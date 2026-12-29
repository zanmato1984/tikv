// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! One close per opened TiKV root. Each unary fragment reads one edge
//! and writes one edge. A LIMIT can close without using either of them.
//! Keep the owner alive if its Arrow response has left the executor.

use tikv_util::time::Instant;

use super::*;

#[derive(Default)]
struct Counts {
    pages: u64,
    ns: u64,
}

impl Counts {
    fn add(&mut self, pages: u64, ns: u64) {
        self.pages = self.pages.saturating_add(pages);
        self.ns = self.ns.saturating_add(ns);
    }
}

struct Root {
    capture: RouteCapture,
    slot: usize,
    input: Mutex<Counts>,
    output: Mutex<Counts>,
}

impl Drop for Root {
    fn drop(&mut self) {
        let input = self.input.get_mut().unwrap();
        let output = self.output.get_mut().unwrap();
        let capture = &self.capture.0;
        capture.closes.lock().unwrap().push(json!({
            "record": "close",
            "host": "tikv",
            "stmt": capture.stmt,
            "plan_id": format!("{}/{}", capture.fragment, self.slot),
            "switch": "on",
            "imports": u64::from(input.pages != 0),
            "exports": u64::from(output.pages != 0),
            "import_pages": input.pages,
            "export_pages": output.pages,
            "import_ns": input.ns,
            "export_ns": output.ns,
        }));
    }
}

#[derive(Clone, Default)]
pub(crate) struct Boundary(Option<Arc<Root>>);

impl Routes {
    pub(crate) fn boundary(&self, slot: usize) -> Boundary {
        Boundary(self.plan.as_ref().map(|plan| {
            debug_assert!(self.enabled);
            Arc::new(Root {
                capture: plan.capture.clone(),
                slot,
                input: Mutex::default(),
                output: Mutex::default(),
            })
        }))
    }
}

impl Boundary {
    pub(crate) fn input(&self) -> InputPage {
        InputPage {
            root: self.0.clone(),
            elapsed: None,
        }
    }

    pub(crate) fn export(&self, pages: usize) -> Option<Export<'_>> {
        self.0.as_deref().filter(|_| pages != 0).map(|root| Export {
            root,
            pages: pages as u64,
            start: Instant::now(),
        })
    }
}

/// Columns used by distinct stages (including keys before arguments)
/// can be demanded at different times. Sum only the conversion intervals
/// and count the native input page once. None means no conversion at all.
pub(crate) struct InputPage {
    root: Option<Arc<Root>>,
    elapsed: Option<u64>,
}

impl InputPage {
    pub(crate) fn interval(&mut self, converting: bool) -> Option<Interval<'_>> {
        (converting && self.root.is_some()).then(|| Interval {
            elapsed: &mut self.elapsed,
            start: Instant::now(),
        })
    }
}

impl Drop for InputPage {
    fn drop(&mut self) {
        if let (Some(root), Some(elapsed)) = (&self.root, self.elapsed) {
            root.input.lock().unwrap().add(1, elapsed);
        }
    }
}

pub(crate) struct Interval<'a> {
    elapsed: &'a mut Option<u64>,
    start: Instant,
}

impl Drop for Interval<'_> {
    fn drop(&mut self) {
        let ns = self.start.saturating_elapsed().as_nanos() as u64;
        *self.elapsed = Some(self.elapsed.unwrap_or(0).saturating_add(ns));
    }
}

pub(crate) struct Export<'a> {
    root: &'a Root,
    pages: u64,
    start: Instant,
}

impl Drop for Export<'_> {
    fn drop(&mut self) {
        let ns = self.start.saturating_elapsed().as_nanos() as u64;
        self.root.output.lock().unwrap().add(self.pages, ns);
    }
}

#[test]
fn close_tracks_page_lifetime_and_reopens_with_the_same_id() {
    let capture = RouteCapture::new("test:1".into(), "scan".into());
    let routes = Routes::new(true, Some((capture.clone(), &[Executor::default()])));
    let first = routes.boundary(0);
    let pending = first.clone();
    drop(first.input());
    for _ in 0..2 {
        let mut page = first.input();
        drop(page.interval(true));
        drop(page.interval(true));
    }
    drop(first);
    assert!(capture.take_records().is_empty());
    drop(pending.export(3));
    drop(pending);
    drop(routes.boundary(0));
    let rows = capture.take_records();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["plan_id"], rows[1]["plan_id"]);
    assert_eq!(rows[0]["imports"], 1);
    assert_eq!(rows[0]["import_pages"], 2);
    assert_eq!(rows[0]["exports"], 1);
    assert_eq!(rows[0]["export_pages"], 3);
    for key in [
        "imports",
        "exports",
        "import_pages",
        "export_pages",
        "import_ns",
        "export_ns",
    ] {
        assert_eq!(rows[1][key], 0);
    }
}
