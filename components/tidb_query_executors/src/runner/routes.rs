// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Observe successful DAG executor opens. The physical ID in TiKV is the
//! executor's slot in the execution summary. It exists even when TiDB omits
//! every executor_id, and survives a new request for the next page.

use std::borrow::Cow;
#[cfg(any(test, feature = "testexport"))]
use std::sync::{Arc, Mutex};

#[cfg(any(test, feature = "testexport"))]
use serde_json::{Value, json};
use tipb::ExecType;
#[cfg(any(test, feature = "testexport"))]
use tipb::Executor;

#[cfg(any(test, feature = "testexport"))]
pub(crate) mod boundary;

#[cfg(any(test, feature = "testexport"))]
/// Scope a capture to one SQL statement and storage fragment. Share the same
/// capture for all pages. Independent fragments use different names even if
/// they happen to have the same executor IDs.
#[derive(Clone)]
pub struct RouteCapture(Arc<Capture>);

#[cfg(any(test, feature = "testexport"))]
struct Capture {
    stmt: String,
    fragment: String,
    opens: Mutex<Vec<Value>>,
    closes: Mutex<Vec<Value>>,
    boundary: Mutex<Vec<BoundaryReceipt>>,
}

#[cfg(any(test, feature = "testexport"))]
/// One boundary record per native batch and direction. Each conversion
/// interval has two clock reads. Row remapping is outside these intervals.
///
/// - `in`: a scan converting the stored cells it staged into TiForth's Arrow
///   layout (`tiforth_scan`, phase B), once per scan page with rows.
/// - `out`: the runner encoding a TiForth root's Arrow pages into the response,
///   once per batch with rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundaryReceipt {
    pub direction: &'static str,
    pub ns: u64,
    pub rows: u64,
    /// `in`: the stored bytes the conversion read. `out`: the bytes it
    /// appended to the response.
    pub bytes: u64,
}

#[cfg(any(test, feature = "testexport"))]
impl RouteCapture {
    pub fn new(stmt: String, fragment: String) -> Self {
        Self(Arc::new(Capture {
            stmt,
            fragment,
            opens: Mutex::new(Vec::new()),
            closes: Mutex::new(Vec::new()),
            boundary: Mutex::new(Vec::new()),
        }))
    }

    pub fn take(&self) -> Vec<Value> {
        std::mem::take(&mut *self.0.opens.lock().unwrap())
    }

    /// Drain after dropping the runner. Keep opens in construction order
    /// and collect the root closes separately from per-scan diagnostics.
    pub fn take_records(&self) -> Vec<Value> {
        let mut rows = self.take();
        rows.append(&mut *self.0.closes.lock().unwrap());
        rows
    }

    pub fn take_boundary(&self) -> Vec<BoundaryReceipt> {
        std::mem::take(&mut *self.0.boundary.lock().unwrap())
    }

    pub(crate) fn record_boundary(&self, receipt: BoundaryReceipt) {
        self.0.boundary.lock().unwrap().push(receipt);
    }
}

#[derive(Clone, Default)]
pub(crate) struct Routes {
    enabled: bool,
    #[cfg(any(test, feature = "testexport"))]
    plan: Option<Arc<CapturedPlan>>,
}

// Keep these links local to this DAG. The capture can outlive a page,
// while a lookup may open its table scan after the builder has returned.
#[cfg(any(test, feature = "testexport"))]
struct CapturedPlan {
    capture: RouteCapture,
    children: Vec<Vec<String>>,
}

pub(super) enum Engine {
    Host,
    PageForward { limit: u64, paging_size: u64 },
    Tiforth,
    Native(Cow<'static, str>),
}

impl Engine {
    pub(super) fn native(reason: &'static str) -> Self {
        Self::Native(reason.into())
    }
}

impl Routes {
    pub(crate) fn new(
        enabled: bool,
        #[cfg(any(test, feature = "testexport"))] input: Option<(RouteCapture, &[Executor])>,
    ) -> Self {
        #[cfg(any(test, feature = "testexport"))]
        let plan = input.map(|(capture, dag)| {
            let mut children = vec![Vec::new(); dag.len()];
            // Same parent convention as build_executor_tree. Leave malformed
            // edges to the runner's validation, including on a partial open.
            for (slot, executor) in dag.iter().enumerate() {
                let parent = match executor.get_parent_idx() {
                    0 => slot + 1,
                    index => index as usize,
                };
                if slot < parent && parent < dag.len() {
                    children[parent].push(format!("{}/{slot}", capture.0.fragment));
                }
            }
            Arc::new(CapturedPlan { capture, children })
        });
        Self {
            enabled,
            #[cfg(any(test, feature = "testexport"))]
            plan,
        }
    }

    pub(crate) fn scan(&self, slot: usize, tp: ExecType) {
        self.open(slot, tp, Engine::Host);
    }

    pub(super) fn open(&self, slot: usize, tp: ExecType, engine: Engine) {
        self.record(slot, tp, engine, None);
    }

    /// A compiled pipeline has one TiKV executor at its root. Each
    /// other operator still has its own physical summary slot.
    pub(crate) fn stream(&self, slot: usize, tp: ExecType, root: usize) {
        self.record(slot, tp, Engine::Tiforth, (slot != root).then_some(root));
    }

    fn record(&self, slot: usize, tp: ExecType, engine: Engine, owner: Option<usize>) {
        let switch = if self.enabled { "on" } else { "off" };
        let mut forward = None;
        let (name, reason) = match engine {
            Engine::Host => ("host", None),
            Engine::PageForward { limit, paging_size } => {
                debug_assert_eq!(tp, ExecType::TypeTopN);
                debug_assert!(limit > paging_size);
                forward = Some((limit, paging_size));
                ("host", None)
            }
            Engine::Tiforth => {
                debug_assert!(self.enabled);
                ("tiforth", None)
            }
            Engine::Native(reason) => (
                "native",
                Some(if self.enabled {
                    reason
                } else {
                    "switch_off".into()
                }),
            ),
        };
        #[cfg(any(test, feature = "testexport"))]
        if let Some(plan) = &self.plan {
            let capture = &plan.capture;
            let suffix = if forward.is_some() {
                "/page-forward"
            } else {
                ""
            };
            let mut row = json!({
                "host": "tikv",
                "stmt": capture.0.stmt,
                "plan_id": format!("{}/{slot}{suffix}", capture.0.fragment),
                "children": plan.children[slot],
                "operator": format!("{tp:?}"),
                "switch": switch,
                "engine": name,
            });
            if let Some(owner) = owner {
                row["folded_into"] = format!("{}/{owner}", capture.0.fragment).into();
            }
            if let Some((limit, paging_size)) = forward {
                row["limit"] = limit.into();
                row["paging_size"] = paging_size.into();
            }
            if let Some(code) = reason {
                row["reason"] = Value::String(code.into_owned());
            }
            capture.0.opens.lock().unwrap().push(row);
            return;
        }
        {
            // A normal storage request has no replay case ID. Keep its
            // observation in the request log without inventing an SQL ID.
            if let Some(owner) = owner {
                tikv_util::debug!("DAG executor opened"; "host" => "tikv",
                    "plan_id" => slot, "operator" => ?tp, "switch" => switch,
                    "engine" => name, "folded_into" => owner);
            } else if let Some((limit, paging_size)) = forward {
                tikv_util::debug!("DAG executor opened"; "host" => "tikv",
                    "plan_id" => %format_args!("{slot}/page-forward"), "operator" => ?tp,
                    "switch" => switch, "engine" => name, "limit" => limit, "paging_size" => paging_size);
            } else if let Some(code) = reason {
                tikv_util::debug!("DAG executor opened"; "host" => "tikv",
                    "plan_id" => slot, "operator" => ?tp, "switch" => switch,
                    "engine" => name, "reason" => %code);
            } else {
                tikv_util::debug!("DAG executor opened"; "host" => "tikv",
                    "plan_id" => slot, "operator" => ?tp, "switch" => switch, "engine" => name);
            }
        }
    }
}

#[test]
fn capture_uses_original_parent_slots_even_if_a_lookup_child_opens_late() {
    let mut index = Executor::default();
    index.set_parent_idx(2);
    let dag = [index, Executor::default(), Executor::default()];
    let capture = RouteCapture::new("lookup:1".into(), "right".into());
    let routes = Routes::new(true, Some((capture.clone(), &dag)));
    routes.scan(0, ExecType::TypeIndexScan);
    routes.open(2, ExecType::TypeIndexLookUp, Engine::Host);
    routes.scan(1, ExecType::TypeTableScan);
    let rows = capture.take();
    assert_eq!(rows[0]["children"], json!([]));
    assert_eq!(rows[1]["children"], json!(["right/0", "right/1"]));
    assert_eq!(rows[2]["children"], json!([]));
}
