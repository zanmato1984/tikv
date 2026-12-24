// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The scan, CPU tasks and output pages share the request deadline.
//! Give yatp the same 1 ms scheduling interval as RangesScanner. A
//! cooperative wait is separate from a request for more source data.
use std::{
    future::{Future, poll_fn},
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
    time::Duration,
};

use tikv_util::{
    deadline::{Deadline, DeadlineError},
    time::Instant,
};

const TIME_SLICE: Duration = Duration::from_millis(1);

#[derive(Default)]
struct Slice {
    started: Option<Instant>,
    #[cfg(test)]
    collected: Option<usize>,
    yielding: Option<Pin<Box<dyn Future<Output = ()> + Send>>>,
}

#[derive(Clone, Default)]
pub(crate) struct Budget {
    deadline: Option<Deadline>,
    slice: Arc<Mutex<Slice>>,
}

impl Budget {
    pub(crate) fn new(deadline: Option<Deadline>) -> Self {
        Self {
            deadline,
            ..Self::default()
        }
    }

    pub(super) fn check(&self) -> Result<(), DeadlineError> {
        if let Some(deadline) = self.deadline {
            deadline.check()?;
        }
        Ok(())
    }

    /// Only the future polling the query drives BP and this checkpoint.
    /// Keep the reschedule future through suspension. Start the next
    /// interval only when the worker actually runs the request again.
    pub(super) fn poll_slice(&self, cx: &mut Context<'_>) -> Poll<()> {
        let mut yielding = {
            let mut slice = self.slice.lock().unwrap();
            if let Some(pending) = slice.yielding.take() {
                pending
            } else if slice
                .started
                .get_or_insert_with(Instant::now)
                .saturating_elapsed()
                < TIME_SLICE
            {
                return Poll::Ready(());
            } else {
                Box::pin(yatp::task::future::reschedule())
            }
        };
        let result = yielding.as_mut().poll(cx);
        let mut slice = self.slice.lock().unwrap();
        if result.is_pending() {
            slice.yielding = Some(yielding);
        } else {
            slice.started = Some(Instant::now());
        }
        result
    }

    pub(super) fn yielding(&self) -> bool {
        self.slice.lock().unwrap().yielding.is_some()
    }

    /// Also check while draining the rest of an already published page.
    /// That read need not invoke another BP callback.
    pub(super) async fn checkpoint(&self) -> Result<(), DeadlineError> {
        poll_fn(|cx| {
            self.check()?;
            self.poll_slice(cx).map(Ok)
        })
        .await
    }
}

#[cfg(test)]
impl Budget {
    pub(super) fn expire_slice(&self) {
        self.slice.lock().unwrap().started = Some(Instant::now() - TIME_SLICE * 2);
    }

    /// Never end the slice: it starts an hour from now, so the elapsed time
    /// stays zero. A test that counts the wakes of its own waker must not see
    /// the reschedule of a slow run, which wakes that waker too. Each check
    /// then logs tikv_util's "monotonic time jumped back"; that comes from
    /// the future start set here and is expected.
    pub(super) fn hold_slice(&self) {
        self.slice.lock().unwrap().started = Some(Instant::now() + Duration::from_secs(3600));
    }
}

#[cfg(test)]
impl Budget {
    pub(super) fn observe_collection(&self) {
        self.slice.lock().unwrap().collected = Some(0);
    }

    pub(super) fn collected(&self) -> usize {
        self.slice.lock().unwrap().collected.unwrap()
    }

    pub(super) fn on_collected_page(&self) {
        let mut state = self.slice.lock().unwrap();
        if let Some(n) = &mut state.collected {
            *n += 1;
            if *n == 1 {
                state.started = Some(Instant::now() - TIME_SLICE * 2);
            }
        }
    }
}
