// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The scan, CPU steps and output pages share the request deadline.
//! Give yatp the same 1 ms scheduling interval as RangesScanner. A
//! cooperative wait is separate from a request for more source data.
use std::{
    sync::{Arc, Mutex},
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
    #[cfg(test)]
    yielding: bool,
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

    /// Whether the worker may go on before it looks at other requests.
    pub(super) fn in_slice(&self) -> bool {
        let mut slice = self.slice.lock().unwrap();
        let started = slice.started.get_or_insert_with(Instant::now);
        started.saturating_elapsed() < TIME_SLICE
    }

    /// Yield the worker once the slice has ended. The next slice starts
    /// only when the worker runs this request again.
    pub(super) async fn checkpoint(&self) -> Result<(), DeadlineError> {
        self.check()?;
        if self.in_slice() {
            return Ok(());
        }
        #[cfg(test)]
        self.set_yielding(true);
        yatp::task::future::reschedule().await;
        #[cfg(test)]
        self.set_yielding(false);
        self.slice.lock().unwrap().started = Some(Instant::now());
        self.check()
    }
}

#[cfg(test)]
impl Budget {
    pub(super) fn yielding(&self) -> bool {
        self.slice.lock().unwrap().yielding
    }

    fn set_yielding(&self, yielding: bool) {
        self.slice.lock().unwrap().yielding = yielding;
    }

    pub(super) fn expire_slice(&self) {
        self.slice.lock().unwrap().started = Some(Instant::now() - TIME_SLICE * 2);
    }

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
