// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The scan, CPU steps and output pages share the request deadline.
//! Give yatp the same 1 ms scheduling interval as RangesScanner. A
//! cooperative wait is separate from a request for more source data.
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Duration,
};

use tikv_util::{
    deadline::{Deadline, DeadlineError},
    time::Instant,
};

const TIME_SLICE: Duration = Duration::from_millis(1);

/// The time slice that the operators of a request share. One worker at a time
/// runs them.
struct Slice {
    origin: Instant,
    /// When the slice ends, in nanoseconds after `origin`; 0 before the first.
    ends: AtomicU64,
    #[cfg(test)]
    yielding: AtomicBool,
}

impl Slice {
    fn nanos(&self, at: Instant) -> u64 {
        at.saturating_duration_since(self.origin).as_nanos() as u64
    }

    fn start(&self, now: u64) {
        self.ends.store(now + TIME_SLICE.as_nanos() as u64, Relaxed);
    }
}

#[derive(Clone)]
pub(crate) struct Budget {
    /// The deadline on the clock that times a slice, so that one reading
    /// answers for both.
    ends: Option<Instant>,
    slice: Arc<Slice>,
}

impl Budget {
    pub(crate) fn new(deadline: Option<Deadline>) -> Self {
        let origin = Instant::now();
        Self {
            ends: deadline.map(|deadline| origin + deadline.remaining_duration()),
            slice: Arc::new(Slice {
                origin,
                ends: AtomicU64::new(0),
                #[cfg(test)]
                yielding: AtomicBool::new(false),
            }),
        }
    }

    /// Whether the worker may go on before it looks at other requests. An
    /// error once the request is past its deadline.
    pub(super) fn proceed(&self) -> Result<bool, DeadlineError> {
        let now = Instant::now();
        if self.ends.is_some_and(|ends| ends <= now) {
            return Err(DeadlineError);
        }
        let now = self.slice.nanos(now);
        let ends = self.slice.ends.load(Relaxed);
        if ends == 0 {
            self.slice.start(now);
        }
        Ok(ends == 0 || now < ends)
    }

    /// Yield the worker: the slice has ended. The next one starts only when
    /// the worker runs this request again.
    pub(super) async fn give_way(&self) {
        #[cfg(test)]
        self.set_yielding(true);
        yatp::task::future::reschedule().await;
        #[cfg(test)]
        self.set_yielding(false);
        self.slice.start(self.slice.nanos(Instant::now()));
    }
}

#[cfg(test)]
impl Default for Budget {
    fn default() -> Self {
        Self::new(None)
    }
}

#[cfg(test)]
impl Budget {
    pub(super) fn yielding(&self) -> bool {
        self.slice.yielding.load(Relaxed)
    }

    fn set_yielding(&self, yielding: bool) {
        self.slice.yielding.store(yielding, Relaxed);
    }

    pub(super) fn expire_slice(&self) {
        // Long ago, but not the 0 of a request without a slice.
        self.slice.ends.store(1, Relaxed);
    }
}
