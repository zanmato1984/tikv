// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Observe a scoped endpoint’s first result backing and preceding allocation
//! refusals.

use std::sync::{Arc, Mutex, Weak, mpsc};

use arrow_array::Int64Array;
use tiforth_memory::{RetainedLayout, SiteId};
use tikv_util::memory::MemoryQuota;

#[derive(Clone, Copy)]
pub struct DeniedAllocation {
    pub site: SiteId,
    pub layout: RetainedLayout,
    pub in_use: usize,
    pub attempts: usize,
}

struct Watch {
    quota: Arc<MemoryQuota>,
    sender: Mutex<Option<mpsc::Sender<Int64Array>>>,
    denial: Mutex<Option<DeniedAllocation>>,
    #[cfg(test)]
    eof: Mutex<bool>,
}

static WATCHES: Mutex<Vec<Weak<Watch>>> = Mutex::new(Vec::new());

pub struct Observation {
    watch: Arc<Watch>,
    receiver: mpsc::Receiver<Int64Array>,
}

pub fn observe_first_page(quota: &Arc<MemoryQuota>) -> Observation {
    let (sender, receiver) = mpsc::channel();
    let watch = Arc::new(Watch {
        quota: quota.clone(),
        sender: Mutex::new(Some(sender)),
        denial: Mutex::new(None),
        #[cfg(test)]
        eof: Mutex::new(false),
    });
    WATCHES.lock().unwrap().push(Arc::downgrade(&watch));
    Observation { watch, receiver }
}

impl Observation {
    #[cfg(test)]
    pub fn observed_eof(&self) -> bool {
        *self.watch.eof.lock().unwrap()
    }

    pub fn denial(&self) -> Option<DeniedAllocation> {
        *self.watch.denial.lock().unwrap()
    }

    pub fn take(&self) -> Option<Int64Array> {
        self.receiver.try_recv().ok()
    }
}

impl Drop for Observation {
    fn drop(&mut self) {
        WATCHES
            .lock()
            .unwrap()
            .retain(|w| w.as_ptr() != Arc::as_ptr(&self.watch));
    }
}

pub(super) fn capture(quota: &Arc<MemoryQuota>, counts: &Int64Array) {
    WATCHES.lock().unwrap().retain(|weak| {
        let Some(watch) = weak.upgrade() else {
            return false;
        };
        if !Arc::ptr_eq(quota, &watch.quota) {
            return true;
        }
        if let Some(sender) = watch.sender.lock().unwrap().take() {
            let _ = sender.send(counts.slice(0, 1));
        }
        true
    });
}

#[cfg(test)]
pub fn record_eof(quota: &Arc<MemoryQuota>) {
    for watch in WATCHES.lock().unwrap().iter().filter_map(Weak::upgrade) {
        if Arc::ptr_eq(quota, &watch.quota) {
            *watch.eof.lock().unwrap() = true;
        }
    }
}

pub(super) fn capture_denial(quota: &Arc<MemoryQuota>, site: SiteId, layout: RetainedLayout) {
    for watch in WATCHES.lock().unwrap().iter().filter_map(Weak::upgrade) {
        if Arc::ptr_eq(quota, &watch.quota) {
            let mut denial = watch.denial.lock().unwrap();
            let attempts = denial.as_ref().map_or(1, |last| last.attempts + 1);
            *denial = Some(DeniedAllocation {
                site,
                layout,
                in_use: quota.in_use(),
                attempts,
            });
        }
    }
}
