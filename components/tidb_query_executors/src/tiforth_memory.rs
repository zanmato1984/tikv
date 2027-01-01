// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::{
    alloc::{GlobalAlloc, Layout},
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use protobuf::Message;
use tidb_query_common::error::{Error, ErrorInner, EvaluateError};
use tiforth_memory::{
    HostAllocator, HostBlock, HostMemory, HostRelease, MemoryError, RetainedLayout, SiteId,
};
use tikv_util::memory::MemoryQuota;

mod poll;
pub use poll::OperatorQuota;

// TiDB ErrMemExceedThreshold. This is a SQL failure, not a read-pool
// rejection: retrying the same request cannot reduce its working set.
pub(crate) const QUOTA_MESSAGE: &str =
    "TiForth operator memory exceeded server.end-point-tiforth-memory-quota";

/// Each DAG has one allocator backed by the endpoint's shared operator
/// quota. Keep the cause local to this DAG: a sibling can exhaust the same
/// pool without changing this request's result.
#[derive(Clone)]
pub(crate) struct OperatorMemory(Arc<CoprocessorMemory>);

struct CoprocessorMemory {
    quota: OperatorQuota,
    balance: poll::Account,
    denied: AtomicBool,
}

impl From<Arc<MemoryQuota>> for OperatorMemory {
    fn from(pool: Arc<MemoryQuota>) -> Self {
        Self::from(OperatorQuota::from(pool))
    }
}

impl From<OperatorQuota> for OperatorMemory {
    fn from(quota: OperatorQuota) -> Self {
        let memory = Arc::new(CoprocessorMemory {
            quota,
            balance: poll::Account::default(),
            denied: AtomicBool::new(false),
        });
        memory.quota.register(&memory);
        Self(memory)
    }
}

impl OperatorMemory {
    pub(crate) fn pool(&self) -> &Arc<MemoryQuota> {
        self.0.quota.pool()
    }

    pub(crate) fn host(&self) -> HostMemory {
        HostMemory::new(self.0.clone())
    }

    /// Several Arrow and pipeline boundaries erase the underlying error
    /// type. Check the allocator's actual refusal at the build/pull boundary
    /// instead of guessing from display text or the current pool balance.
    pub(crate) fn finish<T>(
        memory: Option<&Self>,
        result: tidb_query_common::Result<T>,
    ) -> tidb_query_common::Result<T> {
        let Some(memory) = memory else { return result };
        if memory.0.denied.load(Ordering::Relaxed) {
            memory.0.denied.store(false, Ordering::Relaxed);
            if let Err(error) = &result {
                if matches!(
                    error.0.as_ref(),
                    ErrorInner::Evaluate(EvaluateError::Other(_))
                ) {
                    return Err(quota_error());
                }
            }
        }
        result
    }
}

pub(crate) fn quota_error() -> Error {
    let error = EvaluateError::Custom {
        code: 8001,
        msg: QUOTA_MESSAGE.into(),
    };
    // A failure opening a pipeline occurs before a DAG handler exists.
    // Carry the same SQL condition through that path and the runtime path.
    match crate::runner::evaluation_response(&error).write_to_bytes() {
        Ok(data) => EvaluateError::SelectResponse {
            code: error.code(),
            msg: error.to_string(),
            data,
        }
        .into(),
        Err(_) => error.into(),
    }
}

#[cfg(test)]
pub(crate) fn host_memory(quota: Arc<MemoryQuota>) -> HostMemory {
    OperatorMemory::from(quota).host()
}

/// The allocator behind [`host_memory`], for a test host that wraps it.
#[cfg(test)]
pub(crate) fn host_allocator(quota: Arc<MemoryQuota>) -> Arc<dyn HostAllocator> {
    OperatorMemory::from(quota).0
}

impl HostAllocator for CoprocessorMemory {
    fn allocate(
        self: Arc<Self>,
        layout: RetainedLayout,
        site: SiteId,
    ) -> Result<HostBlock, MemoryError> {
        // SAFETY: the layout is valid and nonempty, and the block's release
        // frees it with the same allocator.
        let block = unsafe {
            allocate_block(
                self.clone(),
                |physical| tikv_alloc::allocator().alloc(physical),
                layout,
                site,
            )
        };
        if matches!(block, Err(MemoryError::Denied)) {
            self.denied.store(true, Ordering::Relaxed);
        }
        block
    }

    /// Reads the books only. By default the block would be allocated and given
    /// back: other requests could miss the memory in that moment, and a refusal
    /// would pass as the cause of a later failure. What the polls of other DAGs
    /// have not spent, some KiB each, counts as used.
    fn has_room(self: Arc<Self>, layout: RetainedLayout, _: SiteId) -> bool {
        let pool = self.quota.pool();
        layout.charge() <= pool.capacity().saturating_sub(pool.in_use())
    }
}

/// Admit and allocate one block. The DAG's memory releases it: the block's
/// token is the poll that lent its bytes, so it needs no owner of its own.
///
/// # Safety
/// A nonnull pointer returned by `alloc` must be a unique allocation of its
/// argument by `tikv_alloc::allocator()`, which releases it.
unsafe fn allocate_block(
    memory: Arc<CoprocessorMemory>,
    alloc: impl FnOnce(Layout) -> *mut u8,
    layout: RetainedLayout,
    site: SiteId,
) -> Result<HostBlock, MemoryError> {
    let charge = memory.charge(layout.charge()).map_err(|_| {
        #[cfg(feature = "testexport")]
        crate::tiforth_count_test::capture_denial(memory.quota.pool(), site, layout);
        MemoryError::Denied
    })?;
    #[cfg(feature = "testexport")]
    crate::tiforth_count_test::capture_grant(memory.quota.pool(), site);
    let physical = layout.layout();
    let ptr = if physical.size() == 0 {
        // GlobalAlloc does not accept empty layouts. Overhead, if any, is still
        // charged.
        physical.dangling_ptr()
    } else {
        // A null return drops the guard above, undoing admission without
        // retrying on another allocator.
        NonNull::new(alloc(physical)).ok_or(MemoryError::AllocationFailure)?
    };
    let poll = charge.into_poll();
    // SAFETY: the unique allocation (or aligned empty sentinel) is handed to
    // TiForth together with the memory and the poll that charged it; the
    // caller guarantees the allocator that memory frees it with.
    Ok(unsafe { HostBlock::from_raw_parts_with_token(ptr, layout, site, poll, memory) })
}

impl HostRelease for CoprocessorMemory {
    unsafe fn release(&self, ptr: NonNull<u8>, layout: RetainedLayout, site: SiteId) {
        // SAFETY: the caller transfers the block under the same contract.
        unsafe { self.release_with_token(ptr, layout, site, poll::EXACT) };
    }

    unsafe fn release_with_token(
        &self,
        ptr: NonNull<u8>,
        layout: RetainedLayout,
        _: SiteId,
        poll: u32,
    ) {
        if layout.layout().size() != 0 {
            // SAFETY: HostBlock returns its original, unreleased allocation and layout.
            unsafe { tikv_alloc::allocator().dealloc(ptr.as_ptr(), layout.layout()) };
        }
        self.refund(layout.charge(), poll);
    }
}

#[cfg(test)]
mod tests {
    use std::{
        ptr,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use tiforth_memory::ScalarLayout;

    use super::*;

    const SITE: SiteId = SiteId::host(1);

    #[test]
    fn denial_is_local_to_one_dag_and_never_overrides_a_typed_error() {
        let pool = Arc::new(MemoryQuota::new(0));
        let first = OperatorMemory::from(pool.clone());
        let other = OperatorMemory::from(pool.clone());
        let deny = || {
            let plan = ScalarLayout::<i64>::try_new(1, 0).unwrap();
            assert!(matches!(
                plan.try_allocate(&first.host(), SITE),
                Err(MemoryError::Denied)
            ));
        };
        let failure = || -> tidb_query_common::Result<()> {
            Err(EvaluateError::Other("Denied".into()).into())
        };
        deny();
        let unchanged = |memory: &OperatorMemory| {
            let err = OperatorMemory::finish(Some(memory), failure()).unwrap_err();
            assert!(
                matches!(*err.0, ErrorInner::Evaluate(EvaluateError::Other(msg)) if msg == "Denied")
            );
        };
        unchanged(&other);
        let error = OperatorMemory::finish(Some(&first), failure()).unwrap_err();
        let ErrorInner::Evaluate(EvaluateError::SelectResponse { code, msg, data }) = *error.0
        else {
            panic!("expected a serialized SQL condition");
        };
        assert_eq!(code, 8001);
        assert_eq!(msg, QUOTA_MESSAGE);
        let response: tipb::SelectResponse = protobuf::parse_from_bytes(&data).unwrap();
        assert_eq!(response.get_error().get_code(), 8001);
        assert_eq!(response.get_error().get_msg(), QUOTA_MESSAGE);
        unchanged(&first);
        deny();
        let deadline =
            OperatorMemory::finish::<()>(Some(&first), Err(EvaluateError::DeadlineExceeded.into()))
                .unwrap_err();
        assert!(matches!(
            *deadline.0,
            ErrorInner::Evaluate(EvaluateError::DeadlineExceeded)
        ));
        assert_eq!(pool.in_use(), 0);
    }

    #[test]
    fn a_question_for_room_reads_the_books() {
        let layout = RetainedLayout::new(100, 8, 7).unwrap();
        let enough = 13 + layout.charge();
        for (limit, fits) in [(enough, true), (enough - 1, false)] {
            let quota = Arc::new(MemoryQuota::new(limit));
            quota.alloc(13).unwrap();
            let memory = OperatorMemory::from(quota.clone());
            for _ in 0..2 {
                assert_eq!(memory.host().has_room(layout, SITE), fits);
                assert_eq!(quota.in_use(), 13);
            }
            // The request itself gets the same answer.
            assert_eq!(memory.host().try_allocate(layout, SITE).is_ok(), fits);
        }
    }

    #[test]
    fn a_refused_question_for_room_is_not_the_cause_of_a_later_failure() {
        let memory = OperatorMemory::from(Arc::new(MemoryQuota::new(0)));
        let layout = RetainedLayout::new(100, 8, 7).unwrap();
        let fail = || -> tidb_query_common::Result<()> {
            Err(EvaluateError::Other("another cause".into()).into())
        };
        assert!(!memory.host().has_room(layout, SITE));
        let error = OperatorMemory::finish(Some(&memory), fail()).unwrap_err();
        assert!(
            matches!(*error.0, ErrorInner::Evaluate(EvaluateError::Other(msg)) if msg == "another cause")
        );
        // A refused request is the cause.
        assert!(memory.host().try_allocate(layout, SITE).is_err());
        let error = OperatorMemory::finish(Some(&memory), fail()).unwrap_err();
        assert!(matches!(
            *error.0,
            ErrorInner::Evaluate(EvaluateError::SelectResponse { code: 8001, .. })
        ));
    }

    #[test]
    fn last_slice_refunds_only_its_origin() {
        let plan = ScalarLayout::<i64>::try_new(2, 9).unwrap();
        let charge = plan.retained_layout().charge();
        let quota = Arc::new(MemoryQuota::new(charge + 13));
        let control = Arc::new(MemoryQuota::new(charge));
        // This baseline detects a duplicate refund even though the counter
        // saturates at zero.
        quota.alloc(13).unwrap();
        let slice = {
            let memory = host_memory(Arc::clone(&quota));
            let mut values = plan.try_allocate(&memory, SITE).unwrap();
            assert!(matches!(
                plan.try_allocate(&memory, SITE),
                Err(MemoryError::Denied)
            ));
            values.as_mut_bytes()[8..].copy_from_slice(&40_i64.to_ne_bytes());
            values.freeze().slice(1, 1)
        };
        assert_eq!(quota.in_use(), 13 + charge);
        let other_work = plan
            .try_allocate(&host_memory(Arc::clone(&control)), SITE)
            .unwrap();
        assert_eq!(control.in_use(), charge);
        std::thread::spawn(move || assert_eq!(slice.as_ref(), &[40]))
            .join()
            .unwrap();
        assert_eq!(quota.in_use(), 13);
        assert_eq!(control.in_use(), charge);
        drop(other_work);
        assert_eq!(control.in_use(), 0);
    }

    #[test]
    fn empty_allocation_still_reserves_overhead() {
        let layout = RetainedLayout::new(0, 64, 7).unwrap();
        let quota = Arc::new(MemoryQuota::new(7));
        let memory = host_memory(Arc::clone(&quota));
        let empty = memory.try_allocate(layout, SITE).unwrap();
        assert_eq!(empty.as_ptr() as usize % 64, 0);
        assert_eq!(quota.in_use(), 7);
        assert!(matches!(
            memory.try_allocate(layout, SITE),
            Err(MemoryError::Denied)
        ));
        drop(empty);
        assert_eq!(quota.in_use(), 0);
    }

    #[test]
    fn physical_failure_rolls_back_admission() {
        let quota = Arc::new(MemoryQuota::new(32));
        let observed = AtomicUsize::new(0);
        let layout = RetainedLayout::new(1, 16, 7).unwrap();
        // SAFETY: null indicates allocation failure; no pointer is ever returned.
        let block = unsafe {
            allocate_block(
                OperatorMemory::from(quota.clone()).0,
                |_| {
                    observed.store(quota.in_use(), Ordering::Relaxed);
                    ptr::null_mut()
                },
                layout,
                SITE,
            )
        };
        assert!(matches!(block, Err(MemoryError::AllocationFailure)));
        assert_eq!(observed.load(Ordering::Relaxed), layout.charge());
        assert_eq!(quota.in_use(), 0);
    }
}
