// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::{alloc::GlobalAlloc, panic::RefUnwindSafe, ptr::NonNull, sync::Arc};

use tiforth_memory::{
    HostAllocator, HostBlock, HostMemory, HostRelease, MemoryError, RetainedLayout, SiteId,
};
use tikv_util::memory::{MemoryQuota, OwnedAllocated};

pub(crate) fn host_memory(quota: Arc<MemoryQuota>) -> HostMemory {
    HostMemory::new(Arc::new(CoprocessorMemory(quota)))
}

struct CoprocessorMemory(Arc<MemoryQuota>);

impl HostAllocator for CoprocessorMemory {
    fn allocate(
        self: Arc<Self>,
        layout: RetainedLayout,
        site: SiteId,
    ) -> Result<HostBlock, MemoryError> {
        allocate_block(&self.0, tikv_alloc::allocator(), layout, site)
    }
}

/// Each block keeps its own admission guard, not a borrow from the request.
struct ChargedBlock<A> {
    allocator: A,
    _charge: OwnedAllocated,
}

fn allocate_block<A: GlobalAlloc + Send + Sync + RefUnwindSafe + 'static>(
    quota: &Arc<MemoryQuota>,
    allocator: A,
    layout: RetainedLayout,
    site: SiteId,
) -> Result<HostBlock, MemoryError> {
    let mut charge = OwnedAllocated::new(Arc::clone(quota));
    charge.alloc(layout.charge()).map_err(|_| {
        #[cfg(feature = "testexport")]
        crate::tiforth_count_test::capture_denial(quota, site, layout);
        MemoryError::Denied
    })?;
    #[cfg(feature = "testexport")]
    crate::tiforth_count_test::capture_grant(quota, site);
    let origin = Arc::new(ChargedBlock {
        allocator,
        _charge: charge,
    });
    let physical = layout.layout();
    let ptr = if physical.size() == 0 {
        // GlobalAlloc does not accept empty layouts. Overhead, if any, is still
        // charged.
        physical.dangling_ptr()
    } else {
        // SAFETY: the requested layout is valid and nonempty. A null return drops
        // the guard above, undoing admission without retrying on another allocator.
        NonNull::new(unsafe { origin.allocator.alloc(physical) })
            .ok_or(MemoryError::AllocationFailure)?
    };
    // SAFETY: the unique allocation (or aligned empty sentinel) is handed to
    // TiForth together with the exact allocator and quota guard that own it.
    Ok(unsafe { HostBlock::from_raw_parts(ptr, layout, site, origin) })
}

impl<A: GlobalAlloc + Send + Sync + RefUnwindSafe + 'static> HostRelease for ChargedBlock<A> {
    unsafe fn release(&self, ptr: NonNull<u8>, layout: RetainedLayout, _: SiteId) {
        if layout.layout().size() != 0 {
            // SAFETY: HostBlock returns its original, unreleased allocation and layout.
            unsafe { self.allocator.dealloc(ptr.as_ptr(), layout.layout()) };
        }
        // Dropping the block owner now refunds the original guard.
    }
}

#[cfg(test)]
mod tests {
    use std::{
        alloc::Layout,
        ptr,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use tiforth_memory::ScalarLayout;

    use super::*;

    const SITE: SiteId = SiteId::host(1);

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
        struct OutOfMemory(Arc<MemoryQuota>, Arc<AtomicUsize>);
        // SAFETY: null indicates allocation failure; no pointer is ever returned.
        unsafe impl GlobalAlloc for OutOfMemory {
            unsafe fn alloc(&self, _: Layout) -> *mut u8 {
                self.1.store(self.0.in_use(), Ordering::Relaxed);
                ptr::null_mut()
            }

            unsafe fn dealloc(&self, _: *mut u8, _: Layout) {
                unreachable!()
            }
        }
        let quota = Arc::new(MemoryQuota::new(32));
        let observed = Arc::new(AtomicUsize::new(0));
        let allocator = OutOfMemory(Arc::clone(&quota), Arc::clone(&observed));
        let layout = RetainedLayout::new(1, 16, 7).unwrap();
        assert!(matches!(
            allocate_block(&quota, allocator, layout, SITE),
            Err(MemoryError::AllocationFailure)
        ));
        assert_eq!(observed.load(Ordering::Relaxed), layout.charge());
        assert_eq!(quota.in_use(), 0);
    }
}
