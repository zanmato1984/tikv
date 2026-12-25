// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The endpoint pool owns every byte, including unspent credit. Only the
//! active balance is per DAG. Only registration, resize and a refused
//! exact request take the registry lock. A sweep that holds it may wait
//! for an in-flight quota transfer. No transfer holds or takes a lock.

use std::{
    future::{Future, poll_fn},
    pin::pin,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering::SeqCst},
    },
};

use tikv_util::memory::{MemoryQuota, MemoryQuotaExceeded, OwnedAllocated};

use super::{CoprocessorMemory, OperatorMemory};

/// All DAGs on an endpoint share this handle, including requests built
/// before an online configuration change.
#[derive(Clone)]
pub struct OperatorQuota(Arc<Pool>);

struct Pool {
    quota: Arc<MemoryQuota>,
    frozen: AtomicBool,
    accounts: Mutex<Vec<Weak<CoprocessorMemory>>>,
}

impl From<Arc<MemoryQuota>> for OperatorQuota {
    fn from(quota: Arc<MemoryQuota>) -> Self {
        Self(Arc::new(Pool {
            quota,
            frozen: AtomicBool::new(false),
            accounts: Mutex::new(Vec::new()),
        }))
    }
}

impl OperatorQuota {
    pub fn pool(&self) -> &Arc<MemoryQuota> {
        &self.0.quota
    }

    pub fn set_capacity(&self, capacity: usize) {
        self.without_spare(|| self.pool().set_capacity(capacity));
    }

    pub(super) fn register(&self, account: &Arc<CoprocessorMemory>) {
        let mut accounts = self.0.accounts.lock().unwrap();
        if accounts.len() == accounts.capacity() {
            accounts.retain(|entry| entry.strong_count() != 0);
        }
        accounts.push(Arc::downgrade(account));
    }

    // Disable reuse for the remainder of each active poll. A peer cannot
    // put refunded bytes back into reclaimed credit during the exact retry.
    fn without_spare<T>(&self, action: impl FnOnce() -> T) -> T {
        let mut accounts = self.0.accounts.lock().unwrap();
        self.0.frozen.store(true, SeqCst);
        accounts.retain(|entry| {
            if let Some(owner) = entry.upgrade() {
                owner.close();
                true
            } else {
                false
            }
        });
        let result = action();
        self.0.frozen.store(false, SeqCst);
        result
    }

    fn exact(
        &self,
        mut admit: impl FnMut() -> Result<(), MemoryQuotaExceeded>,
    ) -> Result<(), MemoryQuotaExceeded> {
        if admit().is_ok() {
            return Ok(());
        }
        self.without_spare(admit)
    }
}

struct PollGuard<'a>(&'a CoprocessorMemory);

impl Drop for PollGuard<'_> {
    fn drop(&mut self) {
        self.0.close();
    }
}

impl OperatorMemory {
    pub(crate) async fn pull<F: Future>(&self, rows: usize, next: F) -> F::Output {
        let mut next = pin!(next);
        poll_fn(|cx| {
            let _guard = self.0.begin(rows);
            next.as_mut().poll(cx)
        })
        .await
    }

    // The native handoff already groups columns in a single reservation.
    // Retry it against actual usage just like an oversized Arrow buffer.
    pub(crate) fn admit_output(
        &self,
        charge: &mut OwnedAllocated,
        bytes: usize,
    ) -> Result<(), MemoryQuotaExceeded> {
        self.0.quota.exact(|| charge.alloc(bytes))
    }
}

// A poll never lends credit to its successor. A single compare/exchange
// covers the generation, the target and the remaining bytes, so a late
// refund cannot race a withdrawal or resurrect a closed poll.
#[derive(Default)]
pub(super) struct Account(AtomicU64);

#[derive(Clone, Copy)]
struct Balance {
    poll: u32,
    target: u16,
    spare: u16,
}

const BUSY: u16 = u16::MAX;

/// In place of the number of the poll that lent a block's bytes: the block
/// was charged to the endpoint pool itself. Polls count from one.
pub(super) const EXACT: u32 = 0;

const _: () = assert!(crate::runner::BATCH_MAX_SIZE * 13 < BUSY as usize);

impl Balance {
    fn word(self) -> u64 {
        (u64::from(self.poll) << 32) | (u64::from(self.target) << 16) | u64::from(self.spare)
    }
}

impl Account {
    fn load(&self) -> Balance {
        let word = self.0.load(SeqCst);
        Balance {
            poll: (word >> 32) as u32,
            target: (word >> 16) as u16,
            spare: word as u16,
        }
    }
    fn replace(&self, old: Balance, spare: u16) -> bool {
        self.0
            .compare_exchange(old.word(), Balance { spare, ..old }.word(), SeqCst, SeqCst)
            .is_ok()
    }
    fn publish(&self, b: Balance) {
        self.0.store(b.word(), SeqCst);
    }
}

impl CoprocessorMemory {
    fn begin(&self, rows: usize) -> PollGuard<'_> {
        // Only the runner polls its own future. Its previous guard closed
        // the old balance before returning Pending.
        let last = self.balance.load();
        debug_assert_eq!(last.target, 0);
        let rows = rows.min(crate::runner::BATCH_MAX_SIZE);
        let bytes = rows * (size_of::<i64>() + size_of::<u32>()) + rows.div_ceil(8);
        // Exhausting the generation space falls back to exact admission.
        if let Some(poll) = last.poll.checked_add(1) {
            self.balance.publish(Balance {
                poll,
                target: bytes as u16,
                spare: 0,
            });
        }
        PollGuard(self)
    }

    fn close(&self) {
        loop {
            let b = self.balance.load();
            if b.target == 0 {
                return;
            }
            if b.spare == BUSY {
                // A transfer touches only the atomic MemoryQuota. It
                // publishes the outcome before any possible slow retry.
                std::hint::spin_loop();
                continue;
            }
            if self.balance.replace(b, BUSY) {
                self.return_spare(b);
                return;
            }
        }
    }

    fn return_spare(&self, b: Balance) {
        if b.spare != 0 {
            self.quota.pool().free(usize::from(b.spare));
        }
        self.balance.publish(Balance {
            poll: b.poll,
            target: 0,
            spare: 0,
        });
    }

    fn debit(&self, bytes: usize) -> Result<u32, MemoryQuotaExceeded> {
        loop {
            let b = self.balance.load();
            if bytes >= usize::from(b.target) || b.spare == BUSY {
                break;
            }
            let n = bytes as u16;
            if let Some(left) = b.spare.checked_sub(n) {
                if self.balance.replace(b, left) {
                    return Ok(b.poll);
                }
                continue;
            }
            if !self.balance.replace(b, BUSY) {
                continue;
            }
            // Publish BUSY before reading the freeze flag. Either this
            // transfer sees the freeze or the sweep sees the transfer.
            if !self.quota.0.frozen.load(SeqCst)
                && self
                    .quota
                    .pool()
                    .alloc(usize::from(b.target - b.spare))
                    .is_ok()
            {
                self.balance.publish(Balance {
                    spare: b.target - n,
                    ..b
                });
                return Ok(b.poll);
            }
            self.return_spare(b);
            break;
        }
        self.quota
            .exact(|| self.quota.pool().alloc(bytes))
            .map(|_| EXACT)
    }

    pub(super) fn charge(&self, bytes: usize) -> Result<Charge<'_>, MemoryQuotaExceeded> {
        let poll = self.debit(bytes)?;
        Ok(Charge {
            owner: self,
            poll,
            bytes,
        })
    }

    /// Return `bytes` that `poll` lent: to that poll if it is still open, or
    /// else, as for an exact charge, to the endpoint pool.
    pub(super) fn refund(&self, bytes: usize, poll: u32) {
        if poll != EXACT {
            loop {
                let b = self.balance.load();
                if poll != b.poll || b.spare == BUSY || bytes > usize::from(b.target - b.spare) {
                    break;
                }
                if self.balance.replace(b, b.spare + bytes as u16) {
                    return;
                }
            }
        }
        self.quota.pool().free(bytes);
    }
}

/// Admitted bytes that no block holds yet. Dropping it refunds them.
pub(super) struct Charge<'a> {
    owner: &'a CoprocessorMemory,
    poll: u32,
    bytes: usize,
}

impl Charge<'_> {
    /// Hand the charge to a block, whose release refunds it to this poll.
    pub(super) fn into_poll(self) -> u32 {
        std::mem::ManuallyDrop::new(self).poll
    }
}

impl Drop for Charge<'_> {
    fn drop(&mut self) {
        self.owner.refund(self.bytes, self.poll);
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::Barrier,
        task::{Context, Poll},
        thread,
    };

    use futures::task::noop_waker_ref;
    use tiforth_memory::{MemoryError, RetainedLayout, SiteId};

    use super::*;

    const SITE: SiteId = SiteId::host(1);

    fn page(bytes: usize) -> RetainedLayout {
        RetainedLayout::new(bytes, 1, 0).unwrap()
    }

    #[test]
    fn sibling_spare_cannot_deny_a_dag_or_native_output() {
        for reserved in [false, true] {
            for output in [false, true] {
                let pool = OperatorQuota::from(Arc::new(MemoryQuota::new(100)));
                let first = OperatorMemory::from(pool.clone());
                let second = OperatorMemory::from(pool.clone());
                let gate = Arc::new(Barrier::new(2));
                let peer = gate.clone();
                let handle = thread::spawn(move || {
                    let _poll = reserved.then(|| first.0.begin(8));
                    let first_block = first.host().try_allocate(page(17), SITE).unwrap();
                    peer.wait();
                    peer.wait();
                    drop(first_block);
                });
                gate.wait();
                let before = pool.pool().in_use();
                let _poll = reserved.then(|| second.0.begin(8));
                let mut native = OwnedAllocated::new(pool.pool().clone());
                let block = if output {
                    second
                        .admit_output(&mut native, 83)
                        .map(|_| None)
                        .map_err(|_| MemoryError::Denied)
                } else {
                    second.host().try_allocate(page(83), SITE).map(Some)
                };
                let full = pool.pool().in_use();
                let extra = second.host().try_allocate(page(1), SITE);
                gate.wait();
                handle.join().unwrap();
                assert_eq!(before, if reserved { 97 } else { 17 });
                assert_eq!(full, 100);
                assert!(matches!(extra, Err(MemoryError::Denied)));
                assert_eq!(pool.pool().in_use(), 83);
                drop(block.unwrap());
                drop(native);
                assert_eq!(pool.pool().in_use(), 0);
            }
        }
    }

    #[test]
    fn pending_closes_the_poll_and_a_late_drop_returns_to_the_pool() {
        let pool = Arc::new(MemoryQuota::new(256));
        let dag = OperatorMemory::from(pool.clone());
        let (tx, rx) = std::sync::mpsc::channel();
        let next = async {
            for _ in 0..12 {
                let tmp = dag.host().try_allocate(page(16), SITE).unwrap();
                assert_eq!(pool.in_use(), 97);
                drop(tmp);
                assert_eq!(pool.in_use(), 97);
            }
            let live = dag.host().try_allocate(page(25), SITE).unwrap();
            assert!(tx.send(live).is_ok());
            let _tail = dag.host().try_allocate(page(2), SITE).unwrap();
            std::future::pending::<()>().await
        };
        {
            let mut next = pin!(dag.pull(8, next));
            assert!(matches!(
                next.as_mut()
                    .poll(&mut Context::from_waker(noop_waker_ref())),
                Poll::Pending
            ));
            assert_eq!(pool.in_use(), 27);
        }
        assert_eq!(pool.in_use(), 25);
        let prior = rx.recv().unwrap();
        let guard = dag.0.begin(8);
        let current = dag.host().try_allocate(page(20), SITE).unwrap();
        assert_eq!(pool.in_use(), 122);
        thread::spawn(move || drop(prior)).join().unwrap();
        assert_eq!(pool.in_use(), 97);
        drop(guard);
        assert_eq!(pool.in_use(), 20);
        drop(current);
        assert_eq!(pool.in_use(), 0);
    }

    #[test]
    fn exact_fit_large_block_and_runtime_shrink() {
        let pool = OperatorQuota::from(Arc::new(MemoryQuota::new(198)));
        let dag = OperatorMemory::from(pool.clone());
        let _poll = dag.0.begin(8);
        let small = dag.host().try_allocate(page(2), SITE).unwrap();
        let large = dag.host().try_allocate(page(101), SITE).unwrap();
        assert_eq!(pool.pool().in_use(), 198);
        pool.set_capacity(104);
        assert_eq!(pool.pool().in_use(), 103);
        let last = dag.host().try_allocate(page(1), SITE).unwrap();
        assert!(matches!(
            dag.host().try_allocate(page(1), SITE),
            Err(MemoryError::Denied)
        ));
        drop((small, large, last));
        assert_eq!(pool.pool().in_use(), 0);
    }

    #[test]
    fn concurrent_pending_cancellation_and_reclamation() {
        let pool = OperatorQuota::from(Arc::new(MemoryQuota::new(8 * 64)));
        let gate = Barrier::new(8);
        thread::scope(|scope| {
            for worker in 0..8 {
                let gate = &gate;
                let dag = OperatorMemory::from(pool.clone());
                scope.spawn(move || {
                    for round in 0..256 {
                        let next = async {
                            let _live = dag.host().try_allocate(page(32), SITE).unwrap();
                            let _other = dag.host().try_allocate(page(32), SITE).unwrap();
                            std::future::pending::<()>().await
                        };
                        let mut next = pin!(dag.pull(8, next));
                        // Synchronize the start, never wait at a barrier
                        // after a fallible allocation.
                        if round == 0 {
                            gate.wait();
                        }
                        let mut cx = Context::from_waker(noop_waker_ref());
                        assert!(next.as_mut().poll(&mut cx).is_pending());
                        if (round + worker) % 2 == 0 {
                            assert!(next.as_mut().poll(&mut cx).is_pending());
                        }
                        // Dropping the suspended future cancels this pull.
                    }
                });
            }
        });
        assert_eq!(pool.pool().in_use(), 0);
    }
}
