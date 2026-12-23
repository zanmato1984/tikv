// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! A per-thread ledger of what building an executor tree constructs, for
//! the bind-once tests: one statement context per request, no allocation
//! before an integer plan's refusals, and no projection built that the
//! stream does not attach. `LEGACY` forces the order before bind once, so a
//! test can compare both orders.
// The runner-level tests that read every count need `testexport`.
#![cfg_attr(not(feature = "testexport"), allow(dead_code))]
use std::cell::Cell;

thread_local! {
    static CONTEXTS: Cell<usize> = const { Cell::new(0) };
    static PLAN_ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static PROJECTION_BUILDS: Cell<usize> = const { Cell::new(0) };
    static PROJECTION_ATTACHED: Cell<usize> = const { Cell::new(0) };
    static CATALOG_CALLS: Cell<usize> = const { Cell::new(0) };
    static INPUT_PROJECTIONS: Cell<usize> = const { Cell::new(0) };
    static LEGACY: Cell<bool> = const { Cell::new(false) };
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Ledger {
    /// `StatementContext`s built from the request's settings.
    pub(crate) contexts: usize,
    /// Integer plans that passed every allocation-free refusal.
    pub(crate) plan_allocations: usize,
    /// Projection operators built from a decision.
    pub(crate) projection_builds: usize,
    /// Projections the stream attached as a stage.
    pub(crate) projection_attached: usize,
    /// Call nodes the shared catalog was asked to bind.
    pub(crate) catalog_calls: usize,
    /// Input projections a blocking operator built.
    pub(crate) input_projections: usize,
}

fn bump(counter: &'static std::thread::LocalKey<Cell<usize>>) {
    counter.with(|count| count.set(count.get() + 1));
}

pub(crate) fn context() {
    bump(&CONTEXTS);
}

pub(crate) fn plan_allocation() {
    bump(&PLAN_ALLOCATIONS);
}

pub(crate) fn projection_build() {
    bump(&PROJECTION_BUILDS);
}

pub(crate) fn projection_attached() {
    bump(&PROJECTION_ATTACHED);
}

pub(crate) fn catalog_call() {
    bump(&CATALOG_CALLS);
}

pub(crate) fn input_projection() {
    bump(&INPUT_PROJECTIONS);
}

/// The counts since the last call, which resets them.
pub(crate) fn take() -> Ledger {
    Ledger {
        contexts: CONTEXTS.take(),
        plan_allocations: PLAN_ALLOCATIONS.take(),
        projection_builds: PROJECTION_BUILDS.take(),
        projection_attached: PROJECTION_ATTACHED.take(),
        catalog_calls: CATALOG_CALLS.take(),
        input_projections: INPUT_PROJECTIONS.take(),
    }
}

/// Whether the pre-bind-once order is forced on this thread.
pub(crate) fn legacy() -> bool {
    LEGACY.get()
}

/// Run `f` with the pre-bind-once order: a context per binding; in a
/// Projection's integer plan, eligibility checked after allocating and no
/// pre-check of a non-BOOLEAN call (so the catalog binds it twice); a
/// projection built before the alias decision; the aggregate bound after its
/// input projections; and a Selection condition built before the next one is
/// admitted.
pub(crate) fn with_legacy<T>(f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            LEGACY.set(self.0);
        }
    }
    let _reset = Reset(LEGACY.replace(true));
    f()
}
