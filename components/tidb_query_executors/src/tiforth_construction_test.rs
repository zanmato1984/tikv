// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! A per-thread ledger of what building an executor tree constructs, for
//! the bind-once tests: one statement context per request, and one catalog
//! binding per call.
// The runner-level tests that read every count need `testexport`.
#![cfg_attr(not(feature = "testexport"), allow(dead_code))]
use std::cell::Cell;

thread_local! {
    static CONTEXTS: Cell<usize> = const { Cell::new(0) };
    static CATALOG_CALLS: Cell<usize> = const { Cell::new(0) };
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Ledger {
    /// `StatementContext`s built from the request's settings.
    pub(crate) contexts: usize,
    /// Call nodes the shared catalog was asked to bind.
    pub(crate) catalog_calls: usize,
}

fn bump(counter: &'static std::thread::LocalKey<Cell<usize>>) {
    counter.with(|count| count.set(count.get() + 1));
}

pub(crate) fn context() {
    bump(&CONTEXTS);
}

pub(crate) fn catalog_call() {
    bump(&CATALOG_CALLS);
}

/// The counts since the last call, which resets them.
pub(crate) fn take() -> Ledger {
    Ledger {
        contexts: CONTEXTS.take(),
        catalog_calls: CATALOG_CALLS.take(),
    }
}
