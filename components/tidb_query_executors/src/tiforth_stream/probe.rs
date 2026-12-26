// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Observe real BP calls only for a request with an installed probe.
//! Weak references compare identity without retaining a pipe.
use std::sync::Weak;

use broken_pipeline::{PipeOperator, SharedSourceOp};

use super::*;

#[derive(Debug, Default)]
pub(crate) struct Probe {
    pub calls: Vec<(usize, String, Weak<dyn PipeOperator<Types>>)>,
}

pub(crate) type Watch = Arc<Mutex<Probe>>;

struct Observed(SharedPipeOp<Types>, Watch);

impl PipeOperator<Types> for Observed {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn pipe(&self, ctx: &TaskContext<Types>, task: usize, input: Option<Batch>) -> Output {
        self.1
            .lock()
            .unwrap()
            .calls
            .push((task, self.name().to_owned(), Arc::downgrade(&self.0)));
        self.0.pipe(ctx, task, input)
    }
    fn has_drain(&self) -> bool {
        self.0.has_drain()
    }
    fn drain(&self, ctx: &TaskContext<Types>, task: usize) -> Output {
        self.0.drain(ctx, task)
    }
    fn implicit_source(&self) -> Option<SharedSourceOp<Types>> {
        self.0.implicit_source()
    }
}

pub(super) fn observe(
    pipes: Vec<SharedPipeOp<Types>>,
    watch: &Option<Watch>,
) -> Vec<SharedPipeOp<Types>> {
    let Some(watch) = watch else { return pipes };
    pipes
        .into_iter()
        .map(|pipe| Arc::new(Observed(pipe, watch.clone())) as SharedPipeOp<Types>)
        .collect()
}
