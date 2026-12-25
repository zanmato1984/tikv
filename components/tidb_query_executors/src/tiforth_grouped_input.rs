// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Supply key and argument programs from the current Arrow traversal.
//! Keep key errors ahead of argument decoding and native RU accounting.
use std::sync::atomic::{AtomicUsize, Ordering};

use broken_pipeline::{OpOutput, PipeOperator, TaskContext};

use super::*;
use crate::tiforth_stream::linear::{Builder, InputView};

struct Program {
    view: InputView,
    projection: Option<Projection<HashAggTypes>>,
    #[cfg(feature = "testexport")]
    trace: Option<(crate::tiforth_projection_test::Observer, &'static str)>,
}

impl Program {
    fn new(plan: &mut InputProjection, src: &mut Builder) -> Self {
        Self {
            view: src.input_view(plan.raw.clone(), plan.typed.slots()),
            projection: plan.projection.take(),
            #[cfg(feature = "testexport")]
            trace: plan.trace.clone(),
        }
    }

    fn read(&self, batch: &Batch, memory: &HostMemory) -> std::result::Result<Page, HashAggError> {
        let raw = self.view.read(batch, memory)?;
        #[cfg(feature = "testexport")]
        if let Some((trace, stage)) = &self.trace {
            trace
                .lock()
                .unwrap()
                .grouped_inputs
                .push((*stage, raw.num_rows()));
        }
        match &self.projection {
            Some(program) => Ok(Arc::new(program.project(&raw)?)),
            None => Ok(raw),
        }
    }
}

enum Work {
    Scalar(usize),
    Groups(Option<Program>),
    Ordered,
    TopN(u64),
}

pub(super) struct ReadInput {
    first: Program,
    work: Work,
    memory: HostMemory,
    schema: Arc<Schema>,
    // Adjacent breakers have no streaming stage to count producer rows.
    meter: Option<Arc<AtomicUsize>>,
}

impl ReadInput {
    pub(super) fn new(
        plan: &mut BlockingState,
        src: &mut Builder,
        meter: Option<Arc<AtomicUsize>>,
    ) -> Self {
        let first = Program::new(&mut plan.first, src);
        let work = match &plan.result {
            Output::Scalar(calls) => Work::Scalar(*calls),
            Output::Ordered => Work::Ordered,
            Output::Groups(_) => {
                Work::Groups(plan.arguments.as_mut().map(|args| Program::new(args, src)))
            }
            Output::TopN { work_per_row, .. } => Work::TopN(*work_per_row),
        };
        Self {
            first,
            work,
            memory: plan.memory.clone(),
            schema: plan.input.clone(),
            meter,
        }
    }
}

impl PipeOperator<HashAggTypes> for ReadInput {
    fn name(&self) -> &str {
        "TiKV aggregate and sort expressions"
    }

    fn pipe(
        &self,
        _: &TaskContext<HashAggTypes>,
        _: usize,
        input: Option<Batch>,
    ) -> std::result::Result<OpOutput<Batch>, HashAggError> {
        let Some(input) = input else {
            return Err(HashAggError::Protocol(
                "input program resumed without a page",
            ));
        };
        if input.is_empty() {
            return Ok(OpOutput::PipeSinkNeedsMore);
        }
        let rows = input.len() as u64;
        if let Work::Scalar(calls) = self.work {
            record_executor_work(
                ExecutorName::batch_simple_aggr,
                rows.saturating_mul(calls as u64),
            );
        }
        if let Some(rows) = &self.meter {
            rows.fetch_add(input.len(), Ordering::Relaxed);
        }
        let memory = &self.memory;
        let mut page = self.first.read(&input, memory)?;
        match &self.work {
            Work::Groups(arguments) => {
                record_executor_work(ExecutorName::batch_fast_hash_aggr, rows);
                if let Some(args) = arguments {
                    let rest = args.read(&input, memory)?;
                    let columns = page
                        .columns()
                        .iter()
                        .chain(rest.columns())
                        .cloned()
                        .collect();
                    page = Arc::new(
                        tiforth_types::record_batch_with_source_validity(
                            &self.schema,
                            columns,
                            input.len(),
                        )
                        .map_err(HashAggError::Stream)?,
                    );
                }
            }
            Work::TopN(work) => {
                record_executor_work(ExecutorName::batch_top_n, rows.saturating_mul(*work))
            }
            Work::Ordered | Work::Scalar(_) => {}
        }
        Ok(OpOutput::PipeEven(
            Batch::all(page).with_deferred_error(input.deferred_error().cloned()),
        ))
    }
}

// The scan is shared by the entire fragment. A sink ends its stage. An
// ordered aggregate is one more pipe of the same stage, including its drain.
pub(super) struct Channel {
    pub(super) bound: Bound,
    pub(super) pipes: Vec<SharedPipeOp<HashAggTypes>>,
}

/// The input stages of a run, and the pipes of its result stage.
pub(super) fn stages(
    channels: impl Iterator<Item = Channel>,
    suffix: Vec<SharedPipeOp<HashAggTypes>>,
) -> (Vec<Breaker<HashAggTypes>>, Vec<SharedPipeOp<HashAggTypes>>) {
    let mut breakers = Vec::new();
    let mut pipes = Vec::new();
    for channel in channels {
        pipes.extend(channel.pipes);
        match channel.bound {
            Bound::Breaker(sink) => breakers.push(Breaker {
                pipes: std::mem::take(&mut pipes),
                sink,
            }),
            Bound::Pipe(pipe) => pipes.push(pipe),
        }
    }
    pipes.extend(suffix);
    (breakers, pipes)
}

// Keep the original summary slot of each intermediate producer and
// its streaming pipes, then collect diagnostics for the next sink.
pub(super) struct Report {
    previous: ResultStages,
    tp: tipb::ExecType,
    keys: TypedInputs,
    arguments: Option<TypedInputs>,
    empty: bool,
    started: Option<tikv_util::time::Instant>,
}

impl BlockingPlan {
    pub(crate) fn read_result(&mut self, src: &mut Builder, meter: Option<Arc<AtomicUsize>>) {
        let read = ReadInput::new(&mut self.state, src, meter);
        self.pipes.insert(0, Arc::new(read));
    }

    pub(crate) fn follow(
        &mut self,
        tp: tipb::ExecType,
        mut previous: ResultStages,
        next: BlockingPlan,
    ) {
        let BlockingPlan {
            bound,
            pipes,
            state,
            links,
        } = next;
        debug_assert!(links.is_empty());
        debug_assert_eq!(state.tasks, NonZeroUsize::MIN);
        let mut stages = previous.pipes(
            #[cfg(feature = "testexport")]
            None,
        );
        stages.extend(pipes);
        // Only the final channel crosses the host boundary.
        self.state.output = state.output;
        self.state.declared_output = state.declared_output;
        self.state.aliases = state.aliases;
        self.links.push((
            Channel {
                bound,
                pipes: stages,
            },
            Report {
                empty: previous.satisfied()
                    || matches!(state.result, Output::TopN { limit: 0, .. }),
                tp,
                previous,
                keys: state.first.typed,
                arguments: state.arguments.map(|a| a.typed),
                started: None,
            },
        ));
    }
}

impl<Src: BatchExecutor> BlockingExec<Src> {
    pub(crate) fn record_channels(&self, routes: &Routes, root: usize) {
        for report in &self.reports {
            report.previous.record(routes, report.tp, root);
        }
    }

    pub(super) fn scan_result(&self) -> Option<&ResultStages> {
        self.reports
            .first()
            .map(|r| &r.previous)
            .or(self.result.as_deref())
    }

    pub(super) fn no_demand(&self) -> bool {
        self.reports.iter().any(|r| r.empty)
    }
}

impl Report {
    pub(super) fn satisfied(&self) -> bool {
        self.previous.satisfied()
    }
    pub(super) fn begin(&mut self) {
        self.started = Some(self.previous.begin());
    }

    pub(super) fn finish(
        &mut self,
        warnings: &mut EvalWarnings,
        status: &mut Result<BatchExecIsDrain>,
    ) {
        // An intermediate LIMIT stops its source. Its consumer still
        // owns any remaining output, so only propagate failures here.
        let mut upstream = Ok(BatchExecIsDrain::Remain);
        self.previous
            .finish(self.started.take().unwrap(), warnings, &mut upstream);
        for typed in std::iter::once(&self.keys).chain(self.arguments.iter()) {
            typed.take_warnings(warnings);
            if let Some(error) = typed.take_error() {
                upstream = Err(error);
            }
        }
        if upstream.is_err() {
            *status = upstream;
        }
    }

    pub(super) fn collect(&mut self, dest: &mut ExecuteStats) {
        self.previous.collect(dest);
    }
}
