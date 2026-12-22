// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Supply key and argument programs from the current Arrow traversal.
//! Keep key errors ahead of argument decoding and native RU accounting.
use broken_pipeline::PipeOperator;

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
    input: Arc<Input>,
}

impl ReadInput {
    pub(super) fn new(plan: &mut BlockingState, src: &mut Builder) -> Self {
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
            input: plan.input.clone(),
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
        let memory = &self.input.memory;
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
                            &self.input.schema,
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
