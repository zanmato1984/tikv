// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! One compiled BP task per DAG. Its only park is demand for another async
//! scan page. The caller wakes that task when the real scan returns.
use std::{
    any::Any,
    sync::{Arc, Mutex},
};

use arrow_schema::ArrowError;
use broken_pipeline::{
    Awaiter, OpOutput, Pipeline, PipelineChannel, SharedPipeOp, SharedResumer, SinkOperator,
    SourceOperator, Task, TaskContext, TaskStatus, compile,
    traits::arrow::{ArrowTypes, Batch},
};
use broken_pipeline_schedule::detail::SingleThreadResumer;

type Output = Result<OpOutput<Batch>, ArrowError>;
type Context = TaskContext<ArrowTypes>;

fn invalid(s: &str) -> ArrowError {
    ArrowError::ComputeError(s.into())
}

struct AwaitInput(SharedResumer);
impl Awaiter for AwaitInput {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[derive(Default)]
struct Input(Mutex<Option<OpOutput<Batch>>>);
impl SourceOperator<ArrowTypes> for Input {
    fn name(&self) -> &str {
        "TiKV scan"
    }
    fn source(&self, ctx: &Context, _: usize) -> Output {
        match self.0.lock().unwrap().take() {
            Some(page) => Ok(page),
            None => Ok(OpOutput::Blocked(ctx.make_resumer()?)),
        }
    }
}

#[derive(Default)]
struct Sink(Mutex<Vec<Batch>>);
impl SinkOperator<ArrowTypes> for Sink {
    fn name(&self) -> &str {
        "TiKV result"
    }
    fn sink(&self, _: &Context, _: usize, page: Option<Batch>) -> Output {
        let page = page.ok_or_else(|| invalid("missing BP output"))?;
        self.0.lock().unwrap().push(page);
        Ok(OpOutput::PipeSinkNeedsMore)
    }
}

#[derive(Default)]
pub(crate) struct Delivery {
    pub pages: Vec<Batch>,
    #[cfg(feature = "testexport")]
    pub finished: bool,
    #[cfg(feature = "testexport")]
    pub resumed: bool,
}

pub(crate) struct Fragment {
    source: Arc<Input>,
    sink: Arc<Sink>,
    task: Task<ArrowTypes>,
    context: Context,
    waiting: Option<SharedResumer>,
}

impl Fragment {
    pub fn new(pipe: SharedPipeOp<ArrowTypes>) -> Result<Self, ArrowError> {
        Self::with_pipes(
            vec![pipe],
            #[cfg(feature = "testexport")]
            None,
        )
    }

    pub(crate) fn with_pipes(
        pipes: Vec<SharedPipeOp<ArrowTypes>>,
        #[cfg(feature = "testexport")] observer: Option<&crate::tiforth_projection_test::Observer>,
    ) -> Result<Self, ArrowError> {
        let source = Arc::new(Input::default());
        let sink = Arc::new(Sink::default());
        let pipeline = Pipeline::new(
            "TiKV streaming DAG",
            vec![PipelineChannel::new(source.clone(), pipes)],
            sink.clone(),
        );
        let compiled = compile(&pipeline, 1)
            .map_err(|e| invalid(&format!("BP rejected the TiKV streaming DAG: {e}")))?;
        let [stage] = compiled.pipelinexes() else {
            unreachable!("one streaming stage")
        };
        let group = stage.pipe_exec().task_group();
        let task = group.task().clone();
        #[cfg(feature = "testexport")]
        if let Some(watch) = observer {
            let pipes = stage.channels()[0].pipes();
            let mut trace = watch.lock().unwrap();
            trace.opens.push(pipes.last().unwrap().name().to_owned());
            trace.selection_fragments.push((
                compiled.pipelinexes().len(),
                group.num_tasks(),
                pipes.iter().map(|p| p.name().to_owned()).collect(),
            ));
        }
        let context = Context::new(
            (),
            Arc::new(|| Ok(Arc::new(SingleThreadResumer::default()))),
            Arc::new(|handles| match handles.as_slice() {
                [r] => Ok(Arc::new(AwaitInput(r.clone()))),
                _ => Err(invalid("expected one BP source")),
            }),
        );
        Ok(Self {
            source,
            sink,
            task,
            context,
            waiting: None,
        })
    }

    pub fn push(&mut self, page: Option<Batch>, last: bool) -> Result<Delivery, ArrowError> {
        let input = match (page, last) {
            (page, true) => OpOutput::Finished(page),
            (Some(page), false) => OpOutput::SourcePipeHasMore(page),
            (None, false) => return Ok(Delivery::default()),
        };
        *self.source.0.lock().unwrap() = Some(input);
        #[cfg(feature = "testexport")]
        let resumed = self.waiting.is_some();
        if let Some(waiting) = self.waiting.take() {
            waiting.resume();
        }
        loop {
            let _finished = match self.task.run(&self.context, 0)? {
                TaskStatus::Continue => continue,
                TaskStatus::Blocked(wait) if !last => {
                    let demand = wait
                        .as_any()
                        .downcast_ref::<AwaitInput>()
                        .ok_or_else(|| invalid("BP task blocked outside its source"))?;
                    self.waiting = Some(demand.0.clone());
                    false
                }
                TaskStatus::Finished if last => true,
                _ => return Err(invalid("unexpected BP task status")),
            };
            return Ok(Delivery {
                pages: std::mem::take(&mut *self.sink.0.lock().unwrap()),
                #[cfg(feature = "testexport")]
                finished: _finished,
                #[cfg(feature = "testexport")]
                resumed,
            });
        }
    }
}
