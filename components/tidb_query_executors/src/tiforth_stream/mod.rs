// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The one driver of TiForth streaming pipes in TiKV. A fragment compiles
//! its pipeline with the request's task count and polls every task inline in
//! the request's own future. Each task's only park is demand for another
//! async scan page; the caller wakes it when the real scan returns.
//!
//! Source pages go to the tasks in turn (page `k` to task `k % tasks`), and
//! the driver runs a page's task until it asks for its next page before it
//! accepts another one. One page is in flight, so output leaves in source
//! page order without a reorder buffer, and a task's host state for its page
//! (inputs, warnings, receipts) is never shared with another page.
pub(crate) mod locate;
use std::{
    any::Any,
    num::NonZeroUsize,
    sync::{Arc, Mutex},
};

use arrow_schema::ArrowError;
use broken_pipeline::{
    Awaiter, OpOutput, Pipeline, PipelineChannel, PipelineExec, PipelineTypes, SharedPipeOp,
    SharedResumer, SinkOperator, SourceOperator, Task, TaskContext, TaskStatus, compile,
};
use broken_pipeline_schedule::detail::SingleThreadResumer;
use tiforth_pipeline::types::{Batch, Page, TiForthTypes};

/// The most tasks a fragment compiles with
/// (`server.end-point-tiforth-task-count`).
pub(crate) const MAX_TASKS: usize = 16;

type Output = Result<OpOutput<Batch>, ArrowError>;
type Context = TaskContext<TiForthTypes>;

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
impl SourceOperator<TiForthTypes> for Input {
    fn name(&self) -> &str {
        "TiKV scan"
    }
    fn source(&self, ctx: &Context, _: usize) -> Output {
        self.next(ctx)
    }
}
impl Input {
    fn next<T: PipelineTypes<Error = ArrowError>>(&self, ctx: &TaskContext<T>) -> Output {
        match self.0.lock().unwrap().take() {
            Some(page) => Ok(page),
            None => Ok(OpOutput::Blocked(ctx.make_resumer()?)),
        }
    }
}

#[derive(Default)]
struct Sink(Mutex<Vec<Batch>>);
impl SinkOperator<TiForthTypes> for Sink {
    fn name(&self) -> &str {
        "TiKV result"
    }
    fn sink(&self, _: &Context, _: usize, page: Option<Batch>) -> Output {
        self.accept(page)
    }
}
impl Sink {
    fn accept(&self, page: Option<Batch>) -> Output {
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
    context: Context,
    driver: Driver<TiForthTypes>,
}

impl Fragment {
    pub fn new(pipe: SharedPipeOp<TiForthTypes>, tasks: NonZeroUsize) -> Result<Self, ArrowError> {
        Self::with_pipes(
            vec![pipe],
            tasks,
            #[cfg(feature = "testexport")]
            None,
        )
    }

    pub(crate) fn with_pipes(
        pipes: Vec<SharedPipeOp<TiForthTypes>>,
        tasks: NonZeroUsize,
        #[cfg(feature = "testexport")] observer: Option<&crate::tiforth_projection_test::Observer>,
    ) -> Result<Self, ArrowError> {
        let source = Arc::new(Input::default());
        let sink = Arc::new(Sink::default());
        let pipeline = Pipeline::new(
            "TiKV streaming DAG",
            vec![PipelineChannel::new(source.clone(), pipes)],
            sink.clone(),
        );
        let compiled = compile(&pipeline, tasks.get())
            .map_err(|e| invalid(&format!("BP rejected the TiKV streaming DAG: {e}")))?;
        #[cfg(feature = "testexport")]
        if let Some(watch) = observer {
            let stage = &compiled.pipelinexes()[0];
            let pipes = stage.channels()[0].pipes();
            let mut trace = watch.lock().unwrap();
            trace.opens.push(pipes.last().unwrap().name().to_owned());
            trace.selection_fragments.push((
                compiled.pipelinexes().len(),
                stage.pipe_exec().task_group().num_tasks(),
                pipes.iter().map(|pipe| pipe.name().to_owned()).collect(),
            ));
        }
        Ok(Self {
            source,
            sink,
            context: context(()),
            driver: Driver::new(&compiled),
        })
    }

    /// The task the next non-empty or last page goes to. A caller keeps
    /// per-task host state for that page under this index.
    pub fn next_task(&self) -> usize {
        self.driver.next
    }

    pub fn push(&mut self, page: Option<Page>, last: bool) -> Result<Delivery, ArrowError> {
        self.driver
            .push(&self.context, &self.source, &self.sink, page, last)
    }
}

fn context<T: PipelineTypes<Error = ArrowError>>(state: T::Context) -> TaskContext<T> {
    TaskContext::new(
        state,
        Arc::new(|| Ok(Arc::new(SingleThreadResumer::default()))),
        Arc::new(|handles| match handles.as_slice() {
            [r] => Ok(Arc::new(AwaitInput(r.clone()))),
            _ => Err(invalid("expected one BP source")),
        }),
    )
}

struct Driver<T: PipelineTypes> {
    task: Task<T>,
    tasks: usize,
    /// Each task's park for its next page.
    waiting: Vec<Option<SharedResumer>>,
    /// The task that takes the next page.
    next: usize,
}

impl<T: PipelineTypes<Batch = Batch, Error = ArrowError> + 'static> Driver<T> {
    fn new(compiled: &PipelineExec<T>) -> Self {
        let [stage] = compiled.pipelinexes() else {
            unreachable!("one streaming pipe")
        };
        let group = stage.pipe_exec().task_group();
        let tasks = group.num_tasks();
        Self {
            task: group.task().clone(),
            tasks,
            waiting: vec![None; tasks],
            next: 0,
        }
    }

    fn push(
        &mut self,
        ctx: &TaskContext<T>,
        source: &Input,
        sink: &Sink,
        page: Option<Page>,
        last: bool,
    ) -> Result<Delivery, ArrowError> {
        // TiKV keeps no column of a scan page outside the fragment.
        let page = page.map(Batch::all);
        let input = match (page, last) {
            (page, true) => OpOutput::Finished(page),
            (Some(page), false) => OpOutput::SourcePipeHasMore(page),
            (None, false) => return Ok(Delivery::default()),
        };
        let task = self.next;
        #[cfg(feature = "testexport")]
        let resumed = self.waiting[task].is_some();
        self.advance(ctx, source, task, input, last)?;
        if last {
            // The source has ended for every task. A task that never received
            // a page sees the end as its first input.
            for other in (0..self.tasks).filter(|&other| other != task) {
                self.advance(ctx, source, other, OpOutput::Finished(None), true)?;
            }
        } else {
            self.next = (task + 1) % self.tasks;
        }
        Ok(Delivery {
            pages: std::mem::take(&mut *sink.0.lock().unwrap()),
            #[cfg(feature = "testexport")]
            finished: last,
            #[cfg(feature = "testexport")]
            resumed,
        })
    }

    /// Hand `input` to `task` and run it until it parks for its next page, or
    /// until it finishes after the last one.
    fn advance(
        &mut self,
        ctx: &TaskContext<T>,
        source: &Input,
        task: usize,
        input: OpOutput<Batch>,
        last: bool,
    ) -> Result<(), ArrowError> {
        *source.0.lock().unwrap() = Some(input);
        if let Some(waiting) = self.waiting[task].take() {
            waiting.resume();
        }
        loop {
            match self.task.run(ctx, task)? {
                TaskStatus::Continue => continue,
                TaskStatus::Blocked(wait) if !last => {
                    let demand = wait
                        .as_any()
                        .downcast_ref::<AwaitInput>()
                        .ok_or_else(|| invalid("BP task blocked outside its source"))?;
                    if source.0.lock().unwrap().is_some() {
                        return Err(invalid("BP task parked before taking its page"));
                    }
                    self.waiting[task] = Some(demand.0.clone());
                    return Ok(());
                }
                TaskStatus::Finished if last => return Ok(()),
                _ => return Err(invalid("unexpected BP task status")),
            }
        }
    }
}

#[cfg(all(test, feature = "testexport"))]
mod tests {
    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use broken_pipeline::PipeOperator;

    use super::*;

    /// Records which task evaluated each page and passes it on.
    #[derive(Default)]
    struct Tag(Mutex<Vec<(usize, i64)>>);

    impl PipeOperator<TiForthTypes> for Tag {
        fn name(&self) -> &str {
            "tag"
        }
        fn pipe(&self, _: &Context, task: usize, input: Option<Batch>) -> Output {
            let page = input.ok_or_else(|| invalid("missing page"))?;
            let first = page
                .page()
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0);
            self.0.lock().unwrap().push((task, first));
            Ok(OpOutput::PipeEven(page))
        }
    }

    fn page(first: i64) -> Page {
        let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
        let values = Int64Array::from_iter_values(first..first + 3);
        Arc::new(RecordBatch::try_new(schema, vec![Arc::new(values)]).unwrap())
    }

    #[test]
    fn pages_go_to_tasks_in_turn_and_leave_in_source_order() {
        let tag = Arc::new(Tag::default());
        let tasks = NonZeroUsize::new(4).unwrap();
        let mut fragment = Fragment::new(tag.clone(), tasks).unwrap();
        let mut delivered = Vec::new();
        for k in 0..10 {
            assert_eq!(fragment.next_task(), k % 4);
            // An empty page is not a page: it neither runs nor takes a turn.
            let empty = fragment.push(None, false).unwrap();
            assert!(empty.pages.is_empty());
            let last = k == 9;
            let output = fragment.push(Some(page(k as i64 * 10)), last).unwrap();
            assert_eq!(output.finished, last);
            delivered.extend(output.pages);
        }
        let firsts: Vec<_> = delivered
            .iter()
            .map(|p| {
                p.page()
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .value(0)
            })
            .collect();
        assert_eq!(firsts, (0..10).map(|k| k * 10).collect::<Vec<_>>());
        let evaluated = tag.0.lock().unwrap().clone();
        assert_eq!(
            evaluated,
            (0..10)
                .map(|k| ((k % 4) as usize, k * 10))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn an_empty_last_page_finishes_every_task() {
        let tag = Arc::new(Tag::default());
        let mut fragment = Fragment::new(tag.clone(), NonZeroUsize::new(3).unwrap()).unwrap();
        let first = fragment.push(Some(page(0)), false).unwrap();
        assert_eq!(first.pages.len(), 1);
        // Tasks 1 and 2 never received a page; the end is their first input.
        let end = fragment.push(None, true).unwrap();
        assert!(end.pages.is_empty() && end.finished);
        assert_eq!(*tag.0.lock().unwrap(), [(0, 0)]);
    }
}
