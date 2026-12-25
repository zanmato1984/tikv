// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! TiForth's streaming pipes in TiKV. The request's own future runs them:
//! `PushRun` hands page `k` to task `k % tasks` and runs that task until it
//! asks for its next page. Output leaves in source page order, and a task's
//! host state for its page (inputs, warnings, receipts) is never shared with
//! another page.
pub(crate) mod linear;
#[cfg(all(test, feature = "testexport"))]
mod locate;
#[cfg(all(test, feature = "testexport"))]
pub(crate) mod probe;
use std::{
    num::NonZeroUsize,
    sync::{Arc, Mutex},
};

use arrow_schema::ArrowError;
use broken_pipeline::{OpOutput, SharedPipeOp, TaskContext};
#[cfg(test)]
use tiforth_pipeline::types::Page;
use tiforth_pipeline::{
    push::{PushRun, Turn},
    types::{Batch, TiForthTypes},
};

/// The most tasks a fragment compiles with
/// (`server.end-point-tiforth-task-count`).
pub(crate) const MAX_TASKS: usize = 16;

type Output = Result<OpOutput<Batch>, ArrowError>;
type Context = TaskContext<TiForthTypes>;

fn invalid(s: &str) -> ArrowError {
    ArrowError::ComputeError(s.into())
}

#[derive(Default)]
pub(crate) struct Delivery {
    pub pages: Vec<Batch>,
    // A row failure can follow pages already delivered.
    pub error: Option<ArrowError>,
    #[cfg(feature = "testexport")]
    pub finished: bool,
}

pub(crate) struct Fragment(PushRun<TiForthTypes>);

impl Fragment {
    #[cfg(test)]
    pub fn new(pipe: SharedPipeOp<TiForthTypes>, tasks: NonZeroUsize) -> Self {
        Self::with_pipes(
            vec![pipe],
            tasks,
            #[cfg(feature = "testexport")]
            &[],
        )
    }

    fn with_pipes(
        pipes: Vec<SharedPipeOp<TiForthTypes>>,
        tasks: NonZeroUsize,
        #[cfg(feature = "testexport")] observers: &[(
            usize,
            &crate::tiforth_projection_test::Observer,
        )],
    ) -> Self {
        #[cfg(all(test, feature = "testexport"))]
        let pipes = {
            let probe = observers
                .iter()
                .find_map(|(_, watch)| watch.lock().unwrap().stream.clone());
            probe::observe(pipes, &probe)
        };
        #[cfg(feature = "testexport")]
        for &(index, watch) in observers {
            let mut trace = watch.lock().unwrap();
            trace.opens.push(pipes[index].name().to_owned());
            trace.selection_fragments.push((
                tasks.get(),
                pipes.iter().map(|pipe| pipe.name().to_owned()).collect(),
            ));
        }
        Self(PushRun::new(
            "TiKV streaming DAG",
            (),
            tasks.get(),
            Vec::new(),
            pipes,
        ))
    }

    /// Run the pipes over one page; `last` ends the input, with or without
    /// one. The pages delivered before a row error are kept.
    pub(crate) fn feed(&mut self, page: Option<Batch>, last: bool) -> Delivery {
        let mut delivery = Delivery::default();
        delivery.error = self.run(page, last, &mut delivery.pages).err();
        #[cfg(feature = "testexport")]
        {
            delivery.finished = last && delivery.error.is_none();
        }
        delivery
    }

    fn run(
        &mut self,
        page: Option<Batch>,
        last: bool,
        pages: &mut Vec<Batch>,
    ) -> Result<(), ArrowError> {
        self.0.push(page, last)?;
        // The caller checks the request's deadline before every scan page.
        while let Turn::Output(page) = self.0.turn(|| Ok(true))? {
            pages.push(page);
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn push(&mut self, page: Option<Page>, last: bool) -> Result<Delivery, ArrowError> {
        let mut delivery = self.feed(page.map(Batch::all), last);
        match delivery.error.take() {
            Some(error) => Err(error),
            None => Ok(delivery),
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
        let mut fragment = Fragment::new(tag.clone(), tasks);
        let mut delivered = Vec::new();
        for k in 0..10 {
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
        let mut fragment = Fragment::new(tag.clone(), NonZeroUsize::new(3).unwrap());
        let first = fragment.push(Some(page(0)), false).unwrap();
        assert_eq!(first.pages.len(), 1);
        // Tasks 1 and 2 never received a page; the end is their first input.
        let end = fragment.push(None, true).unwrap();
        assert!(end.pages.is_empty() && end.finished);
        assert_eq!(*tag.0.lock().unwrap(), [(0, 0)]);
    }

    /// Behaves like a predicate with a row failure after all but its last
    /// input row. Resume once, after the downstream LIMIT has had its turn.
    struct Prefix(tiforth_types::DeferredError);

    impl PipeOperator<TiForthTypes> for Prefix {
        fn name(&self) -> &str {
            "prefix"
        }
        fn pipe(&self, _: &Context, _: usize, input: Option<Batch>) -> Output {
            match input {
                Some(batch) => Ok(OpOutput::SourcePipeHasMore(
                    batch
                        .narrow(0, batch.len() - 1)
                        .unwrap()
                        .with_deferred_error(Some(self.0.clone())),
                )),
                None if self.0.is_settled() => Ok(OpOutput::PipeSinkNeedsMore),
                None => Err(self.0.take()),
            }
        }
    }

    #[test]
    fn collecting_the_prefix_never_takes_or_revives_its_error() {
        use tiforth_operator::limit::Limit;
        use tiforth_types::{DeferredError, Origin};
        for last in [false, true] {
            for count in [1, 2, 3] {
                let raised = DeferredError::new(invalid("row 2"));
                let mut pipe = Fragment::with_pipes(
                    vec![
                        Arc::new(Prefix(raised.clone())),
                        Arc::new(Limit::new(0, count)),
                    ],
                    NonZeroUsize::new(2).unwrap(),
                    &[],
                );
                let input = page(10);
                let output = pipe.feed(Some(Batch::input(input.clone())), last);
                assert_eq!(output.pages.len(), 1);
                let rows = &output.pages[0];
                assert!(Arc::ptr_eq(&input, rows.page()));
                assert!(matches!(rows.origin(), Origin::Input));
                assert_eq!(rows.len(), count.min(2) as usize);
                if count > 2 {
                    assert_eq!(
                        output.error.unwrap().to_string(),
                        invalid("row 2").to_string()
                    );
                    assert!(raised.inspect(|e| e.is_none()));
                    assert!(!raised.is_settled());
                } else {
                    assert!(output.error.is_none());
                    assert!(raised.is_settled());
                    assert!(rows.deferred_error().is_none());
                    assert!(raised.inspect(|e| e.is_some()));
                    if !last {
                        let eof = pipe.feed(None, true);
                        assert!(eof.finished && eof.pages.is_empty() && eof.error.is_none());
                    }
                }
            }
        }
    }
}
