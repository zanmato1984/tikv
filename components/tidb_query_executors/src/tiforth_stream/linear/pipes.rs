// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The pipes of a fragment. Each does the work of one or more DAG executors
//! and counts what TiKV reports about them: see [`Shared`].
use std::result::Result;

use arrow_array::Array;
use tiforth_operator::row_program::RowProgram;

use super::*;
use crate::{tiforth_count::product::Error, tiforth_projection::DualProjection};

/// Where the rows of a breaker's result are counted: at the first pipe that
/// takes them.
pub(super) struct Entry {
    pub(super) shared: Arc<Shared>,
    /// The stage that hands them on, if the pipe is the first one after it.
    pub(super) stage: Option<usize>,
    #[cfg(feature = "testexport")]
    pub(super) count: Option<CountTrace>,
}

#[cfg(feature = "testexport")]
pub(crate) struct CountTrace {
    pub(crate) observer: Option<crate::tiforth_projection_test::Observer>,
    pub(crate) quota: Arc<tikv_util::memory::MemoryQuota>,
}

impl Entry {
    fn take(&self, batch: &Batch) {
        let Some(stage) = self.stage else { return };
        self.shared.leave(stage, batch.len());
        #[cfg(feature = "testexport")]
        if let Some(count) = &self.count {
            let page = batch.page();
            if let Some(counts) = page
                .column(1)
                .as_any()
                .downcast_ref::<arrow_array::Int64Array>()
            {
                crate::tiforth_count_test::capture(&count.quota, counts);
            }
            if count.observer.is_some() {
                let mut output = ArrowOutput::new(WriteBack::Count);
                output.push(page.clone());
                crate::tiforth_count::resolved::observe_arrow_handoff(
                    &count.observer,
                    &output,
                    false,
                );
            }
        }
    }
}

/// `array` as a later stage binds it. TiKV names the word of a count
/// unsigned, which TiForth produces as a nonnegative Int64.
fn column(array: &ArrayRef, field: &FieldRef) -> ArrayRef {
    if field.data_type() == &DataType::UInt64 {
        if let Some(input) = array.as_any().downcast_ref::<arrow_array::Int64Array>() {
            // ScalarBuffer already describes the visible slice. Reuse
            // both buffers, including the validity offset, without copying.
            return Arc::new(arrow_array::UInt64Array::new(
                input.values().inner().clone().into(),
                input.nulls().cloned(),
            ));
        }
    }
    array.clone()
}

/// The columns a pipe binds of the page of a Projection or a breaker.
pub(super) struct View {
    pub(super) slots: Vec<usize>,
    pub(super) schema: SchemaRef,
}

impl View {
    fn read(&self, input: &Batch) -> Result<Batch, ArrowError> {
        let page = input.page();
        let columns = self
            .slots
            .iter()
            .zip(self.schema.fields())
            .map(|(&slot, field)| column(page.column(slot), field))
            .collect();
        with_columns(input, &self.schema, columns)
    }
}

fn with_columns(
    input: &Batch,
    schema: &SchemaRef,
    columns: Vec<ArrayRef>,
) -> Result<Batch, ArrowError> {
    let page = record_batch_with_source_validity(schema, columns, input.page().num_rows())?;
    input
        .with_page(Arc::new(page))
        .map_err(|e| invalid(&format!("{e:?}")))
}

/// Selections, then a Projection or the input of a breaker, as one pipe.
pub(super) struct ProgramPipe {
    pub(super) program: RowProgram,
    pub(super) name: &'static str,
    /// `None` when the program reads the page as it is, or the scan.
    pub(super) view: Option<View>,
    /// The program hands on its input: the page it was given, not its view.
    pub(super) forwards: bool,
    pub(super) entry: Entry,
    #[cfg(feature = "testexport")]
    pub(super) first: usize,
    /// The stage of its Projection.
    #[cfg(feature = "testexport")]
    pub(super) projection: Option<usize>,
}

impl ProgramPipe {
    fn run(
        &self,
        ctx: &TaskContext<Types>,
        task: usize,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, Error> {
        let Some(input) = input else {
            return self.program.pipe(ctx, task, None);
        };
        self.entry.take(&input);
        let Some(view) = &self.view else {
            #[cfg(feature = "testexport")]
            if input.page().num_columns() > 0 {
                let page = input.page();
                let schema = page.schema();
                let watch = &self.entry.shared.watch;
                watch.read(&input, schema.fields(), page.columns());
            }
            return self.program.pipe(ctx, task, Some(input));
        };
        let page = view.read(&input)?;
        #[cfg(feature = "testexport")]
        self.entry
            .shared
            .watch
            .read(&page, view.schema.fields(), page.page().columns());
        let mut output = self.program.pipe(ctx, task, Some(page))?;
        if self.forwards {
            if let OpOutput::PipeEven(batch) | OpOutput::SourcePipeHasMore(batch) = &mut output {
                *batch = input
                    .with_rows(batch.rows().clone())
                    .map_err(|e| invalid(&format!("{e:?}")))?
                    .with_deferred_error(batch.deferred_error().cloned());
            }
        }
        Ok(output)
    }
}

impl PipeOperator<Types> for ProgramPipe {
    fn name(&self) -> &str {
        self.name
    }

    fn pipe(
        &self,
        ctx: &TaskContext<Types>,
        task: usize,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, Error> {
        #[cfg(feature = "testexport")]
        self.entry.shared.watch.pipe(self.first, task, &input);
        let output = self.run(ctx, task, input);
        #[cfg(feature = "testexport")]
        match (&output, self.projection) {
            (Err(_), _) => self.entry.shared.watch.fail(),
            (Ok(OpOutput::PipeEven(page) | OpOutput::SourcePipeHasMore(page)), Some(stage)) => {
                self.entry.shared.watch.project(stage, page)
            }
            _ => {}
        }
        output
    }
}

pub(super) struct LimitPipe {
    pub(super) limit: Arc<Limit>,
    pub(super) stage: usize,
    pub(super) entry: Entry,
}

impl PipeOperator<Types> for LimitPipe {
    fn name(&self) -> &str {
        "limit"
    }

    fn pipe(
        &self,
        ctx: &TaskContext<Types>,
        task: usize,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, Error> {
        let shared = &self.entry.shared;
        #[cfg(feature = "testexport")]
        shared.watch.pipe(self.stage, task, &input);
        if let Some(input) = &input {
            self.entry.take(input);
            shared.enter(self.stage, input.len());
        }
        let output = self.limit.pipe(ctx, task, input)?;
        if let OpOutput::PipeEven(page) = &output {
            shared.leave(self.stage, page.len());
        }
        Ok(output)
    }
}

/// The two LOCATE calls over one pair of columns.
pub(super) struct DualPipe {
    pub(super) projection: DualProjection,
    /// Its operands among the columns of the segment.
    pub(super) columns: [usize; 3],
    pub(super) view: View,
    /// The operands come from the scan page, not from the page of the pipe
    /// before.
    pub(super) scan: bool,
    pub(super) stage: usize,
    pub(super) entry: Entry,
}

impl DualPipe {
    fn run(&self, input: Batch) -> Result<Batch, Error> {
        let shared = &self.entry.shared;
        self.entry.take(&input);
        shared.enter(self.stage, input.len());
        let page = if self.scan {
            // A column nothing read before is converted once: in the order
            // the calls name them, as the row program does.
            let mut order = [0, 1, 2];
            order.sort_unstable_by_key(|&at| self.columns[at]);
            let mut arrays: [Option<ArrayRef>; 3] = [const { None }; 3];
            for at in order {
                let column = self.columns[at];
                let mut array = Vec::with_capacity(1);
                shared.read(&input, column..column + 1, false, &mut array)?;
                arrays[at] = array.pop();
            }
            let arrays = arrays.into_iter().flatten().collect();
            with_columns(&input, &self.view.schema, arrays)?
        } else {
            self.view.read(&input)?
        };
        #[cfg(feature = "testexport")]
        shared
            .watch
            .read(&page, self.view.schema.fields(), page.page().columns());
        let output = self.projection.project(&page)?;
        shared.leave(self.stage, output.len());
        #[cfg(feature = "testexport")]
        shared.watch.project(self.stage, &output);
        Ok(output)
    }
}

impl PipeOperator<Types> for DualPipe {
    fn name(&self) -> &str {
        "projection"
    }

    fn pipe(
        &self,
        _: &TaskContext<Types>,
        _task: usize,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, Error> {
        #[cfg(feature = "testexport")]
        self.entry.shared.watch.pipe(self.stage, _task, &input);
        let input = input.ok_or_else(|| invalid("missing binary LOCATE input"))?;
        let output = self.run(input);
        #[cfg(feature = "testexport")]
        if output.is_err() {
            self.entry.shared.watch.fail();
        }
        output.map(OpOutput::PipeEven)
    }
}
