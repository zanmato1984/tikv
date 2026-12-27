// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The pipes of a fragment. Each does the work of one or more DAG executors
//! and counts what TiKV reports about them: see [`Shared`].
use std::result::Result;

use arrow_array::{Array, BinaryArray, Float64Array, Int64Array, UInt64Array};
use tiforth_operator::row_program::RowProgram;

use super::*;
use crate::tiforth_projection::{numbered, stored_float};

/// Where the rows of a breaker's result are counted: at the first pipe that
/// takes them.
pub(super) struct Entry {
    pub(super) shared: Arc<Shared>,
    /// The stage that hands them on, if the pipe is the first one after it.
    pub(super) stage: Option<usize>,
}

impl Entry {
    fn take(&self, batch: &Batch) {
        if let Some(stage) = self.stage {
            self.shared.leave(stage, batch.len());
        }
    }
}

/// `array` as a later stage binds it. TiKV names the word of a count unsigned,
/// which TiForth produces as a nonnegative Int64. A FLOAT column holds 32 bits
/// of the double that an expression computed for it (Go
/// `chunk.Column.AppendFloat32`). A reference to an ENUM or a SET column can
/// read its number.
fn column(array: &ArrayRef, field: &FieldRef, memory: &HostMemory) -> Result<ArrayRef, ArrowError> {
    let input = array.as_any();
    let read = match field.data_type() {
        DataType::UInt64 if input.is::<Int64Array>() => {
            let input = input.downcast_ref::<Int64Array>().unwrap();
            // ScalarBuffer already describes the visible slice. Reuse
            // both buffers, including the validity offset, without copying.
            Ok(Arc::new(UInt64Array::new(
                input.values().inner().clone().into(),
                input.nulls().cloned(),
            )) as ArrayRef)
        }
        DataType::Float32 if input.is::<Float64Array>() => {
            stored_float(input.downcast_ref().unwrap(), memory)
        }
        number if number.is_integer() && input.is::<BinaryArray>() => {
            numbered::numbers(input.downcast_ref().unwrap(), number, memory)
        }
        _ => Ok(array.clone()),
    };
    read.map_err(|error| invalid(&error.to_string()))
}

/// The columns a pipe binds of the page of a Projection or a breaker.
pub(super) struct View {
    pub(super) slots: Vec<usize>,
    pub(super) schema: SchemaRef,
    pub(super) memory: HostMemory,
}

impl View {
    fn read(&self, input: &Batch) -> Result<Batch, ArrowError> {
        let page = input.page().whole()?;
        let columns = self
            .slots
            .iter()
            .zip(self.schema.fields())
            .map(|(&slot, field)| column(page.column(slot), field, &self.memory))
            .collect::<Result<_, _>>()?;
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
    ) -> Result<OpOutput<Batch>, RunError> {
        let Some(input) = input else {
            return self.program.pipe(ctx, task, None);
        };
        self.entry.take(&input);
        let Some(view) = &self.view else {
            #[cfg(feature = "testexport")]
            if input.page().num_columns() > 0 {
                let page = input.page().whole()?;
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
            .read(&page, view.schema.fields(), page.page().whole()?.columns());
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

    /// The keys of a LIMIT: a row for each row `input` carries. A key that
    /// fails fails the request, as in the native executor.
    fn keys(
        &self,
        ctx: &TaskContext<Types>,
        task: usize,
        input: &Batch,
    ) -> Result<Batch, RunError> {
        match self.run(ctx, task, Some(input.clone()))? {
            OpOutput::PipeEven(keys) => Ok(keys),
            _ => Err(invalid("a program returned no keys").into()),
        }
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
    ) -> Result<OpOutput<Batch>, RunError> {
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
    /// What evaluates the keys it counts by.
    pub(super) keys: Option<ProgramPipe>,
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
    ) -> Result<OpOutput<Batch>, RunError> {
        let shared = &self.entry.shared;
        #[cfg(feature = "testexport")]
        shared.watch.pipe(self.stage, task, &input);
        let input = input.ok_or_else(|| invalid("a LIMIT takes a page at a time"))?;
        self.entry.take(&input);
        shared.enter(self.stage, input.len());
        let output = match &self.keys {
            None => self.limit.claim(input)?,
            Some(keys) => self
                .limit
                .claim_by(input, |input| keys.keys(ctx, task, input))?,
        };
        Ok(match output {
            Some(page) => {
                shared.leave(self.stage, page.len());
                OpOutput::PipeEven(page)
            }
            None => OpOutput::PipeSinkNeedsMore,
        })
    }
}
