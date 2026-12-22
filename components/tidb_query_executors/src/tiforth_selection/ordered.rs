// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Adapt the second pair of columns on the active native page. Both BP pipes
//! run synchronously on its single task. The source parks only after BP has
//! consumed the page and every continuation, so no native page is retained
//! across a subsequent call to the scan.
use std::{
    mem,
    sync::{Arc, Mutex},
};

use arrow_schema::ArrowError;
use broken_pipeline::{OpOutput, PipeOperator, TaskContext};
use tiforth_operator::{Batch, batch_rows::Page};

use super::*;

/// OrderedInput obtains one complete mask before reading the next predicate.
/// Today the first call only compares BIGINT leaves or combines them with
/// AND/OR. Check the entire tree here so a new operand that can report a row
/// condition goes through the regular Selection pipe with its valid prefix.
pub(super) fn compile_first_mask(
    predicate: BoundExpression,
    logical: LogicalSchema<'_>,
) -> std::result::Result<Arc<SelectionPlan>, ArrowError> {
    if predicate.may_report() {
        return Err(ArrowError::NotYetImplemented(
            "a complete mask cannot preserve the rows before a first-predicate diagnostic".into(),
        ));
    }
    SelectionPlan::compile_local(&[predicate], logical)
}

pub(super) struct NativePage {
    context: EvalContext,
    columns: LazyBatchColumnVec,
    rows: Vec<usize>,
    /// The first comparison's input page and its physical rows, kept only
    /// when a NOT NULL operand stores a NULL, until the final survivors are
    /// known.
    first_receipt: Option<(Page, Vec<usize>)>,
}

impl NativePage {
    pub(super) fn shared(config: Arc<EvalConfig>, dop: usize) -> Arc<[Mutex<Self>]> {
        (0..dop)
            .map(|_| {
                Mutex::new(Self {
                    context: EvalContext::new(config.clone()),
                    columns: LazyBatchColumnVec::empty(),
                    rows: Vec::new(),
                    first_receipt: None,
                })
            })
            .collect()
    }

    fn swap(&mut self, child: &mut BatchExecuteResult) {
        mem::swap(&mut self.columns, &mut child.physical_columns);
        mem::swap(&mut self.rows, &mut child.logical_rows);
    }
}

pub(super) enum HostInput {
    Single(Box<[EvalContext]>),
    Ordered(Arc<[Mutex<NativePage>]>),
}

impl HostInput {
    pub(super) fn prepare(
        &mut self,
        task: usize,
        first: &Operands,
        child: &mut BatchExecuteResult,
        memory: &HostMemory,
        direct: Option<&crate::tiforth_direct::DirectPage>,
    ) -> Result<RecordBatch> {
        let mut project = |ctx: &mut EvalContext| {
            first.project(
                ctx,
                &mut child.physical_columns,
                &child.logical_rows,
                memory,
                direct,
            )
        };
        match self {
            Self::Single(contexts) => project(&mut contexts[task]),
            Self::Ordered(pages) => {
                let mut page = pages[task].lock().unwrap();
                let input = project(&mut page.context)?;
                page.swap(child);
                Ok(input)
            }
        }
    }

    pub(super) fn take_first_receipt(&mut self, task: usize) -> Option<(Page, Vec<usize>)> {
        match self {
            Self::Single(_) => None,
            Self::Ordered(pages) => pages[task].lock().unwrap().first_receipt.take(),
        }
    }

    pub(super) fn restore(&mut self, task: usize, child: &mut BatchExecuteResult) {
        if let Self::Ordered(pages) = self {
            pages[task].lock().unwrap().swap(child);
        }
    }

    pub(super) fn append_warnings(&mut self, task: usize, child: &mut BatchExecuteResult) {
        match self {
            Self::Single(contexts) => child.warnings.merge(&mut contexts[task].warnings),
            Self::Ordered(pages) => child
                .warnings
                .merge(&mut pages[task].lock().unwrap().context.warnings),
        }
    }
}

pub(super) struct OrderedInput {
    pub(super) first: SelectionPipe,
    pub(super) plan: Arc<BoundSelection>,
    pub(super) memory: HostMemory,
    pub(super) native: Arc<[Mutex<NativePage>]>,
    #[cfg(feature = "testexport")]
    pub(super) observer: Option<crate::tiforth_projection_test::Observer>,
}

impl PipeOperator<TiForthTypes> for OrderedInput {
    fn name(&self) -> &str {
        "ordered selection input"
    }

    fn pipe(
        &self,
        _: &TaskContext<TiForthTypes>,
        task: usize,
        input: Option<Batch>,
    ) -> std::result::Result<OpOutput<Batch>, ArrowError> {
        let input = input.ok_or_else(|| {
            ArrowError::ComputeError("ordered input requires a source batch".into())
        })?;
        let input = materialize(&input, &self.memory)?;
        let mask = self.first.evaluate(&input)?;
        let mut page = self
            .native
            .get(task)
            .ok_or_else(|| ArrowError::ComputeError(format!("no native page for task {task}")))?
            .lock()
            .unwrap();
        let NativePage {
            context,
            columns,
            rows,
            first_receipt,
        } = &mut *page;
        if input.num_rows() != rows.len() {
            return Err(ArrowError::ComputeError(
                "native page and predicate lengths differ".into(),
            ));
        }
        // A NULL in a NOT NULL operand of the first comparison is checked
        // against the final survivors after the second comparison.
        let declared = &self.plan.first.operands.schema;
        let stored_null = declared
            .fields()
            .iter()
            .zip(input.columns())
            .any(|(field, column)| !field.is_nullable() && column.null_count() != 0);
        *first_receipt = stored_null.then(|| (input.clone(), rows.clone()));
        // Filter the native row mapping once. Its ordering and repetitions
        // belong to the child; the native decoder chooses physical cell order.
        let mut truth = mask.iter();
        rows.retain(|_| truth.next() == Some(Some(true)));
        let second = self
            .plan
            .second
            .as_ref()
            .expect("ordered plan has two comparisons");
        #[cfg(feature = "testexport")]
        if let Some(watch) = &self.observer {
            let mut trace = watch.lock().unwrap();
            trace.ordered_inputs.push((input.num_rows(), rows.len()));
            #[cfg(test)]
            trace.ordered_task_bindings.push((
                task,
                Arc::as_ptr(&self.plan) as usize,
                Arc::as_ptr(&self.plan.first.predicate) as usize,
                Arc::as_ptr(&second.predicate) as usize,
            ));
        }
        drop(mask);
        drop(input);
        if rows.is_empty() {
            return Ok(OpOutput::PipeSinkNeedsMore);
        }
        // Decode both fields over ALL survivors before passing anything
        // downstream. Native RPN decodes in column order across the whole page.
        let next = second
            .operands
            // An ordered pair never reads a scan-decoded column: the chain
            // keeps native columns (see SelectionExec::direct_needs).
            .project(context, columns, rows, &self.memory, None)
            .map_err(|e| ArrowError::ExternalError(Box::new(e)))?;
        Ok(OpOutput::PipeEven(Batch::all(Arc::new(next))))
    }
}
