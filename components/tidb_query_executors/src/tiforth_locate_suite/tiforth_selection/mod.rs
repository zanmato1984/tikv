// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Bind one native signed-column predicate and return survivor offsets into
//! the original TiKV physical columns.
mod unary_warning_input;

use std::sync::Arc;

use arrow_array::{Int64Array, RecordBatch};
use arrow_buffer::Buffer;
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use broken_pipeline::{SharedPipeOp, traits::arrow::ArrowTypes};
use tidb_query_common::{
    Result,
    error::Error,
    metrics::{ExecutorName, record_executor_work},
    storage::IntervalRange,
};
use tidb_query_datatype::{
    codec::data_type::LogicalRows,
    expr::{EvalConfig, EvalContext},
};
use tiforth_expression::BoundExpression;
use tiforth_functions::scalar::ScalarFunction;
use tiforth_memory::HostMemory;
use tiforth_types::{LogicalField, LogicalSchema};
use tikv_util::memory::MemoryQuota;
use tipb::{ExprType, FieldType, ScalarFuncSig, Selection};

use tiforth_operator::selection::SelectionPipe;
use crate::{
    interface::*,
    tiforth_bigint::{column_slot, input_column, signed_type},
    tiforth_stream::Fragment,
};

pub(crate) struct Plan {
    slots: [usize; 2],
    pub(crate) typed: Option<crate::tiforth_projection::resolved::TypedInputs>,
    input: Arc<Schema>,
    memory: HostMemory,
    pipe: SelectionPipe,
}

impl Plan {
    pub(crate) fn bind(
        desc: &Selection,
        native: &[FieldType],
        quota: Arc<MemoryQuota>,
    ) -> Option<Self> {
        let [condition] = desc.get_conditions() else {
            return None;
        };
        let [a, b] = condition.get_children() else {
            return None;
        };
        if desc.has_child()
            || !desc.get_rpn_conditions().is_empty()
            || condition.get_tp() != ExprType::ScalarFunc
            || condition.get_sig() != ScalarFuncSig::LtInt
            || !condition.get_val().is_empty()
        {
            return None;
        }
        let (_, result_nullable) = signed_type(condition.get_field_type())?;
        let slots = [column_slot(a, native)?, column_slot(b, native)?];
        let (a, a_null) = signed_type(&native[slots[0]])?;
        let (b, b_null) = signed_type(&native[slots[1]])?;
        if (a_null || b_null) && !result_nullable {
            return None;
        }
        let fields = [
            LogicalField {
                id: 0,
                name: "left",
                sql_type: a,
                nullable: a_null,
            },
            LogicalField {
                id: 1,
                name: "right",
                sql_type: b,
                nullable: b_null,
            },
        ];
        let logical = LogicalSchema::new(&fields, [0; 32]).ok()?;
        let predicate = BoundExpression::call(
            ScalarFunction::LtI64,
            vec![
                BoundExpression::column(0, logical).ok()?,
                BoundExpression::column(1, logical).ok()?,
            ],
        )
        .ok()?;
        let memory = crate::tiforth_memory::host_memory(quota);
        let pipe = SelectionPipe::try_new_local(&[predicate], logical, memory.clone()).ok()?;
        let arrow = fields
            .iter()
            .map(|f| Field::new(f.name, DataType::Int64, f.nullable))
            .collect::<Vec<_>>();
        Some(Self {
            slots,
            typed: None,
            input: Arc::new(Schema::new(arrow)),
            memory,
            pipe,
        })
    }

    #[cfg(test)]
    pub(crate) fn bind_resolved(
        desc: &Selection,
        native: &[FieldType],
        quota: Arc<MemoryQuota>,
        config: Arc<EvalConfig>,
        id: &str,
    ) -> Result<Self> {
        Self::try_bind_resolved(desc, native, quota, config, id)?
            .ok_or_else(|| diagnostic("catalog declined the selection"))
    }

    pub(crate) fn try_bind_resolved(
        desc: &Selection,
        native: &[FieldType],
        quota: Arc<MemoryQuota>,
        config: Arc<EvalConfig>,
        id: &str,
    ) -> Result<Option<Self>> {
        use crate::tiforth_projection::resolved::BoundInputs;
        let Some(inputs) = BoundInputs::new(desc.get_conditions(), native, config, id, true)? else {
            return Ok(None);
        };
        let fields = BoundInputs::fields(&inputs.logical);
        let logical = inputs.logical_schema(&fields)?;
        crate::tiforth_resolved::attempt(id);
        let memory = crate::tiforth_memory::host_memory(quota);
        // A page can relax a NOT NULL field that stores a NULL. Selection then
        // binds that page's physical validity.
        let pipe = SelectionPipe::try_new_local(&inputs.bound, logical, memory.clone())
            .map_err(diagnostic)?
            .with_native_source_validity()
            .with_statement(inputs.policy()?, inputs.reporter());
        Ok(Some(Self {
            slots: [0, 0],
            input: inputs.arrow,
            typed: Some(inputs.typed),
            memory,
            pipe,
        }))
    }

    pub(crate) fn build<Src: BatchExecutor>(
        self,
        src: Src,
        config: Arc<EvalConfig>,
        _id: &str,
    ) -> Result<SelectionExec<Src>> {
        let pipe: SharedPipeOp<ArrowTypes> = Arc::new(self.pipe);
        #[cfg(feature = "testexport")]
        let observer = crate::tiforth_projection_test::lookup(_id);
        #[cfg(feature = "testexport")]
        let pipe = crate::tiforth_projection_test::trace_selection(pipe, observer.clone());
        #[cfg(feature = "testexport")]
        let operator_name = pipe.name().to_owned();
        let fragment = Fragment::new(pipe).map_err(diagnostic)?;
        #[cfg(feature = "testexport")]
        if let Some(watch) = &observer {
            watch.lock().unwrap().opens.push(operator_name);
        }
        Ok(SelectionExec {
            src,
            slots: self.slots,
            typed: self.typed,
            input: self.input,
            memory: self.memory,
            fragment,
            context: EvalContext::new(config),
            scan_pages: unary_warning_input::ScanPages::default(),
            #[cfg(feature = "testexport")]
            observer,
        })
    }
}

pub(crate) struct SelectionExec<Src> {
    src: Src,
    slots: [usize; 2],
    typed: Option<crate::tiforth_projection::resolved::TypedInputs>,
    input: Arc<Schema>,
    memory: HostMemory,
    fragment: Fragment,
    context: EvalContext,
    scan_pages: unary_warning_input::ScanPages,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

fn diagnostic(e: impl std::fmt::Display) -> Error {
    other_err!("TiForth Selection: {}", e)
}

fn operand_values(page: &RecordBatch, slot: usize) -> Result<&Buffer> {
    page.column(slot)
        .as_any()
        .downcast_ref::<Int64Array>()
        .map(|col| col.values().inner())
        .ok_or_else(|| diagnostic("invalid signed operand in selection output"))
}

impl<Src: BatchExecutor> SelectionExec<Src> {
    fn input_page(&mut self, child: &mut BatchExecuteResult) -> Result<RecordBatch> {
        let rows = &child.logical_rows;
        if let Some(typed) = &mut self.typed {
            let mut arrays =
                typed.arrays(&mut child.physical_columns, rows, &self.input, &self.memory)?;
            // An admitted dense anchor lets BP slices map back to the native
            // survivor positions independently of operand sign or byte layout.
            let anchor = tiforth_memory::ScalarLayout::<i64>::try_new(rows.len(), 0)
                .and_then(|l| {
                    l.try_allocate(
                        &self.memory,
                        tiforth_memory::SiteId {
                            version: 1,
                            site: 0x4b04,
                        },
                    )
                })
                .map_err(diagnostic)?;
            arrays.push(Arc::new(Int64Array::new(anchor.freeze(), None)));
            let schema = crate::tiforth_projection::resolved::observed_schema(&self.input, &arrays);
            return RecordBatch::try_new(schema, arrays).map_err(diagnostic);
        }
        // Match native RPN's sorted, deduplicated decode order and context. Do
        // not decode unrelated columns on rows that the predicate may reject.
        let [left, right] = self.slots;
        let first = left.min(right);
        let second = left.max(right);
        // A real scan supplies an identity mapping. Its native integer decoder
        // can skip constructing a bitmap of selected physical positions.
        let logical = if rows.iter().copied().eq(0..rows.len()) {
            LogicalRows::new_ident(rows.len())
        } else {
            LogicalRows::from_slice(rows)
        };
        child.physical_columns[first].ensure_decoded(
            &mut self.context,
            &self.src.schema()[first],
            logical,
        )?;
        if first != second {
            child.physical_columns[second].ensure_decoded(
                &mut self.context,
                &self.src.schema()[second],
                logical,
            )?;
        }
        let operand = |side, slot| {
            input_column(
                &child.physical_columns[slot],
                rows,
                self.input.field(side).is_nullable(),
                &self.memory,
                "TiForth Selection",
            )
        };
        let a = operand(0, left)?;
        let b = if left == right {
            a.clone()
        } else {
            operand(1, right)?
        };
        RecordBatch::try_new(self.input.clone(), vec![a, b]).map_err(diagnostic)
    }

    fn select(&mut self, child: &mut BatchExecuteResult) -> Result<()> {
        let n = child.logical_rows.len();
        let input = if n == 0 {
            None
        } else {
            // Native work units for this exact shape: three RPN nodes and two column
            // references.
            record_executor_work(ExecutorName::batch_selection, (n as u64).saturating_mul(5));
            Some(Arc::new(self.input_page(child)?))
        };
        let anchor_slot = if self.typed.is_some() {
            self.input.fields().len() - 1
        } else {
            0
        };
        let anchor = input
            .as_ref()
            .map(|page| operand_values(page, anchor_slot).cloned())
            .transpose()?;
        let eof = matches!(child.is_drained, Ok(BatchExecIsDrain::Drain));
        let pushed = self.fragment.push(input, eof);
        if let Some(typed) = &self.typed {
            typed.take_warnings(&mut child.warnings);
            if let Some(error) = typed.take_error() {
                return Err(error);
            }
        }
        let output = pushed.map_err(diagnostic)?;
        #[cfg(feature = "testexport")]
        if let Some(watch) = &self.observer {
            let mut trace = watch.lock().unwrap();
            trace
                .source_pages
                .push((n, eof, output.pages.iter().map(|b| b.num_rows()).collect()));
            trace.finishes += usize::from(output.finished);
            trace.resumes += usize::from(output.resumed);
        }
        // SelectionPipe emits zero-copy contiguous slices of this input.
        // Map these ranges onto TiKV's existing row indices, preserving
        // non-identity order and duplicate physical indices from the child.
        let mut written = 0;
        let mut previous_end = 0;
        for run in output.pages {
            let original = anchor
                .as_ref()
                .ok_or_else(|| diagnostic("survivor without an input"))?;
            if self.typed.is_some() {
                // The surviving rows must honour every NOT NULL declaration of
                // the columns handed to TiForth. A NULL in a filtered row is
                // allowed (docs/requirements.md#declared-not-null-at-host-receipt).
                tiforth_types::check_declared_at(&self.input, &run, 0..run.num_rows())
                    .map_err(|code| diagnostic(format!("{code:?}")))?;
            }
            let slice = operand_values(&run, anchor_slot)?;
            let offset = slice
                .ptr_offset()
                .checked_sub(original.ptr_offset())
                .ok_or_else(|| diagnostic("survivor outside input"))?;
            if slice.data_ptr() != original.data_ptr() || !offset.is_multiple_of(size_of::<i64>()) {
                return Err(diagnostic("survivor is not an input slice"));
            }
            let start = offset / size_of::<i64>();
            let end = start
                .checked_add(run.num_rows())
                .ok_or_else(|| diagnostic("survivor overflow"))?;
            if start < previous_end || end > n {
                return Err(diagnostic("survivor range outside logical rows"));
            }
            child.logical_rows.copy_within(start..end, written);
            written += run.num_rows();
            previous_end = end;
        }
        child.logical_rows.truncate(written);
        Ok(())
    }
}

#[async_trait]
impl<Src: BatchExecutor> BatchExecutor for SelectionExec<Src> {
    type StorageStats = Src::StorageStats;

    fn schema(&self) -> &[FieldType] {
        self.src.schema()
    }
    fn intermediate_schema(&self, index: usize) -> Result<&[FieldType]> {
        self.src.intermediate_schema(index)
    }
    fn consume_and_fill_intermediate_results(
        &mut self,
        results: &mut [Vec<BatchExecuteResult>],
    ) -> Result<()> {
        self.src.consume_and_fill_intermediate_results(results)
    }
    async fn next_batch(&mut self, scan_rows: usize) -> BatchExecuteResult {
        // Grow with the native runner after the first 32 rows while keeping
        // source pages bounded for streaming predicates with long false runs.
        let mut child = if let Some(pending) = self.scan_pages.next(&self.context.cfg) {
            pending
        } else {
            let requested = scan_rows.min(crate::tiforth_projection::resolved::SELECTION_BATCH_ROWS);
            let demand = self
                .typed
                .as_ref()
                .map_or(requested, |plan| plan.child_demand(requested));
            let demand = self.scan_pages.demand(demand);
            #[cfg(feature = "testexport")]
            if let Some(watch) = &self.observer {
                watch.lock().unwrap().child_demands.push(demand);
            }
            let batch = self.src.next_batch(demand).await;
            if demand > 1 && self.typed.as_ref().is_some_and(|plan| plan.batches_warnings()) {
                self.scan_pages.admit(batch, self.src.schema(), &self.context.cfg)
            } else {
                batch
            }
        };
        if let Err(e) = self.select(&mut child) {
            child.is_drained = child.is_drained.and(Err(e));
            child.logical_rows.clear();
        } else {
            child.warnings.merge(&mut self.context.warnings);
        }
        child
    }
    fn collect_exec_stats(&mut self, dest: &mut ExecuteStats) {
        self.src.collect_exec_stats(dest)
    }
    fn collect_storage_stats(&mut self, dest: &mut Self::StorageStats) {
        self.src.collect_storage_stats(dest)
    }
    fn peek_scanned_rows_sum(&self) -> usize {
        self.src.peek_scanned_rows_sum()
    }
    fn peek_scanned_bytes_sum(&self) -> usize {
        self.src.peek_scanned_bytes_sum()
    }
    fn take_scanned_range(&mut self) -> IntervalRange {
        self.src.take_scanned_range()
    }
    fn can_be_cached(&self) -> bool {
        self.src.can_be_cached()
    }
}

#[cfg(test)]
mod tests;
