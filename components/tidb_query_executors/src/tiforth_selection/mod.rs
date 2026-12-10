// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Bind ordered signed-column predicates and return survivor offsets into the
//! original TiKV physical columns.
mod ordered;

use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use arrow_schema::{ArrowError, Field, Schema};
use async_trait::async_trait;
use broken_pipeline::{SharedPipeOp, traits::arrow::ArrowTypes};
use codec::prelude::NumberDecoder;
use tidb_query_common::{
    Result,
    error::Error,
    metrics::{ExecutorName, record_executor_work},
    storage::IntervalRange,
};
use tidb_query_datatype::{
    codec::{batch::LazyBatchColumnVec, data_type::LogicalRows},
    expr::{EvalConfig, EvalContext},
};
use tiforth_expression::BoundExpression;
use tiforth_functions::scalar::Scalar;
use tiforth_memory::{HostMemory, ScalarLayout, SiteId};
use tiforth_types::{LogicalField, LogicalSchema, SqlKind, SqlType};
use tikv_util::memory::MemoryQuota;
use tipb::{Expr, ExprType, FieldType, ScalarFuncSig, Selection};

use self::ordered::{HostInput, NativePage, OrderedInput};
use tiforth_operator::selection::{SelectionPipe, SelectionPlan};
use crate::{
    interface::*,
    tiforth_bigint::{column_slot, input_column, integer_type},
    tiforth_stream::Fragment,
};

const ROW_OFFSET: usize = 2;
const ROW_OFFSETS_SITE: SiteId = SiteId {
    version: 1,
    site: 0x4b04,
};

struct Operands {
    slots: [usize; 2],
    native: [FieldType; 2],
    work_per_row: u64,
    schema: Arc<Schema>,
    physical_nullable: Option<Arc<Schema>>,
}

enum PredicateInput {
    Column(usize),
    Literal(BoundExpression),
}

impl PredicateInput {
    fn read(expr: &Expr, native: &[FieldType]) -> Option<Self> {
        if expr.get_tp() == ExprType::ColumnRef {
            return column_slot(expr, native).map(Self::Column);
        }
        if !expr.get_children().is_empty() || expr.get_val().len() != 8 {
            return None;
        }
        let (ty, _) = integer_type(expr.get_field_type())?;
        let mut bytes = expr.get_val();
        let value = match expr.get_tp() {
            ExprType::Int64 => Scalar::I64(Some(bytes.read_i64().ok()?)),
            ExprType::Uint64 => Scalar::U64(Some(bytes.read_u64().ok()?)),
            _ => return None,
        };
        BoundExpression::literal(ty, value).ok().map(Self::Literal)
    }

    fn column(&self) -> Option<usize> {
        match self {
            Self::Column(slot) => Some(*slot),
            Self::Literal(_) => None,
        }
    }

    fn bind(&self, position: usize, schema: LogicalSchema<'_>) -> Option<BoundExpression> {
        match self {
            Self::Column(_) => BoundExpression::column(position, schema).ok(),
            Self::Literal(value) => Some(value.clone()),
        }
    }
}

struct IntegerPredicate {
    signature: ScalarFuncSig,
    /// The predicate's declared SQL result type.
    result: SqlType,
    inputs: [PredicateInput; 2],
    slots: [usize; 2],
    operands: [(SqlType, bool); 2],
}

struct Condition {
    operands: Operands,
    predicate: Arc<SelectionPlan>,
    physical_predicate: Option<Arc<SelectionPlan>>,
}

impl Condition {
    fn pipe(&self, memory: HostMemory, dop: usize) -> SelectionPipe {
        let pipe = SelectionPipe::from_bound(self.predicate.clone(), memory, dop);
        match self.operands.physical_nullable.clone().zip(self.physical_predicate.clone()) {
            Some((schema, plan)) => pipe.with_prepared_validity(schema, plan),
            None => pipe,
        }
    }
}

struct BoundSelection {
    first: Condition,
    second: Option<Condition>,
}

pub(crate) struct Plan {
    bound: Arc<BoundSelection>,
    memory: HostMemory,
}

impl Plan {
    pub(crate) fn bind(
        desc: &Selection,
        native: &[FieldType],
        quota: Arc<MemoryQuota>,
    ) -> Option<Self> {
        #[cfg(test)]
        tests::BoundEvent::Plan.record();
        if desc.has_child() || !desc.get_rpn_conditions().is_empty() {
            return None;
        }
        let (first, second) = match desc.get_conditions() {
            [first] => (first, None),
            [first, second] => (first, Some(second)),
            _ => return None,
        };
        let first = IntegerPredicate::read(first, native)?;
        let second = match second {
            Some(expr) => Some(IntegerPredicate::read(expr, native)?),
            None => None,
        };
        let first = first.bind(native, second.is_none())?;
        let second = match second {
            Some(comparison) => Some(comparison.bind(native, true)?),
            None => None,
        };
        let memory = crate::tiforth_memory::host_memory(quota);
        Some(Self {
            bound: Arc::new(BoundSelection { first, second }),
            memory,
        })
    }

    /// Allocate only task-local decoding and continuation state. All SQL
    /// functions and both physical projections have already been bound.
    fn operators(
        &self,
        config: Arc<EvalConfig>,
        dop: usize,
        #[cfg(feature = "testexport")] observer: Option<crate::tiforth_projection_test::Observer>,
    ) -> (HostInput, Vec<SharedPipeOp<ArrowTypes>>) {
        #[cfg(test)]
        tests::BoundEvent::Runtime.record();
        let mut pipes: Vec<SharedPipeOp<ArrowTypes>> = Vec::with_capacity(2);
        let (input, last) = match &self.bound.second {
            Some(second) => {
                let pages = NativePage::shared(config, dop);
                pipes.push(Arc::new(OrderedInput {
                    plan: self.bound.clone(),
                    first: self.bound.first.pipe(self.memory.clone(), 0),
                    memory: self.memory.clone(),
                    native: pages.clone(),
                    #[cfg(feature = "testexport")]
                    observer: observer.clone(),
                }));
                (HostInput::Ordered(pages), second)
            }
            None => (
                HostInput::Single((0..dop).map(|_| EvalContext::new(config.clone())).collect()),
                &self.bound.first,
            ),
        };
        let last: SharedPipeOp<ArrowTypes> = Arc::new(last.pipe(self.memory.clone(), dop));
        #[cfg(feature = "testexport")]
        let last = crate::tiforth_projection_test::trace_selection(last, observer);
        pipes.push(last);
        (input, pipes)
    }

    pub(crate) fn build<Src: BatchExecutor>(
        self,
        src: Src,
        config: Arc<EvalConfig>,
        _id: &str,
    ) -> Result<SelectionExec<Src>> {
        #[cfg(feature = "testexport")]
        let observer = crate::tiforth_projection_test::lookup(_id);
        let (input, pipes) = self.operators(
            config,
            1,
            #[cfg(feature = "testexport")]
            observer.clone(),
        );
        let fragment = Fragment::with_pipes(
            pipes,
            #[cfg(feature = "testexport")]
            observer.as_ref(),
        )
        .map_err(fragment_error)?;
        Ok(SelectionExec {
            src,
            bound: self.bound,
            input,
            memory: self.memory,
            fragment,
            #[cfg(feature = "testexport")]
            observer,
        })
    }
}

impl IntegerPredicate {
    fn read(condition: &Expr, native: &[FieldType]) -> Option<Self> {
        let [a, b] = condition.get_children() else {
            return None;
        };
        if condition.get_tp() != ExprType::ScalarFunc || !condition.get_val().is_empty() {
            return None;
        }
        let (result, result_nullable) = integer_type(condition.get_field_type())?;
        let inputs = [
            PredicateInput::read(a, native)?,
            PredicateInput::read(b, native)?,
        ];
        let columns = inputs.each_ref().map(PredicateInput::column);
        // The ordered page layout reserves two input slots before the physical
        // row offset. A literal reads no Arrow slot; alias the existing input
        // array instead of decoding an unrelated native column.
        let anchor = columns[0].or(columns[1])?;
        let slots = columns.map(|c| c.unwrap_or(anchor));
        let operands = [
            integer_type(&native[slots[0]])?,
            integer_type(&native[slots[1]])?,
        ];
        if !result_nullable
            && columns
                .iter()
                .zip(operands)
                .any(|(slot, (_, nullable))| slot.is_some() && nullable)
        {
            return None;
        }
        Some(Self {
            signature: condition.get_sig(),
            result,
            inputs,
            slots,
            operands,
        })
    }

    fn bind(self, native: &[FieldType], include_offsets: bool) -> Option<Condition> {
        let slots = self.slots;
        let (schema, predicate) = self.bind_layout(include_offsets, false)?;
        // Row storage can contain a physical NULL even when the wire declares
        // NOT NULL. Bind the original signature first, and a nullable layout
        // only for those physical pages. Both evaluate the same TiForth call.
        let physical = if self.operands.iter().any(|(_, nullable)| !nullable) {
            Some(self.bind_layout(include_offsets, true)?)
        } else {
            None
        };
        let (physical_nullable, physical_predicate) = physical.unzip();
        Some(Condition {
            operands: Operands {
                slots,
                native: [native[slots[0]].clone(), native[slots[1]].clone()],
                work_per_row: 3 + self
                    .inputs
                    .iter()
                    .filter(|input| input.column().is_some())
                    .count() as u64,
                schema,
                physical_nullable,
            },
            predicate,
            physical_predicate,
        })
    }

    fn bind_layout(
        &self,
        include_offsets: bool,
        physical: bool,
    ) -> Option<(Arc<Schema>, Arc<SelectionPlan>)> {
        let [(a, a_null), (b, b_null)] = self.operands;
        let index = SqlType::new(SqlKind::Signed {
            original_bits: 64,
            display_width: None,
        })
        .ok()?;
        let mut fields = vec![
            LogicalField {
                id: 0,
                name: "left",
                sql_type: a,
                nullable: a_null || physical,
            },
            LogicalField {
                id: 1,
                name: "right",
                sql_type: b,
                nullable: b_null || physical,
            },
        ];
        if include_offsets {
            fields.push(LogicalField {
                id: 2,
                name: "native_row",
                sql_type: index,
                nullable: false,
            });
        }
        let logical = LogicalSchema::new(&fields, [0; 32]).ok()?;
        #[cfg(test)]
        tests::BoundEvent::Function.record();
        let children = vec![
            self.inputs[0].bind(0, logical)?,
            self.inputs[1].bind(1, logical)?,
        ];
        let args: Vec<_> = children.iter().map(BoundExpression::result_type).collect();
        let name = format!("{:?}", self.signature);
        let options = crate::tiforth_resolved::result_options(self.signature, self.result);
        let function = crate::tiforth_resolved::bind(&name, &args, options).ok()?;
        let predicate = BoundExpression::from_bound_call(function, children).ok()?;
        // This Selection reads the predicate's TRUE, FALSE or UNKNOWN as is;
        // a call returning a value (IFNULL, COALESCE) stays native.
        if predicate.result_type().sql_type.kind != SqlKind::Boolean {
            return None;
        }
        let predicate = SelectionPlan::compile_local(&[predicate], logical).ok()?;
        #[cfg(test)]
        tests::BoundEvent::CompileExpression.record();
        let arrow = fields
            .iter()
            .map(|f| {
                Some(Field::new(
                    f.name,
                    f.sql_type.arrow_data_type().ok()?,
                    f.nullable,
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        Some((Arc::new(Schema::new(arrow)), predicate))
    }
}

pub(crate) struct SelectionExec<Src> {
    src: Src,
    bound: Arc<BoundSelection>,
    input: HostInput,
    memory: HostMemory,
    fragment: Fragment,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

fn diagnostic(e: impl std::fmt::Display) -> Error {
    other_err!("TiForth Selection: {}", e)
}

fn fragment_error(error: ArrowError) -> Error {
    match error {
        ArrowError::ExternalError(cause) => match cause.downcast::<Error>() {
            Ok(native) => *native,
            Err(cause) => diagnostic(cause),
        },
        cause => diagnostic(cause),
    }
}

impl Operands {
    fn project(
        &self,
        context: &mut EvalContext,
        columns: &mut LazyBatchColumnVec,
        rows: &[usize],
        memory: &HostMemory,
    ) -> Result<RecordBatch> {
        // Native Selection charges the three RPN nodes plus each column reference.
        record_executor_work(
            ExecutorName::batch_selection,
            (rows.len() as u64).saturating_mul(self.work_per_row),
        );
        let [left, right] = self.slots;
        let order = if left <= right { [0, 1] } else { [1, 0] };
        let logical = LogicalRows::from_slice(rows);
        let decode = |columns: &mut LazyBatchColumnVec, context: &mut EvalContext, i: usize| {
            columns[self.slots[i]].ensure_decoded(context, &self.native[i], logical)
        };
        decode(columns, context, order[0])?;
        if left != right {
            decode(columns, context, order[1])?;
        }
        let physical = self.physical_nullable.as_ref().unwrap_or(&self.schema);
        let operand = |side, slot| {
            input_column(
                &columns[slot],
                rows,
                physical.field(side),
                memory,
                "TiForth Selection",
            )
        };
        let a = operand(0, left)?;
        let b = if left == right {
            a.clone()
        } else {
            operand(1, right)?
        };
        let mut arrays = vec![a, b];
        if self.schema.fields().len() > ROW_OFFSET {
            let mut offsets = ScalarLayout::<i64>::try_new(rows.len(), 0)
                .and_then(|l| l.try_allocate(memory, ROW_OFFSETS_SITE))
                .map_err(diagnostic)?;
            for (&physical, out) in rows.iter().zip(offsets.as_mut_bytes().chunks_exact_mut(8)) {
                out.copy_from_slice(&i64::try_from(physical).map_err(diagnostic)?.to_ne_bytes());
            }
            let offsets: ArrayRef = Arc::new(Int64Array::new(offsets.freeze(), None));
            arrays.push(offsets);
        }
        let needs_validity = arrays[..2]
            .iter()
            .enumerate()
            .any(|(i, array)| !self.schema.field(i).is_nullable() && array.null_count() != 0);
        let layout = if needs_validity {
            physical
        } else {
            &self.schema
        };
        RecordBatch::try_new(layout.clone(), arrays).map_err(diagnostic)
    }
}

impl<Src: BatchExecutor> SelectionExec<Src> {
    fn select(&mut self, child: &mut BatchExecuteResult) -> Result<()> {
        let n = child.logical_rows.len();
        let input = if n == 0 {
            None
        } else {
            Some(Arc::new(self.input.prepare(
                0,
                &self.bound.first.operands,
                child,
                &self.memory,
            )?))
        };
        let eof = matches!(child.is_drained, Ok(BatchExecIsDrain::Drain));
        let output = self.fragment.push(input, eof);
        if n != 0 {
            self.input.restore(0, child);
        }
        let output = output.map_err(fragment_error)?;
        #[cfg(feature = "testexport")]
        if let Some(watch) = &self.observer {
            let mut trace = watch.lock().unwrap();
            trace
                .source_pages
                .push((n, eof, output.pages.iter().map(|b| b.num_rows()).collect()));
            trace.finishes += usize::from(output.finished);
            trace.resumes += usize::from(output.resumed);
        }
        // The rows TiKV receives must honour every NOT NULL declaration of the
        // operands handed to TiForth. A NULL in a filtered row is allowed
        // (docs/requirements.md#declared-not-null-at-host-receipt).
        let last = self.bound.second.as_ref().unwrap_or(&self.bound.first);
        // Each returned row carries its original physical offset, including
        // repeated offsets and non-identity logical ordering from the child.
        child.logical_rows.clear();
        for run in output.pages {
            tiforth_types::check_declared_at(&last.operands.schema, &run, 0..run.num_rows())
                .map_err(|code| diagnostic(format!("{code:?}")))?;
            let offsets = run
                .column(ROW_OFFSET)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| diagnostic("invalid survivor offsets"))?;
            for &offset in offsets.values() {
                child
                    .logical_rows
                    .push(usize::try_from(offset).map_err(diagnostic)?);
            }
        }
        if let Some((page, rows)) = self.input.take_first_receipt(0) {
            // The first comparison's operands of a final survivor.
            let mut position = std::collections::HashMap::with_capacity(rows.len());
            for (index, &row) in rows.iter().enumerate() {
                position.entry(row).or_insert(index);
            }
            let survivors = child
                .logical_rows
                .iter()
                .map(|row| position.get(row).copied())
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| diagnostic("survivor outside the first comparison"))?;
            tiforth_types::check_declared_at(&self.bound.first.operands.schema, &page, survivors)
                .map_err(|code| diagnostic(format!("{code:?}")))?;
        }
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
        // Preserve the native page boundary for an ordered pair. Splitting it
        // can expose a different failing condition or physical cell.
        let demand = match &self.input {
            HostInput::Single(_) => scan_rows.min(32),
            HostInput::Ordered(_) => scan_rows,
        };
        let mut child = self.src.next_batch(demand).await;
        if let Err(e) = self.select(&mut child) {
            child.is_drained = child.is_drained.and(Err(e));
            child.logical_rows.clear();
        } else {
            self.input.append_warnings(0, &mut child);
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
