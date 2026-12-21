// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Bind one or two ordered integer comparisons and return survivor offsets
//! into the original TiKV physical columns. Other predicates bind on the
//! typed route (`typed`).
mod ordered;
pub(crate) mod typed;

use std::{num::NonZeroUsize, sync::Arc};

use arrow_array::{Array, ArrayRef, Int64Array, RecordBatch};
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
    codec::{
        batch::{LazyBatchColumn, LazyBatchColumnVec},
        data_type::{ChunkRef, LogicalRows, VectorValue},
        datum,
    },
    expr::{EvalConfig, EvalContext},
    match_template_evaltype,
};
use tiforth_expression::BoundExpression;
use tiforth_functions::{scalar::Scalar, statement::StatementSettings};
use tiforth_host_binding::{CallMetadata, WireCall, WireOperand};
use tiforth_memory::{HostMemory, ScalarLayout, SiteId};
use tiforth_operator::selection::{SelectionPipe, SelectionPlan};
use tiforth_types::{
    IntegerStorage, LogicalField, LogicalSchema, PhysicalLayout, SqlKind, SqlType,
};
#[cfg(test)]
use tikv_util::memory::MemoryQuota;
use tipb::{Expr, ExprType, FieldType, Selection};

use self::ordered::{HostInput, NativePage, OrderedInput};
use crate::{
    interface::*,
    tiforth_bigint::{column_slot, input_column, integer_type},
    tiforth_field::wire,
    tiforth_resolved::operand_node,
    tiforth_stream::Fragment,
};

const ROW_OFFSET: usize = 2;
const ROW_OFFSETS_SITE: SiteId = SiteId::host(0x4b04);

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

struct IntegerPredicate<'a> {
    /// The predicate call as the plan states it.
    condition: &'a Expr,
    inputs: [PredicateInput; 2],
    slots: [usize; 2],
    operands: [(SqlType, bool); 2],
}

struct Condition {
    operands: Operands,
    predicate: Arc<SelectionPlan>,
}

impl Condition {
    fn pipe(&self, memory: HostMemory, dop: usize) -> SelectionPipe {
        SelectionPipe::from_bound(self.predicate.clone(), memory, dop)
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
    /// Bind under the default request's statement snapshot.
    #[cfg(test)]
    pub(crate) fn bind(
        desc: &Selection,
        native: &[FieldType],
        quota: Arc<MemoryQuota>,
    ) -> Option<Self> {
        let statement = crate::tiforth_resolved::statement_settings(&EvalConfig::default()).ok()?;
        Self::bind_request(desc, native, quota, &statement)
    }

    pub(crate) fn bind_request(
        desc: &Selection,
        native: &[FieldType],
        quota: impl Into<crate::tiforth_memory::OperatorMemory>,
        statement: &StatementSettings,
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
        let first = first.bind(native, second.is_none(), statement)?;
        let second = match second {
            Some(comparison) => Some(comparison.bind(native, true, statement)?),
            None => None,
        };
        let memory = quota.into().host();
        Some(Self {
            bound: Arc::new(BoundSelection { first, second }),
            memory,
        })
    }

    /// Share the declared predicates across tasks. TiForth adapts a
    /// predicate lazily on the first page with an undeclared NULL.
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
        tasks: NonZeroUsize,
    ) -> Result<SelectionExec<Src>> {
        #[cfg(feature = "testexport")]
        let observer = crate::tiforth_projection_test::lookup(_id);
        let (input, pipes) = self.operators(
            config,
            tasks.get(),
            #[cfg(feature = "testexport")]
            observer.clone(),
        );
        let fragment = Fragment::with_pipes(
            pipes,
            tasks,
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
            direct: Default::default(),
            #[cfg(feature = "testexport")]
            observer,
        })
    }
}

impl<'a> IntegerPredicate<'a> {
    fn read(condition: &'a Expr, native: &[FieldType]) -> Option<Self> {
        let [a, b] = condition.get_children() else {
            return None;
        };
        if condition.get_tp() != ExprType::ScalarFunc || !condition.get_val().is_empty() {
            return None;
        }
        let (_, result_nullable) = integer_type(condition.get_field_type())?;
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
            condition,
            inputs,
            slots,
            operands,
        })
    }

    fn bind(
        self,
        native: &[FieldType],
        include_offsets: bool,
        statement: &StatementSettings,
    ) -> Option<Condition> {
        let slots = self.slots;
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
                nullable: a_null,
            },
            LogicalField {
                id: 1,
                name: "right",
                sql_type: b,
                nullable: b_null,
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
        let logical = LogicalSchema::new(&fields).ok()?;
        #[cfg(test)]
        tests::BoundEvent::Function.record();
        let children = vec![
            self.inputs[0].bind(0, logical)?,
            self.inputs[1].bind(1, logical)?,
        ];
        let condition = self.condition;
        let sig = format!("{:?}", condition.get_sig());
        // Both operands are columns or integer literals: no nested call.
        let operands: Vec<_> = condition
            .get_children()
            .iter()
            .zip(&children)
            .map(|(child, bound)| WireOperand {
                bound: bound.result_type(),
                // A BIGINT column or integer literal.
                layout: PhysicalLayout::Default,
                declared: wire(child.get_field_type()),
                node: operand_node(child, ""),
            })
            .collect();
        let function = crate::tiforth_resolved::bind_call(
            &WireCall {
                sig: &sig,
                result: wire(condition.get_field_type()),
                arguments: &operands,
                metadata: CallMetadata::Raw(condition.get_val()),
                explicit_cast_policy: None,
                parent: None,
            },
            statement,
        )
        .ok()?;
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
        // Arrow needs a nullable import schema before TiForth can inspect
        // a stored NULL. The native row offset stays strict in both layouts.
        let physical_nullable = (!a_null || !b_null).then(|| {
            let mut physical = arrow.clone();
            for field in &mut physical[..ROW_OFFSET] {
                *field = field.clone().with_nullable(true);
            }
            Arc::new(Schema::new(physical))
        });
        let schema = Arc::new(Schema::new(arrow));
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
        })
    }
}

pub(crate) struct SelectionExec<Src> {
    src: Src,
    bound: Arc<BoundSelection>,
    input: HostInput,
    memory: HostMemory,
    fragment: Fragment,
    /// The integer columns the scan decodes for this chain.
    direct: crate::tiforth_direct::DirectIntegers,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

impl<Src> SelectionExec<Src> {
    /// What each operand slot needs from the scan, or `None` when this
    /// Selection keeps every native column (an ordered pair reads its
    /// second operands from the native page inside the pipeline).
    pub(crate) fn direct_needs(&self) -> Option<Vec<(usize, Option<IntegerStorage>)>> {
        if matches!(self.input, HostInput::Ordered(_)) || self.bound.second.is_some() {
            return None;
        }
        let operands = &self.bound.first.operands;
        Some(
            operands
                .slots
                .iter()
                .enumerate()
                .map(|(i, &slot)| {
                    (
                        slot,
                        IntegerStorage::from_data_type(operands.schema.field(i).data_type()),
                    )
                })
                .collect(),
        )
    }

    pub(crate) fn read_direct(mut self, direct: crate::tiforth_direct::DirectIntegers) -> Self {
        self.direct = direct;
        self
    }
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

/// The most Arrow Binary input bytes a predicate page of a whole runner batch
/// holds, which bounds the memory one push takes. Small values leave the page
/// the whole batch. A 64-row page could hold 64 values of the widest width
/// the warning-batch check admits, about 2 GiB.
pub(crate) const PAGE_BYTES: usize = 8 << 20;

/// The rows of a predicate page where the page can decide which diagnostic a
/// batch reports. TiForth evaluates each predicate over the page before the
/// next, so with two or more predicates that may report it decides how their
/// conditions interleave across rows and which of two errors comes first. A
/// NOT NULL input that stores a NULL fails the receipt check after its page,
/// so the page also decides whether that check or a predicate's error comes
/// first. Such a batch keeps the 64-row pages it has always read.
pub(crate) const DIAGNOSTIC_PAGE_ROWS: usize = 64;

/// Whether `column` stores a NULL at any of `rows`: a NULL datum, a decoded
/// NULL, or a NULL in the integer array the scan decoded (`direct`).
pub(crate) fn stores_null(
    column: &LazyBatchColumn,
    direct: Option<&ArrayRef>,
    rows: &[usize],
) -> bool {
    if let Some(array) = direct {
        return array.null_count() != 0 && rows.iter().any(|&row| array.is_null(row));
    }
    match column {
        LazyBatchColumn::Raw(raw) => rows
            .iter()
            .any(|&row| raw[row].first() == Some(&datum::NIL_FLAG)),
        LazyBatchColumn::Decoded(values) => match_template_evaltype! {
            TT, match values {
                VectorValue::TT(values) => {
                    rows.iter().any(|&row| values.get_option_ref(row).is_none())
                }
            }
        },
    }
}

/// Where predicate pages over `rows` end, as positions in `rows`. A page holds
/// at most `max_rows` rows and ends before a row that would take its `bytes`
/// past `max_bytes`. A single row past it still forms a page of its own.
pub(crate) fn page_ends(
    rows: &[usize],
    max_rows: usize,
    max_bytes: usize,
    mut bytes: impl FnMut(usize) -> usize,
) -> Vec<usize> {
    let mut ends = Vec::with_capacity(1);
    let (mut start, mut total) = (0, 0usize);
    for (at, &row) in rows.iter().enumerate() {
        let size = bytes(row);
        if at > start && (at - start == max_rows || total.saturating_add(size) > max_bytes) {
            ends.push(at);
            (start, total) = (at, 0);
        }
        total = total.saturating_add(size);
    }
    ends.push(rows.len());
    ends
}

/// A paged DAG checks its row budget and advances the resume key after a
/// whole native batch. Keep one scan, summary iteration and output chunk
/// per batch, and present the predicate the pages that end at `ends`.
/// Compact survivor indices into the consumed prefix, never the unread tail.
fn select_pages(
    child: &mut BatchExecuteResult,
    ends: &[usize],
    mut select: impl FnMut(&mut BatchExecuteResult, bool) -> Result<()>,
) -> Result<()> {
    let eof = child.is_drained.as_ref().is_ok_and(BatchExecIsDrain::stop);
    if ends.len() <= 1 {
        return select(child, eof);
    }
    let mut rows = std::mem::take(&mut child.logical_rows);
    let mut written = 0;
    let mut start = 0;
    for &end in ends {
        child.logical_rows.clear();
        child.logical_rows.extend_from_slice(&rows[start..end]);
        select(child, eof && end == rows.len())?;
        debug_assert!(child.logical_rows.len() <= end - start);
        let next = written + child.logical_rows.len();
        rows[written..next].copy_from_slice(&child.logical_rows);
        written = next;
        start = end;
    }
    rows.truncate(written);
    child.logical_rows = rows;
    Ok(())
}

impl Operands {
    /// Whether a NOT NULL operand stores a NULL at any of `rows`, which the
    /// receipt check refuses on a surviving row.
    fn stores_declared_null(
        &self,
        columns: &LazyBatchColumnVec,
        rows: &[usize],
        direct: Option<&crate::tiforth_direct::DirectPage>,
    ) -> bool {
        self.physical_nullable.is_some()
            && self.slots.iter().enumerate().any(|(side, &slot)| {
                !self.schema.field(side).is_nullable()
                    && stores_null(
                        &columns[slot],
                        direct.and_then(|page| page.column(slot)),
                        rows,
                    )
            })
    }

    fn decode(
        &self,
        context: &mut EvalContext,
        columns: &mut LazyBatchColumnVec,
        rows: &[usize],
        direct: Option<&crate::tiforth_direct::DirectPage>,
    ) -> Result<()> {
        let [left, right] = self.slots;
        let order = if left <= right { [0, 1] } else { [1, 0] };
        let logical = LogicalRows::from_slice(rows);
        let direct_column = |slot: usize| direct.and_then(|page| page.column(slot));
        let decode = |columns: &mut LazyBatchColumnVec, context: &mut EvalContext, i: usize| {
            if direct_column(self.slots[i]).is_some() {
                return Ok(());
            }
            columns[self.slots[i]].ensure_decoded(context, &self.native[i], logical)
        };
        decode(columns, context, order[0])?;
        if left != right {
            decode(columns, context, order[1])?;
        }
        Ok(())
    }

    fn project(
        &self,
        context: &mut EvalContext,
        columns: &mut LazyBatchColumnVec,
        rows: &[usize],
        memory: &HostMemory,
        direct: Option<&crate::tiforth_direct::DirectPage>,
    ) -> Result<RecordBatch> {
        // Native Selection charges the three RPN nodes plus each column reference.
        record_executor_work(
            ExecutorName::batch_selection,
            (rows.len() as u64).saturating_mul(self.work_per_row),
        );
        self.decode(context, columns, rows, direct)?;
        let [left, right] = self.slots;
        let direct_column = |slot: usize| direct.and_then(|page| page.column(slot));
        let physical = self.physical_nullable.as_ref().unwrap_or(&self.schema);
        let operand = |side, slot| {
            input_column(
                &columns[slot],
                direct_column(slot),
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
    /// Select the rows of `child` on the next task.
    fn select(&mut self, child: &mut BatchExecuteResult, eof: bool) -> Result<()> {
        let n = child.logical_rows.len();
        // This page's task keeps the page's host state until the next one.
        let task = self.fragment.next_task();
        let input = if n == 0 {
            None
        } else {
            let page = self.direct.take(child.physical_columns.rows_len())?;
            let input = self.input.prepare(
                task,
                &self.bound.first.operands,
                child,
                &self.memory,
                page.as_ref(),
            );
            self.direct.put(page);
            Some(Arc::new(input?))
        };
        let output = self.fragment.push(input, eof);
        if n != 0 {
            self.input.restore(task, child);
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
        if let Some((page, rows)) = self.input.take_first_receipt(task) {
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
        self.input.append_warnings(task, child);
        Ok(())
    }

    fn select_batch(&mut self, child: &mut BatchExecuteResult) -> Result<()> {
        let HostInput::Single(contexts) = &mut self.input else {
            // The ordered pair owns a whole native page for both predicates.
            let eof = child.is_drained.as_ref().is_ok_and(BatchExecIsDrain::stop);
            return self.select(child, eof);
        };
        // One comparison reports in row order on any page, so its page is
        // the runner batch. Integer operands have no variable-width bytes.
        // A NOT NULL operand that stores a NULL keeps the 64-row pages of
        // before (`DIAGNOSTIC_PAGE_ROWS`); they differ only past 64 rows.
        let mut ends = vec![child.logical_rows.len()];
        if child.logical_rows.len() > DIAGNOSTIC_PAGE_ROWS {
            let page = self.direct.take(child.physical_columns.rows_len())?;
            let operands = &self.bound.first.operands;
            let max_rows = if operands.stores_declared_null(
                &child.physical_columns,
                &child.logical_rows,
                page.as_ref(),
            ) {
                DIAGNOSTIC_PAGE_ROWS
            } else {
                crate::runner::BATCH_MAX_SIZE
            };
            ends = page_ends(&child.logical_rows, max_rows, PAGE_BYTES, |_| 0);
            // Decode the whole batch once: a per-page ensure_decoded would
            // discard rows beyond the first page. Columns the scan handed
            // over as a direct page keep an empty native entry; skip them.
            let decoded = if ends.len() > 1 {
                operands.decode(
                    &mut contexts[0],
                    &mut child.physical_columns,
                    &child.logical_rows,
                    page.as_ref(),
                )
            } else {
                Ok(())
            };
            self.direct.put(page);
            decoded?;
        }
        select_pages(child, &ends, |child, eof| self.select(child, eof))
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
        // Ask the child for the runner's batch, as native Selection does:
        // 32 rows growing to 1024 with or without paging. select_batch
        // presents the batch to the predicate in bounded pages.
        #[cfg(feature = "testexport")]
        if let Some(watch) = &self.observer {
            watch.lock().unwrap().child_demands.push(scan_rows);
        }
        let mut child = self.src.next_batch(scan_rows).await;
        if let Err(e) = self.select_batch(&mut child) {
            child.is_drained = child.is_drained.and(Err(e));
            child.logical_rows.clear();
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
