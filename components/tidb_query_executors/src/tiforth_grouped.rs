// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! TiForth aggregation and TopN over a TiKV batch source. The scanner owns
//! ranges and continuation. Ordered groups can be delivered during the scan.
//! Blocking operators finish their input before returning a page.

use std::{num::NonZeroUsize, sync::Arc};

#[cfg(test)]
use arrow_schema::Field;
use arrow_schema::{DataType, Schema, SchemaRef};
use async_trait::async_trait;
use codec::prelude::NumberEncoder;
use tidb_query_common::{Result, error::Error, metrics::ExecutorName, storage::IntervalRange};
#[cfg(test)]
use tidb_query_datatype::codec::{batch::LazyBatchColumn, data_type::VectorValue};
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeFlag, FieldTypeTp,
    builder::FieldTypeBuilder,
    codec::batch::LazyBatchColumnVec,
    expr::{EvalConfig, EvalWarnings},
};
use tiforth_expression::{BoundExpression, OutputEffectOrder};
use tiforth_functions::statement::StatementSettings;
use tiforth_host_binding::{
    AggregateArgument, AggregateBinding, ExprTypeId, WireAggregate, bind_aggregate,
};
use tiforth_operator::{
    aggregate::{AggregateError, AggregateErrorKind},
    batch_rows::Page,
    hash_agg::{
        HashAgg, HashAggColumn, HashAggOutput, HashAggPlan, HashAggProgress, HashAggRoute,
        HashAggShape,
    },
    ordered_agg::{OrderedAgg, OrderedAggPlan},
    ordering::{
        NullPlacement, OrderPlan, OrderScope, SortDirection, SortKey, SortKeyType,
        topn::{TopN, TopNCount},
    },
    scalar_agg::{ScalarAgg, ScalarAggEmptyInput, ScalarAggPlan},
};
use tiforth_types::{LogicalField, LogicalSchema, PhysicalLayout};
#[cfg(test)]
use tikv_util::memory::MemoryQuota;
use tikv_util::memory::OwnedAllocated;
use tipb::{AggFunctionMode, Aggregation, ExecType, Expr, ExprType, FieldType};

use crate::{
    interface::*,
    runner::{BATCH_MAX_SIZE, routes::Routes},
    tiforth_budget::Budget,
    tiforth_direct::DirectColumns,
    tiforth_memory::OperatorMemory,
    tiforth_projection::resolved::{Binding, Role, requires_native_typed_value},
    tiforth_resolved::RequestStatement,
    tiforth_run::{Run, Step},
    tiforth_stream::linear::{Builder, Charge, Compiled, Stages, field_of},
    tiforth_wire::WriteBack,
};

fn diagnostic(error: impl std::fmt::Display) -> Error {
    other_err!("TiForth blocking executor: {}", error)
}

#[derive(Default)]
struct Arguments {
    exprs: Vec<Expr>,
    columns: Vec<(usize, usize)>,
}

impl Arguments {
    fn add(&mut self, expr: &Expr) -> Result<usize> {
        let next = self.exprs.len();
        if expr.get_tp() == ExprType::ColumnRef {
            let offset = crate::tiforth_field::column_offset(expr)
                .ok_or_else(|| diagnostic("invalid input column offset"))?;
            if let Some((_, slot)) = self.columns.iter().find(|(i, _)| *i == offset) {
                return Ok(*slot);
            }
            self.columns.push((offset, next));
        }
        self.exprs.push(expr.clone());
        Ok(next)
    }
}

fn count_field() -> FieldType {
    FieldTypeBuilder::new()
        .tp(FieldTypeTp::LongLong)
        .flag(FieldTypeFlag::UNSIGNED)
        .build()
}

fn field(expr: &Expr, native: &[FieldType]) -> Result<FieldType> {
    if let Some(slot) = crate::tiforth_field::column_offset(expr) {
        return native
            .get(slot)
            .cloned()
            .ok_or_else(|| diagnostic("unknown group column"));
    }
    Ok(expr.get_field_type().clone())
}

// Go 455ad14a builtin_arithmetic.go:319 and builtin_arithmetic_vec.go:496,
// like TiKV RealPlus::calc, add finite doubles without storage rounding.
// A protobuf field with only tp set reads as (0,0). Even when (M,D) is
// present, the group key or aggregate argument consumes the working sum.
// Only change the private binding copy. The response uses the request's
// original field, and conversions and UNSIGNED results keep their checks.
fn working_real_addition(expr: &mut Expr) {
    let field = expr.get_field_type();
    if expr.get_tp() == ExprType::ScalarFunc
        && expr.get_sig() == tipb::ScalarFuncSig::PlusReal
        && field.get_tp() == FieldTypeTp::Double as i32
        && !field.as_accessor().is_unsigned()
        && field.get_flen() >= 0
        && field.get_decimal() >= 0
    {
        expr.mut_field_type().set_decimal(-1);
    }
    for child in expr.mut_children().iter_mut() {
        working_real_addition(child);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AggregateKind {
    Scalar,
    Ordered,
    Hash,
}

impl AggregateKind {
    fn reason(self) -> &'static str {
        match self {
            Self::Hash => "K22",
            Self::Ordered | Self::Scalar => "K23",
        }
    }
}

/// Match tidb_query_aggr::util::rewrite_exp_for_sum_avg. The cast is an
/// input expression. It does not change the subtotal field or AVG's count.
/// In particular the source integer still carries its own signedness.
fn subtotal_argument(child: &Expr, native: &[FieldType]) -> Result<Expr> {
    use tidb_query_datatype::{EvalType, MAX_DECIMAL_WIDTH, MAX_REAL_WIDTH, UNSPECIFIED_LENGTH};
    use tipb::ScalarFuncSig::*;

    let input = field(child, native)?;
    let tp = input.as_accessor().tp();
    let kind = EvalType::try_from(tp).map_err(diagnostic)?;
    let signature = match kind {
        EvalType::Real | EvalType::Decimal => return Ok(child.clone()),
        EvalType::Int if tp == FieldTypeTp::Bit => CastIntAsReal,
        EvalType::Int => CastIntAsDecimal,
        EvalType::Bytes => CastStringAsReal,
        EvalType::DateTime => CastTimeAsReal,
        EvalType::Duration => CastDurationAsReal,
        EvalType::Json => CastJsonAsReal,
        // No corresponding tipb scalar cast. Let the aggregate binder
        // decide whether the original carrier is supported.
        _ => return Ok(child.clone()),
    };
    let target = if signature == CastIntAsDecimal {
        FieldTypeBuilder::new()
            .tp(FieldTypeTp::NewDecimal)
            .flen(MAX_DECIMAL_WIDTH)
            .build()
    } else {
        FieldTypeBuilder::new()
            .tp(FieldTypeTp::Double)
            .flen(MAX_REAL_WIDTH)
            .decimal(UNSPECIFIED_LENGTH)
            .build()
    };
    let mut expr = Expr::default();
    expr.set_tp(ExprType::ScalarFunc);
    expr.set_sig(signature);
    expr.set_field_type(target);
    expr.mut_children().push(child.clone());
    Ok(expr)
}

fn accept<T>(
    kind: AggregateKind,
    bound: std::result::Result<T, AggregateError>,
    id: &str,
) -> Result<Binding<T>> {
    match bound {
        Ok(bound) => Ok(Binding::Bound(bound)),
        Err(err) if err.kind() == AggregateErrorKind::Unsupported => {
            crate::tiforth_resolved::record_reason(id, || err.to_string());
            Ok(Binding::Native(kind.reason().into()))
        }
        Err(err) => Err(diagnostic(err)),
    }
}

struct GroupedInputs {
    keys: Vec<Expr>,
    arguments: Vec<Expr>,
}

type Descriptor = (GroupedInputs, HashAggPlan, Vec<FieldType>);

fn descriptor(
    kind: AggregateKind,
    id: &str,
    request: &Aggregation,
    native: &[FieldType],
    settings: &StatementSettings,
) -> Result<Binding<Descriptor>> {
    let mut inputs = Arguments::default();
    let groups = request
        .get_group_by()
        .iter()
        .map(|expr| inputs.add(expr))
        .collect::<Result<Vec<_>>>()?;
    // Use the number of slots, not the number of keys. Repeated columns
    // and arguments that refer to a key reuse the original slot.
    let key_slots = inputs.exprs.len();
    let mut calls = Vec::new();
    let mut outputs = Vec::new();
    let mut fields = Vec::new();
    for def in request.get_agg_func() {
        let mut args = Vec::new();
        for child in def.get_children() {
            if def.get_tp() == ExprType::Count
                && !def.get_has_distinct()
                && child.get_children().is_empty()
                && matches!(
                    def.get_agg_func_mode(),
                    AggFunctionMode::CompleteMode | AggFunctionMode::Partial1Mode
                )
                && (child.get_tp() == ExprType::Null
                    || (matches!(child.get_tp(), ExprType::Int64 | ExprType::Uint64)
                        && child.get_val().len() == 8))
            {
                args.push(AggregateArgument::Constant {
                    null: child.get_tp() == ExprType::Null,
                });
            } else if matches!(def.get_tp(), ExprType::Sum | ExprType::Avg)
                && def.get_children().len() == 1
            {
                let arg = subtotal_argument(child, native)?;
                args.push(AggregateArgument::Column(inputs.add(&arg)?));
            } else {
                args.push(AggregateArgument::Column(inputs.add(child)?));
            }
        }
        // The coprocessor emits AVG as count and sum even for an explicit
        // Complete mode or its protobuf default. See AggrFnDefinitionParserAvg
        // and Go mockcopr's GetPartialResult. The caller owns final division.
        let mode = if def.get_tp() == ExprType::Avg
            && def.get_agg_func_mode() == AggFunctionMode::CompleteMode
        {
            AggFunctionMode::Partial1Mode
        } else {
            def.get_agg_func_mode()
        };
        let mut result = crate::tiforth_field::wire(def.get_field_type());
        // As in rewrite_exp_for_sum_avg, widen integer values to DECIMAL.
        // Only infer a missing width. Preserve the native output descriptor
        // as received, including any explicit precision and scale.
        if matches!(def.get_tp(), ExprType::Sum | ExprType::Avg)
            && result.ty.code == FieldTypeTp::NewDecimal as i32
            && !def.get_field_type().has_flen()
            && def.get_children().len() == 1
            && matches!(
                field(&def.get_children()[0], native)?.as_accessor().tp(),
                FieldTypeTp::Tiny
                    | FieldTypeTp::Short
                    | FieldTypeTp::Int24
                    | FieldTypeTp::Long
                    | FieldTypeTp::LongLong
            )
        {
            result.ty.flen = tidb_query_datatype::MAX_DECIMAL_WIDTH as i32;
        }
        let Some(mode_code) = crate::tiforth_resolved::aggregate_mode(mode) else {
            crate::tiforth_resolved::record_reason(id, || {
                format!("unsupported aggregate phase {mode:?}")
            });
            return Ok(Binding::Native(kind.reason().into()));
        };
        let wire = WireAggregate {
            tp: ExprTypeId::from_raw(def.get_tp() as i32),
            mode: mode_code,
            distinct: def.get_has_distinct(),
            arguments: &args,
            result,
            ordered: !def.get_order_by().is_empty(),
            grouping_id: 0,
        };
        let binding = match bind_aggregate(&wire, &groups, settings.div_precision_increment) {
            Ok(binding) => binding,
            Err(decline) => {
                crate::tiforth_resolved::record_decline(id, &decline);
                return Ok(Binding::Native(kind.reason().into()));
            }
        };
        let column = match binding {
            AggregateBinding::GroupKey(index) => HashAggColumn::Group(index),
            AggregateBinding::Call(call) => {
                let index = calls.len();
                if def.get_tp() == ExprType::Avg
                    && matches!(
                        mode,
                        AggFunctionMode::Partial1Mode | AggFunctionMode::Partial2Mode
                    )
                {
                    outputs.push(HashAggOutput {
                        name: String::new(),
                        column: HashAggColumn::PartialCount(index),
                    });
                    fields.push(count_field());
                }
                calls.push(call);
                HashAggColumn::Aggregate(index)
            }
        };
        outputs.push(HashAggOutput {
            name: String::new(),
            column,
        });
        fields.push(match def.get_tp() {
            ExprType::Count => count_field(),
            ExprType::First | ExprType::Min | ExprType::Max if !def.has_field_type() => {
                field(&def.get_children()[0], native)?
            }
            _ => def.get_field_type().clone(),
        });
    }
    for (index, key) in request.get_group_by().iter().enumerate() {
        outputs.push(HashAggOutput {
            name: String::new(),
            column: HashAggColumn::Group(index),
        });
        fields.push(field(key, native)?);
    }
    for expr in &mut inputs.exprs {
        working_real_addition(expr);
    }
    let arguments = inputs.exprs.split_off(key_slots);
    Ok(Binding::Bound((
        GroupedInputs {
            keys: inputs.exprs,
            arguments,
        },
        HashAggPlan {
            groups,
            calls,
            outputs,
        },
        fields,
    )))
}

/// The columns a breaker takes. TiForth reads no name of them.
struct Input {
    fields: Vec<LogicalField<'static>>,
    layouts: Vec<PhysicalLayout>,
    schema: SchemaRef,
}

impl Input {
    fn new<'a>(bound: impl Iterator<Item = &'a BoundExpression>) -> Result<Self> {
        let mut fields = Vec::new();
        let mut layouts = Vec::new();
        let mut arrow = Vec::new();
        for output in bound {
            let result = output.result_type();
            fields.push(LogicalField {
                id: fields.len() as u64,
                name: "",
                sql_type: result.sql_type,
                nullable: result.nullable,
            });
            layouts.push(output.physical_layout());
            arrow.push(field_of(output, result.nullable)?);
        }
        Ok(Self {
            fields,
            layouts,
            schema: Arc::new(Schema::new(arrow)),
        })
    }

    fn logical(&self) -> Result<LogicalSchema<'_>> {
        LogicalSchema::new(&self.fields)
            .and_then(|schema| schema.with_layouts(&self.layouts))
            .map_err(diagnostic)
    }
}

/// How the first breaker of a fragment consumes the scan.
enum Kind {
    /// An ordered aggregate hands on a group once the next one starts, a
    /// scalar one its only group at the end.
    Runs,
    Groups(Option<HashAggProgress>),
    /// The native TopN hands all winners back on the final input batch.
    /// Bound the reservation by actual rows even for an enormous LIMIT.
    TopN {
        limit: usize,
        rows: usize,
    },
}

/// The first breaker of a fragment, as the executor runs it.
pub(crate) struct BlockingHead {
    pub(crate) tasks: NonZeroUsize,
    kind: Kind,
    config: Arc<EvalConfig>,
    quota: OperatorMemory,
    budget: Budget,
}

fn charge(name: ExecutorName, per_row: u64, after: bool) -> Option<Charge> {
    Some(Charge {
        name,
        per_row,
        after,
    })
}

impl Builder {
    pub(crate) fn top_n(
        &mut self,
        slot: usize,
        id: &str,
        request: &tipb::TopN,
        statement: &RequestStatement,
        quota: &OperatorMemory,
        budget: Budget,
    ) -> Result<Binding<()>> {
        let native = self.schema().to_vec();
        let limit = request.get_limit() as usize;
        let mut arguments = Arguments::default();
        // Keep the original payload first. A key may reuse one of its slots
        // or be a computed expression whose value must not escape the sort.
        for (slot, field) in native.iter().enumerate() {
            let mut column = Expr::default();
            column.set_tp(ExprType::ColumnRef);
            column
                .mut_val()
                .write_i64(slot as i64)
                .map_err(diagnostic)?;
            column.set_field_type(field.clone());
            arguments.add(&column)?;
        }
        let keys = request
            .get_order_by()
            .iter()
            .map(|item| Ok((arguments.add(item.get_expr())?, item.get_desc())))
            .collect::<Result<Vec<_>>>()?;
        if requires_native_typed_value(&arguments.exprs, &native, self.config()) {
            return Ok(Binding::Native("K12".into()));
        }
        let bound = match self.bind(&arguments.exprs, statement, id, Role::Input)? {
            Binding::Bound(bound) => bound,
            Binding::Native(reason) => return Ok(Binding::Native(reason)),
        };
        let input = Input::new(bound.iter())?;
        // Same RU estimate as BatchTopNExecutor::process_batch_input.
        let work = (keys.len() as u64).saturating_mul(u64::from(limit.max(2).ilog2()));
        let order = keys
            .into_iter()
            .map(|(slot, desc)| SortKey {
                slot,
                value_type: SortKeyType::Sql(input.fields[slot].sql_type),
                direction: if desc {
                    SortDirection::Descending
                } else {
                    SortDirection::Ascending
                },
                nulls: if desc {
                    NullPlacement::Last
                } else {
                    NullPlacement::First
                },
            })
            .collect();
        let top_n = TopN::bind_plan(
            input.schema.clone(),
            OrderPlan {
                order,
                output: (0..native.len()).collect(),
                scope: OrderScope::Global(0),
            },
            TopNCount::Limited(limit),
            NonZeroUsize::new(BATCH_MAX_SIZE).unwrap(),
            self.input_tasks(),
        )
        .map_err(diagnostic)?;
        let head = BlockingHead {
            tasks: top_n.input_tasks(),
            kind: Kind::TopN { limit, rows: 0 },
            config: self.config().clone(),
            quota: quota.clone(),
            budget,
        };
        let page = top_n.output_schema().clone();
        let part = (bound, charge(ExecutorName::batch_top_n, work, true));
        self.consume(vec![part], OutputEffectOrder::RowMajor, input.schema, None);
        let sink = top_n.sink(quota.host());
        self.sink((slot, ExecType::TypeTopN, id), sink, page, native, head);
        if limit == 0 {
            self.keeps_nothing();
        }
        Ok(Binding::Bound(()))
    }

    /// Bind an aggregate over the page of the last node. A refusal leaves
    /// the fragment as it was.
    pub(crate) fn aggregate(
        &mut self,
        kind: AggregateKind,
        (slot, tp, id): (usize, ExecType, &str),
        request: &Aggregation,
        statement: &RequestStatement,
        quota: &OperatorMemory,
        budget: Budget,
    ) -> Result<Binding<()>> {
        if (request.get_group_by().is_empty() && request.get_agg_func().is_empty())
            || request.get_streamed()
            || request.has_child()
            || !request.get_rpn_group_by().is_empty()
            || !request.get_rpn_agg_func().is_empty()
            || request.get_agg_func().iter().any(|def| {
                !matches!(
                    def.get_tp(),
                    ExprType::Count
                        | ExprType::First
                        | ExprType::Avg
                        | ExprType::Sum
                        | ExprType::SumInt
                        | ExprType::Min
                        | ExprType::Max
                        | ExprType::AggBitAnd
                        | ExprType::AggBitOr
                        | ExprType::AggBitXor
                        | ExprType::VarPop
                        | ExprType::VarSamp
                )
            })
        {
            return Ok(Binding::Native(kind.reason().into()));
        }
        let settings = statement.settings();
        let (mut exprs, plan, fields) =
            match descriptor(kind, id, request, self.schema(), settings)? {
                Binding::Bound(descriptor) => descriptor,
                Binding::Native(reason) => return Ok(Binding::Native(reason)),
            };
        if kind != AggregateKind::Hash {
            // Decode keys before arguments and evaluate them as one part.
            exprs.keys.append(&mut exprs.arguments);
        }
        let mark = self.mark();
        let keys = match self.bind(&exprs.keys, statement, id, Role::Input)? {
            Binding::Bound(keys) => keys,
            Binding::Native(reason) => return Ok(Binding::Native(reason)),
        };
        let arguments = if exprs.arguments.is_empty() {
            Vec::new()
        } else {
            match self.bind(&exprs.arguments, statement, id, Role::Input)? {
                Binding::Bound(arguments) => arguments,
                Binding::Native(reason) => {
                    self.restore(mark);
                    return Ok(Binding::Native(reason));
                }
            }
        };
        let input = Input::new(keys.iter().chain(&arguments))?;
        let schema = input.schema.clone();
        let logical = input.logical()?;
        let time_zone = settings.time_zone;
        let page_rows = NonZeroUsize::new(BATCH_MAX_SIZE).unwrap();
        let memory = quota.host();
        let mut head = BlockingHead {
            tasks: self.input_tasks(),
            kind: Kind::Runs,
            config: self.config().clone(),
            quota: quota.clone(),
            budget,
        };
        let node = (slot, tp, id);
        match kind {
            // StreamAgg compares adjacent keys, even when a key recurs after
            // a different run. Only the planner knows the scan's ordering.
            AggregateKind::Ordered => {
                head.tasks = NonZeroUsize::MIN;
                let plan = OrderedAggPlan {
                    groups: plan.groups,
                    calls: plan.calls,
                    outputs: plan.outputs,
                };
                let bound = OrderedAgg::bind(schema.clone(), logical, plan, time_zone, page_rows);
                let bound = match accept(kind, bound, id)? {
                    Binding::Bound(bound) => bound,
                    Binding::Native(reason) => {
                        self.restore(mark);
                        return Ok(Binding::Native(reason));
                    }
                };
                let page = bound.output_schema().clone();
                let pipe = bound.pipe(0, memory, || Ok(())).map_err(diagnostic)?;
                let order = OutputEffectOrder::OutputMajor;
                self.consume(vec![(keys, None)], order, schema, None);
                self.ordered(node, pipe, page, fields, head);
            }
            AggregateKind::Scalar => {
                // Native SimpleAgg charges once per expression and row, before
                // touching the first argument, including on a decode failure.
                let calls = plan.calls.len() as u64;
                let work = charge(ExecutorName::batch_simple_aggr, calls, false);
                // TiKV returns no scalar row for empty input, including the
                // protobuf default Complete mode.
                let empty = if plan.calls.iter().all(|call| call.emits_subtotal()) {
                    ScalarAggEmptyInput::SkipEmptyPartial
                } else {
                    ScalarAggEmptyInput::SkipEmpty
                };
                let plan = ScalarAggPlan {
                    calls: plan.calls,
                    outputs: plan.outputs,
                };
                let bound = ScalarAgg::bind_plan(schema.clone(), logical, plan, empty)
                    .map(|bound| bound.with_input_tasks(head.tasks));
                let bound = match accept(kind, bound, id)? {
                    Binding::Bound(bound) => bound,
                    Binding::Native(reason) => {
                        self.restore(mark);
                        return Ok(Binding::Native(reason));
                    }
                };
                let page = bound.output_schema().clone();
                let sink = bound.sink(memory).map_err(diagnostic)?;
                let order = OutputEffectOrder::OutputMajor;
                self.consume(vec![(keys, work)], order, schema, None);
                self.sink(node, sink, page, fields, head);
            }
            AggregateKind::Hash => {
                let mut shape = HashAggShape::resident(head.tasks);
                if head.config.paging_size.is_some() || head.config.max_keys_read.is_some() {
                    shape.route = HashAggRoute::ResidentWithProgress;
                }
                let bound = HashAgg::bind_plan(schema.clone(), logical, plan, time_zone, page_rows)
                    .and_then(|bound| bound.with_shape(shape));
                let bound = match accept(kind, bound, id)? {
                    Binding::Bound(bound) => bound,
                    Binding::Native(reason) => {
                        self.restore(mark);
                        return Ok(Binding::Native(reason));
                    }
                };
                let page = bound.output_schema().clone();
                let (sink, progress) = if shape.route == HashAggRoute::ResidentWithProgress {
                    let (sink, progress) = bound
                        .sink_with_group_progress(memory, || Ok(()))
                        .map_err(diagnostic)?;
                    (sink, Some(progress))
                } else {
                    (bound.sink(memory).map_err(diagnostic)?, None)
                };
                head.kind = Kind::Groups(progress);
                // As in FastHashAgg, a key error incurs no grouped work.
                // Charge before even decoding a separate argument column.
                let work = charge(ExecutorName::batch_fast_hash_aggr, 1, true);
                let mut parts = vec![(keys, work)];
                if !arguments.is_empty() {
                    parts.push((arguments, None));
                }
                self.consume(parts, OutputEffectOrder::RowMajor, schema, Some(id));
                self.sink(node, sink, page, fields, head);
            }
        }
        Ok(Binding::Bound(()))
    }
}

/// `schema` with each field's nullability set. The operator's own schema is
/// returned when every field already matches, and each matching field is
/// shared otherwise.
fn with_field_nullability(
    schema: &arrow_schema::SchemaRef,
    nullable: impl Fn(usize) -> bool,
) -> Arc<Schema> {
    let fields = schema.fields();
    if fields
        .iter()
        .enumerate()
        .all(|(slot, field)| field.is_nullable() == nullable(slot))
    {
        return schema.clone();
    }
    Arc::new(Schema::new_with_metadata(
        fields
            .iter()
            .enumerate()
            .map(|(slot, field)| {
                if field.is_nullable() == nullable(slot) {
                    field.clone()
                } else {
                    Arc::new(field.as_ref().clone().with_nullable(nullable(slot)))
                }
            })
            .collect::<Vec<arrow_schema::FieldRef>>(),
        schema.metadata().clone(),
    ))
}

pub(crate) fn host_output_schema(
    physical: &arrow_schema::SchemaRef,
    output: &[FieldType],
) -> Result<Arc<Schema>> {
    if physical.fields().len() != output.len() {
        return Err(diagnostic("unexpected blocking result count"));
    }
    Ok(with_field_nullability(physical, |slot| {
        crate::tiforth_field::wire(&output[slot]).declared_nullable()
    }))
}

/// Runs a fragment whose first breaker has to see its input first. Ordered
/// groups can be delivered during the scan.
pub(crate) struct BlockingExec<Src: BatchExecutor> {
    src: Src,
    head: BlockingHead,
    stages: Stages,
    run: Option<Run>,
    /// What the host gets: the last page, or the columns `aliases` of it.
    fields: Arc<[FieldType]>,
    declared: SchemaRef,
    aliases: Option<Vec<usize>>,
    /// Progress of the scalar or ordered aggregate within this request.
    emitted: u64,
    has_input: bool,
    /// The pages of this batch when the operator is the DAG root; the
    /// runner encodes them (`take_arrow_output`).
    arrow: Option<ArrowOutput>,
    #[cfg(any(test, feature = "testexport"))]
    boundary: crate::runner::routes::boundary::Boundary,
    /// The scan columns this operator reads as Arrow (`tiforth_scan`).
    direct: DirectColumns,
}

impl<Src: BatchExecutor> BlockingExec<Src> {
    pub(crate) fn new(
        src: Src,
        head: BlockingHead,
        compiled: Compiled,
        fields: Arc<[FieldType]>,
        declared: SchemaRef,
        aliases: Option<Vec<usize>>,
        direct: DirectColumns,
        _routes: &Routes,
    ) -> Self {
        let run = Run::new(
            "TiKV blocking result",
            head.tasks.get(),
            compiled.breakers,
            compiled.suffix,
            head.budget.clone(),
            compiled.memory,
        );
        Self {
            #[cfg(any(test, feature = "testexport"))]
            boundary: _routes.boundary(compiled.root),
            src,
            head,
            stages: compiled.stages,
            run: Some(run),
            fields,
            declared,
            aliases,
            emitted: 0,
            has_input: false,
            arrow: None,
            direct,
        }
    }

    fn run(&mut self) -> Result<&mut Run> {
        self.run
            .as_mut()
            .ok_or_else(|| diagnostic("operator already stopped"))
    }

    async fn next(&mut self) -> Result<Step> {
        let mut step = self.run()?.next().await?;
        if let Step::Output(Some(page)) = &mut step {
            if let Some(aliases) = &self.aliases {
                *page = Arc::new(page.project(aliases).map_err(diagnostic)?);
            }
            tiforth_types::check_declared_at(&self.declared, page, 0..page.num_rows())
                .map_err(diagnostic)?;
        }
        Ok(step)
    }

    /// Hand the next part of the scan page to the run. Returns whether more
    /// of the page follows.
    fn supply_part(&mut self) -> Result<bool> {
        let (part, more) = self.stages.next_part()?;
        self.run()?.supply(part, false)?;
        Ok(more)
    }

    /// Hand `page` to the runner, or return its TiKV columns.
    fn write(&mut self, page: Page) -> Result<LazyBatchColumnVec> {
        if let Some(arrow) = &mut self.arrow {
            // The pages stay admitted until the runner encodes them; no
            // TiKV column is built.
            arrow.push(page);
            return Ok(LazyBatchColumnVec::empty());
        }
        #[cfg(any(test, feature = "testexport"))]
        let _export = self.boundary.export(1);
        crate::tiforth_projection::output_columns(&page, &self.fields)
    }

    // The runner stops on its own key/row budget even on Remain. Once
    // that budget can fire, return the complete result in a single batch.
    async fn finish_page(&mut self, expected: usize) -> Result<LazyBatchColumnVec> {
        let result = self.collect_page(expected).await;
        match (result, &mut self.arrow) {
            // The write-back would have failed on an earlier page before the
            // next one was pulled.
            (Err(error), Some(arrow)) => {
                let error = arrow.precede(error, &self.fields);
                arrow.clear();
                Err(error)
            }
            (result, _) => result,
        }
    }

    async fn collect_page(&mut self, expected: usize) -> Result<LazyBatchColumnVec> {
        let mut result = LazyBatchColumnVec::empty();
        let mut charge = OwnedAllocated::new(self.head.quota.pool().clone());
        let mut count = 0usize;
        loop {
            let page = match self.next().await? {
                Step::Output(Some(page)) => page,
                Step::Output(None) => break,
                Step::Input => return Err(diagnostic("input requested after EOF")),
            };
            #[cfg(test)]
            self.head.budget.on_collected_page();
            count = count
                .checked_add(page.num_rows())
                .filter(|&n| n <= expected)
                .ok_or_else(|| diagnostic("row count exceeded at page handoff"))?;
            if self.arrow.is_none() {
                // Pre-admit the row indices, validity and fixed-width columns;
                // Binary payloads are admitted as their pages become available.
                let first = result.columns_len() == 0;
                self.admit(&page, first.then_some(expected), &mut charge)?;
            }
            let mut values = self.write(page)?;
            if self.arrow.is_some() {
                continue;
            }
            if result.columns_len() == 0 {
                result = if count == expected {
                    values
                } else {
                    let mut dest = values.clone_empty(expected);
                    append(&mut dest, &mut values);
                    dest
                };
            } else {
                append(&mut result, &mut values);
            }
        }
        // Count breaker rows before the first consumer. A filter may return
        // fewer, and LIMIT can finish the pipeline without pulling every row.
        let consumed = self.stages.emitted().unwrap_or(count);
        if consumed > expected || (consumed != expected && !self.stages.stopped_early()) {
            return Err(diagnostic("unexpected row count before page handoff"));
        }
        Ok(result)
    }

    /// Admit the TiKV columns of `page`: the payload of its Binary columns,
    /// and everything else for all `rows` of the result.
    fn admit(&self, page: &Page, rows: Option<usize>, charge: &mut OwnedAllocated) -> Result<()> {
        let mut admit = |bytes: usize| {
            self.head
                .quota
                .admit_output(charge, bytes)
                .map_err(|_| crate::tiforth_memory::quota_error())
        };
        if let Some(rows) = rows {
            let mut width = std::mem::size_of::<usize>();
            for col in page.columns() {
                let bytes = match col.data_type() {
                    DataType::Decimal128(..)
                    | DataType::Decimal256(..)
                    | DataType::FixedSizeBinary(_) => {
                        std::mem::size_of::<tidb_query_datatype::codec::mysql::Decimal>()
                    }
                    _ => 8,
                };
                width = width
                    .checked_add(bytes + 1)
                    .ok_or_else(|| diagnostic("output page too wide"))?;
            }
            admit(
                rows.checked_mul(width)
                    .ok_or_else(|| diagnostic("output page too large"))?,
            )?;
        }
        for col in page.columns() {
            if let Some(bytes) = col.as_any().downcast_ref::<arrow_array::BinaryArray>() {
                admit(
                    bytes
                        .value_data()
                        .len()
                        .checked_mul(2)
                        .ok_or_else(|| diagnostic("output payload too large"))?,
                )?;
            }
        }
        Ok(())
    }

    // Native aggregation consumes exactly one complete source batch per
    // iteration. OrderedAgg emits closed groups, retaining one open tail.
    // ScalarAgg retains just that tail. A resume range cannot name it, so
    // complete it before returning a page at a row or key budget.
    async fn advance_runs(
        &mut self,
        drained: BatchExecIsDrain,
        warnings: &mut EvalWarnings,
    ) -> Result<(LazyBatchColumnVec, BatchExecIsDrain)> {
        let mut result = LazyBatchColumnVec::empty();
        let mut closing = drained;
        let mut closed = false;
        let previous = self.emitted;
        let mut more = self.supply_part()?;
        loop {
            let step = self.next().await?;
            if let Some(rows) = self.stages.emitted() {
                self.emitted = previous + rows as u64;
            }
            match step {
                Step::Output(Some(page)) => {
                    if self.stages.emitted().is_none() {
                        self.emitted += page.num_rows() as u64;
                    }
                    let mut next = self.write(page)?;
                    if result.columns_len() == 0 {
                        result = next;
                    } else {
                        append(&mut result, &mut next);
                    }
                }
                Step::Output(None) => {
                    if self.stages.stopped_early() {
                        return Ok((result, BatchExecIsDrain::Drain));
                    }
                    if !closed {
                        return Err(diagnostic("aggregate finished before its source"));
                    }
                    // A row budget takes precedence even at natural EOF
                    // (util/aggr_executor.rs, handle_next_batch).
                    if self
                        .head
                        .config
                        .paging_size
                        .is_some_and(|limit| self.emitted >= limit)
                    {
                        closing = BatchExecIsDrain::PagingDrain;
                    }
                    return Ok((result, closing));
                }
                Step::Input if closed => {
                    return Err(diagnostic("aggregate requested input after EOF"));
                }
                Step::Input if more && !self.stages.fed() => more = self.supply_part()?,
                Step::Input => {
                    self.has_input |= self.stages.finish_page(warnings)? != 0;
                    let config = &self.head.config;
                    let groups = self.emitted + u64::from(self.has_input);
                    if self.stages.fed() || self.stages.stopped_early() {
                        closing = BatchExecIsDrain::Drain;
                    } else if !closing.stop()
                        && (config.paging_size.is_some_and(|limit| groups >= limit)
                            || config.max_keys_read.is_some_and(|limit| {
                                self.src.peek_scanned_rows_sum() as u64 >= limit
                            }))
                    {
                        closing = BatchExecIsDrain::PagingDrain;
                    }
                    if !closing.stop() {
                        return Ok((result, BatchExecIsDrain::Remain));
                    }
                    self.run()?.supply(None, true)?;
                    closed = true;
                }
            }
        }
    }

    // Consume the page before asking TiKV for a new one. The input ends
    // once the run asks for more, so even a final LIMIT can supply fewer
    // rows than the scan returned.
    async fn read(
        &mut self,
        warnings: &mut EvalWarnings,
    ) -> Result<(LazyBatchColumnVec, BatchExecIsDrain)> {
        let mut child = match self.stages.demand(BATCH_MAX_SIZE) {
            Some(rows) => self.src.next_batch(rows).await,
            None => BatchExecuteResult {
                physical_columns: LazyBatchColumnVec::empty(),
                logical_rows: Vec::new(),
                warnings: EvalWarnings::default(),
                is_drained: Ok(BatchExecIsDrain::Drain),
            },
        };
        warnings.merge(&mut child.warnings);
        let mut drained = std::mem::replace(&mut child.is_drained, Ok(BatchExecIsDrain::Remain))?;
        child.is_drained = Ok(drained);
        let direct = self.direct.take(child.physical_columns.rows_len())?;
        self.stages.place(
            &mut child,
            direct,
            #[cfg(any(test, feature = "testexport"))]
            &self.boundary,
        )?;
        if let Kind::Runs = self.head.kind {
            return self.advance_runs(drained, warnings).await;
        }
        loop {
            let more = self.supply_part()?;
            // The run asks for input once the sink has consumed the part.
            // Never pull a speculative batch to find out if it is complete.
            let Step::Input = self.next().await? else {
                return Err(diagnostic("breaker output before input close"));
            };
            if !more || self.stages.fed() {
                break;
            }
        }
        let count = self.stages.finish_page(warnings)?;
        if self.stages.fed() {
            drained = BatchExecIsDrain::Drain;
        }
        if let Kind::Groups(Some(progress)) = &self.head.kind {
            let groups = progress.group_count();
            return self.page_groups(groups, drained).await;
        }
        if let Kind::TopN { limit, rows } = &mut self.head.kind {
            *rows = rows.saturating_add(count).min(*limit);
        }
        if !drained.stop() {
            return Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Remain));
        }
        self.run()?.supply(None, true)?;
        if let Kind::TopN { rows, .. } = self.head.kind {
            return Ok((self.finish_page(rows).await?, BatchExecIsDrain::Drain));
        }
        Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Remain))
    }

    async fn step(
        &mut self,
        warnings: &mut EvalWarnings,
    ) -> Result<(LazyBatchColumnVec, BatchExecIsDrain)> {
        if self.stages.empty() {
            return Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Drain));
        }
        match self.next().await? {
            Step::Input => self.read(warnings).await,
            Step::Output(Some(page)) => Ok((self.write(page)?, BatchExecIsDrain::Remain)),
            Step::Output(None) => Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Drain)),
        }
    }

    async fn page_groups(
        &mut self,
        groups: usize,
        drained: BatchExecIsDrain,
    ) -> Result<(LazyBatchColumnVec, BatchExecIsDrain)> {
        let config = &self.head.config;
        let end = if drained == BatchExecIsDrain::PagingDrain
            || config
                .paging_size
                .is_some_and(|limit| groups as u64 >= limit)
            || (drained == BatchExecIsDrain::Remain
                && config
                    .max_keys_read
                    .is_some_and(|limit| self.src.peek_scanned_rows_sum() as u64 >= limit))
        {
            BatchExecIsDrain::PagingDrain
        } else if drained == BatchExecIsDrain::Drain {
            BatchExecIsDrain::Drain
        } else {
            return Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Remain));
        };
        self.run()?.supply(None, true)?;
        Ok((self.finish_page(groups).await?, end))
    }
}

fn append(dest: &mut LazyBatchColumnVec, src: &mut LazyBatchColumnVec) {
    for (out, part) in dest.as_mut_slice().iter_mut().zip(src.as_mut_slice()) {
        out.mut_decoded().append(part.mut_decoded());
    }
}

#[async_trait]
impl<Src: BatchExecutor> BatchExecutor for BlockingExec<Src> {
    type StorageStats = Src::StorageStats;

    fn schema(&self) -> &[FieldType] {
        &self.fields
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

    async fn next_batch(&mut self, _scan_rows: usize) -> BatchExecuteResult {
        if let Some(arrow) = &mut self.arrow {
            arrow.clear();
        }
        let mut warnings = self.head.config.empty_warnings();
        self.stages.begin();
        let (columns, mut status) = match self.step(&mut warnings).await {
            Ok((columns, drained)) => (columns, Ok(drained)),
            Err(error) => (LazyBatchColumnVec::empty(), Err(error)),
        };
        let rows = self
            .arrow
            .as_ref()
            .map_or(columns.rows_len(), ArrowOutput::rows);
        let rows = self.stages.finish(rows, &mut warnings, &mut status);
        if status.is_err() {
            if let Some(arrow) = &mut self.arrow {
                arrow.clear();
            }
        }
        if !matches!(status, Ok(BatchExecIsDrain::Remain)) {
            // A failed input projection can leave a populated sink parked.
            // Refund it now, even if the runner retains the executor.
            self.run = None;
        }
        #[cfg(feature = "testexport")]
        if let Some(observer) = self.stages.breaker() {
            let mut trace = observer.lock().unwrap();
            let drained = matches!(
                status,
                Ok(BatchExecIsDrain::Drain | BatchExecIsDrain::PagingDrain)
            );
            trace.pages.push((rows, drained));
            trace.finishes += usize::from(drained);
        }
        BatchExecuteResult {
            logical_rows: (0..rows).collect(),
            physical_columns: columns,
            warnings,
            is_drained: status,
        }
    }

    fn collect_exec_stats(&mut self, dest: &mut ExecuteStats) {
        self.stages.collect(dest);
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

    fn route_arrow_output(&mut self) -> bool {
        self.arrow = Some(ArrowOutput::new(WriteBack::Projection));
        true
    }

    fn take_arrow_output(&mut self) -> Option<ArrowOutput> {
        let output = self.arrow.as_mut()?;
        #[cfg(any(test, feature = "testexport"))]
        {
            output.boundary = self.boundary.clone();
        }
        output.take()
    }
}

/// A fragment of one breaker over the scan, for tests.
#[cfg(test)]
pub(crate) struct BlockingPlan(Builder);

#[cfg(test)]
impl BlockingPlan {
    fn accepted(builder: Builder, binding: Binding<()>) -> Binding<Self> {
        match binding {
            Binding::Bound(()) => Binding::Bound(Self(builder)),
            Binding::Native(reason) => Binding::Native(reason),
        }
    }

    pub(crate) fn bind_top_n(
        request: &tipb::TopN,
        native: &[FieldType],
        config: Arc<EvalConfig>,
        statement: &RequestStatement,
        quota: OperatorMemory,
        tasks: NonZeroUsize,
        id: &str,
        budget: Budget,
    ) -> Result<Binding<Self>> {
        let mut builder = Builder::new(native, config, quota.host(), tasks);
        let binding = builder.top_n(0, id, request, statement, &quota, budget)?;
        Ok(Self::accepted(builder, binding))
    }

    pub(crate) fn bind_aggregate(
        kind: AggregateKind,
        request: &Aggregation,
        native: &[FieldType],
        config: Arc<EvalConfig>,
        statement: &RequestStatement,
        quota: OperatorMemory,
        tasks: NonZeroUsize,
        id: &str,
        budget: Budget,
    ) -> Result<Binding<Self>> {
        let mut builder = Builder::new(native, config, quota.host(), tasks);
        let tp = if kind == AggregateKind::Ordered {
            ExecType::TypeStreamAgg
        } else {
            ExecType::TypeAggregation
        };
        let binding = builder.aggregate(kind, (0, tp, id), request, statement, &quota, budget)?;
        Ok(Self::accepted(builder, binding))
    }

    pub(crate) fn build<Src: BatchExecutor>(self, src: Src) -> BlockingExec<Src> {
        self.0
            .finish_blocking(src, None, &Routes::new(true, None))
            .unwrap()
    }
}

#[test]
fn only_signed_double_sums_bind_without_storage_rounding() {
    use tipb::ScalarFuncSig;

    let mut sum = Expr::default();
    sum.set_tp(ExprType::ScalarFunc);
    sum.set_sig(ScalarFuncSig::PlusReal);
    sum.mut_field_type().set_tp(FieldTypeTp::Double as i32);
    let mut binding = sum.clone();
    working_real_addition(&mut binding);
    assert_eq!(binding.get_field_type().get_decimal(), -1);
    assert!(!binding.get_field_type().has_flen());

    sum.mut_field_type().set_flen(22);
    sum.mut_field_type().set_decimal(3);
    let mut cast = sum.clone();
    cast.set_sig(ScalarFuncSig::CastRealAsReal);
    cast.mut_children().push(sum.clone());
    working_real_addition(&mut cast);
    assert_eq!(cast.get_field_type(), sum.get_field_type());
    let child = cast.get_children()[0].get_field_type();
    assert_eq!((child.get_flen(), child.get_decimal()), (22, -1));

    let mut unsigned = sum.clone();
    unsigned
        .mut_field_type()
        .set_flag(FieldTypeFlag::UNSIGNED.bits());
    let mut float = sum.clone();
    float.mut_field_type().set_tp(FieldTypeTp::Float as i32);
    let mut invalid = sum.clone();
    invalid.mut_field_type().set_flen(-2);
    let mut literal = sum;
    literal.set_tp(ExprType::Float64);
    for original in [unsigned, float, invalid, literal] {
        let mut copy = original.clone();
        working_real_addition(&mut copy);
        assert_eq!(copy, original);
    }
}

/// TK-4: a host declaration that matches the operator's schema is that
/// schema; a differing field is the only one rebuilt.
#[test]
fn host_output_schema_shares_what_already_matches() {
    let physical: arrow_schema::SchemaRef = Arc::new(Schema::new(vec![
        Field::new("key_0", DataType::Int64, true),
        Field::new("aggregate_0", DataType::Int64, false),
    ]));
    let nullable = FieldType::from(FieldTypeTp::LongLong);
    let mut not_null = nullable.clone();
    not_null.set_flag(FieldTypeFlag::NOT_NULL.bits());
    let same = host_output_schema(&physical, &[nullable.clone(), not_null]).unwrap();
    assert!(Arc::ptr_eq(&same, &physical));
    let relaxed = host_output_schema(&physical, &[nullable.clone(), nullable]).unwrap();
    assert!(Arc::ptr_eq(
        relaxed.fields().first().unwrap(),
        physical.fields().first().unwrap()
    ));
    assert!(relaxed.field(1).is_nullable());
    assert!(!physical.field(1).is_nullable());
}

/// A HashAgg that refuses its shape (group progress over two input tasks)
/// leaves the fragment as it was, without the columns its keys and arguments
/// bound: a stage already there still finishes and reads only its own.
#[test]
fn a_refused_hash_aggregate_leaves_the_fragment_unchanged() {
    use tipb_helper::ExprDefBuilder;

    let fields: [FieldType; 2] = [FieldTypeTp::LongLong.into(), FieldTypeTp::LongLong.into()];
    let mut count = ExprDefBuilder::aggr_func(ExprType::Count, FieldTypeTp::LongLong)
        .push_child(ExprDefBuilder::column_ref(0, FieldTypeTp::LongLong))
        .build();
    count.set_agg_func_mode(AggFunctionMode::Partial1Mode);
    // COUNT(col0) under GROUP BY col1: the argument is not a key, so the
    // aggregate has both a key and an argument projection.
    let mut request = Aggregation::default();
    request
        .mut_group_by()
        .push(ExprDefBuilder::column_ref(1, FieldTypeTp::LongLong).build());
    request.mut_agg_func().push(count);
    let mut config = EvalConfig::default();
    config.paging_size = Some(64);
    let config = Arc::new(config);
    let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
    let quota = Arc::new(MemoryQuota::new(1 << 20));
    let quota = OperatorMemory::from(quota);
    let two = NonZeroUsize::new(2).unwrap();
    let mut builder = Builder::new(&fields, config, quota.host(), two);
    let binding = builder
        .aggregate(
            AggregateKind::Hash,
            (1, ExecType::TypeAggregation, "refused-hash-agg"),
            &request,
            &RequestStatement::new(settings),
            &quota,
            Budget::default(),
        )
        .unwrap();
    assert!(matches!(binding, Binding::Native(_)));
    assert_eq!(builder.mark(), 0);
    assert_eq!(builder.schema(), fields);
    assert_eq!(builder.input_tasks(), two);
}

#[test]
fn top_n_collection_yields_between_output_pages_without_losing_rows() {
    use std::{
        future::{Future, poll_fn},
        task::Context,
    };

    use futures::executor::block_on;
    use tipb_helper::ExprDefBuilder;

    use crate::util::mock_executor::MockExecutor;

    let width = BATCH_MAX_SIZE;
    let total = width * 3;
    let mut field = FieldType::from(FieldTypeTp::LongLong);
    field.set_flen(20);
    let mut by = tipb::ByItem::default();
    by.set_expr(ExprDefBuilder::column_ref(0, FieldTypeTp::LongLong).build());
    let mut top = tipb::TopN::default();
    top.set_limit(total as u64);
    top.mut_order_by().push(by);
    let pages = (0..3)
        .map(|n| {
            let values = (0..width)
                .map(|i| Some((total - 1 - n * width - i) as i64))
                .collect::<Vec<_>>();
            BatchExecuteResult {
                physical_columns: vec![VectorValue::Int(values.into())].into(),
                logical_rows: (0..width).collect(),
                warnings: EvalWarnings::default(),
                is_drained: Ok(if n == 2 {
                    BatchExecIsDrain::Drain
                } else {
                    BatchExecIsDrain::Remain
                }),
            }
        })
        .collect();
    let src = MockExecutor::new(vec![field], pages);
    let quota = Arc::new(MemoryQuota::new(32 << 20));
    let config = Arc::new(EvalConfig::default());
    let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
    let budget = Budget::default();
    budget.observe_collection();
    let plan = BlockingPlan::bind_top_n(
        &top,
        src.schema(),
        config,
        &RequestStatement::new(settings),
        quota.clone().into(),
        NonZeroUsize::MIN,
        "yielding-top-n",
        budget.clone(),
    )
    .unwrap()
    .into_option()
    .expect("TopN must bind");
    let mut exec = plan.build(src);
    for _ in 0..2 {
        let partial = block_on(exec.next_batch(width));
        assert_eq!(partial.is_drained.unwrap(), BatchExecIsDrain::Remain);
        assert!(partial.logical_rows.is_empty());
    }
    let result = {
        let mut last = std::pin::pin!(exec.next_batch(width));
        let mut seen = false;
        block_on(poll_fn(|cx: &mut Context<'_>| {
            let progress = last.as_mut().poll(cx);
            if progress.is_pending() && budget.yielding() && budget.collected() == 1 {
                seen = true;
            }
            if progress.is_ready() {
                assert!(seen, "no time slice boundary after the first packed page");
            }
            progress
        }))
    };
    assert_eq!(result.is_drained.unwrap(), BatchExecIsDrain::Drain);
    assert_eq!(budget.collected(), 3);
    assert_eq!(result.logical_rows.len(), total);
    let values = result.physical_columns[0].decoded().to_int_vec();
    for (i, row) in result.logical_rows.iter().enumerate() {
        assert_eq!(values[*row], Some(i as i64));
    }
    drop(exec);
    assert_eq!(quota.in_use(), 0);
}

#[cfg(test)]
#[path = "tiforth_prepared_hash_agg_decode_tests.rs"]
mod decode_tests;
#[cfg(test)]
#[path = "tiforth_prepared_simple_agg_direct.rs"]
mod direct;
