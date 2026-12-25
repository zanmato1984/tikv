// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! TiForth aggregation and TopN over a TiKV batch source. The scanner owns
//! ranges and continuation. Ordered groups can be delivered during the scan.
//! Blocking operators finish their input before returning a page.

#[path = "tiforth_grouped_input.rs"]
mod fused;
use broken_pipeline::{SharedPipeOp, SharedSinkOp};
use codec::prelude::NumberEncoder;
use tidb_query_datatype::{FieldTypeTp, builder::FieldTypeBuilder, expr::EvalConfig};
use tiforth_functions::statement::StatementSettings;
use tiforth_host_binding::{
    AggregateArgument, AggregateBinding, ExprTypeId, WireAggregate, bind_aggregate,
};
use tiforth_operator::{
    aggregate::{AggregateError, AggregateErrorKind},
    expression_program::ExpressionConfig,
    hash_agg::{
        HashAgg, HashAggColumn, HashAggOutput, HashAggPlan, HashAggProgress, HashAggRoute,
        HashAggShape,
    },
    ordered_agg::{OrderedAgg, OrderedAggPlan},
    ordering::{
        NullPlacement, OrderPlan, OrderScope, SortDirection, SortKey, SortKeyType,
        topn::{TopN, TopNCount},
    },
    projection::Projection,
    scalar_agg::{ScalarAgg, ScalarAggEmptyInput, ScalarAggPlan},
};
use tiforth_types::{LogicalField, LogicalSchema};
use tikv_util::memory::OwnedAllocated;
use tipb::AggFunctionMode;

use super::*;
use crate::{
    runner::routes::Routes,
    tiforth_projection::resolved::{Binding, BoundInputs, TypedInputs},
    tiforth_resolved::RequestStatement,
    tiforth_stream::linear::{Builder, Feed},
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
            let offset = crate::tiforth_bigint::column_offset(expr)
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
    if let Some(slot) = crate::tiforth_bigint::column_offset(expr) {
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
    for (ordinal, def) in request.get_agg_func().iter().enumerate() {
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
                        name: format!("partial_count_{ordinal}"),
                        column: HashAggColumn::PartialCount(index),
                    });
                    fields.push(count_field());
                }
                calls.push(call);
                HashAggColumn::Aggregate(index)
            }
        };
        outputs.push(HashAggOutput {
            name: format!("aggregate_{ordinal}"),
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
            name: format!("key_{index}"),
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

fn input_fields<'a, 'b>(
    schema: &'a Schema,
    expressions: impl Iterator<Item = &'b tiforth_expression::BoundExpression>,
) -> Vec<LogicalField<'a>> {
    expressions
        .enumerate()
        .map(|(i, b)| LogicalField {
            id: i as u64,
            name: schema.field(i).name(),
            sql_type: b.result_type().sql_type,
            nullable: b.result_type().nullable,
        })
        .collect()
}

enum Output {
    Scalar(usize),
    Ordered,
    Groups(Option<HashAggProgress>),
    // The native TopN hands all winners back on the final input batch.
    // Bound the reservation by actual rows even for an enormous LIMIT.
    TopN {
        limit: usize,
        rows: usize,
        work_per_row: u64,
    },
}

struct InputProjection {
    // Ordered and scalar inputs run this program in the BP channel.
    projection: Option<Projection<HashAggTypes>>,
    typed: TypedInputs,
    raw: Arc<Schema>,
    #[cfg(feature = "testexport")]
    trace: Option<(crate::tiforth_projection_test::Observer, &'static str)>,
}

impl InputProjection {
    fn new(inputs: BoundInputs, projection: Option<Projection<HashAggTypes>>) -> Self {
        Self {
            projection,
            typed: inputs.typed,
            raw: inputs.arrow,
            #[cfg(feature = "testexport")]
            trace: None,
        }
    }

    fn project(
        &mut self,
        columns: &mut LazyBatchColumnVec,
        rows: &[usize],
        memory: &HostMemory,
        warnings: &mut EvalWarnings,
        mut direct: Option<&mut crate::tiforth_direct::DirectPage>,
        #[cfg(any(test, feature = "testexport"))]
        input_page: &mut crate::runner::routes::boundary::InputPage,
    ) -> Result<RecordBatch> {
        let result = (|| {
            let arrays = {
                #[cfg(any(test, feature = "testexport"))]
                let _interval = input_page.interval(!self.typed.columns.slots.is_empty());
                self.typed.columns.bound_arrays(
                    columns,
                    rows,
                    &self.raw,
                    memory,
                    direct.as_deref_mut(),
                )
            };
            self.typed.columns.take_warnings(warnings);
            let arrays = arrays?;
            let schema = crate::tiforth_bigint::observed_schema(&self.raw, &arrays);
            let options = arrow_array::RecordBatchOptions::new().with_row_count(Some(rows.len()));
            let raw =
                RecordBatch::try_new_with_options(schema, arrays, &options).map_err(diagnostic)?;
            #[cfg(feature = "testexport")]
            if let Some((trace, stage)) = &self.trace {
                trace
                    .lock()
                    .unwrap()
                    .grouped_inputs
                    .push((*stage, raw.num_rows()));
            }
            match &self.projection {
                Some(program) => program.project(&raw).map_err(diagnostic),
                None => Ok(raw),
            }
        })();
        self.typed.take_warnings(warnings);
        if let Some(err) = self.typed.take_error() {
            return Err(err);
        }
        result
    }
}

// Keep the bound operators, not a running pull, until the runner has
// visited the consumer of the result. Ordered aggregation is a pipe:
// unlike the other two variants it has no separate output source.
enum Bound {
    Breaker(SharedSinkOp<HashAggTypes>),
    Scalar(ScalarAgg),
    Ordered(OrderedAgg),
}

pub(crate) struct BlockingPlan {
    links: Vec<(fused::Channel, fused::Report)>,
    bound: Bound,
    pipes: Vec<SharedPipeOp<HashAggTypes>>,
    state: BlockingState,
}

struct BlockingState {
    output: Vec<FieldType>,
    declared_output: Option<Arc<Schema>>,
    aliases: Option<Vec<usize>>,
    first: InputProjection,
    arguments: Option<Box<InputProjection>>,
    input: Arc<Input>,
    result: Output,
    config: Arc<EvalConfig>,
    quota: crate::tiforth_memory::OperatorMemory,
}

impl BlockingPlan {
    /// The named outputs of the input projections, `input_{i}` from
    /// `offset`. The bound trees stay with the inputs: the aggregate's
    /// decision reads their types and layouts.
    fn outputs<'a>(
        bound: impl Iterator<Item = &'a tiforth_expression::BoundExpression>,
        offset: usize,
    ) -> Vec<(String, tiforth_expression::BoundExpression)> {
        bound
            .enumerate()
            .map(|(i, b)| (format!("input_{}", offset + i), b.clone()))
            .collect()
    }

    /// Build an input projection with its effect order. Its output schema
    /// is read back from it ([`Projection::output_schema`]).
    fn projection(
        inputs: &BoundInputs,
        outputs: &[(String, tiforth_expression::BoundExpression)],
        memory: &HostMemory,
        order: tiforth_expression::OutputEffectOrder,
    ) -> Result<Projection<HashAggTypes>> {
        #[cfg(test)]
        crate::tiforth_construction_test::input_projection();
        let fields = BoundInputs::fields(&inputs.logical);
        Projection::build_bound_for_fragment_ordered(
            outputs,
            inputs.logical_schema(&fields)?,
            memory.clone(),
            0,
            order,
        )
        .map_err(diagnostic)?
        .with_config(
            ExpressionConfig::default()
                .context(inputs.statement())
                .diagnostics(inputs.reporter()),
        )
        .map_err(diagnostic)
    }

    pub(crate) fn bind_top_n(
        request: &tipb::TopN,
        native: &[FieldType],
        config: Arc<EvalConfig>,
        statement: &RequestStatement,
        quota: crate::tiforth_memory::OperatorMemory,
        tasks: NonZeroUsize,
        id: &str,
        budget: Budget,
    ) -> Result<Binding<Self>> {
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
        if crate::tiforth_projection::resolved::requires_native_typed_value(
            &arguments.exprs,
            native,
            &config,
        ) {
            return Ok(Binding::Native("K12".into()));
        }
        let inputs = match BoundInputs::bind(
            &arguments.exprs,
            native,
            config.clone(),
            statement,
            id,
            false,
        )? {
            Binding::Bound(inputs) => inputs,
            Binding::Native(code) => return Ok(Binding::Native(code)),
        };
        let memory = quota.host();
        let projection = Self::projection(
            &inputs,
            &Self::outputs(inputs.bound.iter(), 0),
            &memory,
            tiforth_expression::OutputEffectOrder::RowMajor,
        )?;
        let schema = projection.output_schema().clone();
        // Same RU estimate as BatchTopNExecutor::process_batch_input.
        let work_per_row = (keys.len() as u64).saturating_mul(u64::from(limit.max(2).ilog2()));
        let order = keys
            .into_iter()
            .map(|(slot, desc)| SortKey {
                slot,
                value_type: SortKeyType::Sql(inputs.bound[slot].result_type().sql_type),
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
        let bound = TopN::bind_plan(
            schema.clone(),
            OrderPlan {
                order,
                output: (0..native.len()).collect(),
                scope: OrderScope::Global(0),
            },
            TopNCount::Limited(limit),
            NonZeroUsize::new(BATCH_MAX_SIZE).unwrap(),
            tasks,
        )
        .map_err(diagnostic)?;
        let declared_output = host_output_schema(bound.output_schema(), native)?;
        let input = Arc::new(Input::new(
            bound.input_tasks(),
            budget,
            false,
            memory.clone(),
            schema,
        ));
        let sink = bound.sink::<HashAggTypes>(memory);
        Ok(Binding::Bound(Self {
            bound: Bound::Breaker(sink),
            pipes: Vec::new(),
            links: Vec::new(),
            state: BlockingState {
                output: native.to_vec(),
                declared_output: Some(declared_output),
                aliases: None,
                first: InputProjection::new(inputs, Some(projection)),
                arguments: None,
                input,
                result: Output::TopN {
                    limit,
                    rows: 0,
                    work_per_row,
                },
                config,
                quota,
            },
        }))
    }

    /// StreamAgg compares adjacent keys, even when a key recurs after a
    /// different run. Only the planner knows the scan's ordering. Decode
    /// keys before arguments and evaluate them in one BP projection.
    fn bind_runs(
        kind: AggregateKind,
        mut exprs: GroupedInputs,
        plan: HashAggPlan,
        output: Vec<FieldType>,
        native: &[FieldType],
        config: Arc<EvalConfig>,
        statement: &RequestStatement,
        quota: crate::tiforth_memory::OperatorMemory,
        tasks: NonZeroUsize,
        id: &str,
        budget: Budget,
    ) -> Result<Binding<Self>> {
        exprs.keys.append(&mut exprs.arguments);
        let inputs =
            match BoundInputs::bind(&exprs.keys, native, config.clone(), statement, id, false)? {
                Binding::Bound(inputs) => inputs,
                Binding::Native(code) => return Ok(Binding::Native(code)),
            };
        let memory = quota.host();
        let mut pipes: Vec<broken_pipeline::SharedPipeOp<HashAggTypes>> = Vec::new();
        let mut tasks = tasks;
        #[cfg(test)]
        let legacy = crate::tiforth_construction_test::legacy();
        #[cfg(not(test))]
        let legacy = false;
        let outputs = Self::outputs(inputs.bound.iter(), 0);
        // An ordered aggregate runs on one task whatever its input
        // projection needs, so it decides before the projection is built.
        // A scalar aggregate's task count depends on the built program
        // (`requires_ordered_lane`), so its projection is built first.
        let decide_first = kind == AggregateKind::Ordered && !inputs.bound.is_empty() && !legacy;
        // COUNT(1) consumes just the row count. Preserve it even on a
        // batch with no physical arrays and no expressions to run.
        let schema = if inputs.bound.is_empty() {
            inputs.arrow.clone()
        } else if decide_first {
            Arc::new(Projection::<HashAggTypes>::bound_output_schema(&outputs).map_err(diagnostic)?)
        } else {
            let projection = Self::projection(
                &inputs,
                &outputs,
                &memory,
                tiforth_expression::OutputEffectOrder::OutputMajor,
            )?;
            if projection.requires_ordered_lane() {
                tasks = NonZeroUsize::MIN;
            }
            let schema = projection.output_schema().clone();
            pipes.push(Arc::new(projection));
            schema
        };
        if kind == AggregateKind::Ordered {
            tasks = NonZeroUsize::MIN;
        }
        let fields = input_fields(&schema, inputs.bound.iter());
        let layouts = inputs
            .bound
            .iter()
            .map(|b| b.physical_layout())
            .collect::<Vec<_>>();
        let logical = LogicalSchema::new(&fields)
            .and_then(|s| s.with_layouts(&layouts))
            .map_err(diagnostic)?;
        let (result, bound, declared_output) = if kind == AggregateKind::Ordered {
            let bound = OrderedAgg::bind(
                schema.clone(),
                logical,
                OrderedAggPlan {
                    groups: plan.groups,
                    calls: plan.calls,
                    outputs: plan.outputs,
                },
                statement.settings().time_zone,
                NonZeroUsize::new(BATCH_MAX_SIZE).unwrap(),
            );
            let bound = match accept(kind, bound, id)? {
                Binding::Bound(bound) => bound,
                Binding::Native(reason) => return Ok(Binding::Native(reason)),
            };
            let declared_output = host_output_schema(bound.output_schema(), &output)?;
            if decide_first {
                // Build the input projection the aggregate accepted. One
                // task already runs it.
                let projection = Self::projection(
                    &inputs,
                    &outputs,
                    &memory,
                    tiforth_expression::OutputEffectOrder::OutputMajor,
                )?;
                pipes.push(Arc::new(projection));
            }
            (Output::Ordered, Bound::Ordered(bound), declared_output)
        } else {
            let calls = plan.calls.len();
            // TiKV returns no scalar row for empty input, including the
            // protobuf default Complete mode.
            let empty = if plan.calls.iter().all(|call| call.emits_subtotal()) {
                ScalarAggEmptyInput::SkipEmptyPartial
            } else {
                ScalarAggEmptyInput::SkipEmpty
            };
            let bound = ScalarAgg::bind_plan(
                schema.clone(),
                logical,
                ScalarAggPlan {
                    calls: plan.calls,
                    outputs: plan.outputs,
                },
                empty,
            )
            .map(|bound| bound.with_input_tasks(tasks));
            let bound = match accept(kind, bound, id)? {
                Binding::Bound(bound) => bound,
                Binding::Native(reason) => return Ok(Binding::Native(reason)),
            };
            let declared_output = host_output_schema(bound.output_schema(), &output)?;
            (Output::Scalar(calls), Bound::Scalar(bound), declared_output)
        };
        let input = Arc::new(Input::new(tasks, budget, false, memory.clone(), schema));
        Ok(Binding::Bound(Self {
            bound,
            pipes,
            links: Vec::new(),
            state: BlockingState {
                output,
                declared_output: Some(declared_output),
                aliases: None,
                first: InputProjection::new(inputs, None),
                arguments: None,
                input,
                result,
                config,
                quota,
            },
        }))
    }

    pub(crate) fn bind_aggregate(
        kind: AggregateKind,
        request: &Aggregation,
        native: &[FieldType],
        config: Arc<EvalConfig>,
        statement: &RequestStatement,
        quota: crate::tiforth_memory::OperatorMemory,
        tasks: NonZeroUsize,
        id: &str,
        budget: Budget,
    ) -> Result<Binding<Self>> {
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
        let (exprs, plan, output) =
            match descriptor(kind, id, request, native, statement.settings())? {
                Binding::Bound(descriptor) => descriptor,
                Binding::Native(reason) => return Ok(Binding::Native(reason)),
            };
        if kind != AggregateKind::Hash {
            return Self::bind_runs(
                kind, exprs, plan, output, native, config, statement, quota, tasks, id, budget,
            );
        }
        let bind =
            |part: &[Expr]| BoundInputs::bind(part, native, config.clone(), statement, id, false);
        let keys = match bind(&exprs.keys)? {
            Binding::Bound(inputs) => inputs,
            Binding::Native(reason) => return Ok(Binding::Native(reason)),
        };
        let arguments = if exprs.arguments.is_empty() {
            None
        } else {
            match bind(&exprs.arguments)? {
                Binding::Bound(inputs) => Some(inputs),
                Binding::Native(reason) => return Ok(Binding::Native(reason)),
            }
        };
        let memory = quota.host();
        // Keys, then arguments: the aggregate's input, named `input_{i}`.
        let outputs = Self::outputs(
            keys.bound
                .iter()
                .chain(arguments.iter().flat_map(|args| args.bound.iter())),
            0,
        );
        let (key_outputs, arg_outputs) = outputs.split_at(keys.bound.len());
        let build = || -> Result<_> {
            let key_projection = Self::projection(
                &keys,
                key_outputs,
                &memory,
                tiforth_expression::OutputEffectOrder::RowMajor,
            )?;
            let arg_projection = arguments
                .as_ref()
                .map(|args| {
                    Self::projection(
                        args,
                        arg_outputs,
                        &memory,
                        tiforth_expression::OutputEffectOrder::RowMajor,
                    )
                })
                .transpose()?;
            Ok((key_projection, arg_projection))
        };
        #[cfg(test)]
        let legacy = crate::tiforth_construction_test::legacy();
        #[cfg(not(test))]
        let legacy = false;
        // The order before bind once built the projections before the
        // aggregate decided; a declining aggregate discarded them.
        let mut built = None;
        if legacy {
            built = Some(build()?);
        }
        // The aggregate's decision reads one schema of its whole input,
        // made from the bound trees. The projections are built only once
        // it accepts.
        let schema = Arc::new(
            Projection::<HashAggTypes>::bound_output_schema(&outputs).map_err(diagnostic)?,
        );
        let expressions = outputs.iter().map(|(_, b)| b);
        let logical = input_fields(&schema, expressions.clone());
        let layouts = expressions.map(|b| b.physical_layout()).collect::<Vec<_>>();
        let logical = LogicalSchema::new(&logical)
            .and_then(|s| s.with_layouts(&layouts))
            .map_err(diagnostic)?;
        let mut shape = HashAggShape::resident(tasks);
        if config.paging_size.is_some() || config.max_keys_read.is_some() {
            shape.route = HashAggRoute::ResidentWithProgress;
        }
        let bound = HashAgg::bind_plan(
            schema.clone(),
            logical,
            plan,
            statement.settings().time_zone,
            NonZeroUsize::new(BATCH_MAX_SIZE).unwrap(),
        )
        .and_then(|bound| bound.with_shape(shape));
        let bound = match accept(kind, bound, id)? {
            Binding::Bound(bound) => bound,
            Binding::Native(reason) => return Ok(Binding::Native(reason)),
        };
        let (key_projection, arg_projection) = match built {
            Some(built) => built,
            None => build()?,
        };
        let declared_output = host_output_schema(bound.output_schema(), &output)?;
        let input = Arc::new(Input::new(tasks, budget, false, memory.clone(), schema));
        let (sink, progress) = if shape.route == HashAggRoute::ResidentWithProgress {
            let (sink, progress) = bound
                .sink_with_group_progress::<HashAggTypes>(memory, || Ok(()))
                .map_err(diagnostic)?;
            (sink, Some(progress))
        } else {
            (
                bound.sink::<HashAggTypes>(memory).map_err(diagnostic)?,
                None,
            )
        };
        Ok(Binding::Bound(Self {
            bound: Bound::Breaker(sink),
            pipes: Vec::new(),
            links: Vec::new(),
            state: BlockingState {
                output,
                declared_output: Some(declared_output),
                aliases: None,
                first: InputProjection::new(keys, Some(key_projection)),
                arguments: arguments.zip(arg_projection).map(|(args, projection)| {
                    Box::new(InputProjection::new(args, Some(projection)))
                }),
                input,
                result: Output::Groups(progress),
                config,
                quota,
            },
        }))
    }

    pub(crate) fn result_builder(&self) -> crate::tiforth_stream::linear::Builder {
        crate::tiforth_stream::linear::Builder::new(
            &self.state.output,
            self.state.config.clone(),
            self.state.quota.host(),
            NonZeroUsize::MIN,
        )
    }

    pub(crate) fn output(
        &mut self,
        fields: Vec<FieldType>,
        aliases: Option<Vec<usize>>,
        computed: bool,
    ) -> Result<()> {
        self.state.output = fields;
        if computed {
            // A computed projection owns its output contract. It can consume
            // physical NULLs even when the earlier declaration was NOT NULL.
            self.state.declared_output = None;
        } else if let Some(slots) = aliases {
            let schema = self.state.declared_output.as_ref().unwrap();
            self.state.declared_output =
                Some(Arc::new(schema.project(&slots).map_err(diagnostic)?));
            self.state.aliases = Some(slots);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn build<Src: BatchExecutor>(self, src: Src, id: &str) -> BlockingExec<Src> {
        self.build_result(src, id, None, None)
    }

    pub(crate) fn build_result<Src: BatchExecutor>(
        self,
        src: Src,
        _id: &str,
        mut result: Option<Box<ResultStages>>,
        prefix: Option<(Box<Builder>, usize, &Routes)>,
    ) -> BlockingExec<Src> {
        let Self {
            bound,
            mut pipes,
            state: plan,
            links,
        } = self;
        #[cfg(feature = "testexport")]
        let observer = crate::tiforth_projection_test::lookup(_id);
        #[cfg(feature = "testexport")]
        let plan = {
            let mut plan = plan;
            if let (Output::Groups(_), Some(trace)) = (&plan.result, &observer) {
                plan.first.trace = Some((trace.clone(), "keys"));
                if let Some(args) = &mut plan.arguments {
                    args.trace = Some((trace.clone(), "arguments"));
                }
            }
            plan
        };
        let mut plan = plan;
        let feed = prefix.map(|(mut src, root, routes)| {
            let read = fused::ReadInput::new(&mut plan, &mut src, None);
            pipes.insert(0, Arc::new(read));
            Box::new(src.into_feed(root, routes, &mut pipes))
        });
        let reader = plan.input.clone();
        let suffix = result.as_mut().map_or_else(Vec::new, |tail| {
            tail.pipes(
                #[cfg(feature = "testexport")]
                None,
            )
        });
        let (channels, reports): (Vec<_>, Vec<_>) = links.into_iter().unzip();
        let channels = std::iter::once(fused::Channel { bound, pipes }).chain(channels);
        let pull = product::serial(
            "TiKV blocking result",
            &plan.input.budget,
            fused::prepare(reader, channels, suffix),
        );
        BlockingExec {
            reports,
            src,
            plan,
            feed,
            result,
            pull: Some(pull),
            waiter: None,
            emitted: 0,
            has_input: false,
            arrow: None,
            #[cfg(any(test, feature = "testexport"))]
            boundary: Default::default(),
            direct: Default::default(),
            #[cfg(feature = "testexport")]
            observer,
        }
    }
}

impl BlockingState {
    fn project(
        &mut self,
        columns: &mut LazyBatchColumnVec,
        rows: &[usize],
        warnings: &mut EvalWarnings,
        mut direct: Option<&mut crate::tiforth_direct::DirectPage>,
        #[cfg(any(test, feature = "testexport"))]
        input_page: &mut crate::runner::routes::boundary::InputPage,
    ) -> Result<Option<Page>> {
        if rows.is_empty() {
            return Ok(None);
        }
        if let Output::Scalar(calls) = self.result {
            // Native SimpleAgg charges once per expression and row, before
            // touching the first argument, including on a decode failure.
            record_executor_work(
                ExecutorName::batch_simple_aggr,
                (rows.len() as u64).saturating_mul(calls as u64),
            );
        }
        let first = self.first.project(
            columns,
            rows,
            &self.input.memory,
            warnings,
            direct.as_deref_mut(),
            #[cfg(any(test, feature = "testexport"))]
            input_page,
        )?;
        match &mut self.result {
            Output::Scalar(_) | Output::Ordered => {}
            Output::Groups(_) => {
                // As in FastHashAgg, a key error incurs no grouped work.
                // Charge before even decoding a separate argument column.
                record_executor_work(ExecutorName::batch_fast_hash_aggr, rows.len() as u64);
                if let Some(args) = &mut self.arguments {
                    let rest = args.project(
                        columns,
                        rows,
                        &self.input.memory,
                        warnings,
                        direct,
                        #[cfg(any(test, feature = "testexport"))]
                        input_page,
                    )?;
                    let arrays = first
                        .columns()
                        .iter()
                        .chain(rest.columns())
                        .cloned()
                        .collect();
                    let page = tiforth_types::record_batch_with_source_validity(
                        &self.input.schema,
                        arrays,
                        first.num_rows(),
                    )
                    .map_err(diagnostic)?;
                    return Ok(Some(Arc::new(page)));
                }
            }
            Output::TopN {
                limit,
                rows: seen,
                work_per_row,
            } => {
                *seen = seen.saturating_add(rows.len()).min(*limit);
                record_executor_work(
                    ExecutorName::batch_top_n,
                    (rows.len() as u64).saturating_mul(*work_per_row),
                );
            }
        }
        Ok(Some(Arc::new(first)))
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

fn host_output_schema(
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

pub(crate) struct BlockingExec<Src: BatchExecutor> {
    feed: Option<Box<Feed>>,
    reports: Vec<fused::Report>,
    src: Src,
    plan: BlockingState,
    pull: Option<tiforth_pipeline::pull::BatchPull<HashAggError>>,
    pub(crate) result: Option<Box<ResultStages>>,
    waiter: Option<SharedResumer>,
    /// Progress of the scalar or ordered aggregate within this request.
    emitted: u64,
    has_input: bool,
    /// The pages of this batch when the operator is the DAG root; the
    /// runner encodes them (`take_arrow_output`).
    arrow: Option<ArrowOutput>,
    /// The scan columns this operator reads as Arrow (`tiforth_scan`).
    #[cfg(any(test, feature = "testexport"))]
    boundary: crate::runner::routes::boundary::Boundary,
    direct: crate::tiforth_direct::DirectColumns,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

impl<Src: BatchExecutor> BlockingExec<Src> {
    /// What each input slot of the keys and arguments needs from the scan
    /// (see `tiforth_direct`).
    pub(crate) fn direct_needs(&self) -> Vec<crate::tiforth_direct::Need> {
        if let Some(feed) = &self.feed {
            return feed.direct_needs();
        }
        let mut needs = self
            .plan
            .first
            .typed
            .columns
            .direct_needs(&self.plan.first.raw);
        if let Some(arguments) = &self.plan.arguments {
            needs.extend(arguments.typed.columns.direct_needs(&arguments.raw));
        }
        needs
    }

    #[cfg(any(test, feature = "testexport"))]
    pub(crate) fn with_boundary(
        mut self,
        boundary: crate::runner::routes::boundary::Boundary,
    ) -> Self {
        self.boundary = boundary;
        self
    }

    pub(crate) fn read_direct(mut self, direct: crate::tiforth_direct::DirectColumns) -> Self {
        self.direct = direct;
        self
    }

    async fn next(&mut self, rows: usize) -> Result<Step> {
        let pull = self
            .pull
            .as_mut()
            .ok_or_else(|| diagnostic("operator already stopped"))?;
        let mut step = poll_next(pull, &self.plan.input, rows).await?;
        if let Step::Output(Some(page)) = &mut step {
            if let Some(aliases) = &self.plan.aliases {
                *page = Arc::new(page.project(aliases).map_err(diagnostic)?);
            }
            if let Some(schema) = &self.plan.declared_output {
                tiforth_types::check_declared_at(schema, page, 0..page.num_rows())
                    .map_err(diagnostic)?;
            }
        }
        Ok(step)
    }

    // The runner stops on its own key/row budget even on Remain. Once
    // that budget can fire, return the complete result in a single batch.
    async fn finish_page(&mut self, expected: usize) -> Result<LazyBatchColumnVec> {
        let result = self.collect_page(expected).await;
        match (result, &mut self.arrow) {
            // The write-back would have failed on an earlier page before the
            // next one was pulled.
            (Err(error), Some(arrow)) => {
                let error = arrow.precede(error, &self.plan.output);
                arrow.clear();
                Err(error)
            }
            (result, _) => result,
        }
    }

    async fn collect_page(&mut self, expected: usize) -> Result<LazyBatchColumnVec> {
        let mut result = LazyBatchColumnVec::empty();
        let mut charge = OwnedAllocated::new(self.plan.quota.pool().clone());
        let mut count = 0usize;
        loop {
            let page = match self.next(BATCH_MAX_SIZE).await? {
                Step::Output(Some(page)) => page,
                Step::Output(None) => break,
                Step::Input(_) => return Err(diagnostic("input requested after EOF")),
            };
            #[cfg(test)]
            self.plan.input.budget.on_collected_page();
            count = count
                .checked_add(page.num_rows())
                .filter(|&n| n <= expected)
                .ok_or_else(|| diagnostic("row count exceeded at page handoff"))?;
            if let Some(arrow) = &mut self.arrow {
                // The pages stay admitted until the runner encodes them; no
                // TiKV column is built.
                arrow.push(page);
                continue;
            }
            // Pre-admit the row indices, validity and fixed-width columns;
            // Binary payloads are admitted as their pages become available.
            if result.columns_len() == 0 {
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
                self.plan
                    .quota
                    .admit_output(
                        &mut charge,
                        expected
                            .checked_mul(width)
                            .ok_or_else(|| diagnostic("output page too large"))?,
                    )
                    .map_err(|_| crate::tiforth_memory::quota_error())?;
            }
            for col in page.columns() {
                if let Some(bytes) = col.as_any().downcast_ref::<arrow_array::BinaryArray>() {
                    self.plan
                        .quota
                        .admit_output(
                            &mut charge,
                            bytes
                                .value_data()
                                .len()
                                .checked_mul(2)
                                .ok_or_else(|| diagnostic("output payload too large"))?,
                        )
                        .map_err(|_| crate::tiforth_memory::quota_error())?;
                }
            }
            let mut values = {
                #[cfg(any(test, feature = "testexport"))]
                let _export = self.boundary.export(1);
                crate::tiforth_projection::output_columns(&page, &self.plan.output)?
            };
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
        let consumed = self.scan_result().map_or(count, ResultStages::rows);
        if consumed > expected || (consumed != expected && !self.stopped_early()) {
            return Err(diagnostic("unexpected row count before page handoff"));
        }
        Ok(result)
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
        let previous = self.emitted;
        loop {
            let step = self.next(BATCH_MAX_SIZE).await;
            let typed = &self.plan.first.typed;
            typed.take_warnings(warnings);
            if let Some(err) = typed.take_error() {
                return Err(err);
            }
            if let Some(result) = self.scan_result() {
                self.emitted = previous + result.rows() as u64;
            }
            match step? {
                Step::Output(Some(page)) => {
                    if self.scan_result().is_none() {
                        self.emitted += page.num_rows() as u64;
                    }
                    if let Some(arrow) = &mut self.arrow {
                        arrow.push(page);
                    } else {
                        let mut next = {
                            #[cfg(any(test, feature = "testexport"))]
                            let _export = self.boundary.export(1);
                            crate::tiforth_projection::output_columns(&page, &self.plan.output)?
                        };
                        if result.columns_len() == 0 {
                            result = next;
                        } else {
                            append(&mut result, &mut next);
                        }
                    }
                }
                Step::Output(None) => {
                    if self.stopped_early() {
                        return Ok((result, BatchExecIsDrain::Drain));
                    }
                    if !closing.stop() {
                        return Err(diagnostic("aggregate finished before its source"));
                    }
                    // A row budget takes precedence even at natural EOF
                    // (util/aggr_executor.rs, handle_next_batch).
                    if self
                        .plan
                        .config
                        .paging_size
                        .is_some_and(|limit| self.emitted >= limit)
                    {
                        closing = BatchExecIsDrain::PagingDrain;
                    }
                    return Ok((result, closing));
                }
                Step::Input(waiter) => {
                    if let Some(feed) = self.feed.as_mut().filter(|f| f.in_flight()) {
                        self.has_input |= feed.finish(warnings)? != 0;
                        if feed.satisfied() {
                            closing = BatchExecIsDrain::Drain;
                        }
                        if closing.stop() {
                            self.plan.input.place(None, true);
                            waiter.resume();
                            continue;
                        }
                    }
                    if self.stopped_early() {
                        closing = BatchExecIsDrain::Drain;
                        self.plan.input.place(None, true);
                        waiter.resume();
                        continue;
                    }
                    if closing.stop() {
                        return Err(diagnostic("aggregate requested input after EOF"));
                    }
                    let config = &self.plan.config;
                    let groups = self.emitted + u64::from(self.has_input);
                    if config.paging_size.is_some_and(|limit| groups >= limit)
                        || config
                            .max_keys_read
                            .is_some_and(|limit| self.src.peek_scanned_rows_sum() as u64 >= limit)
                    {
                        closing = BatchExecIsDrain::PagingDrain;
                        self.plan.input.place(None, true);
                        waiter.resume();
                    } else {
                        self.waiter = Some(waiter);
                        return Ok((result, BatchExecIsDrain::Remain));
                    }
                }
            }
        }
    }

    fn stopped_early(&self) -> bool {
        self.reports.iter().any(fused::Report::satisfied) || self.satisfied()
    }

    fn satisfied(&self) -> bool {
        self.result.as_deref().is_some_and(ResultStages::satisfied)
    }

    // Resume the input channel and consume the page before asking TiKV
    // for a new one. The final host page is closed at the source park so
    // even a final LIMIT can supply fewer rows than the scan returned.
    async fn supply_stream(
        &mut self,
        waiter: SharedResumer,
        warnings: &mut EvalWarnings,
    ) -> Result<(LazyBatchColumnVec, BatchExecIsDrain)> {
        let feed = self.feed.as_mut().unwrap();
        let demand = feed.demand(BATCH_MAX_SIZE);
        let mut child = if demand == 0 {
            BatchExecuteResult {
                physical_columns: LazyBatchColumnVec::empty(),
                logical_rows: Vec::new(),
                warnings: EvalWarnings::default(),
                is_drained: Ok(BatchExecIsDrain::Drain),
            }
        } else {
            self.src.next_batch(demand).await
        };
        warnings.merge(&mut child.warnings);
        let mut drained = std::mem::replace(&mut child.is_drained, Ok(BatchExecIsDrain::Remain))?;
        child.is_drained = Ok(drained);
        let direct = self.direct.take(child.physical_columns.rows_len())?;
        let input = feed.place(
            child,
            direct,
            #[cfg(any(test, feature = "testexport"))]
            &self.boundary,
        )?;
        self.plan.input.place_batch(input, false);
        waiter.resume();
        let runs = matches!(self.plan.result, Output::Ordered | Output::Scalar(_));
        if runs {
            return self.advance_runs(drained, warnings).await;
        }
        let step = self.next(BATCH_MAX_SIZE).await;
        let feed = self.feed.as_mut().unwrap();
        let count = feed.finish(warnings)?;
        self.plan.first.typed.take_warnings(warnings);
        if let Some(err) = self.plan.first.typed.take_error() {
            return Err(err);
        }
        if let Some(args) = &self.plan.arguments {
            args.typed.take_warnings(warnings);
            if let Some(err) = args.typed.take_error() {
                return Err(err);
            }
        }
        if feed.satisfied() {
            drained = BatchExecIsDrain::Drain;
        }
        let Step::Input(next) = step? else {
            return Err(diagnostic("breaker output before input close"));
        };
        if let Output::TopN { rows, limit, .. } = &mut self.plan.result {
            *rows = rows.saturating_add(count).min(*limit);
        }
        if matches!(self.plan.result, Output::Groups(Some(_))) {
            return self.page_groups(next, drained).await;
        }
        if !drained.stop() {
            self.waiter = Some(next);
            return Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Remain));
        }
        self.plan.input.place(None, true);
        next.resume();
        if let Output::TopN { rows, .. } = self.plan.result {
            return Ok((self.finish_page(rows).await?, BatchExecIsDrain::Drain));
        }
        Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Remain))
    }

    async fn step(
        &mut self,
        warnings: &mut EvalWarnings,
    ) -> Result<(LazyBatchColumnVec, BatchExecIsDrain)> {
        if self.satisfied()
            || self.no_demand()
            || matches!(self.plan.result, Output::TopN { limit: 0, .. })
        {
            return Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Drain));
        }
        let step = match self.waiter.take() {
            Some(waiter) => Step::Input(waiter),
            None => self.next(BATCH_MAX_SIZE).await?,
        };
        let waiter = match step {
            Step::Input(waiter) => waiter,
            Step::Output(Some(page)) => {
                let columns = match &mut self.arrow {
                    Some(arrow) => {
                        arrow.push(page);
                        LazyBatchColumnVec::empty()
                    }
                    None => {
                        #[cfg(any(test, feature = "testexport"))]
                        let _export = self.boundary.export(1);
                        crate::tiforth_projection::output_columns(&page, &self.plan.output)?
                    }
                };
                return Ok((columns, BatchExecIsDrain::Remain));
            }
            Step::Output(None) => {
                return Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Drain));
            }
        };
        if self.feed.is_some() {
            return self.supply_stream(waiter, warnings).await;
        }
        let mut child = self.src.next_batch(BATCH_MAX_SIZE).await;
        warnings.merge(&mut child.warnings);
        let direct = self.direct.take(child.physical_columns.rows_len());
        let drained = child.is_drained?;
        let mut direct = direct?;
        let page = self.plan.project(
            &mut child.physical_columns,
            &child.logical_rows,
            warnings,
            direct.as_mut(),
            #[cfg(any(test, feature = "testexport"))]
            &mut self.boundary.input(),
        )?;
        let budget = matches!(self.plan.result, Output::Groups(Some(_)));
        self.plan.input.place(page, !budget && drained.stop());
        waiter.resume();
        match self.plan.result {
            Output::Ordered | Output::Scalar(_) => {
                self.has_input |= !child.logical_rows.is_empty();
                return self.advance_runs(drained, warnings).await;
            }
            Output::TopN { rows, .. } if drained.stop() => {
                return Ok((self.finish_page(rows).await?, BatchExecIsDrain::Drain));
            }
            Output::Groups(Some(_)) => {}
            _ => return Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Remain)),
        }
        // In a single-task pipeline, the next source park acknowledges
        // consumption by the sink, even for an empty selection. Never pull
        // a speculative batch to find out if this page is complete.
        let Step::Input(next) = self.next(BATCH_MAX_SIZE).await? else {
            return Err(diagnostic("aggregate output before page close"));
        };
        self.page_groups(next, drained).await
    }

    async fn page_groups(
        &mut self,
        next: SharedResumer,
        drained: BatchExecIsDrain,
    ) -> Result<(LazyBatchColumnVec, BatchExecIsDrain)> {
        let Output::Groups(Some(progress)) = &self.plan.result else {
            return Err(diagnostic("missing aggregate progress"));
        };
        let groups = progress.group_count();
        let config = &self.plan.config;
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
            self.waiter = Some(next);
            return Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Remain));
        };
        self.plan.input.place(None, true);
        next.resume();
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
        &self.plan.output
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
        let mut warnings = self.plan.config.empty_warnings();
        for report in &mut self.reports {
            report.begin();
        }
        let start = self.result.as_mut().map(|result| result.begin());
        let (columns, mut status) = match self.step(&mut warnings).await {
            Ok((columns, drained)) => (columns, Ok(drained)),
            Err(error) => (LazyBatchColumnVec::empty(), Err(error)),
        };
        if let Some(feed) = self.feed.as_mut().filter(|f| f.in_flight()) {
            if let Err(error) = feed.finish(&mut warnings) {
                status = Err(error);
            }
        }
        for report in &mut self.reports {
            report.finish(&mut warnings, &mut status);
        }
        if let (Some(result), Some(start)) = (&mut self.result, start) {
            result.finish(start, &mut warnings, &mut status);
        }
        let rows = match &mut self.arrow {
            Some(arrow) if status.is_err() => {
                arrow.clear();
                0
            }
            Some(arrow) => arrow.rows(),
            None => columns.rows_len(),
        };
        if !matches!(status, Ok(BatchExecIsDrain::Remain)) {
            // A failed input projection can leave a populated sink parked.
            // Refund it now, even if the runner retains the executor.
            self.waiter = None;
            self.pull = None;
            self.plan.input.place(None, true);
        }
        #[cfg(feature = "testexport")]
        if let Some(observer) = &self.observer {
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
        if let Some(feed) = &mut self.feed {
            feed.collect(dest);
        }
        for report in &mut self.reports {
            report.collect(dest);
        }
        if let Some(result) = &mut self.result {
            result.collect(dest);
        }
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

/// TK-4: TopN and a scalar aggregate take their input schema from the
/// projection they build (`Projection::output_schema`). Before bind once they
/// rebuilt it with `Projection::bound_output_schema(&outputs)`. Both
/// schemas must be equal. `Schema`'s `==` compares the schema metadata and,
/// for every field, its name, data type, nullability and metadata.
#[test]
fn read_back_input_schemas_equal_the_bound_output_schema() {
    use tipb::ScalarFuncSig;
    use tipb_helper::ExprDefBuilder;

    let nullable = FieldType::from(FieldTypeTp::LongLong);
    let mut not_null = nullable.clone();
    not_null.set_flag(FieldTypeFlag::NOT_NULL.bits());
    let native = [nullable, not_null];
    // A column reference as `bind_top_n` makes one for its payload.
    let column = |slot: usize| {
        let mut expr = ExprDefBuilder::column_ref(slot, FieldTypeTp::LongLong).build();
        expr.set_field_type(native[slot].clone());
        expr
    };
    // A computed input next to the plain column reads.
    let sum = ExprDefBuilder::scalar_func(ScalarFuncSig::PlusInt, FieldTypeTp::LongLong)
        .push_child(column(0))
        .push_child(column(1))
        .build();
    let config = Arc::new(EvalConfig::default());
    let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
    let statement = RequestStatement::new(settings);
    let quota = Arc::new(MemoryQuota::new(32 << 20));
    let bound_output_schema = |exprs: &[Expr], id: &str| {
        let inputs = BoundInputs::bind(exprs, &native, config.clone(), &statement, id, false)
            .unwrap()
            .into_option()
            .expect("the inputs must bind");
        Projection::<HashAggTypes>::bound_output_schema(&BlockingPlan::outputs(
            inputs.bound.iter(),
            0,
        ))
        .unwrap()
    };

    // TopN over [col0, col1] ORDER BY col0 + col1: the payload columns, then
    // the key.
    let mut by = tipb::ByItem::default();
    by.set_expr(sum.clone());
    let mut top = tipb::TopN::default();
    top.set_limit(4);
    top.mut_order_by().push(by);
    let plan = BlockingPlan::bind_top_n(
        &top,
        &native,
        config.clone(),
        &statement,
        quota.clone().into(),
        NonZeroUsize::MIN,
        "read-back-top-n",
        Budget::default(),
    )
    .unwrap()
    .into_option()
    .expect("TopN must bind");
    assert_eq!(
        *plan.state.input.schema,
        bound_output_schema(&[column(0), column(1), sum.clone()], "read-back-top-n")
    );

    // A scalar aggregate COUNT(col0), MAX(col0 + col1): its inputs are the
    // two arguments.
    let mut count = ExprDefBuilder::aggr_func(ExprType::Count, FieldTypeTp::LongLong)
        .push_child(column(0))
        .build();
    count.set_agg_func_mode(AggFunctionMode::Partial1Mode);
    let mut max = ExprDefBuilder::aggr_func(ExprType::Max, FieldTypeTp::LongLong)
        .push_child(sum.clone())
        .build();
    max.set_agg_func_mode(AggFunctionMode::Partial1Mode);
    let mut request = Aggregation::default();
    request.mut_agg_func().push(count);
    request.mut_agg_func().push(max);
    let plan = BlockingPlan::bind_aggregate(
        AggregateKind::Scalar,
        &request,
        &native,
        config.clone(),
        &statement,
        quota.clone().into(),
        NonZeroUsize::MIN,
        "read-back-scalar-agg",
        Budget::default(),
    )
    .unwrap()
    .into_option()
    .expect("the scalar aggregate must bind");
    assert_eq!(
        *plan.state.input.schema,
        bound_output_schema(&[column(0), sum], "read-back-scalar-agg")
    );
}

/// HashAgg decides before its input projections are built: a HashAgg that
/// refuses its shape (group progress over two input tasks) builds neither.
/// The order before bind once built both and discarded them.
#[test]
fn a_refused_hash_aggregate_builds_no_input_projection() {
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
    let bind = || {
        BlockingPlan::bind_aggregate(
            AggregateKind::Hash,
            &request,
            &fields,
            config.clone(),
            &RequestStatement::new(settings.clone()),
            quota.clone().into(),
            NonZeroUsize::new(2).unwrap(),
            "refused-hash-agg",
            Budget::default(),
        )
        .unwrap()
    };
    crate::tiforth_construction_test::take();
    assert!(matches!(bind(), Binding::Native(_)));
    assert_eq!(
        crate::tiforth_construction_test::take().input_projections,
        0
    );
    assert!(matches!(
        crate::tiforth_construction_test::with_legacy(bind),
        Binding::Native(_)
    ));
    assert_eq!(
        crate::tiforth_construction_test::take().input_projections,
        2
    );
    assert_eq!(quota.in_use(), 0);
}

#[test]
fn top_n_collection_yields_between_output_pages_without_losing_rows() {
    use std::{future::Future, task::Context};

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
    // TK-4: the TopN input is the schema its projection reports, not a copy.
    assert!(Arc::ptr_eq(
        &plan.state.input.schema,
        plan.state
            .first
            .projection
            .as_ref()
            .unwrap()
            .output_schema()
    ));
    let mut exec = plan.build(src, "yielding-top-n");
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
