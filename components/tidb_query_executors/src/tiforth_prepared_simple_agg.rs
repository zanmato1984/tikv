// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Bind native subtotal producers. TiDB owns the final AVG over count and sum.

use api_version::KvFormat;
use kvproto::coprocessor::KeyRange;
use tidb_query_datatype::codec::table::encode_index_seek_key;
use tiforth_functions::aggregate::{
    DECIMAL_SUM_LAYOUT, DecimalAggregate, DecimalAggregateInput, DecimalAggregateOutput,
};
use tiforth_operator::{
    ordered_agg::{OrderedAgg, OrderedAggPlan},
    scalar_agg::{ScalarAgg, ScalarAggEmptyInput, ScalarAggPlan},
};
use tiforth_types::PhysicalLayout;
use tipb::{ExecType, Executor};

use super::*;

pub(crate) struct PreparedSimpleAggPlan(PreparedOutput);

// Also the SUM output declaration: InputColumn keeps a DECIMAL UNSIGNED one.
fn decimal_type(field: &FieldType) -> Option<SqlType> {
    if field.as_accessor().tp() != FieldTypeTp::NewDecimal {
        return None;
    }
    crate::tiforth_field::sql_type(field, FieldPurpose::InputColumn).ok()
}

// IndexScan requires the output columns to follow the index encoding order,
// followed by handle and partition metadata. For a native signed BIGINT
// prefix, the one-range forward scan yields contiguous groups (including NULL).
// Selection preserves that proof. Other plans stay on the native executor.
pub(crate) fn ordered_index_prefix<F: KvFormat>(scan: &Executor, ranges: &[KeyRange]) -> bool {
    if scan.get_tp() != ExecType::TypeIndexScan {
        return false;
    }
    let scan = scan.get_idx_scan();
    let Some(first) = scan.get_columns().first() else {
        return false;
    };
    if scan.get_desc()
        || !scan.get_primary_column_ids().is_empty()
        || first.get_column_id() <= 0
        || first.get_pk_handle()
        || first.as_accessor().tp() != FieldTypeTp::LongLong
        || first.as_accessor().is_unsigned()
    {
        return false;
    }

    let [range] = ranges else {
        return false;
    };
    let (Ok((start_space, start)), Ok((end_space, end))) = (
        F::parse_keyspace(range.get_start()),
        F::parse_keyspace(range.get_end()),
    ) else {
        return false;
    };
    let prefix = encode_index_seek_key(scan.get_table_id(), scan.get_index_id(), &[]);
    let mut after = prefix.clone();
    while let Some(255) = after.last() {
        after.pop();
    }
    let Some(tail) = after.last_mut() else {
        return false;
    };
    *tail += 1;
    start_space == end_space && start.starts_with(&prefix) && start < end && end <= &after[..]
}

impl PreparedSimpleAggPlan {
    pub(crate) fn bind(
        request: &Aggregation,
        input: &[FieldType],
        config: Arc<EvalConfig>,
        settings: &tiforth_functions::statement::StatementSettings,
        ordered: bool,
        tasks: NonZeroUsize,
    ) -> Option<Self> {
        if request.get_streamed()
            || request.has_child()
            || !request.get_rpn_group_by().is_empty()
            || !request.get_rpn_agg_func().is_empty()
            || config.paging_size.is_some()
            || (request.get_agg_func().is_empty() && request.get_group_by().is_empty())
        {
            return None;
        }
        let div_precision_increment = settings.div_precision_increment;
        let mut ctx = EvalContext::new(config);
        let mut projection = Vec::new();
        let mut input_types = Vec::new();
        let mut schema = Vec::new();
        let mut calls = Vec::new();
        let mut outputs = Vec::new();
        let key = match request.get_group_by() {
            [] if !ordered => None,
            [key] if ordered && super::super::column_offset(key) == Some(0) => {
                let key =
                    RpnExpressionBuilder::build_from_expr_tree(key.clone(), &mut ctx, input.len())
                        .ok()?;
                let field = key.ret_field_type(input).clone();
                input_types.push(input_type(&field)?);
                projection.push(key);
                Some(field)
            }
            _ => return None,
        };
        // The ordered key is input column 0.
        let groups: &[usize] = if key.is_some() { &[0] } else { &[] };

        for definition in request.get_agg_func() {
            let [arg] = definition.get_children() else {
                return None;
            };
            let function = definition.get_tp();
            // Older coprocessor requests omit the phase on COUNT. Both
            // Complete and Partial1 count non-NULL values into a single
            // unsigned word. Never interpret a partial count as a raw row.
            let raw_count = function == ExprType::Count
                && (!definition.has_agg_func_mode()
                    || definition.get_agg_func_mode() == AggFunctionMode::CompleteMode);
            let partial = definition.has_agg_func_mode()
                && definition.get_agg_func_mode() == AggFunctionMode::Partial1Mode;
            if !matches!(function, ExprType::Count | ExprType::Sum | ExprType::Avg)
                || !(raw_count || partial)
                || definition.get_has_distinct()
                || !definition.get_order_by().is_empty()
                || !(arg.get_tp() == ExprType::ColumnRef
                    || function == ExprType::Count && arg.get_tp() == ExprType::Int64)
            {
                return None;
            }
            let mut fields = Vec::new();
            let mut expressions = Vec::new();
            AllAggrDefinitionParser.check_supported(definition).ok()?;
            AllAggrDefinitionParser
                .parse(
                    definition.clone(),
                    &mut ctx,
                    input,
                    &mut fields,
                    &mut expressions,
                )
                .ok()?;
            let [expression] = <[RpnExpression; 1]>::try_from(expressions).ok()?;
            let argument = projection.len();
            let arg_type = expression.ret_field_type(input);
            let argument_type = input_type(arg_type).or_else(|| decimal_type(arg_type))?;
            let call = calls.len();
            let agg = match (function, fields.as_slice()) {
                (ExprType::Count, [count]) if native_count(count) => {
                    super::bind_descriptor(definition, argument, groups, div_precision_increment)?
                }
                // The shared binding also takes AVG's Partial1 sum subtotal
                // (`bind_aggregate`); this adapter still builds that subtotal
                // itself and emits the count beside it.
                (ExprType::Avg, [count, sum]) if native_count(count) => {
                    outputs.push(HashAggOutput {
                        name: format!("avg_count_{call}"),
                        column: HashAggColumn::PartialCount(call),
                    });
                    average(argument, argument_type, sum)?
                }
                (ExprType::Sum, [sum]) if sum_carrier(argument_type, sum) => {
                    super::bind_descriptor(definition, argument, groups, div_precision_increment)?
                }
                _ => return None,
            };
            input_types.push(argument_type);
            projection.push(expression);
            calls.push(agg);
            outputs.push(HashAggOutput {
                name: format!("aggregate_{call}"),
                column: HashAggColumn::Aggregate(call),
            });
            schema.extend(fields);
        }

        if let Some(field) = key {
            schema.push(field);
            outputs.push(HashAggOutput {
                name: "key".into(),
                column: HashAggColumn::Group(0),
            });
        }

        let names = (0..projection.len())
            .map(|i| format!("input_{i}"))
            .collect::<Vec<_>>();
        let fields = projection
            .iter()
            .zip(&names)
            .zip(input_types)
            .enumerate()
            .map(|(i, ((expr, name), sql_type))| LogicalField {
                id: i as u64,
                name,
                sql_type,
                nullable: !expr
                    .ret_field_type(input)
                    .as_accessor()
                    .flag()
                    .contains(FieldTypeFlag::NOT_NULL),
            })
            .collect::<Vec<_>>();
        let layouts = fields
            .iter()
            .map(|field| match field.sql_type.kind {
                SqlKind::Decimal { .. } => DECIMAL_SUM_LAYOUT,
                _ => PhysicalLayout::Default,
            })
            .collect::<Vec<_>>();
        let logical = LogicalSchema::new(&fields)
            .ok()?
            .with_layouts(&layouts)
            .ok()?;
        let arrow = Arc::new(Schema::new(
            (0..fields.len())
                .map(|i| logical.arrow_field(i))
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()?,
        ));
        let aggregate = if ordered {
            PreparedAggregate::Ordered(
                OrderedAgg::bind(
                    arrow.clone(),
                    logical,
                    OrderedAggPlan {
                        groups: vec![0],
                        calls,
                        outputs,
                    },
                    settings.time_zone,
                    NonZeroUsize::new(PAGE_ROWS).unwrap(),
                )
                .ok()?,
            )
        } else {
            let call_count = calls.len();
            // TiKV omits the empty group even for a COUNT with the
            // protobuf default Complete mode. Keep the subtotal check
            // for plans consisting entirely of partial calls.
            let empty = if calls.iter().any(|call| {
                matches!(
                    call,
                    AggregateCall::Count {
                        mode: CountMode::Complete,
                        ..
                    }
                )
            }) {
                ScalarAggEmptyInput::SkipEmpty
            } else {
                ScalarAggEmptyInput::SkipEmptyPartial
            };
            PreparedAggregate::Scalar(
                ScalarAgg::bind_with_empty_input(
                    arrow.clone(),
                    logical,
                    ScalarAggPlan { calls, outputs },
                    tasks,
                    empty,
                )
                .ok()?,
                call_count,
            )
        };
        // An ordered aggregate's groups follow the index order of one input.
        let tasks = if ordered { NonZeroUsize::MIN } else { tasks };
        Some(Self(PreparedOutput {
            schema,
            input: arrow,
            projection,
            aggregate,
            tasks,
        }))
    }

    pub(crate) fn build<Src: BatchExecutor>(
        self,
        config: Arc<EvalConfig>,
        src: Src,
        quota: impl Into<crate::tiforth_memory::OperatorMemory>,
        id: &str,
        budget: Budget,
    ) -> PreparedAggregateExec<Src> {
        self.0.build(config, src, quota, id, budget)
    }
}

fn native_count(field: &FieldType) -> bool {
    field.as_accessor().tp() == FieldTypeTp::LongLong && field.as_accessor().is_unsigned()
}

/// The native subtotal carriers: a nullable DOUBLE sum of a DOUBLE argument
/// or a nullable DECIMAL sum of a DECIMAL argument.
fn sum_carrier(input: SqlType, sum: &FieldType) -> bool {
    let field = sum.as_accessor();
    !field.flag().contains(FieldTypeFlag::NOT_NULL)
        && matches!(
            (input.kind, field.tp()),
            (SqlKind::Float64, FieldTypeTp::Double)
                | (SqlKind::Decimal { .. }, FieldTypeTp::NewDecimal)
        )
}

/// AVG's Partial1 subtotal: the sum beside the count output.
fn average(argument: usize, input: SqlType, sum: &FieldType) -> Option<AggregateCall> {
    if !sum_carrier(input, sum) {
        return None;
    }
    match input.kind {
        SqlKind::Float64 => Some(AggregateCall::Real(RealAggregate {
            input: RealAggregateInput::Values(argument),
            output: RealAggregateOutput::Partial,
            declaration: input,
        })),
        SqlKind::Decimal { .. } => Some(AggregateCall::Decimal(DecimalAggregate {
            input: DecimalAggregateInput::Values(argument),
            output: DecimalAggregateOutput::Partial,
            declaration: decimal_type(sum)?,
        })),
        _ => None,
    }
}

#[cfg(test)]
#[path = "tiforth_prepared_simple_agg_direct.rs"]
mod direct;
