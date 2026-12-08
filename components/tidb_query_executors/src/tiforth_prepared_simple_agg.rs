// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Bind native subtotal producers. TiDB owns the final AVG over count and sum.

use api_version::KvFormat;
use kvproto::coprocessor::KeyRange;
use tidb_query_datatype::codec::table::encode_index_seek_key;
use tiforth_functions::{
    CivilTimeZone,
    aggregate::{
        DECIMAL_SUM_LAYOUT, DecimalAggregate, DecimalAggregateInput, DecimalAggregateOutput,
    },
};
use tiforth_operator::{
    ordered_agg::{OrderedAgg, OrderedAggPlan},
    scalar_agg::{ScalarAgg, ScalarAggEmptyInput, ScalarAggPlan},
};
use tiforth_types::PhysicalLayout;
use tipb::{ExecType, Executor};

use super::*;

pub(crate) struct PreparedSimpleAggPlan(PreparedOutput);

fn decimal_type(field: &FieldType) -> Option<SqlType> {
    let field = field.as_accessor();
    if field.tp() != FieldTypeTp::NewDecimal {
        return None;
    }
    let precision = u8::try_from(field.flen()).ok()?;
    let scale = u8::try_from(field.decimal()).ok()?;
    SqlType::new(SqlKind::Decimal { precision, scale }).ok()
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
        ordered: bool,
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

        for definition in request.get_agg_func() {
            let [arg] = definition.get_children() else {
                return None;
            };
            let function = definition.get_tp();
            if !matches!(function, ExprType::Count | ExprType::Sum | ExprType::Avg)
                || !definition.has_agg_func_mode()
                || definition.get_agg_func_mode() != AggFunctionMode::Partial1Mode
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
            let argument_type = input_type(arg_type)
                .or_else(|| decimal_type(arg_type))
                .or_else(|| {
                    // Native SUM and AVG rewrite integer input to DECIMAL. The
                    // synthetic CAST field has no declared precision or scale.
                    let slot = super::super::column_offset(arg)?;
                    let field = input.get(slot)?.as_accessor();
                    if arg_type.as_accessor().tp() != FieldTypeTp::NewDecimal
                        || field.tp() != FieldTypeTp::LongLong
                        || field.is_unsigned()
                    {
                        return None;
                    }
                    SqlType::new(SqlKind::Decimal {
                        precision: 19,
                        scale: 0,
                    })
                    .ok()
                })?;
            let call = calls.len();
            let agg = match (function, fields.as_slice()) {
                (ExprType::Count, [count]) if native_count(count) => AggregateCall::Count {
                    mode: CountMode::Partial1,
                    argument: CountArgument::Column(argument),
                },
                (ExprType::Avg, [count, sum]) if native_count(count) => {
                    outputs.push(HashAggOutput {
                        name: format!("avg_count_{call}"),
                        column: HashAggColumn::PartialCount(call),
                    });
                    numeric(argument, argument_type, sum, true)?
                }
                (ExprType::Sum, [sum]) => numeric(argument, argument_type, sum, false)?,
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
        let logical = LogicalSchema::new(&fields, [0; 32])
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
                    CivilTimeZone::UTC,
                    NonZeroUsize::new(PAGE_ROWS).unwrap(),
                )
                .ok()?,
            )
        } else {
            let call_count = calls.len();
            PreparedAggregate::Scalar(
                ScalarAgg::bind_with_empty_input(
                    arrow.clone(),
                    logical,
                    ScalarAggPlan { calls, outputs },
                    NonZeroUsize::MIN,
                    ScalarAggEmptyInput::SkipEmptyPartial,
                )
                .ok()?,
                call_count,
            )
        };
        Some(Self(PreparedOutput {
            schema,
            input: arrow,
            projection,
            aggregate,
        }))
    }

    pub(crate) fn build<Src: BatchExecutor>(
        self,
        config: Arc<EvalConfig>,
        src: Src,
        quota: Arc<MemoryQuota>,
        id: &str,
    ) -> PreparedAggregateExec<Src> {
        self.0.build(config, src, quota, id)
    }
}

fn native_count(field: &FieldType) -> bool {
    field.as_accessor().tp() == FieldTypeTp::LongLong && field.as_accessor().is_unsigned()
}

fn numeric(
    argument: usize,
    input: SqlType,
    sum: &FieldType,
    average: bool,
) -> Option<AggregateCall> {
    let field = sum.as_accessor();
    if field.flag().contains(FieldTypeFlag::NOT_NULL) {
        return None;
    }
    match (input.kind, field.tp()) {
        (SqlKind::Float64, FieldTypeTp::Double) => Some(AggregateCall::Real(RealAggregate {
            input: RealAggregateInput::Values(argument),
            output: if average {
                RealAggregateOutput::Partial
            } else {
                RealAggregateOutput::Sum
            },
            declaration: input,
        })),
        (SqlKind::Decimal { .. }, FieldTypeTp::NewDecimal) => {
            Some(AggregateCall::Decimal(DecimalAggregate {
                input: DecimalAggregateInput::Values(argument),
                output: if average {
                    DecimalAggregateOutput::Partial
                } else {
                    DecimalAggregateOutput::Sum
                },
                declaration: decimal_type(sum)?,
            }))
        }
        _ => None,
    }
}

#[cfg(test)]
#[path = "tiforth_prepared_simple_agg_direct.rs"]
mod direct;
