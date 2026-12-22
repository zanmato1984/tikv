// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use arrow_schema::Field;
use tidb_query_common::Result;
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeFlag, FieldTypeTp, builder::FieldTypeBuilder,
};
use tiforth_functions::aggregate::{AggregateCall, CountArgument};
use tiforth_host_binding::{
    AggregateArgument, AggregateBinding, ExprTypeId, WireAggregate, bind_aggregate,
};
use tiforth_operator::UnsupportedOperator;
use tiforth_types::{SqlKind, SqlType};
use tipb::{AggFunctionMode, Aggregation, Expr, ExprType, FieldType};

use super::{CountPlan, column_offset};
use crate::{
    tiforth_field::wire,
    tiforth_resolved::{aggregate_mode, attempt, operator_error},
};

impl CountPlan {
    /// This optimization reads one integer word and computes one distinct
    /// subtotal. Keep other expressions and phases on the full TiForth path.
    pub(crate) fn one_word(agg: &Aggregation, native: &[FieldType]) -> bool {
        let [expr] = agg.get_group_by() else {
            return false;
        };
        let Some(key) = column_offset(expr) else {
            return false;
        };
        let Some(field) = native.get(key) else {
            return false;
        };
        if !matches!(
            crate::tiforth_projection::resolved::field_type(field).map(|ty| ty.kind),
            Ok(SqlKind::Signed { .. } | SqlKind::Year { .. })
        ) {
            return false;
        }
        let mut prior = None;
        for call in agg.get_agg_func() {
            let mode = call.get_agg_func_mode();
            if !matches!(
                mode,
                AggFunctionMode::CompleteMode | AggFunctionMode::Partial1Mode
            ) || call.get_has_distinct()
                || !call.get_order_by().is_empty()
            {
                return false;
            }
            let arg = match (call.get_tp(), call.get_children()) {
                (ExprType::First, [arg]) if column_offset(arg) == Some(key) => continue,
                (ExprType::Count, []) => AggregateArgument::Constant { null: false },
                (ExprType::Count, [arg]) => aggregate_argument(arg),
                _ => return false,
            };
            let arg = match arg {
                AggregateArgument::Other => return false,
                AggregateArgument::Column(slot)
                    if native.get(slot).is_some_and(|f| {
                        f.as_accessor().flag().contains(FieldTypeFlag::NOT_NULL)
                    }) =>
                {
                    AggregateArgument::Constant { null: false }
                }
                AggregateArgument::Column(slot) if slot != key => return false,
                other => other,
            };
            if prior
                .replace((arg, mode))
                .is_some_and(|old| old != (arg, mode))
            {
                return false;
            }
        }
        prior.is_some()
    }
}

/// An aggregate argument this input carrier reads: a column, a NULL
/// literal or an integer literal. Anything else is not representable.
fn aggregate_argument(arg: &Expr) -> AggregateArgument {
    match arg.get_tp() {
        ExprType::Null if arg.get_children().is_empty() => {
            AggregateArgument::Constant { null: true }
        }
        ExprType::Int64 | ExprType::Uint64
            if arg.get_val().len() == 8 && arg.get_children().is_empty() =>
        {
            AggregateArgument::Constant { null: false }
        }
        _ => column_offset(arg).map_or(AggregateArgument::Other, AggregateArgument::Column),
    }
}

/// The carrier holds only the key: COUNT(key) reads it at column 0, and a
/// COUNT of another NOT NULL column counts rows.
fn count_argument(argument: CountArgument, key: usize, fields: &[Field]) -> Option<CountArgument> {
    match argument {
        CountArgument::Column(slot) if slot == key => Some(CountArgument::Column(0)),
        // The original bound field proves a non-NULL contribution.
        CountArgument::Column(slot) => {
            (!fields.get(slot)?.is_nullable()).then_some(CountArgument::Rows)
        }
        other => Some(other),
    }
}

pub(super) fn bind(
    agg: &Aggregation,
    native: &[FieldType],
    id: &str,
    settings: &tiforth_functions::statement::StatementSettings,
    field_type: impl Fn(&FieldType) -> Option<(SqlType, bool)>,
) -> Result<Option<CountPlan>> {
    if agg.get_streamed()
        || agg.has_child()
        || !agg.get_rpn_group_by().is_empty()
        || !agg.get_rpn_agg_func().is_empty()
    {
        return Ok(None);
    }
    // This adapter selects the COUNT-specific native carrier. DECIMAL
    // partial aggregation keeps the native SUM/AVG output field ordering.
    if agg.get_agg_func().iter().any(|expr| {
        matches!(expr.get_tp(), ExprType::Sum | ExprType::Avg)
            && expr.get_field_type().as_accessor().tp() == FieldTypeTp::NewDecimal
    }) {
        return Ok(None);
    }
    let Some(groups) = agg
        .get_group_by()
        .iter()
        .map(column_offset)
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let Some((types, fields)): Option<(Vec<_>, Vec<_>)> = native
        .iter()
        .enumerate()
        .map(|(slot, f)| {
            let (ty, nullable) = field_type(f)?;
            let arrow = ty.arrow_data_type().ok()?;
            Some((ty, Field::new(format!("col_{slot}"), arrow, nullable)))
        })
        .collect::<Option<Vec<_>>>()
        .map(|columns| columns.into_iter().unzip())
    else {
        return Ok(None);
    };
    attempt(id);
    #[cfg(feature = "testexport")]
    if let Some(witness) = crate::tiforth_projection_test::lookup(id) {
        witness.lock().unwrap().count_bind_attempts += 1;
    }
    let reject = |reason| operator_error(id, UnsupportedOperator::new("hash_agg", reason));
    let [key] = groups.as_slice() else {
        return Err(reject("this native adapter requires a single group slot"));
    };
    let key = *key;
    let key_field = fields
        .get(key)
        .ok_or_else(|| reject("group slot is out of bounds"))?;
    let key_nullable = key_field.is_nullable();
    // The key crosses as a BIGINT word (product::bind). Admit the
    // declarations formerly stored as signed Int64, whatever their declared
    // width: a signed integer, YEAR or an ENUM ordinal (#bootstrap:#130).
    if !matches!(
        types[key].kind,
        SqlKind::Signed { .. } | SqlKind::Year { .. } | SqlKind::EnumOrdinal(_)
    ) {
        return Err(operator_error(
            id,
            UnsupportedOperator::new("grouped-count", "a grouping key other than signed Int64"),
        ));
    }
    let aggregates = agg.get_agg_func();
    let mut slots = Vec::with_capacity(aggregates.len() + 1);
    let mut schema = Vec::with_capacity(aggregates.len() + 1);
    let mut count = None;
    for expr in aggregates {
        let mode = match expr.get_agg_func_mode() {
            phase @ (AggFunctionMode::CompleteMode | AggFunctionMode::Partial1Mode) => {
                aggregate_mode(phase)
            }
            _ => None,
        }
        .ok_or_else(|| reject("aggregate phase uses another native carrier"))?;
        if expr.get_has_distinct() || !expr.get_order_by().is_empty() {
            return Err(reject("aggregate modifiers require another native carrier"));
        }
        let arguments: Vec<_> = expr.get_children().iter().map(aggregate_argument).collect();
        let binding = bind_aggregate(
            &WireAggregate {
                tp: ExprTypeId::from_raw(expr.get_tp() as i32),
                mode,
                distinct: false,
                arguments: &arguments,
                result: wire(expr.get_field_type()),
                ordered: false,
                grouping_id: 0,
            },
            &[key],
            settings.div_precision_increment,
        );
        match (expr.get_tp(), binding) {
            (
                ExprType::Count,
                Ok(AggregateBinding::Call(AggregateCall::Count { mode, argument })),
            ) => {
                let argument = count_argument(argument, key, &fields)
                    .ok_or_else(|| reject("COUNT argument is outside the input carrier"))?;
                if let Some((prior, prior_mode)) = count {
                    let same_count = prior == argument
                        || (!key_nullable
                            && prior != CountArgument::Null
                            && argument != CountArgument::Null);
                    if !same_count || prior_mode != mode {
                        return Err(reject(
                            "different COUNT calls require independent result fields",
                        ));
                    }
                } else {
                    count = Some((argument, mode));
                }
                // Equivalent calls share a subtotal while retaining their
                // independent native output ordinals and declared fields.
                slots.push(0);
                let declared = expr.get_field_type();
                if declared.as_accessor().tp() == FieldTypeTp::LongLong
                    && !declared.as_accessor().is_unsigned()
                {
                    schema.push(declared.clone());
                } else {
                    schema.push(
                        FieldTypeBuilder::new()
                            .tp(FieldTypeTp::LongLong)
                            .flag(FieldTypeFlag::UNSIGNED)
                            .build(),
                    );
                }
            }
            (ExprType::Count, _) => {
                return Err(reject("COUNT argument is outside the input carrier"));
            }
            // FIRST_ROW of the group key re-emits it.
            (ExprType::First, Ok(AggregateBinding::GroupKey(_))) => {
                slots.push(1);
                schema.push(expr.get_field_type().clone());
            }
            _ => {
                return Err(reject(
                    "native HashAgg call cannot be represented by the current input carrier",
                ));
            }
        }
    }
    let (argument, mode) = count.ok_or_else(|| reject("expected a COUNT"))?;
    slots.push(1);
    schema.push(native[key].clone());
    Ok(Some(CountPlan {
        time_zone: settings.time_zone,
        key,
        key_nullable,
        argument,
        mode,
        slots,
        schema,
        #[cfg(feature = "testexport")]
        observer: crate::tiforth_projection_test::lookup(id),
    }))
}

/// The same observation of a root's Arrow page: each row's count and key
/// (page columns 1 and 0).
#[cfg(feature = "testexport")]
pub(super) fn observe_arrow_handoff(
    observer: &Option<crate::tiforth_projection_test::Observer>,
    output: &crate::tiforth_wire::ArrowOutput,
    drained: bool,
) {
    use arrow_array::{Array, Int64Array};

    let Some(observer) = observer else {
        return;
    };
    let mut trace = observer.lock().unwrap();
    for page in &output.pages {
        let n = page.batch.num_rows();
        if n > 0 {
            let column = |slot: usize| {
                page.batch
                    .column(slot)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .expect("grouped COUNT handoff column")
            };
            let (count, key) = (column(1), column(0));
            let value = |array: &Int64Array, i: usize| array.is_valid(i).then(|| array.value(i));
            trace
                .count_key_rows
                .push((0..n).map(|i| [value(count, i), value(key, i)]).collect());
            trace.pages.push((n, drained));
        }
    }
    trace.finishes += usize::from(drained);
}

#[cfg(feature = "testexport")]
pub(super) fn observe_handoff(
    observer: &Option<crate::tiforth_projection_test::Observer>,
    columns: &tidb_query_datatype::codec::batch::LazyBatchColumnVec,
    drained: bool,
) {
    use tidb_query_datatype::codec::{
        batch::LazyBatchColumn,
        data_type::{ChunkRef, VectorValue},
    };
    let Some(observer) = observer else {
        return;
    };
    let mut trace = observer.lock().unwrap();
    let n = columns.rows_len();
    if n > 0 {
        let value = |slot: usize, i: usize| match &columns[slot] {
            LazyBatchColumn::Decoded(VectorValue::Int(values)) => values.get_option_ref(i).copied(),
            _ => panic!("unexpected grouped COUNT handoff column"),
        };
        trace
            .count_key_rows
            .push((0..n).map(|i| [value(0, i), value(1, i)]).collect());
        trace.pages.push((n, drained));
    }
    trace.finishes += usize::from(drained);
}
