// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! An executor reads the DECIMAL that one below it computed. The page holds it
//! in the storage its expression gave it, 128 or 256 bits or nine words, which
//! the declared type does not tell.
use super::*;

pub(super) fn decimal(precision: i32, scale: i32) -> FieldType {
    let mut decimal = field(FieldTypeTp::NewDecimal, precision, 0);
    decimal.set_decimal(scale);
    decimal
}

fn fields() -> [FieldType; 2] {
    [field(FieldTypeTp::LongLong, 20, 0), decimal(10, 2)]
}

pub(super) fn function(sig: ScalarFuncSig, result: FieldType, children: Vec<Expr>) -> Expr {
    let mut expr = Expr::default();
    expr.set_tp(ExprType::ScalarFunc);
    expr.set_sig(sig);
    expr.set_field_type(result);
    expr.set_children(children.into());
    expr
}

fn constant(text: &str, field: FieldType) -> Expr {
    use tidb_query_datatype::codec::mysql::decimal::{Decimal, DecimalEncoder};

    let (precision, scale) = (field.get_flen() as u8, field.get_decimal() as u8);
    let mut expr = Expr::default();
    expr.set_tp(ExprType::MysqlDecimal);
    let value: Decimal = text.parse().unwrap();
    expr.mut_val()
        .write_decimal(&value, precision, scale)
        .unwrap()
        .unwrap();
    expr.set_field_type(field);
    expr
}

/// The BIGINT column as a DECIMAL(22, 0).
fn cast() -> Expr {
    use protobuf::Message;

    let operand = vec![column(0, &fields())];
    let mut cast = function(ScalarFuncSig::CastIntAsDecimal, decimal(22, 0), operand);
    let mut metadata = tipb::InUnionMetadata::default();
    metadata.set_in_union(false);
    cast.set_val(metadata.write_to_bytes().unwrap());
    cast
}

/// Each of `columns`, and its double.
pub(super) fn doubled(columns: &[FieldType]) -> Executor {
    let exprs = (0..columns.len()).flat_map(|slot| {
        let mut result = columns[slot].clone();
        result.set_flen((result.get_flen() + 1).min(65));
        let operands = vec![column(slot, columns), constant("2", decimal(1, 0))];
        let double = function(ScalarFuncSig::MultiplyDecimal, result, operands);
        [column(slot, columns), double]
    });
    project(exprs.collect())
}

/// The rows whose DECIMAL column `slot` is above zero.
fn positive(slot: usize, columns: &[FieldType]) -> Executor {
    let zero = constant("0", decimal(1, 0));
    selection(vec![call(
        ScalarFuncSig::GtDecimal,
        column(slot, columns),
        zero,
    )])
}

/// MIN and MAX of the cast, grouped by it.
fn aggregate(tp: ExecType) -> (Executor, [FieldType; 3]) {
    let mut executor = Executor::default();
    executor.set_tp(tp);
    let calls = [ExprType::Min, ExprType::Max].map(|tp| partial(tp, cast(), decimal(22, 0)));
    let aggregation = executor.mut_aggregation();
    aggregation.set_agg_func(calls.to_vec().into());
    aggregation.mut_group_by().push(cast());
    (executor, std::array::from_fn(|_| decimal(22, 0)))
}

/// The answer of TiForth over `executors`, which is that of native.
fn answer(executors: Vec<Executor>, width: usize) -> Vec<Value> {
    let mut nodes = vec![scan(&fields())];
    nodes.extend(executors);
    let mut request = dag(nodes, (0..width as u32).collect());
    request.set_flags(482);
    let cents = |text: &str| Datum::Dec(text.parse().unwrap());
    let input = [
        vec![Datum::I64(-9_000_000_000_000_000_000), cents("-0.01")],
        vec![Datum::Null, cents("12345678.90")],
        vec![Datum::I64(0), Datum::Null],
        vec![Datum::I64(7), cents("1.50")],
        vec![Datum::I64(7), cents("0.00")],
        vec![Datum::I64(1_234_567_890_123), cents("-99999999.99")],
    ];
    let (store, range) = fixture_storage(&request, &input);
    let [native, tiforth] = [false, true].map(|enabled| {
        let (result, routes) = submit_page(&request, &store, &range, None, None, enabled);
        let (response, _) = result.unwrap();
        assert!(!response.has_error(), "{:?}", response.get_error());
        let engine = if enabled { "tiforth" } else { "native" };
        for route in &routes[1..] {
            assert_eq!(route["engine"], engine, "{routes:?}");
        }
        let mut rows = decode(&response, width);
        rows.sort_by_cached_key(Value::to_string);
        rows
    });
    assert_eq!(tiforth, native);
    tiforth
}

pub(super) fn has(rows: &[Value], cells: &[&str]) -> bool {
    let row: Vec<_> = cells
        .iter()
        .map(|cell| json!({ "decimal": cell }))
        .collect();
    rows.contains(&json!(row))
}

#[test]
fn decimal_stage_reads_constants() {
    let (one, half) = (decimal(3, 2), decimal(2, 1));
    let condition = call(ScalarFuncSig::GtInt, column(0, &fields()), literal(0));
    let branches = vec![
        condition,
        constant("1.5", half.clone()),
        constant("2.5", half.clone()),
    ];
    let lower = project(vec![
        constant("1.25", one.clone()),
        function(ScalarFuncSig::IfDecimal, half.clone(), branches),
    ]);
    let rows = answer(vec![lower, doubled(&[one, half])], 4);
    assert_eq!(rows.len(), 6);
    assert!(has(&rows, &["1.25", "2.50", "1.5", "3.0"]), "{rows:?}");
    assert!(has(&rows, &["1.25", "2.50", "2.5", "5.0"]), "{rows:?}");
}

/// A cast, a stored column and a quotient.
fn computed() -> (Executor, [FieldType; 3]) {
    let columns = [decimal(22, 0), decimal(10, 2), decimal(14, 6)];
    let operands = vec![column(1, &fields()), constant("3", decimal(1, 0))];
    let quotient = function(ScalarFuncSig::DivideDecimal, columns[2].clone(), operands);
    let exprs = vec![cast(), column(1, &fields()), quotient];
    (project(exprs), columns)
}

#[test]
fn decimal_stage_reads_a_projection() {
    let (lower, columns) = computed();
    let rows = answer(vec![lower, doubled(&columns)], 6);
    assert_eq!(rows.len(), 6);
    let seven = ["7", "14", "1.50", "3.00", "0.500000000", "1.000000000"];
    assert!(has(&rows, &seven), "{rows:?}");
}

#[test]
fn decimal_stage_filters_a_projection() {
    let (lower, columns) = computed();
    let rows = answer(vec![lower, positive(0, &columns)], 3);
    assert_eq!(rows.len(), 3);
    assert!(has(&rows, &["7", "1.50", "0.500000000"]), "{rows:?}");
}

#[test]
fn decimal_stage_reads_a_top_n() {
    for desc in [false, true] {
        let (lower, columns) = computed();
        let mut by = tipb::ByItem::default();
        by.set_expr(column(0, &columns));
        by.set_desc(desc);
        let mut top = Executor::default();
        top.set_tp(ExecType::TypeTopN);
        top.mut_top_n().mut_order_by().push(by);
        // No tie crosses the limit in either order.
        top.mut_top_n().set_limit(3);
        let rows = answer(vec![lower, top, doubled(&columns)], 6);
        assert_eq!(rows.len(), 3);
    }
}

#[test]
fn decimal_stage_reads_an_aggregate() {
    for tp in [ExecType::TypeAggregation, ExecType::TypeStreamAgg] {
        let (lower, columns) = aggregate(tp);
        let rows = answer(vec![lower.clone(), doubled(&columns)], 6);
        assert_eq!(rows.len(), 5, "{tp:?}");
        assert!(has(&rows, &["7", "14", "7", "14", "7", "14"]), "{rows:?}");
        let rows = answer(vec![lower, positive(1, &columns)], 3);
        assert_eq!(rows.len(), 2, "{tp:?}");
    }
}

/// A Projection that only moves the columns has no pipe of its own.
#[test]
fn decimal_stage_moves_the_columns_of_an_aggregate() {
    for tp in [ExecType::TypeAggregation, ExecType::TypeStreamAgg] {
        let (lower, columns) = aggregate(tp);
        let moved = project(vec![column(2, &columns), column(0, &columns)]);
        let rows = answer(vec![lower.clone(), moved.clone()], 2);
        assert_eq!(rows.len(), 5, "{tp:?}");
        assert!(has(&rows, &["1234567890123"; 2]), "{rows:?}");
        let rows = answer(vec![lower, moved, doubled(&columns[..2])], 4);
        assert!(has(&rows, &["7", "14", "7", "14"]), "{rows:?}");
    }
}
