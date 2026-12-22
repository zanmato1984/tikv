// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Go 455ad14a Unistore, Raft #refine:#188 bbc64ed1 and 526b7b3e.
//! Selection and Projection evaluate the same tree on the same records.
use tidb_query_datatype::expr::Flag;

use super::*;

const PREFIX: &str = "Truncated incorrect INTEGER value: '1x'";
const INVALID: &str = "Truncated incorrect INTEGER value: 'x'";

fn unary(sig: ScalarFuncSig, arg: Expr, result: FieldType) -> Expr {
    let mut expr = Expr::default();
    expr.set_tp(ExprType::ScalarFunc);
    expr.set_sig(sig);
    expr.set_field_type(result);
    expr.mut_children().push(arg);
    expr
}

fn fixture(a: Option<i64>, strings: &[&str]) -> (Vec<FieldType>, Vec<Vec<Datum>>, Expr) {
    let mut text = field(FieldTypeTp::VarString, 16, FieldTypeFlag::BINARY.bits());
    text.set_collate(63);
    text.set_charset("binary".into());
    let integer = field(FieldTypeTp::LongLong, 20, FieldTypeFlag::BINARY.bits());
    let fields = vec![integer.clone(), text, integer.clone()];
    let cast = unary(
        ScalarFuncSig::CastStringAsInt,
        column(1, &fields),
        integer.clone(),
    );
    let mut sum = call(PlusInt, column(0, &fields), cast);
    sum.set_field_type(integer);
    let predicate = unary(
        ScalarFuncSig::IntIsNull,
        sum,
        field(FieldTypeTp::LongLong, 1, FieldTypeFlag::BINARY.bits()),
    );
    let rows = strings
        .iter()
        .enumerate()
        .map(|(i, s)| {
            vec![
                a.map_or(Datum::Null, Datum::I64),
                Datum::Bytes(s.as_bytes().to_vec()),
                Datum::I64(1 + i as i64),
            ]
        })
        .collect();
    (fields, rows, predicate)
}

fn check(mut request: DagRequest, input: &[Vec<Datum>], expected: Value, warnings: &[&str]) {
    request.set_flags(
        (Flag::IN_SELECT_STMT | Flag::TRUNCATE_AS_WARNING | Flag::OVERFLOW_AS_WARNING).bits(),
    );
    let (store, range) = fixture_storage(&request, input);
    let (result, routes) = grouped::submit_tasks(
        &request,
        &store,
        &range,
        None,
        None,
        true,
        crate::runner::harness_task_count().get(),
    );
    let (response, next) = result.unwrap();
    assert!(next.is_none());
    assert!(!response.has_error(), "{response:?}");
    assert_eq!(routes.last().unwrap()["engine"], "tiforth", "{routes:?}");
    assert_eq!(
        Value::Array(decode(&response, request.get_output_offsets().len())),
        expected
    );
    assert_eq!(response.get_warning_count() as usize, warnings.len());
    let actual: Vec<_> = response
        .get_warnings()
        .iter()
        .map(|w| (w.get_code(), w.get_msg()))
        .collect();
    assert_eq!(
        actual,
        warnings
            .iter()
            .map(|&text| (1292, text))
            .collect::<Vec<_>>()
    );
}

fn pair(a: Option<i64>, strings: &[&str], selected: Value, projected: Value, warnings: &[&str]) {
    let (fields, input, predicate) = fixture(a, strings);
    let projection = project(vec![column(2, &fields), predicate.clone()]);
    check(
        dag(vec![scan(&fields), projection], vec![0, 1]),
        &input,
        projected,
        if a.is_none() { &[] } else { warnings },
    );
    check(
        dag(vec![scan(&fields), selection(vec![predicate])], vec![2]),
        &input,
        selected,
        warnings,
    );
}

#[test]
fn null_with_numeric_prefix() {
    pair(None, &["1x"], json!([[1]]), json!([[1, 1]]), &[PREFIX]);
}

#[test]
fn null_without_numeric_prefix() {
    pair(None, &["x"], json!([[1]]), json!([[1, 1]]), &[INVALID]);
}

#[test]
fn null_preserves_warning_order() {
    pair(
        None,
        &["1x", "x"],
        json!([[1], [2]]),
        json!([[1, 1], [2, 1]]),
        &[PREFIX, INVALID],
    );
}

#[test]
fn zero_reaches_the_cast_at_both_sites() {
    pair(
        Some(0),
        &["1x", "x"],
        json!([]),
        json!([[1, 0], [2, 0]]),
        &[PREFIX, INVALID],
    );
}

#[test]
fn exact_integer_is_quiet() {
    pair(None, &["1"], json!([[1]]), json!([[1, 1]]), &[]);
}

#[test]
fn a_nested_row_only_comparison_also_changes_the_first_condition() {
    let (mut fields, mut input, first) = fixture(None, &["1x", "x"]);
    fields.push(field(
        FieldTypeTp::TiDbVectorFloat32,
        2,
        FieldTypeFlag::BINARY.bits(),
    ));
    for row in &mut input {
        row.push(Datum::Null);
    }
    let eq = call(
        ScalarFuncSig::EqVectorFloat32,
        column(3, &fields),
        column(3, &fields),
    );
    let second = unary(ScalarFuncSig::IntIsNull, eq, first.get_field_type().clone());
    let request = dag(vec![scan(&fields), selection(vec![first, second])], vec![2]);
    check(request, &input, json!([[1], [2]]), &[]);
}
