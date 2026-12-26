// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! A BOOLEAN result that one Projection of a fragment emits into a BIGINT
//! slot reaches the next stage of the fragment as BOOLEAN. A stage forwards
//! it unchanged; only a call that reads it as an argument gets an explicit
//! `CastIntAsInt` to the BIGINT its plan declares. The fragment root writes
//! the BOOLEAN as 0/1 and NULL as NULL.
use tidb_query_datatype::FieldTypeTp;
use tikv_util::codec::number::NumberEncoder;
use tipb::Expr;

#[path = "integer_fixture.rs"]
#[allow(dead_code)]
mod integer_fixture;
use integer_fixture::{column, field, literal, project, scan, selection};

use super::*;
use crate::{
    tiforth_projection::resolved::{Binding, BoundInputs},
    tiforth_resolved::{RequestStatement, statement_settings},
};

fn bigint(flags: FieldTypeFlag) -> FieldType {
    field(FieldTypeTp::LongLong, 20, flags.bits())
}

fn function(sig: ScalarFuncSig, result: FieldType, children: Vec<Expr>) -> Expr {
    let mut expr = Expr::default();
    expr.set_tp(ExprType::ScalarFunc);
    expr.set_sig(sig);
    expr.set_field_type(result);
    expr.set_children(children.into());
    expr
}

fn unsigned_literal(n: u64) -> Expr {
    let mut expr = Expr::default();
    expr.set_tp(ExprType::Uint64);
    expr.set_field_type(bigint(FieldTypeFlag::UNSIGNED | FieldTypeFlag::NOT_NULL));
    expr.mut_val().encode_u64(n).unwrap();
    expr
}

/// `NOT c0` over one nullable BIGINT column, a BOOLEAN result in a BIGINT
/// slot: 1, 0, 0 and NULL for the rows below.
fn negated() -> (Vec<FieldType>, Executor, Executor) {
    let fields = vec![bigint(FieldTypeFlag::empty())];
    let not = function(
        ScalarFuncSig::UnaryNotInt,
        field(FieldTypeTp::LongLong, 1, 0),
        vec![column(0, &fields)],
    );
    (fields.clone(), scan(&fields), project(vec![not]))
}

fn input() -> Vec<Vec<Datum>> {
    [Datum::I64(0), Datum::I64(1), Datum::I64(2), Datum::Null]
        .into_iter()
        .map(|value| vec![value])
        .collect()
}

struct Outcome {
    rows: Vec<Value>,
    watches: Vec<crate::tiforth_projection_test::Observation>,
}

fn run(name: &str, executors: Vec<Executor>, width: u32, tiforth: bool) -> Outcome {
    let mut executors = executors;
    for (i, exec) in executors.iter_mut().enumerate().skip(1) {
        exec.set_executor_id(format!("fused-boolean/{name}/{tiforth}/{i}"));
    }
    let request = dag(executors, (0..width).collect());
    let watches: Vec<_> = request.get_executors()[1..]
        .iter()
        .map(|exec| observe(exec.get_executor_id()))
        .collect();
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let mut runner = try_fixture_runner(
        request.clone(),
        fixture_storage(&request, &input()),
        TiforthOptions {
            quota: tiforth.then(|| quota.clone().into()),
            capture: None,
        },
    )
    .unwrap();
    let (response, _) = block_on(runner.handle_request()).unwrap();
    drop(runner);
    assert_eq!(quota.in_use(), 0, "{name}");
    assert!(!response.has_error(), "{name}: {:?}", response.get_error());
    Outcome {
        rows: decode(&response, width as usize),
        watches,
    }
}

/// The calls of a resolved binding of `exprs` over `native`, with the type
/// each argument was bound as: here the reading calls over a real column.
fn bound_over_columns(
    name: &str,
    exprs: &[Expr],
    native: &[FieldType],
) -> Vec<(ScalarFuncSig, Vec<String>)> {
    let id = format!("fused-boolean/{name}/columns");
    let watch = observe(&id);
    let config = Arc::new(EvalConfig::default());
    let statement = RequestStatement::new(statement_settings(&config).unwrap());
    let binding = BoundInputs::bind(exprs, native, config, &statement, &id, false).unwrap();
    assert!(matches!(binding, Binding::Bound(_)), "{name}");
    let trace = watch.trace.lock().unwrap();
    trace.resolved_arguments.clone()
}

/// The resolved calls other than the inserted casts, and the casts.
fn split_casts(
    calls: &[(ScalarFuncSig, Vec<String>)],
) -> (
    Vec<(ScalarFuncSig, Vec<String>)>,
    Vec<(ScalarFuncSig, Vec<String>)>,
) {
    calls
        .iter()
        .cloned()
        .partition(|(sig, _)| *sig != ScalarFuncSig::CastIntAsInt)
}

#[test]
fn a_boolean_slot_is_cast_only_where_a_call_reads_it() {
    let (_, scan, lower) = negated();
    // The upper Projection's view of the lower's BIGINT slot.
    let signed = vec![field(FieldTypeTp::LongLong, 1, 0)];
    let reads = vec![
        // A logical use, cast like any argument (#tiforth-general:#29).
        function(
            ScalarFuncSig::UnaryNotInt,
            field(FieldTypeTp::LongLong, 1, 0),
            vec![column(0, &signed)],
        ),
        // An integer comparison.
        function(
            ScalarFuncSig::EqInt,
            field(FieldTypeTp::LongLong, 1, 0),
            vec![column(0, &signed), literal(1)],
        ),
    ];
    // Forwarded first: no cast; the root writes 0/1.
    let mut exprs = vec![column(0, &signed)];
    exprs.extend(reads.iter().cloned());
    let executors = vec![scan, lower, project(exprs)];
    let native = run("cast", executors.clone(), 3, false);
    let tiforth = run("cast", executors, 3, true);
    let expected = json!([[1, 0, 1], [0, 1, 0], [0, 1, 0], [null, null, null]]);
    assert_eq!(json!(native.rows), expected);
    assert_eq!(json!(tiforth.rows), expected);
    let [lower, upper] = tiforth.watches.as_slice() else {
        panic!("two Projections")
    };
    let (lower, upper) = (lower.trace.lock().unwrap(), upper.trace.lock().unwrap());
    // Both stages ran in TiForth; the upper one was bound by the resolved
    // binder, not declined to native.
    assert_eq!(lower.opens, ["projection"], "{lower:?}\n{upper:?}");
    assert_eq!(upper.opens, ["projection"], "{upper:?}");
    assert_eq!((lower.native, upper.native), (0, 0));
    assert_eq!(upper.catalog_decline, None);
    // No conversion between the stages: the upper stage imported the
    // lower's BOOLEAN array.
    let (input, ..) = upper.projection_input.clone().expect("first page");
    assert_eq!(input.field(0).data_type(), &arrow_schema::DataType::Boolean);
    // One explicit cast per argument read, none for the forwarded output;
    // each cast reads the BOOLEAN.
    let (calls, casts) = split_casts(&upper.resolved_arguments);
    let boolean = vec!["Boolean".to_owned()];
    assert_eq!(
        casts,
        vec![(ScalarFuncSig::CastIntAsInt, boolean.clone()); 2],
        "{:?}",
        upper.resolved_arguments
    );
    // Each reading call binds exactly as it does over a real signed BIGINT
    // column: the same calls with Int64 arguments.
    assert_eq!(calls, bound_over_columns("cast", &reads, &signed));
    assert_eq!(
        calls,
        vec![
            (ScalarFuncSig::UnaryNotInt, vec!["Int64".to_owned()]),
            (
                ScalarFuncSig::EqInt,
                vec!["Int64".to_owned(), "Int64".to_owned()]
            ),
        ]
    );
    assert_eq!(
        format!("{:?}", upper.arrow_types),
        "[Boolean, Boolean, Boolean]"
    );
}

#[test]
fn an_unsigned_read_of_a_boolean_slot_stays_native() {
    // The cast keeps the read's declaration, BIGINT UNSIGNED, and TiForth's
    // `CastIntAsInt` binds only a signed result, so host binding refuses it
    // (`compatible_result`): the fragment ends at the lower Projection, whose
    // root writes the BOOLEAN as 0/1, and the reading Projection runs native.
    // Listed as a native fallback in #refine:#195; once the catalog selects
    // the unsigned int-to-int cast, flip this to assert that both stages
    // open in TiForth.
    // TiDB types comparison and logic results as signed BIGINT, so a plan
    // rarely reads one as unsigned.
    let (_, scan, lower) = negated();
    let signed = vec![field(FieldTypeTp::LongLong, 1, 0)];
    let mut unsigned = column(0, &signed);
    unsigned.set_field_type(bigint(FieldTypeFlag::UNSIGNED));
    // Above 2^63 the literal exceeds 0 and 1 as BIGINT UNSIGNED.
    let upper = project(vec![function(
        ScalarFuncSig::LtInt,
        field(FieldTypeTp::LongLong, 1, 0),
        vec![unsigned, unsigned_literal((1 << 63) + 1)],
    )]);
    let executors = vec![scan, lower, upper];
    let native = run("unsigned", executors.clone(), 1, false);
    let tiforth = run("unsigned", executors, 1, true);
    let expected = json!([[1], [1], [1], [null]]);
    assert_eq!(json!(native.rows), expected);
    assert_eq!(json!(tiforth.rows), expected);
    let [lower, upper] = tiforth.watches.as_slice() else {
        panic!("two Projections")
    };
    let (lower, upper) = (lower.trace.lock().unwrap(), upper.trace.lock().unwrap());
    assert!(upper.catalog_decline.is_some(), "{upper:?}");
    assert_eq!(lower.opens, ["projection"], "{lower:?}");
    assert!(upper.opens.is_empty(), "{upper:?}");
    assert_eq!((lower.native, upper.native), (0, 1));
    let mut calls = upper.resolved_arguments.iter().map(|(call, _)| *call);
    assert!(calls.all(|call| call != ScalarFuncSig::LtInt), "{upper:?}");
}

#[test]
fn a_selection_reads_a_boolean_slot_as_bound() {
    let (_, scan, lower) = negated();
    let signed = vec![field(FieldTypeTp::LongLong, 1, 0)];
    let condition = function(
        ScalarFuncSig::EqInt,
        field(FieldTypeTp::LongLong, 1, 0),
        vec![column(0, &signed), literal(1)],
    );
    let filter = selection(vec![condition.clone()]);
    let executors = vec![scan, lower, filter];
    let native = run("selection", executors.clone(), 1, false);
    let tiforth = run("selection", executors, 1, true);
    assert_eq!(json!(native.rows), json!([[1]]));
    assert_eq!(json!(tiforth.rows), json!([[1]]));
    let [lower, filter] = tiforth.watches.as_slice() else {
        panic!("a Projection and a Selection")
    };
    let (lower, filter) = (lower.trace.lock().unwrap(), filter.trace.lock().unwrap());
    assert_eq!(lower.opens, ["projection"], "{lower:?}\n{filter:?}");
    assert!(!filter.opens.is_empty(), "{filter:?}");
    assert_eq!((lower.native, filter.native), (0, 0));
    assert_eq!(filter.catalog_decline, None);
    let (calls, casts) = split_casts(&filter.resolved_arguments);
    assert_eq!(
        casts,
        vec![(ScalarFuncSig::CastIntAsInt, vec!["Boolean".to_owned()])],
        "{:?}",
        filter.resolved_arguments
    );
    assert_eq!(
        calls,
        bound_over_columns("selection", &[condition], &signed)
    );
}

/// A breaker takes its inputs as a call takes its arguments. The payload of
/// this TopN is also its key.
#[test]
fn a_top_n_reads_a_boolean_slot_as_an_integer() {
    let (_, scan, lower) = negated();
    let signed = [field(FieldTypeTp::LongLong, 1, 0)];
    let mut by = tipb::ByItem::default();
    by.set_expr(column(0, &signed));
    by.set_desc(true);
    let mut top = Executor::default();
    top.set_tp(ExecType::TypeTopN);
    top.mut_top_n().mut_order_by().push(by);
    top.mut_top_n().set_limit(3);
    let executors = vec![scan, lower, top];
    let native = run("top-n", executors.clone(), 1, false);
    let tiforth = run("top-n", executors, 1, true);
    assert_eq!(json!(native.rows), json!([[1], [0], [0]]));
    assert_eq!(json!(tiforth.rows), json!([[1], [0], [0]]));
    let top = tiforth.watches[1].trace.lock().unwrap();
    assert_eq!((top.native, &top.catalog_decline), (0, &None));
    let boolean = vec!["Boolean".to_owned()];
    assert_eq!(
        top.resolved_arguments,
        [(ScalarFuncSig::CastIntAsInt, boolean)]
    );
}
