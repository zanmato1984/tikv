// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Bind once: a request validates one statement context and asks the catalog
//! to bind each call once. Whatever the fragments of a request bind or
//! refuse, a client sees the native answer.
use tidb_query_common::error::ErrorInner;
use tidb_query_datatype::{FieldTypeTp, expr::Flag};
use tipb::Expr;

#[path = "integer_fixture.rs"]
#[allow(dead_code)]
mod integer_fixture;
use integer_fixture::{call, column, field, literal, project, scan, selection};

use super::*;
use crate::tiforth_construction_test::{self as ledger, Ledger};

fn bigint() -> FieldType {
    field(FieldTypeTp::LongLong, 20, 0)
}

fn varchar() -> FieldType {
    let mut ty = field(FieldTypeTp::VarChar, 16, 0);
    ty.set_charset("utf8mb4".into());
    ty.set_collate(-46);
    ty
}

fn function(sig: ScalarFuncSig, result: FieldType, children: Vec<Expr>) -> Expr {
    let mut expr = Expr::default();
    expr.set_tp(ExprType::ScalarFunc);
    expr.set_sig(sig);
    expr.set_field_type(result);
    expr.set_children(children.into());
    expr
}

fn plus(left: Expr, right: Expr) -> Expr {
    function(ScalarFuncSig::PlusInt, bigint(), vec![left, right])
}

/// HashAgg `group by keys, count(arg)`; two keys keep it off the one-word
/// COUNT path. Its result is `[count, keys..]`.
fn count_by(fields: &[FieldType], keys: &[usize], arg: usize) -> Executor {
    let mut agg = Executor::default();
    agg.set_tp(ExecType::TypeAggregation);
    for &key in keys {
        agg.mut_aggregation()
            .mut_group_by()
            .push(column(key, fields));
    }
    let mut count = Expr::default();
    count.set_tp(ExprType::Count);
    count.set_field_type(counted()[0].clone());
    count.mut_children().push(column(arg, fields));
    count.set_agg_func_mode(tipb::AggFunctionMode::Partial1Mode);
    agg.mut_aggregation().mut_agg_func().push(count);
    agg
}

/// The result of [`count_by`] over one BIGINT key.
fn counted() -> Vec<FieldType> {
    vec![
        field(FieldTypeTp::LongLong, 20, FieldTypeFlag::UNSIGNED.bits()),
        bigint(),
    ]
}

fn top_n(fields: &[FieldType], key: usize, limit: u64) -> Executor {
    let mut by = tipb::ByItem::default();
    by.set_expr(column(key, fields));
    let mut exec = Executor::default();
    exec.set_tp(ExecType::TypeTopN);
    exec.mut_top_n().set_limit(limit);
    exec.mut_top_n().mut_order_by().push(by);
    exec
}

struct Shape {
    name: String,
    request: DagRequest,
    input: Vec<Vec<Datum>>,
}

fn shape(test: &str, name: &str, executors: Vec<Executor>, width: u32) -> Shape {
    let name = format!("bind-once/{test}/{name}");
    let mut executors = executors;
    for (i, exec) in executors.iter_mut().enumerate().skip(1) {
        exec.set_executor_id(format!("{name}/{i}"));
    }
    let mut request = dag(executors, (0..width).collect());
    request.set_flags(
        (Flag::TRUNCATE_AS_WARNING | Flag::IN_SELECT_STMT | Flag::OVERFLOW_AS_WARNING).bits(),
    );
    let fields: Vec<_> = request.get_executors()[0]
        .get_tbl_scan()
        .get_columns()
        .iter()
        .map(|c| c.get_tp())
        .collect();
    // Integer rows for an all-BIGINT scan; no rows otherwise, unless the
    // shape supplies its own.
    let input = if fields.iter().all(|&tp| tp == FieldTypeTp::LongLong as i32) {
        (0..6)
            .map(|i| fields.iter().map(|_| Datum::I64(i % 4)).collect())
            .collect()
    } else {
        Vec::new()
    };
    Shape {
        name,
        request,
        input,
    }
}

fn integers() -> Vec<FieldType> {
    vec![bigint(), bigint()]
}

/// agg_proj: `[PlusInt(key, 1), count]` over a HashAgg, the timing
/// harness's shape: `COUNT(col0) GROUP BY col1`, so the aggregate has a key
/// and an argument input.
fn agg_proj(test: &str) -> Shape {
    let fields = integers();
    let result = counted();
    shape(
        test,
        "agg_proj",
        vec![
            scan(&fields),
            count_by(&fields, &[1], 0),
            project(vec![
                plus(column(1, &result), literal(1)),
                column(0, &result),
            ]),
        ],
        2,
    )
}

/// sel_agg: a Selection under a HashAgg.
fn sel_agg(test: &str) -> Shape {
    let fields = integers();
    shape(
        test,
        "sel_agg",
        vec![
            scan(&fields),
            selection(vec![call(
                ScalarFuncSig::GtInt,
                column(0, &fields),
                literal(0),
            )]),
            count_by(&fields, &[1], 0),
        ],
        2,
    )
}

fn top(test: &str) -> Shape {
    let fields = integers();
    shape(test, "top_n", vec![scan(&fields), top_n(&fields, 0, 3)], 2)
}

/// proj_stream: a column-only Projection the stream aliases.
fn proj_stream(test: &str) -> Shape {
    let fields = integers();
    shape(
        test,
        "proj_stream",
        vec![
            scan(&fields),
            project(vec![column(0, &fields), column(1, &fields)]),
        ],
        2,
    )
}

/// A comparison over two columns.
fn compared(test: &str) -> Shape {
    let fields = integers();
    shape(
        test,
        "compared",
        vec![
            scan(&fields),
            project(vec![call(
                ScalarFuncSig::LtInt,
                column(0, &fields),
                column(1, &fields),
            )]),
        ],
        1,
    )
}

/// Integer arithmetic over columns.
fn added(test: &str) -> Shape {
    let fields = integers();
    shape(
        test,
        "added",
        vec![
            scan(&fields),
            project(vec![plus(column(0, &fields), column(1, &fields))]),
        ],
        1,
    )
}

/// Projections: computed, of plain columns, and of columns above another one.
fn corpus(test: &str) -> Vec<Shape> {
    let mut decimal = field(FieldTypeTp::NewDecimal, 10, 0);
    decimal.set_decimal(2);
    let mut datetime = field(FieldTypeTp::DateTime, 26, 0);
    // An invalid precision keeps the projection native (K12).
    datetime.set_decimal(7);
    let mut shapes = vec![
        proj_stream(test),
        agg_proj(test),
        compared(test),
        added(test),
    ];
    for (name, ty) in [
        ("bigint_column", bigint()),
        ("varchar_column", varchar()),
        ("decimal_column", decimal),
        ("datetime_column", datetime),
    ] {
        let fields = [bigint(), ty];
        shapes.push(shape(
            test,
            name,
            vec![scan(&fields), project(vec![column(1, &fields)])],
            1,
        ));
    }
    let fields = integers();
    shapes.push(shape(
        test,
        "duplicate_columns",
        vec![
            scan(&fields),
            project(vec![column(0, &fields), column(0, &fields)]),
        ],
        2,
    ));
    // The second Projection reads the first one's result: it is not an alias.
    let computed = [bigint(), bigint()];
    shapes.push(shape(
        test,
        "column_after_computed",
        vec![
            scan(&fields),
            project(vec![
                call(ScalarFuncSig::LtInt, column(0, &fields), column(1, &fields)),
                column(0, &fields),
            ]),
            project(vec![column(1, &computed)]),
        ],
        1,
    ));
    shapes
}

/// Requests that report a warning or an error or refuse an executor.
fn reported(test: &str) -> Vec<Shape> {
    let fields = [bigint(), varchar()];
    let mut truncated = shape(
        test,
        "truncation_warnings",
        vec![
            scan(&fields),
            project(vec![function(
                ScalarFuncSig::CastStringAsInt,
                bigint(),
                vec![column(1, &fields)],
            )]),
        ],
        1,
    );
    truncated.input = ["1a", "2", "x3", "4"]
        .iter()
        .enumerate()
        .map(|(i, text)| vec![Datum::I64(i as i64), Datum::Bytes(text.as_bytes().to_vec())])
        .collect();
    let integers = integers();
    // Row 1 overflows.
    let mut overflow = shape(
        test,
        "overflow_error",
        vec![
            scan(&integers),
            project(vec![plus(column(0, &integers), literal(i64::MAX))]),
        ],
        1,
    );
    overflow.input = (0..4).map(|i| vec![Datum::I64(i), Datum::I64(i)]).collect();
    // The second condition is not in the catalog.
    let hex = function(
        ScalarFuncSig::HexIntArg,
        varchar(),
        vec![column(0, &integers)],
    );
    let declined = shape(
        test,
        "second_condition_declines",
        vec![
            scan(&integers),
            selection(vec![
                call(ScalarFuncSig::GtInt, column(0, &integers), literal(0)),
                hex,
            ]),
        ],
        2,
    );
    vec![truncated, overflow, declined, sel_agg(test), top(test)]
}

/// The rows of a response. Those of a HashAgg come in any order.
fn rows(response: &tipb::SelectResponse, request: &DagRequest) -> Vec<Vec<Datum>> {
    let width = request.get_output_offsets().len();
    let mut rows = Vec::new();
    for chunk in response.get_chunks() {
        let datums = datum::decode(&mut chunk.get_rows_data()).unwrap();
        rows.extend(datums.chunks_exact(width).map(<[Datum]>::to_vec));
    }
    let hashed = |exec: &Executor| exec.get_tp() == ExecType::TypeAggregation;
    if request.get_executors().iter().any(hashed) {
        rows.sort_by_key(|row| format!("{row:?}"));
    }
    rows
}

/// What building and running a request constructs and reports.
struct Outcome {
    ledger: Ledger,
    routes: Vec<Value>,
    /// Rows, warnings in order, and the error.
    response: String,
}

fn run(shape: &Shape, tiforth: bool) -> Outcome {
    let request = &shape.request;
    let capture = RouteCapture::new(shape.name.clone(), "dag".into());
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    ledger::take();
    let built = try_fixture_runner(
        request.clone(),
        fixture_storage(request, &shape.input),
        TiforthOptions {
            quota: tiforth.then(|| quota.clone().into()),
            capture: Some(capture.clone()),
            task_count: NonZeroUsize::MIN,
        },
    );
    let constructed = ledger::take();
    let response = match built {
        Ok(mut runner) => {
            let result = block_on(runner.handle_request());
            drop(runner);
            match result {
                Ok((response, _)) => format!(
                    "{:?}",
                    (
                        rows(&response, request),
                        response.get_warning_count(),
                        response
                            .get_warnings()
                            .iter()
                            // Only the native warning names its source.
                            .map(|w| {
                                let text = w.get_msg();
                                let text = text.strip_prefix("evaluation failed: ").unwrap_or(text);
                                (w.get_code(), text.to_owned())
                            })
                            .collect::<Vec<_>>(),
                        response.has_error().then(|| {
                            (
                                response.get_error().get_code(),
                                response.get_error().get_msg().to_owned(),
                            )
                        }),
                    )
                ),
                // TiForth names the column of an overflow as TiDB does.
                Err(error) => match &*error.0 {
                    ErrorInner::Evaluate(error) => format!("SQL error {}", error.code()),
                    other => format!("error: {other}"),
                },
            }
        }
        Err(error) => format!("construction error: {error}"),
    };
    assert_eq!(quota.in_use(), 0, "{}: tiforth {tiforth}", shape.name);
    Outcome {
        ledger: constructed,
        routes: capture.take(),
        response,
    }
}

/// The engine the route capture recorded for the executor at `slot`.
fn engine(outcome: &Outcome, slot: usize) -> Value {
    let plan_id = format!("dag/{slot}");
    outcome
        .routes
        .iter()
        .find(|route| route["plan_id"] == plan_id.as_str())
        .map_or(Value::Null, |route| route["engine"].clone())
}

/// TK-1: every binding of a request shares one statement context: a
/// condition, a HashAgg's keys and arguments, the Projection over it.
#[test]
fn a_request_validates_one_statement_context() {
    for shape in [agg_proj("context"), sel_agg("context"), top("context")] {
        let outcome = run(&shape, true);
        let bound = shape.request.get_executors().len();
        for slot in 1..bound {
            let engine = engine(&outcome, slot);
            assert_eq!(engine, "tiforth", "{}: {:?}", shape.name, outcome.routes);
        }
        assert_eq!(outcome.ledger.contexts, 1, "{}", shape.name);
    }
}

/// The catalog binds the calls of a Projection once each.
#[test]
fn integer_arithmetic_over_columns_is_bound_once() {
    for shape in [added("catalog"), compared("catalog")] {
        let outcome = run(&shape, true);
        assert_eq!(engine(&outcome, 1), "tiforth", "{:?}", outcome.routes);
        assert_eq!(outcome.ledger.catalog_calls, 1, "{}", shape.name);
    }
}

/// TK-5: rows, warnings and errors are the native ones, whichever executors
/// TiForth bound.
#[test]
fn fragments_answer_as_native() {
    let mut shapes = corpus("equivalent");
    shapes.extend(reported("equivalent"));
    let mut bound = 0;
    for shape in shapes {
        let (native, tiforth) = (run(&shape, false), run(&shape, true));
        let count = |outcome: &Outcome| {
            let tiforth = |route: &&Value| route["engine"] == "tiforth";
            outcome.routes.iter().filter(tiforth).count()
        };
        assert_eq!(count(&native), 0, "{}", shape.name);
        bound += count(&tiforth);
        assert_eq!(tiforth.response, native.response, "{}", shape.name);
    }
    assert!(bound > 0);
}
