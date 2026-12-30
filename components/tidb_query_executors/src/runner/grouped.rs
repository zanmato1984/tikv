// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! A completed scan batch is indivisible even if it crosses a page boundary.
use super::*;

#[path = "decimal_stages.rs"]
mod decimal_stages;
#[path = "partitions.rs"]
mod partitions;
#[path = "stored_decimals.rs"]
mod stored_decimals;

fn grouped(fields: &[FieldType], keys: &[usize], calls: Vec<Expr>) -> DagRequest {
    let mut agg = Executor::default();
    agg.set_tp(ExecType::TypeAggregation);
    for &key in keys {
        agg.mut_aggregation()
            .mut_group_by()
            .push(column(key, fields));
    }
    let width = (keys.len() + calls.len()) as u32;
    agg.mut_aggregation().set_agg_func(calls.into());
    let mut request = dag(vec![scan(fields), agg], (0..width).collect());
    request.set_flags(482);
    request
}

fn count(arg: Expr) -> Expr {
    let mut count = Expr::default();
    count.set_tp(ExprType::Count);
    count.set_field_type(field(
        FieldTypeTp::LongLong,
        20,
        FieldTypeFlag::UNSIGNED.bits(),
    ));
    count.mut_children().push(arg);
    count.set_agg_func_mode(tipb::AggFunctionMode::Partial1Mode);
    count
}

struct Reply {
    rows: Vec<Value>,
    range: Option<tidb_query_common::storage::IntervalRange>,
    scanned: i64,
    routes: Vec<Value>,
}

fn forwards(exec: &Executor, page: Option<u64>) -> bool {
    exec.get_tp() == ExecType::TypeTopN
        && page.is_some_and(|size| size < exec.get_top_n().get_limit())
}

fn execute(
    request: &DagRequest,
    store: &FixtureStorage,
    range: &KeyRange,
    page: Option<u64>,
    keys: Option<u64>,
    enabled: bool,
) -> Reply {
    let reply = run_page(request, store, range, page, keys, enabled);
    let routes = &reply.routes;
    let last = routes.last().unwrap();
    let bypass = forwards(request.get_executors().last().unwrap(), page);
    assert_eq!(
        last["engine"],
        if bypass {
            "host"
        } else if !enabled {
            "native"
        } else {
            "tiforth"
        },
        "{routes:?}"
    );
    reply
}

type PageResult = tidb_query_common::Result<(
    SelectResponse,
    Option<tidb_query_common::storage::IntervalRange>,
)>;

fn submit_page(
    request: &DagRequest,
    store: &FixtureStorage,
    range: &KeyRange,
    page: Option<u64>,
    keys: Option<u64>,
    enabled: bool,
) -> (PageResult, Vec<Value>) {
    let capture = RouteCapture::new("group:1".into(), "dag".into());
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let opts = TiforthOptions {
        quota: enabled.then(|| quota.clone().into()),
        capture: Some(capture.clone()),
    };
    let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
        request.clone(),
        vec![range.clone()],
        store.clone(),
        StubAccessor::none(),
        Deadline::from_now(Duration::from_secs(300)),
        1024,
        false,
        page,
        keys,
        None,
        Arc::new(QuotaLimiter::default()),
        opts,
    )
    .unwrap();
    let result = block_on(runner.handle_request());
    drop(runner);
    assert_eq!(quota.in_use(), 0);
    (result, capture.take())
}

fn run_page(
    request: &DagRequest,
    store: &FixtureStorage,
    range: &KeyRange,
    page: Option<u64>,
    keys: Option<u64>,
    enabled: bool,
) -> Reply {
    let (result, routes) = submit_page(request, store, range, page, keys, enabled);
    let (response, range) = result.unwrap();
    assert!(!response.has_error());
    assert_eq!(response.get_warning_count(), 0);
    let last = routes.last().unwrap();
    let last_exec = request.get_executors().last().unwrap();
    assert_eq!(last["operator"], format!("{:?}", last_exec.get_tp()));
    let top = last_exec.get_tp() == ExecType::TypeTopN;
    let bypass = forwards(last_exec, page);
    let mut rows = decode(&response, request.get_output_offsets().len());
    if bypass {
        assert_eq!(last["plan_id"], "dag/1/page-forward");
        assert_eq!(last["children"], serde_json::json!(["dag/0"]));
        assert_eq!(last["limit"], last_exec.get_top_n().get_limit());
        assert_eq!(last["paging_size"], page.unwrap());
        assert!(last.get("reason").is_none());
    } else if top {
        assert_eq!(last["plan_id"], "dag/1");
        assert!(last.get("limit").is_none() && last.get("paging_size").is_none());
    }
    if top {
        let summaries = response.get_execution_summaries();
        assert_eq!(summaries.len(), 2);
        assert_eq!(summaries[1].get_num_produced_rows(), rows.len() as u64);
        if bypass {
            assert_eq!(
                summaries[0].get_num_iterations(),
                summaries[1].get_num_iterations()
            );
            assert_eq!(
                summaries[0].get_num_produced_rows(),
                summaries[1].get_num_produced_rows()
            );
        }
    } else if last_exec.get_tp() != ExecType::TypeStreamAgg {
        rows.sort_by_cached_key(Value::to_string);
    }
    Reply {
        routes,
        rows,
        range,
        scanned: response.get_output_counts().iter().sum(),
    }
}

#[test]
fn string_group_and_first() {
    for coll in [-45, -46] {
        let mut key = field(FieldTypeTp::VarChar, 20, 0);
        key.set_collate(coll);
        key.set_charset("utf8mb4".into());
        let fields = [key, field(FieldTypeTp::LongLong, 20, 0)];
        let mut first = Expr::default();
        first.set_tp(ExprType::First);
        first.set_agg_func_mode(tipb::AggFunctionMode::Partial1Mode);
        first.set_field_type(fields[1].clone());
        first.mut_children().push(column(1, &fields));
        let mut representative = first.clone();
        representative.set_field_type(fields[0].clone());
        representative.mut_children()[0] = column(0, &fields);
        let request = grouped(
            &fields,
            &[0],
            vec![
                count(literal(1)),
                first,
                representative,
                count(column(1, &fields)),
            ],
        );
        let input = vec![
            vec![Datum::Bytes(b"A".to_vec()), Datum::Null],
            vec![Datum::Bytes(b"a".to_vec()), Datum::I64(10)],
            vec![Datum::Bytes(b"B".to_vec()), Datum::I64(20)],
            vec![Datum::Bytes(b"B".to_vec()), Datum::I64(30)],
        ];
        let (store, range) = fixture_storage(&request, &input);
        for page in [None, Some(128), Some(1)] {
            let on = execute(&request, &store, &range, page, None, true);
            let off = execute(&request, &store, &range, page, None, false);
            assert_eq!(on.rows, off.rows);
            assert_eq!(on.range, off.range);
            assert_eq!(on.range.is_some(), page == Some(1));
            assert_eq!(on.scanned, 4);
            assert_eq!(on.rows.len(), if coll == -45 { 2 } else { 3 });
            if coll == -45 {
                assert!(on.rows.contains(&json!([2, null, "41", 1, "41"])));
            }
        }
    }
}

#[test]
fn whole_batch_before_resume() {
    let fields = [field(FieldTypeTp::LongLong, 20, 0)];
    let request = grouped(&fields, &[0], vec![count(literal(1))]);
    let input = (0..2049).map(|i| vec![Datum::I64(i)]).collect::<Vec<_>>();
    let (store, range) = fixture_storage(&request, &input);
    for page in [1, 128, 1023, 1024, 1025] {
        let expected = if page <= 1024 { 1024 } else { 2048 };
        let on = execute(&request, &store, &range, Some(page), None, true);
        let off = execute(&request, &store, &range, Some(page), None, false);
        assert_eq!(on.scanned, expected);
        assert_eq!(on.rows.len(), expected as usize);
        assert_eq!(on.rows, off.rows);
        assert_eq!(on.range, off.range);
        let mut suffix = range.clone();
        suffix.set_start(on.range.unwrap().upper_exclusive);
        let last = execute(&request, &store, &suffix, None, None, true);
        assert_eq!(last.scanned, 2049 - expected);
        assert_eq!(last.rows.len(), (2049 - expected) as usize);
        assert!(last.range.is_none());
        // Native may stop on an empty Remain at the key boundary (#124).
        let budget = execute(&request, &store, &range, None, Some(page), true);
        assert_eq!(budget.rows, on.rows);
        assert_eq!(budget.range, off.range);
    }
    let (store, range) = fixture_storage(&request, &input[..1024]);
    for page in [Some(1), None] {
        let exact = execute(&request, &store, &range, page, Some(1024), true);
        assert_eq!(exact.rows.len(), 1024);
        let mut suffix = range.clone();
        suffix.set_start(exact.range.unwrap().upper_exclusive);
        let empty = execute(&request, &store, &suffix, page, Some(1), true);
        assert!(empty.rows.is_empty() && empty.range.is_none());
        assert_eq!(empty.scanned, 0);
    }
}

/// Go plans a DISTINCT call as group keys without a call of their own.
#[test]
fn keys_without_calls_return_each_group_once() {
    let fields = [
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
    ];
    let input = [1, 2]
        .into_iter()
        .flat_map(|i| {
            [10, 20, 20]
                .into_iter()
                .map(move |x| vec![Datum::I64(i), Datum::I64(x)])
        })
        .collect::<Vec<_>>();
    let request = grouped(&fields, &[0, 1], vec![]);
    let (store, range) = fixture_storage(&request, &input);
    for page in [None, Some(1), Some(128)] {
        let on = execute(&request, &store, &range, page, None, true);
        let off = execute(&request, &store, &range, page, None, false);
        assert_eq!(
            on.rows,
            vec![
                json!([1, 10]),
                json!([1, 20]),
                json!([2, 10]),
                json!([2, 20])
            ]
        );
        assert_eq!(on.rows, off.rows);
        assert_eq!(on.range, off.range);
    }
}

/// A Partial1 call of `tp` over `arg` that returns `result`.
fn partial(tp: ExprType, arg: Expr, result: FieldType) -> Expr {
    let mut call = count(arg);
    call.set_tp(tp);
    call.set_field_type(result);
    call
}

/// Go sends one shape: Partial1 calls of the functions it can merge, with one
/// argument each, or keys. Anything else is the request's error under each
/// aggregation executor. TiForth never leaves it to native.
#[test]
fn a_shape_go_never_sends_fails_the_request() {
    use tipb::AggFunctionMode::{DedupMode, FinalMode, Partial2Mode};

    let fields = [
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
    ];
    let call = |tp| partial(tp, column(1, &fields), fields[1].clone());
    let edit = |tp, change: &dyn Fn(&mut Expr)| {
        let mut call = call(tp);
        change(&mut call);
        call
    };
    let mut double = field(FieldTypeTp::Double, 23, 0);
    double.set_decimal(-1);
    let shapes = [
        (
            edit(ExprType::Count, &|call| call.set_has_distinct(true)),
            "Count with DISTINCT",
        ),
        (
            edit(ExprType::SumInt, &|call| call.set_has_distinct(true)),
            "SumInt with DISTINCT",
        ),
        (
            edit(ExprType::Max, &|call| {
                let mut by = tipb::ByItem::default();
                by.set_expr(column(0, &fields));
                call.mut_order_by().push(by);
            }),
            "Max with ORDER BY",
        ),
        (
            edit(ExprType::Count, &|call| call.set_agg_func_mode(FinalMode)),
            "Count with FinalMode",
        ),
        (
            edit(ExprType::Min, &|call| call.set_agg_func_mode(Partial2Mode)),
            "Min with Partial2Mode",
        ),
        (
            edit(ExprType::Count, &|call| call.set_agg_func_mode(DedupMode)),
            "Count with DedupMode",
        ),
        (
            edit(ExprType::Count, &|call| call.clear_children()),
            "Count with 0 arguments",
        ),
        (
            edit(ExprType::First, &|call| {
                call.mut_children().push(column(0, &fields));
            }),
            "First with 2 arguments",
        ),
        (
            partial(ExprType::VarPop, column(1, &fields), double.clone()),
            "VarPop: ",
        ),
        (
            partial(ExprType::VarSamp, column(1, &fields), double),
            "VarSamp: ",
        ),
        (call(ExprType::GroupConcat), "GroupConcat: "),
    ];
    let keys: [&[usize]; 2] = [&[], &[0]];
    let mut requests: Vec<_> = shapes
        .into_iter()
        .flat_map(|(call, text)| {
            keys.map(|keys| {
                let request = grouped(&fields, keys, vec![call.clone()]);
                (request, format!("not a coprocessor aggregate: {text}"))
            })
        })
        .collect();
    requests.push((
        grouped(&fields, &[], vec![]),
        "an aggregation needs a key or a call".into(),
    ));
    let input = [vec![Datum::I64(1), Datum::I64(2)]];
    for (mut request, text) in requests {
        for tp in [ExecType::TypeAggregation, ExecType::TypeStreamAgg] {
            request.mut_executors()[1].set_tp(tp);
            let quota = Arc::new(MemoryQuota::new(1 << 20));
            let options = TiforthOptions {
                quota: Some(quota.clone().into()),
                capture: None,
            };
            let storage = fixture_storage(&request, &input);
            let Err(error) = try_fixture_runner(request.clone(), storage, options) else {
                panic!("{tp:?} ran: {text}")
            };
            let error = error.to_string();
            assert!(error.contains(&text), "{tp:?}: {error}");
            assert_eq!(quota.in_use(), 0);
        }
    }
}

/// A comparison is an integer argument, 0 or 1, for every function that takes
/// one, and a group key.
#[test]
fn comparisons_are_integer_arguments_and_keys() {
    let fields = [
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
    ];
    let above = || call(GtInt, column(1, &fields), literal(1));
    // typeInfer4Sum gives DECIMAL(1 + 21, 0), typeInfer4BitFuncs BIGINT(21)
    // UNSIGNED (pkg/expression/aggregation/base_func.go).
    let mut decimal = field(FieldTypeTp::NewDecimal, 22, FieldTypeFlag::BINARY.bits());
    decimal.set_decimal(0);
    let bigint = field(FieldTypeTp::LongLong, 20, FieldTypeFlag::BINARY.bits());
    let bits = field(
        FieldTypeTp::LongLong,
        21,
        (FieldTypeFlag::BINARY | FieldTypeFlag::UNSIGNED).bits(),
    );
    let own = above().get_field_type().clone();
    let calls: Vec<_> = [
        (ExprType::Sum, &decimal),
        (ExprType::Avg, &decimal),
        (ExprType::SumInt, &bigint),
        (ExprType::AggBitAnd, &bits),
        (ExprType::AggBitOr, &bits),
        (ExprType::AggBitXor, &bits),
        (ExprType::Min, &own),
        (ExprType::Max, &own),
        (ExprType::First, &own),
        (ExprType::Count, &bigint),
    ]
    .into_iter()
    .map(|(tp, result)| partial(tp, above(), result.clone()))
    .collect();
    // AVG returns its count and its sum.
    let width = calls.len() + 1;
    let row =
        |key, value: Option<i64>| vec![Datum::I64(key), value.map_or(Datum::Null, Datum::I64)];
    let small = [
        row(1, None),
        row(1, Some(2)),
        row(1, Some(5)),
        row(1, Some(0)),
        row(2, None),
    ];
    let large: Vec<_> = (0..2 * BATCH_MAX_SIZE as i64 + 1)
        .map(|i| row(i / 700, (i % 5 != 0).then_some(i % 3)))
        .collect();
    let two = json!({"decimal": "2"});
    let mixed = json!([two, 3, two, 2, 0, 1, 0, 0, 1, null, 3, 1]);
    let nulls = json!([null, 0, null, null, u64::MAX, 0, 0, null, null, null, 0, 2]);
    for (tp, keyed) in [
        (ExecType::TypeAggregation, true),
        (ExecType::TypeStreamAgg, true),
        (ExecType::TypeAggregation, false),
        (ExecType::TypeStreamAgg, false),
    ] {
        let keys: &[usize] = if keyed { &[0] } else { &[] };
        let mut request = grouped(&fields, keys, calls.clone());
        request.mut_executors()[1].set_tp(tp);
        request.set_output_offsets((0..(width + keys.len()) as u32).collect());
        for input in [&small[..], &small[..0], &large[..]] {
            let (store, range) = fixture_storage(&request, input);
            for page in [None, Some(1), Some(128)] {
                let off = execute(&request, &store, &range, page, None, false);
                let on = execute(&request, &store, &range, page, None, true);
                assert_eq!(on.rows, off.rows, "{tp:?} keyed={keyed} {page:?}");
                assert_eq!(on.range, off.range);
                assert_eq!(on.scanned, off.scanned);
                if input.is_empty() {
                    assert!(on.rows.is_empty());
                } else if input.len() == small.len() && keyed {
                    assert_eq!(on.rows.len(), 2);
                    assert!(on.rows.contains(&mixed), "{:?}", on.rows);
                    assert!(on.rows.contains(&nulls), "{:?}", on.rows);
                } else if input.len() == small.len() {
                    // The NULL of the second group changes nothing.
                    let row = &mixed.as_array().unwrap()[..width];
                    assert_eq!(on.rows, [json!(row)]);
                }
            }
        }
    }

    let mut request = grouped(&fields, &[0], vec![count(literal(1))]);
    request.mut_executors()[1].mut_aggregation().mut_group_by()[0] = above();
    let (store, range) = fixture_storage(&request, &small);
    for page in [None, Some(1), Some(128)] {
        let off = execute(&request, &store, &range, page, None, false);
        let on = execute(&request, &store, &range, page, None, true);
        assert_eq!(on.rows, off.rows);
        assert_eq!(
            on.rows,
            [json!([1, 0]), json!([2, 1]), json!([2, null])],
            "{page:?}"
        );
    }
}

/// A vector is a key, an extremum and a first row. Go orders vectors lane by
/// lane, a shorter one before its extension.
#[test]
fn vectors_are_keys_extrema_and_first_rows() {
    let mut vector = field(FieldTypeTp::TiDbVectorFloat32, -1, 0);
    vector.set_collate(63);
    vector.set_charset("binary".into());
    let fields = [field(FieldTypeTp::LongLong, 20, 0), vector.clone()];
    let extrema: Vec<_> = [ExprType::Min, ExprType::Max, ExprType::First]
        .into_iter()
        .map(|tp| partial(tp, column(1, &fields), vector.clone()))
        .collect();
    let cell = |lanes: &[f32]| {
        let value = tidb_query_datatype::codec::mysql::VectorFloat32::from_f32(lanes.to_vec());
        Datum::VectorFloat32(value.unwrap())
    };
    let input = [
        vec![Datum::I64(1), cell(&[2.0, 1.0])],
        vec![Datum::I64(1), Datum::Null],
        vec![Datum::I64(1), cell(&[2.0])],
        vec![Datum::I64(1), cell(&[2.0, 1.0])],
        vec![Datum::I64(2), Datum::Null],
    ];
    let long = json!({"vector": "[2,1]"});
    let short = json!({"vector": "[2]"});
    let grouped_rows = [json!([null, null, null, 2]), json!([short, long, long, 1])];
    let keys = [json!([1, short]), json!([2, null]), json!([2, long])];
    for (key, calls, expected) in [
        (0, extrema, &grouped_rows[..]),
        (1, vec![count(literal(1))], &keys[..]),
    ] {
        let request = grouped(&fields, &[key], calls);
        for rows in [&input[..], &input[..0]] {
            let (store, range) = fixture_storage(&request, rows);
            for page in [None, Some(1), Some(128)] {
                let off = execute(&request, &store, &range, page, None, false);
                let on = execute(&request, &store, &range, page, None, true);
                assert_eq!(on.rows, off.rows, "key {key} {page:?}");
                assert_eq!(on.range, off.range);
                if rows.is_empty() {
                    assert!(on.rows.is_empty());
                } else {
                    assert_eq!(on.rows, expected);
                }
            }
        }
    }
}

/// The sum that leaves BIGINT is condition 1690 with the text Go's
/// `types.AddInt64` and `types.AddUint64` give it.
#[test]
fn an_out_of_range_sum_int_keeps_its_condition() {
    let unsigned = FieldTypeFlag::UNSIGNED.bits();
    let fields = [
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, unsigned),
    ];
    let input = [
        vec![Datum::I64(7), Datum::I64(i64::MAX), Datum::U64(u64::MAX)],
        vec![Datum::I64(7), Datum::Null, Datum::Null],
        vec![Datum::I64(7), Datum::I64(1), Datum::U64(1)],
    ];
    for (slot, text) in [
        (
            1,
            "BIGINT value is out of range in '(9223372036854775807, 1)'",
        ),
        (
            2,
            "BIGINT UNSIGNED value is out of range in '(18446744073709551615, 1)'",
        ),
    ] {
        let declared = fields[slot].clone();
        let sum = partial(ExprType::SumInt, column(slot, &fields), declared);
        for (tp, keys) in [
            (ExecType::TypeAggregation, vec![0]),
            (ExecType::TypeStreamAgg, vec![0]),
            (ExecType::TypeStreamAgg, vec![]),
        ] {
            let mut request = grouped(&fields, &keys, vec![sum.clone()]);
            request.mut_executors()[1].set_tp(tp);
            let (store, range) = fixture_storage(&request, &input);
            for page in [None, Some(128)] {
                let [off, on] = [false, true].map(|enabled| {
                    let (result, _) = submit_page(&request, &store, &range, page, None, enabled);
                    let error = result.unwrap_err();
                    let tidb_query_common::error::ErrorInner::Evaluate(error) = *error.0 else {
                        panic!("expected an evaluation error")
                    };
                    crate::runner::evaluation_response(&error)
                });
                assert_eq!(off.get_error().get_code(), 1690);
                let mut expected = SelectResponse::default();
                expected.mut_error().set_code(1690);
                expected.mut_error().set_msg(text.into());
                assert_eq!(on, expected, "{tp:?} {keys:?} {page:?}");
            }
        }
    }
}

#[test]
fn integer_sum_and_avg_subtotals() {
    let fields = [
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, FieldTypeFlag::UNSIGNED.bits()),
    ];
    let input = vec![
        vec![Datum::I64(1), Datum::I64(i64::MIN), Datum::U64(u64::MAX)],
        vec![Datum::I64(2), Datum::Null, Datum::Null],
        vec![Datum::I64(1), Datum::I64(i64::MAX), Datum::U64(u64::MAX)],
    ];
    for mode in [
        None,
        Some(tipb::AggFunctionMode::CompleteMode),
        Some(tipb::AggFunctionMode::Partial1Mode),
    ] {
        let subtotal = |tp, slot| {
            let mut call = Expr::default();
            call.set_tp(tp);
            call.mut_field_type().set_tp(FieldTypeTp::NewDecimal as i32);
            if let Some(mode) = mode {
                call.set_agg_func_mode(mode);
                call.mut_field_type().set_flen(65);
                call.mut_field_type().set_decimal(0);
            }
            call.mut_children().push(column(slot, &fields));
            call
        };
        let mut request = grouped(
            &fields,
            &[0],
            vec![
                subtotal(ExprType::Sum, 1),
                subtotal(ExprType::Avg, 1),
                subtotal(ExprType::Sum, 2),
                subtotal(ExprType::Avg, 2),
            ],
        );
        request.set_output_offsets((0..7).collect());
        let (store, range) = fixture_storage(&request, &input);
        for computed in [false, true] {
            if computed {
                let mut key = call(ScalarFuncSig::PlusInt, column(0, &fields), literal(10));
                key.set_field_type(fields[0].clone());
                request.mut_executors()[1].mut_aggregation().mut_group_by()[0] = key;
            }
            let first = if computed { 11 } else { 1 };
            for page in [None, Some(128), Some(1)] {
                let off = execute(&request, &store, &range, page, None, false);
                let on = execute(&request, &store, &range, page, None, true);
                assert_eq!(on.rows, off.rows, "{mode:?} {computed} {page:?}");
                assert_eq!(on.range, off.range);
                assert_eq!(on.rows.len(), 2);
                assert!(on.rows.contains(&json!([
                    {"decimal":"-1"}, 2, {"decimal":"-1"},
                    {"decimal":"36893488147419103230"}, 2, {"decimal":"36893488147419103230"}, first
                ])));
                assert!(
                    on.rows
                        .contains(&json!([null, 0, null, null, 0, null, first + 1]))
                );
            }
        }
    }
}

#[test]
fn scalar_count_phase() {
    let fields = [field(FieldTypeTp::LongLong, 20, 0)];
    for mode in [
        None,
        Some(tipb::AggFunctionMode::CompleteMode),
        Some(tipb::AggFunctionMode::Partial1Mode),
    ] {
        let mut call = count(column(0, &fields));
        // DagSelect::aggr_col copies the input field onto the COUNT.
        call.set_field_type(fields[0].clone());
        if let Some(mode) = mode {
            call.set_agg_func_mode(mode);
        } else {
            call.clear_agg_func_mode();
        }
        let request = grouped(&fields, &[], vec![call]);
        for input in [
            vec![],
            vec![vec![Datum::Null]],
            vec![vec![Datum::I64(5)], vec![Datum::Null], vec![Datum::I64(7)]],
        ] {
            let (store, range) = fixture_storage(&request, &input);
            let off = execute(&request, &store, &range, None, None, false);
            let on = execute(&request, &store, &range, None, None, true);
            assert_eq!(on.rows, off.rows);
            let expected = match input.len() {
                0 => vec![],
                1 => vec![json!([0])],
                _ => vec![json!([2])],
            };
            assert_eq!(on.rows, expected);
            assert_eq!(on.scanned, input.len() as i64);
        }
    }
}

fn ordered(fields: &[FieldType], keys: &[(usize, bool)], limit: u64) -> DagRequest {
    let mut exec = Executor::default();
    exec.set_tp(ExecType::TypeTopN);
    for &(slot, desc) in keys {
        let mut by = tipb::ByItem::default();
        by.set_expr(column(slot, fields));
        by.set_desc(desc);
        exec.mut_top_n().mut_order_by().push(by);
    }
    exec.mut_top_n().set_limit(limit);
    let mut request = dag(vec![scan(fields), exec], (0..fields.len() as u32).collect());
    request.set_flags(482);
    request
}

#[test]
fn top_n_mixed_sort_and_payload() {
    let mut name = field(FieldTypeTp::VarChar, 20, 0);
    name.set_collate(-46);
    name.set_charset("utf8mb4".into());
    let fields = [
        field(FieldTypeTp::LongLong, 20, 0),
        name,
        field(FieldTypeTp::LongLong, 20, 0),
    ];
    let input = vec![
        vec![Datum::I64(2), Datum::Bytes(b"b".to_vec()), Datum::I64(10)],
        vec![Datum::I64(3), Datum::Bytes(b"a".to_vec()), Datum::Null],
        vec![Datum::I64(4), Datum::Null, Datum::I64(10)],
        vec![Datum::I64(1), Datum::Bytes(b"a".to_vec()), Datum::I64(10)],
    ];
    for n in [0, 2, 4, 5] {
        let request = ordered(&fields, &[(2, true), (1, false)], n);
        let (store, range) = fixture_storage(&request, &input);
        for page in [None, Some(128)] {
            let off = execute(&request, &store, &range, page, None, false);
            let on = execute(&request, &store, &range, page, None, true);
            assert_eq!(on.rows, off.rows);
            assert_eq!(on.scanned, if n == 0 { 0 } else { 4 });
            let expected = [
                json!([4, null, 10]),
                json!([1, "61", 10]),
                json!([2, "62", 10]),
                json!([3, "61", null]),
            ];
            assert_eq!(on.rows, &expected[..(n as usize).min(input.len())]);
        }
    }
}

#[test]
fn top_n_scan_and_handoff() {
    let fields = [field(FieldTypeTp::LongLong, 20, 0)];
    let input = (0..3073).map(|i| vec![Datum::I64(i)]).collect::<Vec<_>>();
    for n in [5, 1025] {
        let request = ordered(&fields, &[(0, true)], n);
        for data in [&input[..], &input[..0]] {
            let (store, range) = fixture_storage(&request, data);
            for page in [None, Some(n), Some(n - 1)] {
                let off = execute(&request, &store, &range, page, None, false);
                let on = execute(&request, &store, &range, page, None, true);
                assert_eq!(on.range, off.range);
                assert_eq!(on.scanned, off.scanned);
                assert_eq!(on.rows, off.rows);
                if page.is_none() && !data.is_empty() {
                    assert_eq!(on.rows.len(), n as usize);
                    assert_eq!(on.rows[0], json!([3072]));
                    assert_eq!(on.rows.last(), Some(&json!([3073 - n])));
                }
            }
        }
    }
}

#[test]
fn top_n_starts_sorting_when_the_page_can_hold_the_limit() {
    const ID: &str = "top_n_growing_page";
    let fields = [field(FieldTypeTp::LongLong, 20, 0)];
    let mut request = ordered(&fields, &[(0, true)], 5);
    request.mut_executors()[1].set_executor_id(ID.into());
    let input = (0..4097).map(|i| vec![Datum::I64(i)]).collect::<Vec<_>>();
    let (store, mut range) = fixture_storage(&request, &input);
    let mut next = 0;
    for size in [1, 2, 4, 8] {
        let forward = size < 5;
        let run = |enabled| {
            let watch = crate::tiforth_projection_test::observe(ID);
            let reply = execute(&request, &store, &range, Some(size), None, enabled);
            let trace = watch.trace.lock().unwrap();
            assert_eq!(trace.native, usize::from(!forward && !enabled));
            if !forward && enabled {
                assert_eq!(trace.opens, ["top_n"]);
            } else {
                assert!(trace.opens.is_empty());
            }
            for route in &reply.routes {
                eprintln!("TOP_N_PAGE {route}");
            }
            reply
        };
        let off = run(false);
        let on = run(true);
        assert_eq!(on.range, off.range);
        assert_eq!(on.scanned, off.scanned);
        assert_eq!(on.rows, off.rows);
        if forward {
            // The page budget never truncates a physical scan batch.
            assert!(on.scanned >= size as i64);
            let end = next + on.scanned;
            assert_eq!(on.rows, (next..end).map(|i| json!([i])).collect::<Vec<_>>());
            next = end;
            let resume = on.range.unwrap().upper_exclusive;
            assert!(resume.as_slice() > range.get_start());
            range.set_start(resume);
        } else {
            assert!(on.range.is_none());
            assert_eq!(next + on.scanned, 4097);
            assert_eq!(
                on.rows,
                (4092..4097).rev().map(|i| json!([i])).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn top_n_computed_key_is_not_payload() {
    let fields = [
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
    ];
    let mut request = ordered(&fields, &[(0, false)], 3);
    request.mut_executors()[1].mut_top_n().mut_order_by()[0].set_expr(call(
        PlusInt,
        column(0, &fields),
        column(1, &fields),
    ));
    let input = vec![
        vec![Datum::I64(1), Datum::I64(4)],
        vec![Datum::I64(3), Datum::I64(-1)],
        vec![Datum::I64(4), Datum::Null],
        vec![Datum::I64(2), Datum::I64(9)],
    ];
    let (store, range) = fixture_storage(&request, &input);
    for page in [None, Some(128)] {
        let on = execute(&request, &store, &range, page, None, true);
        let off = execute(&request, &store, &range, page, None, false);
        assert_eq!(on.rows, off.rows);
        assert_eq!(
            on.rows,
            vec![json!([4, null]), json!([3, -1]), json!([1, 4])]
        );
    }
}

#[test]
fn grouped_preserves_the_input_binding_refusal() {
    let fields = [field(FieldTypeTp::LongLong, 20, 0)];
    let mut ty = field(FieldTypeTp::VarChar, 16, 0);
    ty.set_charset("utf8mb4".into());
    ty.set_collate(-46);
    let mut hex = Expr::default();
    hex.set_tp(ExprType::ScalarFunc);
    hex.set_sig(ScalarFuncSig::HexIntArg);
    hex.set_field_type(ty);
    hex.mut_children().push(column(0, &fields));

    let mut key = grouped(&fields, &[0], vec![count(literal(1))]);
    key.mut_executors()[1].mut_aggregation().mut_group_by()[0] = hex.clone();
    let argument = grouped(&fields, &[0], vec![count(hex)]);
    let input = [vec![Datum::I64(10)], vec![Datum::I64(10)]];
    for request in [&key, &argument] {
        let (store, range) = fixture_storage(request, &input);
        for page in [None, Some(128)] {
            let off = run_page(request, &store, &range, page, None, false);
            let on = run_page(request, &store, &range, page, None, true);
            assert_eq!(on.rows, off.rows);
            assert_eq!(on.rows.len(), 1);
            assert_eq!(on.rows[0][0], 2);
            for (reply, why) in [(&off, "switch_off"), (&on, "unregistered:hexintarg")] {
                let node = reply.routes.last().unwrap();
                assert_eq!(node["engine"], "native", "{node}");
                assert_eq!(node["reason"], why, "{node}");
            }
        }
    }
}

#[test]
fn first_use_at_group_key_argument_and_sort_key() {
    let mut text = field(FieldTypeTp::VarChar, 20, 0);
    text.set_collate(-46);
    text.set_charset("utf8mb4".into());
    let fields = [field(FieldTypeTp::LongLong, 20, 0), text];
    for (shape, mut request) in [
        (
            "key",
            grouped(&fields, &[1], vec![count(column(0, &fields))]),
        ),
        (
            "argument",
            grouped(&fields, &[0], vec![count(column(1, &fields))]),
        ),
        ("order", ordered(&fields, &[(1, false)], 2)),
    ] {
        let guard = selection(vec![call(GtInt, column(0, &fields), literal(0))]);
        let end = request.mut_executors().pop().unwrap();
        request.mut_executors().push(guard);
        request.mut_executors().push(end);
        for keep in [false, true] {
            let input = vec![
                vec![Datum::I64(3), Datum::Bytes(b"z".to_vec())],
                vec![Datum::I64(if keep { 2 } else { 0 }), Datum::I64(7)],
                vec![Datum::I64(1), Datum::Bytes(b"a".to_vec())],
            ];
            let (store, range) = fixture_storage(&request, &input);
            let mut results = Vec::new();
            for enabled in [false, true] {
                let (reply, routes) = submit_page(&request, &store, &range, None, None, enabled);
                let engine = if enabled { "tiforth" } else { "native" };
                for route in &routes[1..] {
                    assert_eq!(route["engine"], engine, "{shape}: {routes:?}");
                }
                let result = reply
                    .map(|(response, token)| {
                        assert!(token.is_none() && !response.has_error());
                        let mut rows = decode(&response, 2);
                        if shape != "order" {
                            rows.sort_by_cached_key(Value::to_string);
                        }
                        rows
                    })
                    .map_err(|e| format!("{e:?}"));
                results.push(result);
            }
            assert_eq!(results[0], results[1], "{shape}, keep={keep}");
            if keep {
                assert!(
                    results[0]
                        .as_ref()
                        .unwrap_err()
                        .contains("Unsupported datum flag 8")
                );
            } else {
                assert_eq!(results[0].as_ref().unwrap().len(), 2);
            }
        }
    }
}

#[test]
fn bad_output_only_cell_follows_native_response_encoding() {
    let mut text = field(FieldTypeTp::VarString, 16, FieldTypeFlag::BINARY.bits());
    text.set_charset("binary".into());
    text.set_collate(63);
    let fields = [field(FieldTypeTp::LongLong, 20, 0), text];
    for encoding in [EncodeType::TypeDefault, EncodeType::TypeChunk] {
        for alias in [false, true] {
            let filter = selection(vec![call(GtInt, column(0, &fields), literal(0))]);
            let mut nodes = vec![scan(&fields), filter];
            if alias {
                nodes.push(project(vec![column(1, &fields)]));
            }
            let mut request = dag(nodes, vec![if alias { 0 } else { 1 }]);
            request.set_encode_type(encoding);
            let input = vec![vec![Datum::I64(1), Datum::I64(7)]];
            let (store, range) = fixture_storage(&request, &input);
            let mut replies = Vec::new();
            for enabled in [false, true] {
                let (reply, routes) = submit_page(&request, &store, &range, None, None, enabled);
                if enabled {
                    assert_eq!(routes[1]["engine"], "tiforth", "{routes:?}");
                }
                replies.push(
                    reply
                        .map(|(response, token)| {
                            assert!(token.is_none() && !response.has_error());
                            (
                                response.get_encode_type(),
                                response
                                    .get_chunks()
                                    .iter()
                                    .map(|c| c.get_rows_data().to_vec())
                                    .collect::<Vec<_>>(),
                            )
                        })
                        .map_err(|e| format!("{e:?}")),
                );
            }
            assert_eq!(replies[0], replies[1], "{encoding:?}, alias={alias}");
            if encoding == EncodeType::TypeDefault {
                assert!(replies[0].is_ok());
            }
        }
    }
}

/// The plan supplies the order. An expression can yield the same key on
/// both sides of a different key. StreamAgg must compare adjacent runs
/// and HashAgg must combine all rows for each key.
#[test]
fn grouping_computed_keys_preserves_native_runs() {
    let fields = [
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
    ];
    let input = vec![
        vec![Datum::I64(0), Datum::I64(0)],
        vec![Datum::I64(1), Datum::I64(0)],
        vec![Datum::I64(2), Datum::I64(-2)],
    ];
    for ordered in [false, true] {
        let mut key = call(PlusInt, column(0, &fields), column(1, &fields));
        key.set_field_type(fields[0].clone());
        let mut req = grouped(&fields, &[0], vec![count(column(0, &fields))]);
        let desc = &mut req.mut_executors()[1];
        desc.mut_aggregation().mut_group_by()[0] = key;
        if ordered {
            desc.set_tp(ExecType::TypeStreamAgg);
        }
        let (store, range) = fixture_storage(&req, &input);
        for enabled in [false, true] {
            let (result, routes) = submit_page(&req, &store, &range, None, None, enabled);
            let (reply, token) = result.unwrap();
            assert!(token.is_none() && !reply.has_error());
            assert_eq!(reply.get_warning_count(), 0);
            let mut rows = decode(&reply, 2);
            if ordered {
                assert_eq!(json!(rows), json!([[1, 0], [1, 1], [1, 0]]));
            } else {
                rows.sort_by_cached_key(Value::to_string);
                assert_eq!(json!(rows), json!([[1, 1], [2, 0]]));
            }
            assert_eq!(
                routes[1]["engine"],
                if enabled { "tiforth" } else { "native" },
                "{routes:?}"
            );
        }
    }
}

/// Native executors ignore a descriptor's `child`, which Go sets for TiFlash
/// only, and a Selection without conditions forwards its rows. TiForth does
/// the same and keeps every stage.
#[test]
fn child_descriptors_and_empty_selections_change_nothing() {
    let fields = [field(FieldTypeTp::LongLong, 20, 0)];
    let mut filter = selection(vec![]);
    filter.mut_selection().set_child(scan(&fields));
    let mut plus = call(PlusInt, column(0, &fields), literal(1));
    plus.set_field_type(fields[0].clone());
    let mut next = project(vec![plus]);
    next.mut_projection().set_child(filter.clone());
    let mut total =
        grouped(&fields, &[0], vec![count(column(0, &fields))]).get_executors()[1].clone();
    total.mut_aggregation().set_child(next.clone());
    let input: Vec<_> = [1, 1, 2].into_iter().map(|v| vec![Datum::I64(v)]).collect();
    for (stages, expected, summaries) in [
        (vec![filter.clone()], json!([[1], [1], [2]]), vec![3, 3]),
        (
            vec![next.clone(), filter.clone()],
            json!([[2], [2], [3]]),
            vec![3, 3, 3],
        ),
        (
            vec![filter.clone(), next, total, filter],
            json!([[1, 3], [2, 2]]),
            vec![3, 3, 3, 2, 2],
        ),
    ] {
        let width = expected[0].as_array().unwrap().len();
        let executors = std::iter::once(scan(&fields)).chain(stages).collect();
        let mut req = dag(executors, (0..width as u32).collect());
        req.set_flags(482);
        let (store, range) = fixture_storage(&req, &input);
        for enabled in [false, true] {
            let (result, routes) = submit_page(&req, &store, &range, None, None, enabled);
            let (reply, next) = result.unwrap();
            assert!(next.is_none() && !reply.has_error());
            let mut rows = decode(&reply, width);
            rows.sort_by_cached_key(Value::to_string);
            assert_eq!(json!(rows), expected, "{routes:?}");
            let produced: Vec<_> = reply
                .get_execution_summaries()
                .iter()
                .map(|s| s.get_num_produced_rows())
                .collect();
            assert_eq!(produced, summaries, "{routes:?}");
            let engine = if enabled { "tiforth" } else { "native" };
            for route in &routes[1..] {
                assert_eq!(route["engine"], engine, "{routes:?}");
            }
        }
    }
}

/// A run can cross a physical range boundary, including on a reverse scan.
/// The second projected value is the key. Repeating it must preserve both
/// output positions. A computed nullable argument reuses the value column.
#[test]
fn ordered_projection_preserves_runs_across_reverse_ranges() {
    let fields = [
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
    ];
    let input = vec![
        vec![Datum::I64(10), Datum::I64(1)],
        vec![Datum::I64(20), Datum::I64(2)],
        vec![Datum::Null, Datum::I64(2)],
        vec![Datum::I64(40), Datum::I64(3)],
        vec![Datum::I64(50), Datum::Null],
    ];
    let mut arg = call(PlusInt, column(0, &fields), literal(1));
    arg.set_field_type(fields[0].clone());
    for calls in [vec![], vec![count(arg)]] {
        let width = 2 + calls.len();
        let mut req = grouped(&fields, &[1, 1], calls);
        req.mut_executors()[0].mut_tbl_scan().set_desc(true);
        req.mut_executors()[1].set_tp(ExecType::TypeStreamAgg);
        let projection = project(vec![column(0, &fields), column(1, &fields)]);
        let mut chain: Vec<Executor> = req.take_executors().into();
        chain.insert(1, projection);
        req.set_executors(chain.into());
        let (store, mut lower) = fixture_storage(&req, &input);
        let mut upper = lower.clone();
        let split = table::encode_row_key(41, 2);
        lower.set_end(split.clone());
        upper.set_start(split);
        for enabled in [false, true] {
            let capture = RouteCapture::new("runs:1".into(), "dag".into());
            let quota = Arc::new(MemoryQuota::new(64 << 20));
            let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
                req.clone(),
                vec![lower.clone(), upper.clone()],
                store.clone(),
                StubAccessor::none(),
                Deadline::from_now(Duration::from_secs(300)),
                1024,
                false,
                None,
                None,
                None,
                Arc::new(QuotaLimiter::default()),
                TiforthOptions {
                    quota: enabled.then(|| quota.clone().into()),
                    capture: Some(capture.clone()),
                },
            )
            .unwrap();
            let (response, resume) = block_on(runner.handle_request()).unwrap();
            drop(runner);
            assert_eq!(quota.in_use(), 0);
            assert!(resume.is_none() && !response.has_error());
            assert_eq!(response.get_warning_count(), 0);
            let expected = if width == 3 {
                json!([[1, null, null], [1, 3, 3], [1, 2, 2], [1, 1, 1]])
            } else {
                json!([[null, null], [3, 3], [2, 2], [1, 1]])
            };
            assert_eq!(json!(decode(&response, width)), expected);
            let routes = capture.take();
            assert_eq!(
                routes.last().unwrap()["engine"],
                if enabled { "tiforth" } else { "native" },
                "{routes:?}"
            );
        }
    }
}

#[test]
fn ordered_and_scalar_integer_subtotals_match_native() {
    let fields = [
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, FieldTypeFlag::UNSIGNED.bits()),
    ];
    let input = [
        vec![Datum::I64(1), Datum::I64(i64::MIN), Datum::U64(u64::MAX)],
        vec![Datum::I64(1), Datum::I64(i64::MAX), Datum::U64(u64::MAX)],
        vec![Datum::I64(2), Datum::Null, Datum::Null],
    ];
    let subtotal = |tp, slot| {
        let mut f = field(FieldTypeTp::NewDecimal, 41, FieldTypeFlag::BINARY.bits());
        f.set_decimal(0);
        let mut arg = call(PlusInt, column(slot, &fields), literal(0));
        arg.set_field_type(fields[slot].clone());
        let mut expr = Expr::default();
        expr.set_tp(tp);
        expr.set_field_type(f);
        expr.set_agg_func_mode(tipb::AggFunctionMode::Partial1Mode);
        expr.mut_children().push(if slot == 1 {
            arg
        } else {
            column(slot, &fields)
        });
        expr
    };
    for keys in [vec![], vec![0]] {
        let mut request = grouped(
            &fields,
            &keys,
            vec![
                subtotal(ExprType::Sum, 1),
                subtotal(ExprType::Avg, 1),
                subtotal(ExprType::Sum, 2),
                subtotal(ExprType::Avg, 2),
            ],
        );
        request.mut_executors()[1].set_tp(ExecType::TypeStreamAgg);
        request.set_output_offsets((0..6 + keys.len() as u32).collect());
        for rows in [&input[..], &input[2..], &input[..0]] {
            let (store, range) = fixture_storage(&request, rows);
            let (native, _) = submit_page(&request, &store, &range, None, None, false);
            let (enabled, routes) = submit_page(&request, &store, &range, None, None, true);
            let (native, _) = native.unwrap();
            let (enabled, _) = enabled.unwrap();
            assert!(!native.has_error() && !enabled.has_error());
            assert_eq!(native.get_warning_count(), 0);
            assert_eq!(enabled.get_warning_count(), 0);
            assert_eq!(native.get_warnings(), enabled.get_warnings());
            assert_eq!(routes.last().unwrap()["engine"], "tiforth", "{routes:?}");
            let width = 6 + keys.len();
            let actual = decode(&enabled, width);
            assert_eq!(actual, decode(&native, width));
            if rows.is_empty() {
                assert!(actual.is_empty());
            } else if rows.len() == 1 {
                assert_eq!(
                    actual[0].as_array().unwrap()[..6],
                    [
                        Value::Null,
                        json!(0),
                        Value::Null,
                        Value::Null,
                        json!(0),
                        Value::Null
                    ]
                );
            } else {
                assert_eq!(actual[0][0], json!({"decimal":"-1"}));
                assert_eq!(actual[0][3], json!({"decimal":"36893488147419103230"}));
                assert_eq!(actual[0][1], 2);
                assert_eq!(actual[0][4], 2);
                assert_eq!(actual[0][2], actual[0][0]);
                assert_eq!(actual[0][5], actual[0][3]);
            }
        }
    }
}

/// A constant COUNT reads no physical array. A zero-column Arrow batch
/// must still carry its row count, including after a scan batch boundary.
#[test]
fn scalar_constant_counts_keep_rows_without_projected_arrays() {
    let fields = [field(FieldTypeTp::LongLong, 20, 0)];
    let mut null = Expr::default();
    null.set_tp(ExprType::Null);
    null.set_field_type(field(FieldTypeTp::Null, 0, 0));
    let mut request = grouped(&fields, &[], vec![count(literal(1)), count(null)]);
    let input = vec![vec![Datum::Null]; BATCH_MAX_SIZE + 7];
    for ty in [ExecType::TypeAggregation, ExecType::TypeStreamAgg] {
        request.mut_executors()[1].set_tp(ty);
        for rows in [&input[..], &input[..1], &input[..0]] {
            let (store, range) = fixture_storage(&request, rows);
            let off = execute(&request, &store, &range, None, None, false);
            let on = execute(&request, &store, &range, None, None, true);
            assert_eq!(on.rows, off.rows);
            assert_eq!(on.scanned, off.scanned);
            if rows.is_empty() {
                assert!(on.rows.is_empty());
            } else {
                assert_eq!(on.rows, [json!([rows.len(), 0])]);
            }
        }
    }
}

/// A refusal while binding a key or argument stays with that expression.
#[test]
fn scalar_and_stream_preserve_expression_and_page_refusals() {
    let fields = [field(FieldTypeTp::LongLong, 20, 0)];
    let mut ty = field(FieldTypeTp::VarChar, 16, 0);
    ty.set_charset("utf8mb4".into());
    ty.set_collate(-46);
    let mut hex = Expr::default();
    hex.set_tp(ExprType::ScalarFunc);
    hex.set_sig(ScalarFuncSig::HexIntArg);
    hex.set_field_type(ty);
    hex.mut_children().push(column(0, &fields));
    let input = [vec![Datum::I64(10)], vec![Datum::I64(10)]];
    let mut keyed = grouped(&fields, &[0], vec![count(literal(1))]);
    keyed.mut_executors()[1].set_tp(ExecType::TypeStreamAgg);
    keyed.mut_executors()[1].mut_aggregation().mut_group_by()[0] = hex.clone();
    let scalar = grouped(&fields, &[], vec![count(hex)]);
    for request in [&keyed, &scalar] {
        let (store, range) = fixture_storage(request, &input);
        for (page, keys, why) in [
            (None, None, "unregistered:hexintarg"),
            (Some(1), None, "unregistered:hexintarg"),
            (None, Some(1), "unregistered:hexintarg"),
        ] {
            let off = run_page(request, &store, &range, page, keys, false);
            let on = run_page(request, &store, &range, page, keys, true);
            assert_eq!(on.rows, off.rows);
            assert_eq!(on.range, off.range);
            assert_eq!(on.scanned, off.scanned);
            let node = on.routes.last().unwrap();
            assert_eq!(node["engine"], "native", "{node}");
            assert_eq!(node["reason"], why, "{node}");
        }
    }
}

#[test]
fn aggregate_resume_keeps_the_open_group() {
    let fields = [field(FieldTypeTp::LongLong, 20, 0)];
    // Run 341 starts with the last row of the first complete scan batch.
    // Key 682 spans the second boundary. A single scalar spans both.
    let input = (0..2049)
        .map(|i| vec![Datum::I64(i / 3)])
        .collect::<Vec<_>>();
    for scalar in [false, true] {
        let keys: &[usize] = if scalar { &[] } else { &[0] };
        let mut req = grouped(&fields, keys, vec![count(column(0, &fields))]);
        req.mut_executors()[1].set_tp(ExecType::TypeStreamAgg);
        for desc in [false, true] {
            req.mut_executors()[0].mut_tbl_scan().set_desc(desc);
            let (store, range) = fixture_storage(&req, &input);
            let check = |limit, max| {
                let mut suffix = range.clone();
                let mut total = 0i64;
                let mut groups = std::collections::BTreeMap::<i64, i64>::new();
                let mut pages = 0;
                loop {
                    let on = execute(&req, &store, &suffix, limit, max, true);
                    let off = execute(&req, &store, &suffix, limit, max, false);
                    assert_eq!(on.scanned, off.scanned);
                    assert_eq!(on.range, off.range);
                    let mut rows = on.rows;
                    if max.is_some() && on.range.is_some() && limit.is_none() {
                        // #124. The runner may stop native aggregation on Remain
                        // before the still open group reaches the response.
                        assert_eq!(rows.len(), off.rows.len() + 1);
                        let count = rows.iter().map(|row| row[0].as_i64().unwrap()).sum::<i64>();
                        assert_eq!(count, on.scanned);
                        assert_eq!(&rows[..off.rows.len()], &off.rows);
                    } else {
                        assert_eq!(
                            rows, off.rows,
                            "scalar={scalar} desc={desc} limit={limit:?} page={pages}"
                        );
                    }
                    for row in rows.drain(..) {
                        let count = row[0].as_i64().unwrap();
                        total += count;
                        if !scalar {
                            *groups.entry(row[1].as_i64().unwrap()).or_default() += count;
                        }
                    }
                    pages += 1;
                    assert!(pages <= 4);
                    let Some(span) = on.range else { break };
                    if desc {
                        assert!(span.lower_inclusive.as_slice() < suffix.get_end());
                        suffix.set_end(span.lower_inclusive);
                    } else {
                        assert!(span.upper_exclusive.as_slice() > suffix.get_start());
                        suffix.set_start(span.upper_exclusive);
                    }
                    // A page budget also fires at natural EOF. A range
                    // covering the last key leaves no valid suffix.
                    assert!(suffix.get_start() <= suffix.get_end());
                    if suffix.get_start() == suffix.get_end() {
                        break;
                    }
                }
                assert_eq!(total, 2049);
                if !scalar {
                    assert_eq!(groups.len(), 683);
                    assert!(groups.values().all(|&v| v == 3));
                }
            };
            for limit in [1, 342, 343, 683, 684] {
                check(Some(limit), None);
            }
            check(None, Some(1024));
            check(Some(1), Some(1));
        }
        let (empty, range) = fixture_storage(&req, &[]);
        for enabled in [false, true] {
            let result = execute(&req, &empty, &range, Some(1), None, enabled);
            assert!(result.rows.is_empty() && result.range.is_none());
        }
    }
}

// Results of sinks are BP sources. Check the original slots as well as
// the rows, so a return to TiKV columns between two BP plans fails here.
#[test]
fn adjacent_sinks_share_one_result_channel_chain() {
    let key = field(FieldTypeTp::LongLong, 20, FieldTypeFlag::BINARY.bits());
    let fields = [key.clone()];
    let subtotal = field(FieldTypeTp::LongLong, 20, FieldTypeFlag::UNSIGNED.bits());
    let groups = [subtotal, key];
    let aggregate =
        grouped(&fields, &[0], vec![count(column(0, &fields))]).get_executors()[1].clone();
    let mut runs = aggregate.clone();
    runs.set_tp(ExecType::TypeStreamAgg);
    let sort = ordered(&groups, &[(1, true)], 2).get_executors()[1].clone();
    let first = ordered(&fields, &[(0, false)], 5).get_executors()[1].clone();
    let scalar = grouped(&groups, &[], vec![count(column(1, &groups))]).get_executors()[1].clone();
    let keys = project(vec![column(1, &groups)]);
    let mut limit = Executor::default();
    limit.set_tp(ExecType::TypeLimit);
    limit.mut_limit().set_limit(1);
    let mut zero = limit.clone();
    zero.mut_limit().set_limit(0);
    let mut empty = sort.clone();
    empty.mut_top_n().set_limit(0);
    let rows: Vec<_> = [1, 1, 2, 2, 3, 3]
        .into_iter()
        .map(|k| vec![Datum::I64(k)])
        .collect();
    for (stages, expected, summaries) in [
        (
            vec![aggregate.clone(), sort.clone()],
            vec![json!([2, 3]), json!([2, 2])],
            vec![3, 2],
        ),
        (
            vec![first, runs.clone(), sort.clone()],
            vec![json!([1, 3]), json!([2, 2])],
            vec![5, 3, 2],
        ),
        (
            vec![aggregate.clone(), keys, aggregate.clone(), sort.clone()],
            vec![json!([1, 3]), json!([1, 2])],
            vec![3, 3, 3, 2],
        ),
        (
            vec![aggregate.clone(), scalar.clone()],
            vec![json!([3])],
            vec![3, 1],
        ),
        (vec![runs, limit, scalar], vec![json!([1])], vec![3, 1, 1]),
        (vec![aggregate.clone(), zero, sort], vec![], vec![0, 0, 0]),
        (vec![aggregate, empty], vec![], vec![0, 0]),
    ] {
        let width = if stages.last().unwrap().get_tp() == ExecType::TypeTopN {
            2
        } else {
            1
        };
        let mut req = dag(
            std::iter::once(scan(&fields)).chain(stages).collect(),
            (0..width).collect(),
        );
        req.set_flags(482);
        let (store, range) = fixture_storage(&req, &rows);
        let (result, routes) = submit_page(&req, &store, &range, None, None, true);
        let (reply, next) = result.unwrap();
        assert!(next.is_none());
        assert!(!reply.has_error(), "{:?}", reply.get_error());
        assert_eq!(reply.get_warning_count(), 0);
        assert_eq!(decode(&reply, width as usize), expected, "{routes:?}");
        assert_eq!(routes.len(), summaries.len() + 1);
        let root = format!("dag/{}", summaries.len());
        for (slot, route) in routes.iter().enumerate().skip(1) {
            assert_eq!(route["engine"], "tiforth", "{routes:?}");
            assert_eq!(route["plan_id"], format!("dag/{slot}"));
            assert_eq!(route.get("folded_into").unwrap_or(&route["plan_id"]), &root);
        }
        let counts: Vec<_> = reply
            .get_execution_summaries()
            .iter()
            .skip(1)
            .map(|s| s.get_num_produced_rows())
            .collect();
        assert_eq!(counts, summaries, "{routes:?}");
    }
}

/// The summary counts the batches that each executor returned. TiForth
/// returns the batches of native, with one difference. Native returns all
/// groups of a HashAgg in one batch. TiForth returns them in pages of up to
/// `BATCH_MAX_SIZE`: all of them at once, beside the state of the groups,
/// would raise the peak memory. Each page after the first is one more
/// iteration of the aggregate and of the executors behind it.
#[test]
fn every_executor_counts_the_iterations_of_native() {
    let integer = field(FieldTypeTp::LongLong, 20, FieldTypeFlag::NOT_NULL.bits());
    let fields = [integer.clone(), integer.clone()];
    // Three rows in each group.
    let hash = grouped(&fields, &[1], vec![count(literal(1))]).get_executors()[1].clone();
    let mut runs = hash.clone();
    runs.set_tp(ExecType::TypeStreamAgg);
    let scalar = grouped(&fields, &[], vec![count(literal(1))]).get_executors()[1].clone();
    let top = |limit| ordered(&fields, &[(0, true)], limit).get_executors()[1].clone();
    let counts = field(FieldTypeTp::LongLong, 20, FieldTypeFlag::UNSIGNED.bits());
    let groups = [counts, integer];
    let keys = project(vec![column(1, &groups)]);
    let sort = |limit| ordered(&groups, &[(1, true)], limit).get_executors()[1].clone();
    let filter = selection(vec![call(NeInt, column(0, &fields), literal(7))]);
    let limit = |rows| {
        let mut exec = Executor::default();
        exec.set_tp(ExecType::TypeLimit);
        exec.mut_limit().set_limit(rows);
        exec
    };
    let mut differences = Vec::new();
    // Beside the executors, the first one that returns groups page by page.
    for (stages, first_paged) in [
        (vec![hash.clone()], Some(1)),
        (vec![filter.clone(), hash.clone()], Some(2)),
        (vec![hash.clone(), keys.clone()], Some(1)),
        (vec![hash.clone(), sort(5)], None),
        (vec![hash.clone(), sort(5000)], None),
        (vec![hash, limit(4)], None),
        (vec![runs.clone()], None),
        (vec![filter.clone(), runs.clone(), keys], None),
        (vec![runs, limit(4)], None),
        (vec![scalar], None),
        (vec![top(5)], None),
        (vec![filter.clone(), top(5)], None),
        (vec![top(2000)], None),
        (vec![filter, limit(100)], None),
    ] {
        let kinds: Vec<_> = stages.iter().map(|exec| exec.get_tp()).collect();
        let mut request = dag(
            std::iter::once(scan(&fields)).chain(stages).collect(),
            vec![0],
        );
        request.set_flags(482);
        let sorts_groups = kinds == [ExecType::TypeAggregation, ExecType::TypeTopN];
        let mut below = request.clone();
        below.mut_executors().pop();
        // No row, less than one scan batch, a full one, several of them, one
        // full page of groups, one group more, and three pages.
        for rows in [0, 20, 32, 200, 3072, 3073, 9000] {
            if sorts_groups && rows > 3 * BATCH_MAX_SIZE as i64 {
                // Native panics when a TopN gets more groups in one batch.
                continue;
            }
            let input: Vec<_> = (0..rows)
                .map(|i| vec![Datum::I64(i), Datum::I64(i / 3)])
                .collect();
            let (store, range) = fixture_storage(&request, &input);
            for (page, max_keys) in [
                (None, None),
                (Some(5), None),
                (Some(64), None),
                (Some(4096), None),
                (None, Some(32)),
                (None, Some(33)),
            ] {
                let run = |enabled| {
                    let (result, routes) =
                        submit_page(&request, &store, &range, page, max_keys, enabled);
                    let (response, resume) = result.unwrap();
                    assert!(!response.has_error());
                    let iterations: Vec<_> = response
                        .get_execution_summaries()
                        .iter()
                        .map(|summary| summary.get_num_iterations())
                        .collect();
                    (iterations, resume, routes)
                };
                let case = format!("{kinds:?}, {rows} rows, page {page:?}, keys {max_keys:?}");
                let (mut expected, mut native_resume, _) = run(false);
                let (iterations, resume, routes) = run(true);
                if page.is_none() && max_keys.is_none() {
                    let mut above_scan = routes.iter().skip(1);
                    assert!(above_scan.all(|r| r["engine"] == "tiforth"), "{case}");
                    let pages = (rows as u64).div_ceil(3).div_ceil(BATCH_MAX_SIZE as u64);
                    for calls in &mut expected[first_paged.unwrap_or(kinds.len() + 1)..] {
                        *calls += pages.saturating_sub(1);
                    }
                }
                match kinds[..] {
                    // Native reports the end of the scan even if the HashAgg
                    // stopped at the page, and the rows behind the page are
                    // never read. TiForth hands back what is left, as native
                    // does without the TopN.
                    [ExecType::TypeAggregation, ExecType::TypeTopN] => {
                        let (groups, _) =
                            submit_page(&below, &store, &range, page, max_keys, false);
                        native_resume = groups.unwrap().1;
                    }
                    // At the key budget native drops the groups and asks for
                    // more. In TiForth the LIMIT has its rows.
                    [ExecType::TypeAggregation, ExecType::TypeLimit] if max_keys.is_some() => {
                        native_resume = None;
                    }
                    _ => {}
                }
                if (&iterations, &resume) != (&expected, &native_resume) {
                    differences.push(format!(
                        "{case}: {iterations:?} {resume:?}, expected {expected:?} {native_resume:?}"
                    ));
                }
            }
        }
    }
    assert!(differences.is_empty(), "{differences:#?}");
}
