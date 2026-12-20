// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Equivalent Endpoint DAGs constructed from the two upstream MockExecutor
//! inputs. The upstream unit tests do not construct Endpoint requests.

use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use concurrency_manager::ConcurrencyManager;
use protobuf::Message;
use resource_metering::ResourceTagFactory;
use serde_json::{Value, json};
use test_coprocessor::{
    ColumnBuilder, DagSelect, ProductTable, Store, Table, TableBuilder, handle_request,
    init_data_with_details, offset_for_column,
};
use tidb_query_datatype::{FieldTypeTp, codec::Datum};
use tidb_query_executors::tiforth_projection_test::observe;
use tikv::{
    config::CoprReadPoolConfig,
    coprocessor::{Endpoint, readpool_impl},
    read_pool::ReadPool,
    server::Config,
};
use tikv_kv::RocksEngine;
use tikv_util::{
    memory::MemoryQuota,
    quota_limiter::QuotaLimiter,
    thread_group::{self, GroupProperties},
};
use tipb::{AggFunctionMode, ExecType, Executor, Expr, ExprType, ScalarFuncSig, SelectResponse};
use tipb_helper::ExprDefBuilder;

use super::test_tiforth_count::count_request;

fn endpoint_with_config(store: &Store<RocksEngine>, config: Config) -> Endpoint<RocksEngine> {
    thread_group::set_properties(Some(GroupProperties::default()));
    let pool = ReadPool::from(readpool_impl::build_read_pool_for_test(
        &CoprReadPoolConfig::default_for_test(),
        store.get_engine(),
    ));
    Endpoint::new(
        &config,
        pool.handle(),
        ConcurrencyManager::new_for_test(1.into()),
        ResourceTagFactory::new_for_test(),
        Arc::new(QuotaLimiter::default()),
        None,
    )
}

fn assert_refunded(quota: &MemoryQuota) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while quota.in_use() != 0 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(quota.in_use(), 0);
}

#[derive(Clone, Copy)]
enum Case {
    Original,
    SwappedCounts,
    AvgOnly,
    FirstError,
    EmptySelection,
    Complete,
    Implicit,
}

fn request(table: &Table, id: &str, constant: bool, case: Case) -> kvproto::coprocessor::Request {
    use FieldTypeTp::{Double, LongLong};
    let width = if matches!(case, Case::AvgOnly) { 3 } else { 5 };
    let mut dag = DagSelect::from(table).output_offsets(Some((0..width).collect()));
    // The test table builder stores row values from Datum and only builds
    // BIGINT/VARCHAR metadata. Set the real input types in the scan DAG.
    let [a, b, selected] = {
        let columns = dag.execs[0].mut_tbl_scan().mut_columns();
        let offsets =
            ["a", "b", "selected"].map(|name| offset_for_column(columns, table[name].id) as usize);
        columns[offsets[0]].set_tp(Double as i32);
        columns[offsets[1]].set_tp(Double as i32);
        offsets
    };
    let col = ExprDefBuilder::column_ref;
    let mut selection = Executor::default();
    selection.set_tp(ExecType::TypeSelection);
    selection.mut_selection().mut_conditions().push(
        ExprDefBuilder::scalar_func(ScalarFuncSig::EqInt, LongLong)
            .push_child(col(selected, LongLong))
            .push_child(ExprDefBuilder::constant_int(1))
            .build(),
    );
    dag.execs.push(selection);

    let real_add = |lhs, rhs| {
        ExprDefBuilder::scalar_func(ScalarFuncSig::PlusReal, Double)
            .push_child(lhs)
            .push_child(rhs)
            .build()
    };
    let key = if constant {
        ExprDefBuilder::constant_int(1).build()
    } else {
        real_add(col(a, Double), col(b, Double))
    };
    let count_addend = if matches!(case, Case::FirstError) {
        1.7e308
    } else {
        5.0
    };
    let count_arg = real_add(col(b, Double), ExprDefBuilder::constant_real(count_addend));
    let phase = if matches!(case, Case::Complete) {
        AggFunctionMode::CompleteMode
    } else {
        AggFunctionMode::Partial1Mode
    };
    let call = |fun, ty, arg| {
        let mut expr = ExprDefBuilder::aggr_func(fun, ty).push_child(arg).build();
        if matches!(case, Case::Implicit) {
            expr.clear_agg_func_mode();
        } else {
            expr.set_agg_func_mode(phase);
        }
        expr
    };
    let mut aggregate = Executor::default();
    aggregate.set_tp(ExecType::TypeAggregation);
    aggregate.set_executor_id(id.into());
    aggregate.mut_aggregation().mut_group_by().push(key);
    let count_rows = call(
        ExprType::Count,
        LongLong,
        ExprDefBuilder::constant_int(1).build(),
    );
    let count_value = call(ExprType::Count, LongLong, count_arg);
    let avg = call(ExprType::Avg, Double, col(a, Double).build());
    let calls = match case {
        Case::SwappedCounts => vec![count_value, count_rows, avg],
        Case::AvgOnly => vec![avg],
        _ => vec![count_rows, count_value, avg],
    };
    aggregate.mut_aggregation().set_agg_func(calls.into());
    dag.execs.push(aggregate);
    dag.build()
}

fn datum(value: &Value) -> Datum {
    value.as_f64().map_or(Datum::Null, Datum::F64)
}

fn read_rows(result: &mut SelectResponse, width: usize) -> Vec<Value> {
    let value = |cell: &Datum| match cell {
        Datum::Null => Value::Null,
        Datum::I64(value) => json!(value),
        Datum::U64(value) => json!(value),
        Datum::F64(value) => json!(value),
        _ => panic!("unexpected HashAgg output {cell:?}"),
    };
    let mut rows = test_coprocessor::DagChunkSpliter::new(result.take_chunks().into(), width)
        .map(|row| Value::Array(row.iter().map(value).collect()))
        .collect::<Vec<_>>();
    rows.sort_by_cached_key(Value::to_string);
    rows
}

fn count_paging() -> Vec<Value> {
    let product = ProductTable::new();
    let id = "prepared_hash_agg_count_paging";
    let endpoints = [false, true].map(|enabled| {
        let config = Config {
            end_point_enable_tiforth: enabled,
            end_point_tiforth_task_count: task_count(),
            ..Default::default()
        };
        let engine = tikv::storage::TestEngineBuilder::new().build().unwrap();
        init_data_with_details(
            kvproto::kvrpcpb::Context::default(),
            engine,
            &product,
            &[(1, None, 7), (2, None, 7)],
            true,
            &config,
        )
        .1
    });
    let mut request = count_request(&product, true);
    let mut dag = tipb::DagRequest::default();
    dag.merge_from_bytes(request.get_data()).unwrap();
    dag.mut_executors()
        .last_mut()
        .unwrap()
        .set_executor_id(id.into());
    request.set_data(dag.write_to_bytes().unwrap());
    request.set_paging_size(1);
    let mut arms = Vec::new();
    for (enabled, endpoint) in [false, true].into_iter().zip(&endpoints) {
        let trace = observe(id);
        let response = handle_request(endpoint, request.clone());
        assert!(!response.has_region_error());
        assert!(response.get_other_error().is_empty(), "{response:?}");
        let mut result = SelectResponse::default();
        result.merge_from_bytes(response.get_data()).unwrap();
        assert!(!result.has_error());
        assert!(result.get_warnings().is_empty());
        let rows = test_coprocessor::DagChunkSpliter::new(result.take_chunks().into(), 2)
            .map(|row| match row.as_slice() {
                [Datum::I64(key), Datum::U64(count)] => (*key, *count),
                _ => panic!("unexpected native COUNT page {row:?}"),
            })
            .collect::<Vec<_>>();
        assert_eq!(rows, [(7, 2)]);
        assert_refunded(endpoint.memory_quota_for_test());
        assert_refunded(endpoint.tiforth_memory_quota_for_test());
        let logged = trace.trace.lock().unwrap();
        if enabled {
            assert_eq!(logged.opens, ["hash_agg"]);
        } else {
            assert!(logged.opens.is_empty());
        }
        assert_eq!(logged.count_native, usize::from(!enabled));
        arms.push(json!({"enabled": enabled, "rows": rows, "native": logged.count_native,
                         "opens": logged.opens, "remaining_quota": endpoint.memory_quota_for_test().in_use()}));
    }
    arms
}

fn declared_sums(packet: &kvproto::coprocessor::Request) -> Vec<u8> {
    fn declare(expr: &mut Expr) {
        assert_eq!(expr.get_sig(), ScalarFuncSig::PlusReal);
        let field = expr.mut_field_type();
        assert_eq!(field.get_tp(), FieldTypeTp::Double as i32);
        assert!(!field.has_flen() && !field.has_decimal());
        field.set_flen(22);
        field.set_decimal(3);
    }
    let mut copy = packet.clone();
    let mut dag = tipb::DagRequest::default();
    dag.merge_from_bytes(copy.get_data()).unwrap();
    let agg = dag.mut_executors().last_mut().unwrap().mut_aggregation();
    declare(&mut agg.mut_group_by()[0]);
    declare(&mut agg.mut_agg_func()[1].mut_children()[0]);
    copy.set_data(dag.write_to_bytes().unwrap());
    copy.write_to_bytes().unwrap()
}

fn replay_pair(
    store: &Store<RocksEngine>,
    id: &str,
    wire: &[u8],
    case: Case,
    constant: bool,
) -> Vec<Value> {
    let mut arms = Vec::new();
    for enabled in [false, true] {
        let endpoint = endpoint_with_config(
            store,
            Config {
                end_point_enable_tiforth: enabled,
                end_point_tiforth_task_count: task_count(),
                ..Default::default()
            },
        );
        let trace = observe(id);
        let mut request = kvproto::coprocessor::Request::default();
        request.merge_from_bytes(wire).unwrap();
        let response = handle_request(&endpoint, request);
        assert!(!response.has_region_error());
        let range = response.has_range().then(|| {
            let range = response.get_range();
            json!([range.get_start(), range.get_end()])
        });
        let mut result = SelectResponse::default();
        result.merge_from_bytes(response.get_data()).unwrap();
        let warnings = result
            .get_warnings()
            .iter()
            .map(|w| json!([w.get_code(), w.get_msg()]))
            .collect::<Vec<_>>();
        let error = if result.has_error() {
            let error = result.get_error();
            Some(json!([error.get_code(), error.get_msg()]))
        } else if !response.get_other_error().is_empty() {
            Some(json!(response.get_other_error()))
        } else {
            None
        };
        let width = if matches!(case, Case::AvgOnly) { 3 } else { 5 };
        let rows = read_rows(&mut result, width);
        let ru = response.get_exec_details_v2().get_ru_v2();
        let inputs = ru.get_executor_inputs();
        let scan = inputs.get_tikv_coprocessor_executor_work_total_batch_table_scan();
        let selection = inputs.get_tikv_coprocessor_executor_work_total_batch_selection();
        let work = inputs.get_tikv_coprocessor_executor_work_total_batch_fast_hash_aggr();
        assert_refunded(endpoint.memory_quota_for_test());
        assert_refunded(endpoint.tiforth_memory_quota_for_test());
        let logged = trace.trace.lock().unwrap();
        let fields = logged
            .encoded_schema
            .iter()
            .map(|field| {
                json!([
                    field.get_tp(),
                    field.get_flen(),
                    field.get_decimal(),
                    field.get_flag(),
                    field.get_collate(),
                    field.get_charset()
                ])
            })
            .collect::<Vec<_>>();
        assert_eq!(
            logged.opens,
            if enabled { vec!["hash_agg"] } else { vec![] },
            "{id} enabled={enabled} error={error:?}"
        );
        assert_eq!(
            logged.native,
            usize::from(!enabled),
            "{id} enabled={enabled} error={error:?}"
        );
        // Counting the HashAgg open alone cannot distinguish a native
        // RPN projection from actual TiForth execution of the two sums.
        if enabled {
            let calls = usize::from(!constant) + usize::from(!matches!(case, Case::AvgOnly));
            assert_eq!(logged.bind_attempts, calls, "{id}");
            if error.is_none() {
                assert_eq!(logged.finishes, 1);
            }
            let expected = match case {
                Case::EmptySelection => vec![],
                Case::FirstError if !constant => vec![("keys", 6)],
                Case::FirstError => vec![("keys", 6), ("arguments", 6)],
                _ => vec![("keys", work as usize), ("arguments", work as usize)],
            };
            assert_eq!(logged.grouped_inputs, expected, "{id}");
        } else {
            assert_eq!(logged.bind_attempts, 0);
            assert!(logged.grouped_inputs.is_empty());
        }
        arms.push(
            json!({"enabled": enabled, "rows": rows, "fields": fields, "warnings": warnings,
                         "error": error, "opens": logged.opens, "pages": logged.pages, "grouped_work": work,
                         "bind_attempts": logged.bind_attempts, "input_projections": logged.grouped_inputs,
                         "scan_work": scan, "selection_work": selection,
                         "iterations": ru.get_coprocessor_executor_iterations(),
                         "response_bytes": ru.get_coprocessor_response_bytes(),
                         "range": range,
                         "remaining_quota": endpoint.memory_quota_for_test().in_use(),
                         "remaining_operator_quota": endpoint.tiforth_memory_quota_for_test().in_use()}),
        );
    }
    for field in [
        "rows",
        "range",
        "fields",
        "warnings",
        "error",
        "grouped_work",
        "scan_work",
        "selection_work",
        "response_bytes",
    ] {
        assert_eq!(arms[0][field], arms[1][field], "{id} {field}");
    }
    arms
}

// Both keys would become 6.000 if PlusReal rounded like a storage cast.
// A dyadic increment keeps the expected sum exact in both engines.
fn check_working_sums() {
    let mut store = Store::<RocksEngine>::new();
    let table = TableBuilder::new()
        .add_col("a", ColumnBuilder::new().build())
        .add_col("b", ColumnBuilder::new().build())
        .add_col("selected", ColumnBuilder::new().build())
        .build();
    let step = 1.0 / 4096.0;
    store.begin();
    for b in [4.5, 4.5 + step] {
        store
            .insert_into(&table)
            .set(&table["a"], Datum::F64(1.5))
            .set(&table["b"], Datum::F64(b))
            .set(&table["selected"], Datum::I64(1))
            .execute();
    }
    store.commit();
    let id = format!("fast_hash_agg_{}_working", table.id);
    let mut packet = request(&table, &id, false, Case::Original);
    packet.set_paging_size(1);
    let mut expected = vec![
        json!([1, 1, 1, 1.5, 6.0]),
        json!([1, 1, 1, 1.5, 6.0 + step]),
    ];
    expected.sort_by_cached_key(Value::to_string);
    for wire in [packet.write_to_bytes().unwrap(), declared_sums(&packet)] {
        let arms = replay_pair(&store, &id, &wire, Case::Original, false);
        assert!(arms[1]["error"].is_null());
        assert_eq!(arms[1]["warnings"], json!([]));
        assert_eq!(arms[1]["rows"], json!(expected));
        eprintln!(
            "TIKV_REAL_WORKING {}",
            json!({
                "wire_hex":wire.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                "arms":arms
            })
        );
    }
}

#[test]
fn prepared_hash_agg_matches_native_endpoint() {
    let fixture: Value =
        serde_json::from_str(include_str!("prepared_hash_agg_fixture.json")).unwrap();
    let mut receipts = Vec::new();
    for constant in [false, true] {
        // A coprocessor returns the AVG count and subtotal for every raw
        // input mode, including an omitted mode. All three modes use the
        // same TiForth projections with and without paging.
        let raw = [Case::Original, Case::Complete, Case::Implicit];
        let controls = [
            Case::SwappedCounts,
            Case::AvgOnly,
            Case::FirstError,
            Case::EmptySelection,
        ];
        for (case, page) in raw
            .into_iter()
            .flat_map(|case| [0, 1, 128].map(|page| (case, page)))
            .chain(controls.map(|case| (case, 0)))
        {
            let mut store = Store::<RocksEngine>::new();
            let table = TableBuilder::new()
                .add_col("a", ColumnBuilder::new().build())
                .add_col("b", ColumnBuilder::new().build())
                .add_col("selected", ColumnBuilder::new().build())
                .build();
            store.begin();
            for poll in fixture["polls"].as_array().unwrap() {
                let selected = poll["logical_rows"].as_array().unwrap();
                for (index, row) in poll["physical_rows"].as_array().unwrap().iter().enumerate() {
                    let selected =
                        !matches!(case, Case::EmptySelection) && selected.contains(&json!(index));
                    store
                        .insert_into(&table)
                        .set(&table["a"], datum(&row[0]))
                        .set(&table["b"], datum(&row[1]))
                        .set(&table["selected"], Datum::I64(i64::from(selected)))
                        .execute();
                }
            }
            if matches!(case, Case::FirstError) {
                store
                    .insert_into(&table)
                    .set(&table["a"], Datum::F64(1.4e308))
                    .set(&table["b"], Datum::F64(1.6e308))
                    .set(&table["selected"], Datum::I64(1))
                    .execute();
            }
            store.commit();

            let label = match case {
                Case::Original => "original",
                Case::SwappedCounts => "swapped-counts",
                Case::AvgOnly => "avg-only",
                Case::FirstError => "first-error",
                Case::EmptySelection => "empty-selection",
                Case::Complete => "complete",
                Case::Implicit => "implicit",
            };
            let id = format!("fast_hash_agg_{}_{}", table.id, label);
            let mut packet = request(&table, &id, constant, case);
            if page > 0 {
                packet.set_paging_size(page);
            }
            let wire = packet.write_to_bytes().unwrap();
            let arms = replay_pair(&store, &id, &wire, case, constant);
            if !constant
                && page != 0
                && matches!(case, Case::Original | Case::Complete | Case::Implicit)
            {
                // Replay the same page, including its snapshot and key range.
                let explicit = declared_sums(&packet);
                let declared = replay_pair(&store, &id, &explicit, case, constant);
                for (old, new) in arms.iter().zip(&declared) {
                    for name in [
                        "rows",
                        "range",
                        "error",
                        "warnings",
                        "opens",
                        "grouped_work",
                        "selection_work",
                        "scan_work",
                    ] {
                        assert_eq!(old[name], new[name], "{id} {name}");
                    }
                    let key = new["fields"].as_array().unwrap().last().unwrap();
                    assert_eq!(key[1], json!(22));
                    assert_eq!(key[2], json!(3));
                }
                eprintln!(
                    "TIKV_REAL_DECLARED {}",
                    json!({
                        "case":label, "page":page, "arms":declared,
                        "wire_hex":explicit.iter().map(|byte| format!("{byte:02x}")).collect::<String>()
                    })
                );
            }
            let result = &arms[1];
            match case {
                Case::FirstError => {
                    assert!(!result["error"].is_null());
                    assert_eq!(result["rows"], json!([]));
                    let (lhs, rhs) = if constant {
                        (1.6e308, 1.7e308)
                    } else {
                        (1.4e308, 1.6e308)
                    };
                    let operands = format!("({lhs} + {rhs})");
                    let expected = format!("DOUBLE value is out of range in '{operands}'");
                    assert_eq!(result["error"], json!([1690, expected]), "{result:?}");
                }
                Case::EmptySelection => {
                    assert!(result["error"].is_null());
                    assert_eq!(result["rows"], json!([]));
                    assert_eq!(result["grouped_work"], json!(0));
                }
                Case::Original
                | Case::SwappedCounts
                | Case::AvgOnly
                | Case::Complete
                | Case::Implicit => {
                    assert!(result["error"].is_null(), "{id}: {result:?}");
                    assert_eq!(result["warnings"], json!([]), "{id}");
                    let key = if constant {
                        "constant_key_rows"
                    } else {
                        "computed_key_rows"
                    };
                    let mut expected = fixture[key]
                        .as_array()
                        .unwrap()
                        .iter()
                        .cloned()
                        .map(|mut row| {
                            match case {
                                Case::SwappedCounts => row.as_array_mut().unwrap().swap(0, 1),
                                Case::AvgOnly => {
                                    drop(row.as_array_mut().unwrap().drain(..2));
                                }
                                _ => {}
                            }
                            row
                        })
                        .collect::<Vec<_>>();
                    expected.sort_by_cached_key(Value::to_string);
                    assert_eq!(result["rows"], json!(expected), "{id}");
                    let width = if matches!(case, Case::AvgOnly) { 3 } else { 5 };
                    assert_eq!(result["fields"].as_array().unwrap().len(), width, "{id}");
                    assert_eq!(result["grouped_work"], json!(5), "{id}: wire RU");
                }
            }
            receipts.push(json!({"key": if constant {"constant"} else {"computed"}, "case": label, "page": page,
                                 "wire_hex": wire.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
                                 "arms": arms}));
        }
    }
    eprintln!(
        "TIKV_PREPARED_HASHAGG_COUNT_PAGING {}",
        json!(count_paging())
    );
    check_working_sums();
    eprintln!("TIKV_PREPARED_HASHAGG {}", json!(receipts));
}

/// The TiForth task count the host-parity harness replays with
/// (`TIFORTH_TIKV_TASK_COUNT`, default 1).
fn task_count() -> usize {
    std::env::var("TIFORTH_TIKV_TASK_COUNT").map_or(1, |count| {
        count
            .parse()
            .unwrap_or_else(|_| panic!("invalid TIFORTH_TIKV_TASK_COUNT {count:?}"))
    })
}
