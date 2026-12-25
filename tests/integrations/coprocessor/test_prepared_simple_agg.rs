// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::{
    str::FromStr,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use concurrency_manager::ConcurrencyManager;
use kvproto::{
    coprocessor::{KeyRange, Request},
    kvrpcpb::Context,
};
use protobuf::Message;
use resource_metering::ResourceTagFactory;
use serde_json::{Value, json};
use test_coprocessor::{
    ColumnBuilder, DagChunkSpliter, DagSelect, ProductTable, Store, Table, TableBuilder,
    handle_request, init_data_with_details, next_id, offset_for_column,
};
use test_storage::new_raft_engine;
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeFlag, FieldTypeTp,
    codec::{Datum, mysql::Decimal, table::encode_index_seek_key},
};
use tidb_query_executors::{runner::BATCH_MAX_SIZE, tiforth_projection_test::observe};
use tikv::{
    config::CoprReadPoolConfig,
    coprocessor::{Endpoint, readpool_impl},
    read_pool::ReadPool,
    server::Config,
    storage::Engine,
};
use tikv_util::{
    quota_limiter::QuotaLimiter,
    thread_group::{self, GroupProperties},
};
use tipb::{AggFunctionMode, ExecType, Executor, Expr, ExprType, ScalarFuncSig, SelectResponse};
use tipb_helper::ExprDefBuilder;
use txn_types::Key;

fn endpoint<E: Engine>(store: &Store<E>, enabled: bool) -> Endpoint<E> {
    thread_group::set_properties(Some(GroupProperties::default()));
    let pool = ReadPool::from(readpool_impl::build_read_pool_for_test(
        &CoprReadPoolConfig::default_for_test(),
        store.get_engine(),
    ));
    Endpoint::new(
        &Config {
            end_point_enable_tiforth: enabled,
            ..Default::default()
        },
        pool.handle(),
        ConcurrencyManager::new_for_test(1.into()),
        ResourceTagFactory::new_for_test(),
        Arc::new(QuotaLimiter::default()),
        None,
    )
}

fn indexed_table() -> Table {
    TableBuilder::new()
        .add_col("id", ColumnBuilder::new().primary_key(true).build())
        .add_col("g", ColumnBuilder::new().index_key(7).build())
        .add_col("d", ColumnBuilder::new().index_key(7).build())
        .add_col("r", ColumnBuilder::new().index_key(7).build())
        .add_col("selected", ColumnBuilder::new().index_key(7).build())
        .build()
}

fn index_range(table: &Table) -> KeyRange {
    let mut range = KeyRange::default();
    range.set_start(encode_index_seek_key(table.id, table["g"].index, &[]));
    range.set_end(encode_index_seek_key(table.id, table["g"].index + 1, &[]));
    range
}

#[derive(Clone, Copy)]
enum Route {
    Scalar(ExecType),
    Ordered,
    TableStream,
    CompletePhase,
    Distinct,
}

fn request(table: &Table, ctx: Context, route: Route, id: &str) -> (Request, &'static [u32]) {
    use FieldTypeTp::{Double, LongLong, NewDecimal};
    let indexed = matches!(
        route,
        Route::Ordered | Route::CompletePhase | Route::Distinct
    );
    let keyed = !matches!(route, Route::Scalar(_));
    let mut dag = if indexed {
        DagSelect::from_index(table, &table["g"]).key_ranges(vec![index_range(table)])
    } else {
        DagSelect::from(table)
    };
    let cols = if indexed {
        dag.execs[0].mut_idx_scan().mut_columns()
    } else {
        dag.execs[0].mut_tbl_scan().mut_columns()
    };
    let [group, decimal, real, selected] =
        ["g", "d", "r", "selected"].map(|name| offset_for_column(cols, table[name].id) as usize);
    cols[decimal].set_tp(NewDecimal as i32);
    cols[decimal].set_column_len(12);
    cols[decimal].set_decimal(2);
    cols[real].set_tp(Double as i32);

    let col = ExprDefBuilder::column_ref;
    dag = dag.where_expr(
        ExprDefBuilder::scalar_func(ScalarFuncSig::EqInt, LongLong)
            .push_child(col(selected, LongLong))
            .push_child(ExprDefBuilder::constant_int(1))
            .build(),
    );
    let mut descriptor = Executor::default();
    descriptor.set_tp(match route {
        Route::Scalar(tp) => tp,
        _ => ExecType::TypeStreamAgg,
    });
    descriptor.set_executor_id(id.into());
    let aggregation = descriptor.mut_aggregation();
    if keyed {
        aggregation
            .mut_group_by()
            .push(col(group, LongLong).build());
    }
    let call = |function, kind, arg: Expr| {
        let mut expr = ExprDefBuilder::aggr_func(function, kind)
            .push_child(arg)
            .build();
        expr.set_agg_func_mode(if matches!(route, Route::CompletePhase) {
            AggFunctionMode::CompleteMode
        } else {
            AggFunctionMode::Partial1Mode
        });
        if kind == NewDecimal {
            let field = expr.mut_field_type();
            field.set_flen(22);
            field.set_decimal(2);
        }
        expr
    };
    let mut count = call(
        ExprType::Count,
        LongLong,
        ExprDefBuilder::constant_int(1).build(),
    );
    if matches!(route, Route::Distinct) {
        count.set_has_distinct(true);
    }
    for function in [
        count,
        call(ExprType::Avg, NewDecimal, col(decimal, NewDecimal).build()),
        call(ExprType::Avg, Double, col(real, Double).build()),
        call(ExprType::Sum, NewDecimal, col(decimal, NewDecimal).build()),
    ] {
        aggregation.mut_agg_func().push(function);
    }
    dag.execs.push(descriptor);
    let outputs: &[_] = if keyed {
        &[6, 4, 1, 2, 3]
    } else {
        &[4, 1, 2, 3]
    };
    (
        dag.output_offsets(Some(outputs.into()))
            .build_with(ctx, &[0]),
        outputs,
    )
}

fn decimal(value: &str) -> Datum {
    Datum::Dec(Decimal::from_str(value).unwrap())
}

fn typed_row(row: &[Datum], keyed: bool) -> Value {
    let mut fields = row;
    let key: Value = if keyed {
        let value = match row[0] {
            Datum::I64(value) => json!(value),
            Datum::Null => Value::Null,
            ref value => panic!("expected signed BIGINT or NULL group, got {value:?}"),
        };
        fields = &row[1..];
        value
    } else {
        Value::Null
    };
    let [r, Datum::U64(d_count), d, Datum::U64(r_count)] = fields else {
        panic!("expected native [nullable DOUBLE, U64, nullable DECIMAL, U64], got {fields:?}");
    };
    let r = match r {
        Datum::F64(value) => json!(value),
        Datum::Null => Value::Null,
        _ => panic!("unexpected DOUBLE subtotal: {r:?}"),
    };
    let d = match d {
        Datum::Dec(value) => json!(value.to_string()),
        Datum::Null => Value::Null,
        _ => panic!("unexpected DECIMAL subtotal: {d:?}"),
    };
    json!([key, r, d_count, d, r_count])
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut hex = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(hex, "{byte:02x}").unwrap();
    }
    hex
}

#[test]
fn native_scalar_and_ordered_subtotals_across_regions() {
    let (mut cluster, engine, ctx) = new_raft_engine(1, "");
    let (mut store, ..) = init_data_with_details(
        ctx.clone(),
        engine,
        &ProductTable::new(),
        &[],
        true,
        &Config::default(),
    );
    let left = indexed_table();
    let mut right = left.clone();
    right.id = next_id();
    let mut empty = left.clone();
    empty.id = next_id();

    let rows = [
        (
            &left,
            [
                (None, None, None, true),
                (Some(1), Some("1.25"), Some(2.5), true),
                (Some(1), Some("-0.25"), None, true),
                (Some(2), None, Some(4.0), true),
                (Some(99), Some("99.99"), Some(99.0), false),
            ],
        ),
        (
            &right,
            [
                (None, None, None, true),
                (Some(1), Some("4.00"), Some(1.5), true),
                (Some(2), Some("2.75"), Some(6.0), true),
                (Some(2), Some("1.25"), None, true),
                (Some(99), Some("99.99"), Some(99.0), false),
            ],
        ),
    ];
    store.begin();
    for (table, rows) in rows {
        for (row, (g, d, r, selected)) in rows.into_iter().enumerate() {
            store
                .insert_into(table)
                .set(&table["id"], Datum::I64(row as i64 + 1))
                .set(&table["g"], g.map_or(Datum::Null, Datum::I64))
                .set(&table["d"], d.map_or(Datum::Null, decimal))
                .set(&table["r"], r.map_or(Datum::Null, Datum::F64))
                .set(&table["selected"], Datum::I64(i64::from(selected)))
                .execute_with_ctx(ctx.clone());
        }
    }
    store.commit_with_ctx(ctx.clone());

    for table in [&right, &empty] {
        let split = Key::from_raw(&table.get_table_prefix());
        let region = cluster.get_region(split.as_encoded());
        cluster.must_split(&region, split.as_encoded());
    }
    let region_context = |table: &Table| {
        let key = Key::from_raw(&table.get_table_prefix());
        let region = cluster.get_region(key.as_encoded());
        let mut context = Context::default();
        context.set_region_id(region.get_id());
        context.set_region_epoch(region.get_region_epoch().clone());
        context.set_peer(cluster.leader_of_region(region.get_id()).unwrap());
        context
    };
    let contexts = [&left, &right, &empty].map(region_context);
    assert_ne!(contexts[0].get_region_id(), contexts[1].get_region_id());
    assert_ne!(contexts[1].get_region_id(), contexts[2].get_region_id());

    let routes = [
        (
            "scalar-hash-descriptor",
            Route::Scalar(ExecType::TypeAggregation),
            Some("scalar_agg"),
        ),
        (
            "scalar-stream-descriptor",
            Route::Scalar(ExecType::TypeStreamAgg),
            Some("scalar_agg"),
        ),
        ("ordered", Route::Ordered, Some("ordered_agg")),
        ("table-stream", Route::TableStream, Some("ordered_agg")),
        ("complete-mode", Route::CompletePhase, Some("ordered_agg")),
        ("distinct", Route::Distinct, Some("ordered_agg")),
    ];
    let endpoints = [endpoint(&store, false), endpoint(&store, true)];
    let mut receipts = Vec::new();
    for (label, route, expected_delegate) in routes {
        for (shard, (table, ctx)) in [&left, &right, &empty]
            .into_iter()
            .zip(&contexts)
            .enumerate()
        {
            let id = format!("aggregate_subtotal_{label}_{}", ctx.get_region_id());
            let (request, offsets) = request(table, ctx.clone(), route, &id);
            let mut arms = Vec::new();
            let mut replay = None;
            for (arm, endpoint) in endpoints.iter().enumerate() {
                let observer = observe(&id);
                let response = handle_request(endpoint, request.clone());
                assert!(
                    !response.has_region_error() && !response.has_locked(),
                    "{response:?}"
                );
                assert!(response.get_other_error().is_empty(), "{response:?}");
                let bytes = response.get_data();
                let mut decoded = SelectResponse::default();
                decoded.merge_from_bytes(bytes).unwrap();
                assert!(
                    !decoded.has_error() && decoded.get_warnings().is_empty(),
                    "{decoded:?}"
                );
                let raw_rows = decoded
                    .get_chunks()
                    .iter()
                    .map(|c| hex(c.get_rows_data()))
                    .collect::<Vec<_>>();
                let rows = DagChunkSpliter::new(decoded.take_chunks().into(), offsets.len())
                    .collect::<Vec<_>>();
                let keyed = offsets.len() == 5;
                let typed = rows
                    .iter()
                    .map(|row| typed_row(row, keyed))
                    .collect::<Vec<_>>();

                let quota = endpoint.memory_quota_for_test();
                let deadline = Instant::now() + Duration::from_secs(5);
                while quota.in_use() != 0 && Instant::now() < deadline {
                    thread::sleep(Duration::from_millis(1));
                }
                assert_eq!(quota.in_use(), 0);
                assert_eq!(endpoint.tiforth_memory_quota_for_test().in_use(), 0);
                let trace = observer.trace.lock().unwrap();
                let selected = expected_delegate.filter(|_| arm == 1);
                assert_eq!(
                    trace.opens,
                    selected.into_iter().collect::<Vec<_>>(),
                    "{id}"
                );
                assert_eq!(trace.native, usize::from(selected.is_none()), "{id}");
                if selected.is_some() {
                    assert_eq!(trace.finishes, 1, "{id}");
                }
                let fields = &trace.encoded_schema;
                let shift = usize::from(keyed);
                assert_eq!(fields.len(), offsets.len());
                assert_eq!(fields[shift].as_accessor().tp(), FieldTypeTp::Double);
                for index in [shift + 1, shift + 3] {
                    assert_eq!(fields[index].as_accessor().tp(), FieldTypeTp::LongLong);
                    assert!(fields[index].as_accessor().is_unsigned());
                }
                let dec = fields[shift + 2].as_accessor();
                assert_eq!(dec.tp(), FieldTypeTp::NewDecimal);
                assert_eq!((dec.flen(), dec.decimal()), (22, 2));
                assert!(!dec.flag().contains(FieldTypeFlag::NOT_NULL));
                if let Some((expected_rows, expected_fields)) = &replay {
                    assert_eq!(&rows, expected_rows, "{id}");
                    assert_eq!(fields, expected_fields, "{id}");
                } else {
                    replay = Some((rows, fields.clone()));
                }
                arms.push(json!({
                    "opens": trace.opens,
                    "native": trace.native,
                    "pages": trace.pages,
                    "rows": typed,
                    "fields": fields.iter().map(|f| json!([
                        f.get_tp(), f.get_flen(), f.get_decimal(), f.get_flag(), f.get_collate(),
                    ])).collect::<Vec<_>>(),
                    "chunks_hex": raw_rows,
                    "response_hex": hex(bytes),
                }));
            }
            let (rows, _) = replay.unwrap();
            let expected = if shard == 2 {
                vec![]
            } else if offsets.len() == 4 {
                let (r, dc, d) = if shard == 0 {
                    (6.5, 2, "1.00")
                } else {
                    (7.5, 3, "8.00")
                };
                vec![vec![
                    Datum::F64(r),
                    Datum::U64(dc),
                    decimal(d),
                    Datum::U64(2),
                ]]
            } else {
                let (k1, k2) = if shard == 0 {
                    ((2.5, 2, decimal("1.00")), (4.0, 0, Datum::Null))
                } else {
                    ((1.5, 1, decimal("4.00")), (6.0, 2, decimal("4.00")))
                };
                vec![
                    vec![
                        Datum::Null,
                        Datum::Null,
                        Datum::U64(0),
                        Datum::Null,
                        Datum::U64(0),
                    ],
                    vec![
                        Datum::I64(1),
                        Datum::F64(k1.0),
                        Datum::U64(k1.1),
                        k1.2,
                        Datum::U64(1),
                    ],
                    vec![
                        Datum::I64(2),
                        Datum::F64(k2.0),
                        Datum::U64(k2.1),
                        k2.2,
                        Datum::U64(1),
                    ],
                ]
            };
            assert_eq!(rows, expected, "{id}");
            receipts.push(json!({
                "region": ctx.get_region_id(),
                "case": label,
                "offsets": offsets,
                "request_hex": hex(request.get_data()),
                "arms": arms,
            }));
        }
    }
    eprintln!("TIKV_NATIVE_SCALAR_AND_ORDERED {}", json!(receipts));
}

#[test]
fn native_ordered_group_keys_without_functions_across_pages() {
    let (_cluster, engine, ctx) = new_raft_engine(1, "");
    let (mut store, ..) = init_data_with_details(
        ctx.clone(),
        engine,
        &ProductTable::new(),
        &[],
        true,
        &Config::default(),
    );
    let table = TableBuilder::new()
        .add_col("id", ColumnBuilder::new().primary_key(true).build())
        .add_col("g", ColumnBuilder::new().index_key(7).build())
        .build();
    // The ordered aggregate asks its child for BATCH_MAX_SIZE (1024) rows a
    // page (tiforth_grouped.rs `feed.demand` and `src.next_batch`). A NULL
    // group of 1024 + 76 rows comes first (NULL sorts first in the index)
    // and stays open across the first page boundary, so NULL keys must group
    // as equal across pages. Forty 2-row groups follow, then one group of
    // 2 x 1024 + 52 rows, open across two more page boundaries, then forty
    // more 2-row groups. The NULL group and the forty close in page two.
    const SMALL: usize = 40;
    let big = 2 * BATCH_MAX_SIZE + 52;
    let expected = [Datum::Null]
        .into_iter()
        .chain((-(SMALL as i64)..=SMALL as i64).map(Datum::I64))
        .map(|key| vec![key])
        .collect::<Vec<_>>();
    store.begin();
    let mut handle = 0;
    for key in &expected {
        let repetitions = match key[0] {
            Datum::Null => BATCH_MAX_SIZE + 76,
            Datum::I64(0) => big,
            _ => 2,
        };
        for _ in 0..repetitions {
            handle += 1;
            store
                .insert_into(&table)
                .set(&table["id"], Datum::I64(handle))
                .set(&table["g"], key[0].clone())
                .execute_with_ctx(ctx.clone());
        }
    }
    store.commit_with_ctx(ctx.clone());

    let id = "aggregate_ordered_keys_without_functions";
    let mut dag = DagSelect::from_index(&table, &table["g"]).key_ranges(vec![index_range(&table)]);
    let cols = dag.execs[0].get_idx_scan().get_columns();
    let group = offset_for_column(cols, table["g"].id) as usize;
    assert_eq!(group, 0);
    let mut descriptor = Executor::default();
    descriptor.set_tp(ExecType::TypeStreamAgg);
    descriptor.set_executor_id(id.into());
    descriptor
        .mut_aggregation()
        .mut_group_by()
        .push(ExprDefBuilder::column_ref(group, FieldTypeTp::LongLong).build());
    dag.execs.push(descriptor);
    let request = dag.output_offsets(Some(vec![0])).build_with(ctx, &[0]);
    let mut arms = Vec::new();
    let mut native_schema = None;
    for enabled in [false, true] {
        let endpoint = endpoint(&store, enabled);
        let observer = observe(id);
        let response = handle_request(&endpoint, request.clone());
        assert!(
            !response.has_region_error() && !response.has_locked(),
            "{response:?}"
        );
        assert!(response.get_other_error().is_empty(), "{response:?}");
        let mut decoded = SelectResponse::default();
        let bytes = response.get_data();
        decoded.merge_from_bytes(bytes).unwrap();
        assert!(
            !decoded.has_error() && decoded.get_warnings().is_empty(),
            "{decoded:?}"
        );
        let rows = DagChunkSpliter::new(decoded.take_chunks().into(), 1).collect::<Vec<_>>();
        assert_eq!(rows, expected);
        let trace = observer.trace.lock().unwrap();
        assert_eq!(trace.native, usize::from(!enabled));
        if enabled {
            assert_eq!(trace.opens, ["ordered_agg"]);
            assert_eq!(trace.finishes, 1);
            // The groups that close in the second input page are output
            // before the input ends. An empty terminal batch is not a page
            // (the #188 meter_read ruling), so the last page may carry rows.
            let streamed: usize = trace
                .pages
                .iter()
                .take_while(|(_, drained)| !drained)
                .map(|(rows, _)| rows)
                .sum();
            assert!(streamed > SMALL, "{:?}", trace.pages);
            assert!(trace.pages.iter().filter(|(rows, _)| *rows > 0).count() >= 2);
            assert_eq!(
                trace.pages.iter().map(|(rows, _)| rows).sum::<usize>(),
                expected.len()
            );
            assert_eq!(native_schema.as_ref(), Some(&trace.encoded_schema));
        } else {
            assert!(trace.opens.is_empty());
            assert_eq!(trace.encoded_schema.len(), 1);
            assert_eq!(
                trace.encoded_schema[0].as_accessor().tp(),
                FieldTypeTp::LongLong
            );
            native_schema = Some(trace.encoded_schema.clone());
        }
        arms.push(json!({
            "enabled": enabled,
            "opens": trace.opens,
            "native": trace.native,
            "pages": trace.pages,
            "fields": trace.encoded_schema.iter().map(|f| json!([
                f.get_tp(), f.get_flen(), f.get_decimal(), f.get_flag(), f.get_collate(),
            ])).collect::<Vec<_>>(),
            "rows": rows.iter().map(|row| match row[0] {
                Datum::I64(value) => json!(value),
                Datum::Null => Value::Null,
                _ => unreachable!("checked against expected keys"),
            }).collect::<Vec<_>>(),
            "response_hex": hex(bytes),
        }));
    }
    eprintln!(
        "TIKV_NATIVE_ORDERED_KEYS_ONLY {}",
        json!({
            "input_rows": handle, "request_hex": hex(request.get_data()), "arms": arms,
        })
    );
}
