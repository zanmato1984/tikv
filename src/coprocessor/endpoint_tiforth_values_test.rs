// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

#[test]
fn tiforth_decimal_json_through_endpoint() {
    use codec::prelude::NumberEncoder;
    use tidb_query_datatype::{
        FieldTypeFlag, FieldTypeTp,
        codec::{
            chunk::{Chunk, RowIterator},
            data_type::{Decimal, Json},
            datum::{Datum, encode_key},
            table::{encode_row, encode_row_key},
        },
        expr::EvalContext,
    };
    use tidb_query_executors::{
        runner::{BoundaryReceipt, RouteCapture},
        tiforth_count_test::observe_first_page,
        tiforth_projection_test::{native_selections, observe},
    };
    use tikv_util::config::ReadableSize;
    use tipb::{
        ColumnInfo, EncodeType, ExecType, ExprType, FieldType, ScalarFuncSig, SelectResponse,
    };

    use crate::storage::txn::tests::{must_commit, must_prewrite_put};

    /// A TiForth root encodes its Arrow pages straight into the response;
    /// each encoded batch leaves one `out` receipt. A native root, or a
    /// TiForth root that falls back to TiKV columns, leaves none.
    fn assert_out(receipts: &[BoundaryReceipt], enabled: bool, rows: u64, bytes: usize) {
        if !enabled {
            assert!(receipts.is_empty(), "{receipts:?}");
            return;
        }
        // The scan's conversions into Arrow (`in`) come with the encoder's.
        let (inbound, receipts): (Vec<&BoundaryReceipt>, Vec<_>) =
            receipts.iter().partition(|r| r.direction == "in");
        assert!(
            inbound.iter().all(|r| r.ns > 0 && r.rows > 0),
            "{inbound:?}"
        );
        assert!(!receipts.is_empty(), "no Arrow encoding");
        assert!(
            receipts.iter().all(|r| r.direction == "out" && r.ns > 0),
            "{receipts:?}"
        );
        assert_eq!(receipts.iter().map(|r| r.rows).sum::<u64>(), rows);
        assert_eq!(receipts.iter().map(|r| r.bytes).sum::<u64>(), bytes as u64);
    }

    fn column(slot: i64, tp: FieldTypeTp, width: i32, scale: i32) -> ColumnInfo {
        let mut column = ColumnInfo::default();
        column.set_column_id(slot);
        column.set_tp(tp as i32);
        column.set_column_len(width);
        column.set_decimal(scale);
        column.set_collation(63);
        column
    }

    fn slot(index: i64, field: &FieldType) -> Expr {
        let mut pos = Vec::new();
        pos.write_i64(index).unwrap();
        let mut expr = Expr::default();
        expr.set_tp(ExprType::ColumnRef);
        expr.set_val(pos);
        expr.set_field_type(field.clone());
        expr
    }

    fn not(sig: ScalarFuncSig, input: Expr) -> Expr {
        let mut expr = Expr::default();
        expr.set_tp(ExprType::ScalarFunc);
        expr.set_sig(sig);
        expr.mut_field_type().set_tp(FieldTypeTp::LongLong as i32);
        expr.mut_field_type().set_flen(1);
        expr.mut_field_type().set_decimal(0);
        expr.mut_children().push(input);
        expr
    }

    fn insert(engine: &mut RocksEngine, table_id: i64, row_id: i64, values: Vec<Datum>) {
        let key = encode_row_key(table_id, row_id);
        let record = encode_row(&mut EvalContext::default(), values, &[2, 3, 4]).unwrap();
        must_prewrite_put(engine, &key, &record, &key, 10);
        must_commit(engine, &key, 10, 20);
    }

    let mut handle = column(1, FieldTypeTp::LongLong, 20, 0);
    handle.set_pk_handle(true);
    handle.set_flag(FieldTypeFlag::NOT_NULL.bits() as i32);
    let columns = vec![
        handle,
        column(2, FieldTypeTp::NewDecimal, 38, 9),
        column(3, FieldTypeTp::NewDecimal, 65, 30),
        column(4, FieldTypeTp::Json, -1, -1),
    ];
    let fields: Vec<_> = columns
        .iter()
        .map(native_selections::field_type_from_column_info)
        .collect();
    let narrow = |text: &str| Datum::Dec(text.parse::<Decimal>().unwrap());
    let wide = narrow("-99999999999999999999999999999999999.999999999999999999999999999999");
    let maximum = narrow("99999999999999999999999999999.999999999");
    let zero = narrow("0.000000000");
    let one = narrow("1.000000000");
    let json = |v: Json| Datum::Json(v);
    let signed_zero = json(Json::from_i64(0).unwrap());
    let unsigned_zero = json(Json::from_u64(0).unwrap());
    let json_null = json(Json::none().unwrap());
    let nested = json(Json::from_array(vec![Json::from_i64(0).unwrap()]).unwrap());
    let rows = vec![
        (
            vec![zero.clone(), wide.clone(), signed_zero.clone()],
            Datum::I64(1),
            Datum::I64(1),
        ),
        (
            vec![zero.clone(), Datum::Null, json_null.clone()],
            Datum::I64(1),
            Datum::I64(0),
        ),
        (
            vec![Datum::Null, wide.clone(), unsigned_zero.clone()],
            Datum::Null,
            Datum::I64(1),
        ),
        (
            vec![maximum.clone(), wide.clone(), nested.clone()],
            Datum::I64(0),
            Datum::I64(0),
        ),
        (
            vec![zero.clone(), wide.clone(), Datum::Null],
            Datum::I64(1),
            Datum::Null,
        ),
        (
            vec![one.clone(), wide.clone(), json_null.clone()],
            Datum::I64(0),
            Datum::I64(0),
        ),
    ];
    let mut engine = TestEngineBuilder::new().build().unwrap();
    for (index, (values, ..)) in rows.iter().enumerate() {
        insert(&mut engine, 71, index as i64 + 1, values.clone());
    }
    let large = json(Json::from_string("x".repeat(2 << 20)).unwrap());
    insert(&mut engine, 72, 1, vec![one.clone(), wide.clone(), large]);
    let near_zero = json(Json::from_f64(1e-12).unwrap());
    insert(&mut engine, 73, 1, vec![one, wide, near_zero.clone()]);
    // `WHERE j` over a JSON column, and whether Go and native TiKV keep the
    // row. Go 455ad14a compares the value with the JSON integer 0
    // (pkg/types/json_binary.go BinaryJSON.IsZero): every kind but a number
    // differs from it, and a real within 1e-8 equals it. Native TiKV uses
    // machine epsilon for the real.
    let conditions = [
        (signed_zero.clone(), false, false),
        (unsigned_zero.clone(), false, false),
        (json(Json::from_f64(-0.0).unwrap()), false, false),
        (json(Json::from_f64(0.0).unwrap()), false, false),
        (json(Json::from_string("".into()).unwrap()), true, true),
        (json(Json::from_string("0".into()).unwrap()), true, true),
        (json_null.clone(), true, true),
        (json(Json::from_array(vec![]).unwrap()), true, true),
        (
            json(Json::from_object(Default::default()).unwrap()),
            true,
            true,
        ),
        (Datum::Null, false, false),
        (nested.clone(), true, true),
        (json(Json::from_bool(false).unwrap()), true, true),
        (json(Json::from_bool(true).unwrap()), true, true),
        (json(Json::from_i64(-1).unwrap()), true, true),
        (json(Json::from_f64(0.5).unwrap()), true, true),
        (near_zero, false, true),
    ];
    for (index, (value, ..)) in conditions.iter().enumerate() {
        let values = vec![zero.clone(), Datum::Null, value.clone()];
        insert(&mut engine, 74, index as i64 + 1, values);
    }

    let read_pool = ReadPool::from(build_read_pool_for_test(
        &CoprReadPoolConfig::default_for_test(),
        engine,
    ));
    let dag = |table_id, predicate: Option<Expr>, limit: Option<u64>| {
        let mut dag = DagRequest::default();
        let mut scan = Executor::default();
        scan.set_tp(ExecType::TypeTableScan);
        scan.mut_tbl_scan().set_table_id(table_id);
        scan.mut_tbl_scan().set_columns(columns.clone().into());
        dag.mut_executors().push(scan);
        if let Some(predicate) = predicate {
            let mut select = Executor::default();
            select.set_tp(ExecType::TypeSelection);
            select.mut_selection().mut_conditions().push(predicate);
            dag.mut_executors().push(select);
        }
        let mut project = Executor::default();
        project.set_tp(ExecType::TypeProjection);
        project.set_executor_id(format!("tiforth-decimal-json-{table_id}-{limit:?}"));
        project.mut_projection().set_exprs(
            vec![
                slot(0, &fields[0]),
                slot(1, &fields[1]),
                slot(2, &fields[2]),
                slot(3, &fields[3]),
                not(ScalarFuncSig::UnaryNotDecimal, slot(1, &fields[1])),
                not(ScalarFuncSig::UnaryNotJson, slot(3, &fields[3])),
                slot(3, &fields[3]),
            ]
            .into(),
        );
        dag.mut_executors().push(project);
        if let Some(limit) = limit {
            let mut executor = Executor::default();
            executor.set_tp(ExecType::TypeLimit);
            executor.set_executor_id(format!("tiforth-decimal-json-limit-{table_id}-{limit}"));
            executor.mut_limit().set_limit(limit);
            dag.mut_executors().push(executor);
        }
        dag.set_output_offsets((0..7).collect());
        dag.set_encode_type(EncodeType::TypeDefault);
        dag.set_collect_execution_summaries(true);
        dag
    };
    let request = |table_id, dag: &DagRequest| {
        let mut request = coppb::Request::default();
        request
            .mut_context()
            .set_isolation_level(IsolationLevel::Si);
        request.set_tp(REQ_TYPE_DAG);
        request.set_start_ts(100);
        request.set_data(dag.write_to_bytes().unwrap());
        let mut range = coppb::KeyRange::default();
        range.set_start(encode_row_key(table_id, 1));
        range.set_end(encode_row_key(table_id, 100));
        request.mut_ranges().push(range);
        request
    };
    let endpoint = |enabled, quota| {
        Endpoint::<RocksEngine>::new(
            &Config {
                end_point_enable_tiforth: enabled,
                end_point_tiforth_memory_quota: ReadableSize(quota),
                ..Config::default()
            },
            read_pool.handle(),
            ConcurrencyManager::new_for_test(1.into()),
            ResourceTagFactory::new_for_test(),
            Arc::new(QuotaLimiter::default()),
            None,
        )
    };
    let response = |endpoint: &Endpoint<RocksEngine>, request| {
        let outer = block_on(endpoint.parse_and_handle_unary_request(request, None));
        assert!(!outer.has_region_error(), "{outer:?}");
        assert!(outer.get_other_error().is_empty(), "{outer:?}");
        let inner: SelectResponse = protobuf::parse_from_bytes(outer.get_data()).unwrap();
        assert!(!inner.has_error(), "{inner:?}");
        assert_eq!(inner.get_warning_count(), 0);
        assert!(inner.get_warnings().is_empty());
        inner
    };
    let row_bytes = |res: &SelectResponse| {
        res.get_chunks()
            .iter()
            .flat_map(|chunk| chunk.get_rows_data().iter().copied())
            .collect::<Vec<_>>()
    };

    let mut aggregate = dag(71, None, None);
    aggregate.mut_executors().pop();
    let mut stage = Executor::default();
    stage.set_tp(ExecType::TypeAggregation);
    // Keep the old wire ID even though the enabled arm now runs HashAgg.
    stage.set_executor_id("decimal-sum-avg-native".into());
    stage
        .mut_aggregation()
        .mut_group_by()
        .push(slot(0, &fields[0]));
    for kind in [ExprType::Sum, ExprType::Avg] {
        let mut call = Expr::default();
        call.set_tp(kind);
        call.set_agg_func_mode(tipb::AggFunctionMode::Partial1Mode);
        call.set_children(vec![slot(1, &fields[1])].into());
        call.set_field_type(fields[1].clone());
        stage.mut_aggregation().mut_agg_func().push(call);
    }
    aggregate.mut_executors().push(stage);
    aggregate.set_output_offsets(vec![0, 1, 2, 3]);
    for enabled in [false, true] {
        let observer = observe("decimal-sum-avg-native");
        let capture = RouteCapture::new("decimal-sum-avg".into(), "71".into());
        let copr = endpoint(enabled, 64 << 20).with_route_capture(capture.clone());
        let output = response(&copr, request(71, &aggregate));
        let raw = row_bytes(&output);
        // The HashAgg root's groups leave through the Arrow encoder.
        assert_out(
            &capture.take_boundary(),
            enabled,
            rows.len() as u64,
            raw.len(),
        );
        let values = tidb_query_datatype::codec::datum::decode(&mut raw.as_slice()).unwrap();
        assert_eq!(values.len(), rows.len() * 4);
        let mut groups = std::collections::BTreeMap::new();
        for output in values.chunks_exact(4) {
            let Datum::I64(key) = output[3] else {
                panic!("expected integer grouping key");
            };
            groups.insert(key, &output[..3]);
        }
        assert_eq!(groups.len(), rows.len());
        for (index, (input, ..)) in rows.iter().enumerate() {
            let sum = &input[0];
            let count = Datum::U64(u64::from(sum != &Datum::Null));
            assert_eq!(
                groups[&(index as i64 + 1)],
                &[sum.clone(), count, sum.clone()]
            );
        }
        let trace = observer.trace.lock().unwrap();
        if enabled {
            assert_eq!(trace.opens, ["hash_agg"]);
            assert_eq!(trace.finishes, 1);
        } else {
            assert!(trace.opens.is_empty());
        }
        assert_eq!(trace.native, usize::from(!enabled));
        println!(
            "decimal-sum-avg enabled={enabled} opens={:?} native={} finishes={} groups={} wire={}",
            trace.opens,
            trace.native,
            trace.finishes,
            groups.len(),
            hex::encode(&raw)
        );
        assert_eq!(copr.settled_memory_quota_in_use_for_test(), 0);
    }

    for (label, predicate, limit, expected) in [
        ("projection", None, None, vec![1, 2, 3, 4, 5, 6]),
        (
            "decimal_where",
            Some(not(ScalarFuncSig::UnaryNotDecimal, slot(1, &fields[1]))),
            Some(2),
            vec![1, 2],
        ),
        (
            "json_where",
            Some(not(ScalarFuncSig::UnaryNotJson, slot(3, &fields[3]))),
            Some(2),
            vec![1, 3],
        ),
    ] {
        let has_predicate = predicate.is_some();
        let dag = dag(71, predicate, limit);
        let projection = dag
            .get_executors()
            .iter()
            .find(|ed| ed.get_tp() == ExecType::TypeProjection)
            .unwrap();
        let encoding_fields: Vec<_> = fields
            .iter()
            .cloned()
            .chain(
                projection.get_projection().get_exprs()[4..6]
                    .iter()
                    .map(|expr| expr.get_field_type().clone()),
            )
            .chain([fields[3].clone()])
            .collect();
        let mut expected_wire = Vec::new();
        let expected_rows = expected.len();
        for id in expected {
            let (values, decimal, json) = &rows[id as usize - 1];
            let encoded: Vec<_> = [Datum::I64(id)]
                .into_iter()
                .chain(values.iter().cloned())
                .chain([decimal.clone(), json.clone(), values[2].clone()])
                .collect();
            expected_wire.extend(encode_key(&mut EvalContext::default(), &encoded).unwrap());
        }
        let mut native_counts = None;
        for enabled in [false, true] {
            let stages = native_selections::observe_with_projection(dag.get_executors());
            let encoder = observe(dag.get_executors().last().unwrap().get_executor_id());
            let capture = RouteCapture::new(format!("decimal-json-{label}"), "71".into());
            let copr = endpoint(enabled, 64 << 20).with_route_capture(capture.clone());
            let res = response(&copr, request(71, &dag));
            let actual = row_bytes(&res);
            assert_eq!(actual, expected_wire, "{label}/{enabled}: encoded rows");
            // The Projection root, also under the TiForth LIMIT, leaves
            // through the Arrow encoder; the LIMIT trims its rows.
            assert_out(
                &capture.take_boundary(),
                enabled,
                expected_rows as u64,
                actual.len(),
            );
            assert_eq!(
                encoder.trace.lock().unwrap().encoded_schema,
                encoding_fields
            );
            for (_, stage) in &stages.stages {
                let stage = stage.trace.lock().unwrap();
                if enabled {
                    assert_eq!(stage.native, 0, "{label}: {stage:?}");
                    assert_eq!(stage.opens.len(), 1, "{label}: {stage:?}");
                } else {
                    assert_eq!(stage.native, 1, "{label}: {stage:?}");
                    assert!(stage.opens.is_empty(), "{label}: {stage:?}");
                }
            }
            let projection_trace = stages.stages.last().unwrap().1.trace.lock().unwrap();
            if enabled {
                assert!(projection_trace.shared_columns.contains(&(3, 6)));
                assert_eq!(
                    projection_trace
                        .arrow_types
                        .iter()
                        .map(|t| format!("{t:?}"))
                        .collect::<Vec<_>>(),
                    [
                        "Int64",
                        "FixedSizeBinary(40)",
                        "FixedSizeBinary(40)",
                        "Binary",
                        "Boolean",
                        "Boolean",
                        "Binary"
                    ]
                );
            }
            if has_predicate {
                // Only a LIMIT directly above a scan reduces the child batch.
                // Here each parent reads the previous stage's output.
                let counts = res
                    .get_execution_summaries()
                    .iter()
                    .map(|s| s.get_num_produced_rows())
                    .collect::<Vec<_>>();
                let kept = if label == "decimal_where" { 3 } else { 2 };
                let limit_trace = encoder.trace.lock().unwrap();
                println!(
                    "{label}/{enabled} outputs={counts:?} scanned={:?} demands={:?} limit={:?} native={} warnings=0 errors=0",
                    res.get_output_counts(),
                    projection_trace.child_demands,
                    limit_trace.opens,
                    limit_trace.native
                );
                assert_eq!(res.get_output_counts(), &[6]);
                assert_eq!(counts, [6, kept, kept, 2], "{label}/{enabled}");
                if enabled {
                    assert_eq!(Some(&counts), native_counts.as_ref());
                    assert_eq!(projection_trace.child_demands, [32]);
                    assert_eq!(limit_trace.native, 0);
                    assert_eq!(limit_trace.opens, ["limit"]);
                    assert_eq!(limit_trace.source_pages, [(kept as usize, true, vec![2])]);
                } else {
                    assert_eq!(limit_trace.native, 1);
                    assert!(limit_trace.opens.is_empty());
                    native_counts = Some(counts);
                }
            }
            drop(projection_trace);
            assert_eq!(copr.settled_memory_quota_in_use_for_test(), 0);
            if !has_predicate {
                let mut chunk_dag = dag.clone();
                chunk_dag.set_encode_type(EncodeType::TypeChunk);
                let chunk_res = response(&copr, request(71, &chunk_dag));
                assert_eq!(chunk_res.get_encode_type(), EncodeType::TypeChunk);
                assert_out(
                    &capture.take_boundary(),
                    enabled,
                    expected_rows as u64,
                    row_bytes(&chunk_res).len(),
                );
                let mut decoded_wire = Vec::new();
                for chunk in chunk_res.get_chunks() {
                    let mut bytes = chunk.get_rows_data();
                    let native = Chunk::decode_for_test(&mut bytes, &encoding_fields).unwrap();
                    assert!(bytes.is_empty());
                    for row in RowIterator::new(&native) {
                        let cells: Vec<_> = encoding_fields
                            .iter()
                            .enumerate()
                            .map(|(i, field)| row.get_datum(i, field).unwrap())
                            .collect();
                        decoded_wire
                            .extend(encode_key(&mut EvalContext::default(), &cells).unwrap());
                    }
                }
                assert_eq!(decoded_wire, expected_wire, "TypeChunk/{enabled}");
                assert_eq!(copr.settled_memory_quota_in_use_for_test(), 0);
                println!(
                    "projection/{enabled} TypeChunk decoded rows={} quota_after=0",
                    hex::encode(decoded_wire)
                );
            }
            println!(
                "{label}/{enabled} scan_rows={} rows={} fields={:?}",
                res.get_execution_summaries()[0].get_num_produced_rows(),
                hex::encode(actual),
                encoding_fields
            );
        }
    }

    let mut bare = dag(74, Some(slot(3, &fields[3])), None);
    bare.set_output_offsets(vec![0]);
    for enabled in [false, true] {
        let stages = native_selections::observe_with_projection(bare.get_executors());
        let copr = endpoint(enabled, 64 << 20);
        let kept: Vec<_> = conditions
            .iter()
            .zip(1..)
            .filter(|((_, go, native), _)| if enabled { *go } else { *native })
            .map(|(_, id)| Datum::I64(id))
            .collect();
        assert_eq!(
            row_bytes(&response(&copr, request(74, &bare))),
            encode_key(&mut EvalContext::default(), &kept).unwrap(),
            "JSON condition/{enabled}"
        );
        for (_, stage) in &stages.stages {
            let stage = stage.trace.lock().unwrap();
            assert_eq!(stage.native, usize::from(!enabled), "{stage:?}");
            assert_eq!(stage.opens.len(), usize::from(enabled), "{stage:?}");
        }
        assert_eq!(copr.settled_memory_quota_in_use_for_test(), 0);
    }

    let refused = |endpoint: &Endpoint<RocksEngine>, request| {
        let outer = block_on(endpoint.parse_and_handle_unary_request(request, None));
        assert!(!outer.has_region_error() && outer.get_other_error().is_empty());
        let inner: SelectResponse = protobuf::parse_from_bytes(outer.get_data()).unwrap();
        assert_eq!(inner.get_error().get_code(), 8001);
        assert_eq!(
            inner.get_error().get_msg(),
            "TiForth operator memory exceeded server.end-point-tiforth-memory-quota"
        );
    };
    // An aggregate takes memory as it binds, before the request reads a row.
    let observer = observe("decimal-sum-avg-native");
    let tiny = endpoint(true, 1);
    refused(&tiny, request(71, &aggregate));
    assert!(observer.trace.lock().unwrap().opens.is_empty());
    assert_eq!(tiny.settled_memory_quota_in_use_for_test(), 0);

    let quota = endpoint(true, 1 << 20);
    let watch = observe_first_page(quota.tiforth_memory_quota_for_test());
    refused(&quota, request(72, &dag(72, None, None)));
    // The scan stages each page's stored values (STAGING) before it imports
    // the variable-width column into Arrow, so the page's staging is denied.
    let denial = watch.denial().expect("denial at the host page staging");
    assert_eq!(
        (denial.site.version(), denial.site.site()),
        (0x8000, 0x4b19)
    );
    assert_eq!(denial.attempts, 1);
    assert!(
        denial.in_use > 0,
        "prior inputs should have been retained until refusal"
    );
    assert_eq!(quota.settled_memory_quota_in_use_for_test(), 0);
    let recovered = response(&quota, request(71, &dag(71, None, Some(1))));
    assert!(!row_bytes(&recovered).is_empty());
    assert_eq!(quota.settled_memory_quota_in_use_for_test(), 0);
    println!(
        "JSON input denied site={} request_bytes={} live_bytes={} quota_after=0",
        denial.site,
        denial.layout.charge(),
        denial.in_use
    );

    // The pinned Go comparison regards abs(real - integer) < 1e-8 as equal.
    // Native TiKV uses machine epsilon. Explicit NOT retains the Go result.
    let mut mixed = dag(73, None, None);
    mixed.set_output_offsets(vec![5]);
    for (enabled, expected) in [(false, 0), (true, 1)] {
        let copr = endpoint(enabled, 64 << 20);
        let res = response(&copr, request(73, &mixed));
        assert_eq!(
            row_bytes(&res),
            encode_key(&mut EvalContext::default(), &[Datum::I64(expected)]).unwrap()
        );
        assert_eq!(copr.settled_memory_quota_in_use_for_test(), 0);
        println!("JSON NOT 1e-12/{enabled}={expected}");
    }
}

#[test]
fn tiforth_working_decimal_across_endpoint_projections() {
    use codec::prelude::NumberEncoder;
    use tidb_query_datatype::{
        FieldTypeFlag, FieldTypeTp,
        codec::{
            data_type::{Decimal, Json},
            datum::{Datum, encode_key},
            mysql::{DecimalDecoder, json::JsonEncoder},
            table::{encode_row, encode_row_key},
        },
        expr::EvalContext,
    };
    use tidb_query_executors::tiforth_projection_test::observe;
    use tipb::{
        ColumnInfo, EncodeType, ExecType, ExprType, FieldType, InUnionMetadata, ScalarFuncSig,
        SelectResponse,
    };

    use crate::storage::txn::tests::{must_commit, must_prewrite_put};

    fn field(tp: FieldTypeTp, width: i32, scale: i32) -> FieldType {
        let mut field = FieldType::from(tp);
        field.set_flen(width);
        field.set_decimal(scale);
        field.set_collate(63);
        field
    }
    fn slot(index: i64, field: &FieldType) -> Expr {
        let mut pos = Vec::new();
        pos.write_i64(index).unwrap();
        let mut expr = Expr::default();
        expr.set_tp(ExprType::ColumnRef);
        expr.set_val(pos);
        expr.set_field_type(field.clone());
        expr
    }
    fn call(sig: ScalarFuncSig, field: &FieldType, args: Vec<Expr>) -> Expr {
        let mut expr = Expr::default();
        expr.set_tp(ExprType::ScalarFunc);
        expr.set_sig(sig);
        expr.set_field_type(field.clone());
        expr.set_children(args.into());
        expr
    }
    fn projection(id: &str, exprs: Vec<Expr>) -> Executor {
        let mut executor = Executor::default();
        executor.set_tp(ExecType::TypeProjection);
        executor.set_executor_id(id.into());
        executor.mut_projection().set_exprs(exprs.into());
        executor
    }

    fn literal(kind: ExprType, field: &FieldType, bytes: &[u8]) -> Expr {
        let mut expr = Expr::default();
        expr.set_tp(kind);
        expr.set_field_type(field.clone());
        expr.set_val(bytes.to_vec());
        expr
    }

    let table_id = 81;
    let mut engine = TestEngineBuilder::new().build().unwrap();
    let lhs = "9".repeat(64).parse::<Decimal>().unwrap();
    let rhs = "9".repeat(17).parse::<Decimal>().unwrap();
    let negative = format!("-{}", "9".repeat(64)).parse::<Decimal>().unwrap();
    let power = format!("1{}", "0".repeat(16)).parse::<Decimal>().unwrap();
    for (id, value) in [
        (1, Datum::Dec(lhs)),
        (2, Datum::Dec(negative)),
        (3, Datum::Null),
    ] {
        let key = encode_row_key(table_id, id);
        let value = encode_row(
            &mut EvalContext::default(),
            vec![
                value,
                Datum::Dec(rhs),
                Datum::Bytes(match id {
                    1 => format!("01{}", "0".repeat(63)).into_bytes(),
                    2 => format!("1{}", "0".repeat(63)).into_bytes(),
                    _ => vec![b'9'; 65],
                }),
                Datum::Dec(if id == 3 { rhs } else { power }),
                match id {
                    1 => Datum::Dec("9.9900".parse().unwrap()),
                    2 => Datum::Dec("6.0000".parse().unwrap()),
                    _ => Datum::Null,
                },
            ],
            &[2, 3, 4, 5, 6],
        )
        .unwrap();
        must_prewrite_put(&mut engine, &key, &value, &key, 10);
        must_commit(&mut engine, &key, 10, 20);
    }
    let input = [
        field(FieldTypeTp::NewDecimal, 64, 0),
        field(FieldTypeTp::NewDecimal, 17, 0),
    ];
    let result = field(FieldTypeTp::NewDecimal, 65, 0);
    let boolean = field(FieldTypeTp::LongLong, 1, 0);
    let mut handle = ColumnInfo::default();
    handle.set_column_id(1);
    handle.set_tp(FieldTypeTp::LongLong as i32);
    handle.set_pk_handle(true);
    handle.set_flag(FieldTypeFlag::NOT_NULL.bits() as i32);
    let mut columns = vec![handle];
    for (index, field) in input.iter().enumerate() {
        let mut col = ColumnInfo::default();
        col.set_column_id(2 + index as i64);
        col.set_tp(field.get_tp());
        col.set_column_len(field.get_flen());
        col.set_decimal(field.get_decimal());
        col.set_collation(63);
        columns.push(col);
    }
    let mut scan = Executor::default();
    scan.set_tp(ExecType::TypeTableScan);
    scan.mut_tbl_scan().set_table_id(table_id);
    scan.mut_tbl_scan().set_columns(columns.into());
    let root = projection(
        "working-decimal-multiply",
        vec![call(
            ScalarFuncSig::MultiplyDecimal,
            &result,
            vec![slot(1, &input[0]), slot(2, &input[1])],
        )],
    );
    let carrier = projection(
        "working-decimal-arrow",
        vec![
            slot(0, &result),
            slot(0, &result),
            call(
                ScalarFuncSig::UnaryNotDecimal,
                &boolean,
                vec![slot(0, &result)],
            ),
        ],
    );
    let above = projection(
        "working-decimal-compare",
        vec![
            call(
                ScalarFuncSig::EqDecimal,
                &boolean,
                vec![slot(0, &result), slot(1, &result)],
            ),
            slot(2, &boolean),
        ],
    );
    let mut dag = DagRequest::default();
    dag.set_executors(vec![scan.clone(), root, carrier, above].into());
    dag.set_output_offsets(vec![0, 1]);
    dag.set_encode_type(EncodeType::TypeDefault);
    let mut request = coppb::Request::default();
    request
        .mut_context()
        .set_isolation_level(IsolationLevel::Si);
    request.set_tp(REQ_TYPE_DAG);
    request.set_start_ts(100);
    request.set_data(dag.write_to_bytes().unwrap());
    let mut range = coppb::KeyRange::default();
    range.set_start(encode_row_key(table_id, 1));
    range.set_end(encode_row_key(table_id, 100));
    request.mut_ranges().push(range);

    let expected = encode_key(
        &mut EvalContext::default(),
        &[
            Datum::I64(1),
            Datum::I64(0),
            Datum::I64(1),
            Datum::I64(0),
            Datum::Null,
            Datum::Null,
        ],
    )
    .unwrap();
    let pool = ReadPool::from(build_read_pool_for_test(
        &CoprReadPoolConfig::default_for_test(),
        engine,
    ));
    let make_endpoint = |enabled| {
        Endpoint::<RocksEngine>::new(
            &Config {
                end_point_enable_tiforth: enabled,
                ..Config::default()
            },
            pool.handle(),
            ConcurrencyManager::new_for_test(1.into()),
            ResourceTagFactory::new_for_test(),
            Arc::new(QuotaLimiter::default()),
            None,
        )
    };
    for enabled in [false, true] {
        let first = observe("working-decimal-multiply");
        let middle = observe("working-decimal-arrow");
        let last = observe("working-decimal-compare");
        let endpoint = make_endpoint(enabled);
        let response = block_on(endpoint.parse_and_handle_unary_request(request.clone(), None));
        assert!(
            !response.has_region_error() && response.get_other_error().is_empty(),
            "{response:?}"
        );
        let decoded: SelectResponse = protobuf::parse_from_bytes(response.get_data()).unwrap();
        assert!(!decoded.has_error(), "{decoded:?}");
        assert_eq!(decoded.get_warning_count(), 0);
        let bytes: Vec<_> = decoded
            .get_chunks()
            .iter()
            .flat_map(|page| page.get_rows_data().iter().copied())
            .collect();
        assert_eq!(bytes, expected, "enabled={enabled}");
        let first = first.trace.lock().unwrap();
        assert_eq!(first.native, usize::from(!enabled));
        assert_eq!(first.opens.len(), usize::from(enabled));
        assert_eq!(first.catalog_decline, None);
        let last = last.trace.lock().unwrap();
        assert_eq!(last.opens.len(), usize::from(enabled));
        assert_eq!(last.native, usize::from(!enabled));
        assert_eq!(last.catalog_decline, None);
        let middle = middle.trace.lock().unwrap();
        if enabled {
            assert_eq!(middle.opens, ["projection"]);
            assert_eq!(middle.native, 0);
            assert!(middle.shared_columns.contains(&(0, 1)));
            assert_eq!(
                format!("{:?}", middle.arrow_types[0]),
                "FixedSizeBinary(40)"
            );
        } else {
            assert_eq!(middle.native, 1);
            assert!(middle.opens.is_empty());
        }
        assert_eq!(endpoint.settled_memory_quota_in_use_for_test(), 0);
    }

    let cast_source = field(FieldTypeTp::VarString, 65, 0);
    let mut case_scan = scan.clone();
    case_scan.mut_tbl_scan().clear_columns();
    for (id, field) in [(4, &cast_source), (5, &input[1])] {
        let mut column = ColumnInfo::default();
        column.set_column_id(id);
        column.set_tp(field.get_tp());
        column.set_column_len(field.get_flen());
        column.set_decimal(field.get_decimal());
        column.set_collation(63);
        case_scan.mut_tbl_scan().mut_columns().push(column);
    }
    let cast = projection(
        "working-decimal-case-native-cast",
        vec![
            call(
                ScalarFuncSig::CastStringAsDecimal,
                &result,
                vec![slot(0, &cast_source)],
            ),
            slot(1, &input[1]),
        ],
    );
    let product = call(
        ScalarFuncSig::MultiplyDecimal,
        &result,
        vec![slot(0, &result), slot(1, &input[1])],
    );
    for (tag, id, select, expected) in [
        // Go 455ad14a counts the leading zero in digitsInt. Its
        // pkg/types/mydecimal.go:2060,2069-2074 budgets ten words for
        // 65 + 17 digits and reports 1690, as does native TiKV. The
        // actual 80-digit product fits in nine words (see TiForth's
        // docs/decimal-representation.md), just as for the plain input.
        (
            "working-decimal-case-selected-padded",
            1,
            true,
            [None, Some(format!("1{}", "0".repeat(79)))],
        ),
        // The Go row evaluator skips the unselected multiplication.
        // The native TiKV CASE evaluates it eagerly and returns 1690.
        (
            "working-decimal-case-unselected-padded",
            1,
            false,
            [None, Some("7".into())],
        ),
        (
            "working-decimal-case-selected-plain",
            2,
            true,
            [
                Some(format!("1{}", "0".repeat(79))),
                Some(format!("1{}", "0".repeat(79))),
            ],
        ),
        (
            "working-decimal-case-unselected-plain",
            2,
            false,
            [Some("7".into()), Some("7".into())],
        ),
        // A full 65 digits of nines times 17 digits of nines really
        // needs a tenth word. Only the selected arm should overflow.
        (
            "working-decimal-case-selected-overflow",
            3,
            true,
            [None, None],
        ),
        (
            "working-decimal-case-unselected-overflow",
            3,
            false,
            [None, Some("7".into())],
        ),
    ] {
        let mut predicate = Vec::new();
        predicate.write_i64(i64::from(select)).unwrap();
        let choose = call(
            ScalarFuncSig::CaseWhenDecimal,
            &result,
            vec![
                literal(ExprType::Int64, &boolean, &predicate),
                product.clone(),
                literal(ExprType::MysqlDecimal, &result, &[1, 0, 0x87]),
            ],
        );
        let mut dag = DagRequest::default();
        dag.set_executors(
            vec![
                case_scan.clone(),
                cast.clone(),
                projection(tag, vec![choose]),
            ]
            .into(),
        );
        dag.set_output_offsets(vec![0]);
        dag.set_encode_type(EncodeType::TypeDefault);
        let mut req = request.clone();
        req.set_data(dag.write_to_bytes().unwrap());
        req.mut_ranges()[0].set_start(encode_row_key(table_id, id));
        req.mut_ranges()[0].set_end(encode_row_key(table_id, id + 1));

        for (enabled, expected) in [false, true].into_iter().zip(expected) {
            let watch = observe(tag);
            let endpoint = make_endpoint(enabled);
            let response = block_on(endpoint.parse_and_handle_unary_request(req.clone(), None));
            assert!(
                !response.has_region_error() && response.get_other_error().is_empty(),
                "{tag} {response:?}"
            );
            let decoded: SelectResponse = protobuf::parse_from_bytes(response.get_data()).unwrap();
            assert_eq!(decoded.get_warning_count(), 0, "{tag} {enabled}");
            if let Some(expected) = expected {
                assert!(!decoded.has_error(), "{tag} {enabled}: {decoded:?}");
                let bytes: Vec<_> = decoded
                    .get_chunks()
                    .iter()
                    .flat_map(|page| page.get_rows_data().iter().copied())
                    .collect();
                assert_eq!(
                    bytes,
                    encode_key(
                        &mut EvalContext::default(),
                        &[Datum::Dec(expected.parse().unwrap())]
                    )
                    .unwrap(),
                    "{tag} {enabled}"
                );
            } else {
                assert_eq!(
                    decoded.get_error().get_code(),
                    1690,
                    "{tag} {enabled}: {decoded:?}"
                );
                assert!(
                    decoded.get_chunks().is_empty(),
                    "{tag} {enabled}: {decoded:?}"
                );
            }
            let trace = watch.trace.lock().unwrap();
            assert_eq!(trace.native, usize::from(!enabled), "{tag} {enabled}");
            assert_eq!(trace.opens.len(), usize::from(enabled), "{tag} {enabled}");
            assert_eq!(trace.catalog_decline, None, "{tag} {enabled}");
            assert_eq!(endpoint.settled_memory_quota_in_use_for_test(), 0);
        }
    }

    let amount = field(FieldTypeTp::NewDecimal, 18, 4);
    let mut amount_column = ColumnInfo::default();
    amount_column.set_column_id(6);
    amount_column.set_tp(amount.get_tp());
    amount_column.set_column_len(amount.get_flen());
    amount_column.set_decimal(amount.get_decimal());
    amount_column.set_collation(63);
    let mut filter_scan = scan.clone();
    let handle = filter_scan.get_tbl_scan().get_columns()[0].clone();
    filter_scan
        .mut_tbl_scan()
        .set_columns(vec![handle, amount_column].into());
    // These are the actual Go PbConverter payloads for 9.99 and 9.9900.
    for (tag, wire) in [
        ("decimal-filter-working-literal", &[3, 2, 0x89, 0x63][..]),
        (
            "decimal-filter-fitted-literal",
            &[5, 4, 0x89, 0x26, 0xac][..],
        ),
    ] {
        let mut selection = Executor::default();
        selection.set_executor_id(tag.into());
        selection.set_tp(ExecType::TypeSelection);
        selection.mut_selection().mut_conditions().push(call(
            ScalarFuncSig::EqDecimal,
            &boolean,
            vec![
                slot(1, &amount),
                literal(ExprType::MysqlDecimal, &amount, wire),
            ],
        ));
        let mut dag = DagRequest::default();
        dag.set_executors(vec![filter_scan.clone(), selection].into());
        dag.set_output_offsets(vec![0]);
        dag.set_encode_type(EncodeType::TypeDefault);
        let mut req = request.clone();
        req.set_data(dag.write_to_bytes().unwrap());
        let expected = encode_key(&mut EvalContext::default(), &[Datum::I64(1)]).unwrap();
        for enabled in [false, true] {
            let stage = observe(tag);
            let endpoint = make_endpoint(enabled);
            let outer = block_on(endpoint.parse_and_handle_unary_request(req.clone(), None));
            assert!(
                !outer.has_region_error() && outer.get_other_error().is_empty(),
                "{tag}: {outer:?}"
            );
            let response: SelectResponse = protobuf::parse_from_bytes(outer.get_data()).unwrap();
            assert!(!response.has_error(), "{tag}: {response:?}");
            assert_eq!(response.get_warning_count(), 0);
            let rows: Vec<_> = response
                .get_chunks()
                .iter()
                .flat_map(|chunk| chunk.get_rows_data().iter().copied())
                .collect();
            assert_eq!(rows, expected, "{tag} enabled={enabled}");
            let trace = stage.trace.lock().unwrap();
            assert_eq!(trace.native, usize::from(!enabled), "{tag} {enabled}");
            assert_eq!(trace.opens.len(), usize::from(enabled), "{tag} {enabled}");
            assert_eq!(trace.catalog_decline, None);
            assert_eq!(endpoint.settled_memory_quota_in_use_for_test(), 0);
        }
    }

    let declared = field(FieldTypeTp::NewDecimal, 5, 4);
    let scale_nine = field(FieldTypeTp::NewDecimal, 10, 9);
    let json = field(FieldTypeTp::Json, -1, -1);
    let signed = field(FieldTypeTp::LongLong, 20, 0);
    let mut unsigned = signed.clone();
    unsigned.set_flag(FieldTypeFlag::UNSIGNED.bits());
    let mut division_wire: &[u8] = &[9, 9, 0x89, 0xef, 0x21, 0xaa];
    let mut tenth_wire: &[u8] = &[1, 1, 0x81];
    let division = literal(ExprType::MysqlDecimal, &declared, division_wire);
    // Go declares the literal 0.1 with its own digits.
    let tenth = literal(
        ExprType::MysqlDecimal,
        &field(FieldTypeTp::NewDecimal, 1, 1),
        tenth_wire,
    );
    let division_result = division_wire.read_decimal().unwrap();
    let tenth_result = tenth_wire.read_decimal().unwrap();
    let max = Json::from_u64(u64::MAX).unwrap();
    let mut max_json_wire = Vec::new();
    max_json_wire.write_json(max.as_ref()).unwrap();
    let max_literal = literal(ExprType::MysqlJson, &json, &max_json_wire);
    let same_json_null = || literal(ExprType::MysqlJson, &json, &[0x04, 0x00]);
    let mut minus_one_wire = Vec::new();
    minus_one_wire
        .write_json(Json::from_i64(-1).unwrap().as_ref())
        .unwrap();
    let supported_signed = call(
        ScalarFuncSig::CastJsonAsInt,
        &signed,
        vec![literal(ExprType::MysqlJson, &json, &minus_one_wire)],
    );
    let int_literal = |value: i64| {
        let mut wire = Vec::new();
        wire.write_i64(value).unwrap();
        literal(ExprType::Int64, &signed, &wire)
    };
    // CAST(-1 AS UNSIGNED), which the planner's UNION flag makes 0.
    let minus_one_unsigned = |in_union: bool| {
        let mut cast = call(
            ScalarFuncSig::CastIntAsInt,
            &unsigned,
            vec![int_literal(-1)],
        );
        let mut metadata = InUnionMetadata::default();
        metadata.set_in_union(in_union);
        cast.set_val(metadata.write_to_bytes().unwrap());
        cast
    };
    let integer = field(FieldTypeTp::NewDecimal, 1, 0);
    let fitted_product = field(FieldTypeTp::NewDecimal, 2, 0);
    let cases = [
        (
            "literal-multiply-fitted-decimal",
            vec![call(
                ScalarFuncSig::MultiplyDecimal,
                &fitted_product,
                vec![
                    literal(ExprType::MysqlDecimal, &integer, &[1, 0, 0x82]),
                    literal(ExprType::MysqlDecimal, &integer, &[1, 0, 0x83]),
                ],
            )],
            vec![Datum::Dec("6".parse().unwrap())],
            true,
        ),
        (
            "typed-wire-literals",
            vec![
                division.clone(),
                tenth.clone(),
                max_literal.clone(),
                same_json_null(),
                literal(ExprType::Null, &json, &[]),
                call(
                    ScalarFuncSig::UnaryNotDecimal,
                    &boolean,
                    vec![division.clone()],
                ),
            ],
            vec![
                Datum::Dec(division_result),
                Datum::Dec(tenth_result),
                Datum::Json(max),
                Datum::Json(Json::none().unwrap()),
                Datum::Null,
                Datum::I64(0),
            ],
            true,
        ),
        (
            "literal-eq-decimal-working-arrow",
            vec![call(
                ScalarFuncSig::EqDecimal,
                &boolean,
                vec![division.clone(), division.clone()],
            )],
            vec![Datum::I64(1)],
            true,
        ),
        (
            "literal-eq-decimal-fitted-arrow",
            vec![call(
                ScalarFuncSig::EqDecimal,
                &boolean,
                vec![
                    literal(ExprType::MysqlDecimal, &integer, &[1, 0, 0x89]),
                    literal(ExprType::MysqlDecimal, &integer, &[1, 0, 0x89]),
                ],
            )],
            vec![Datum::I64(1)],
            true,
        ),
        (
            "literal-cast-decimal-native",
            vec![call(
                ScalarFuncSig::CastDecimalAsDecimal,
                &scale_nine,
                vec![division],
            )],
            vec![Datum::Dec(division_result)],
            false,
        ),
        (
            "literal-cast-decimal-int-arrow",
            vec![call(ScalarFuncSig::CastDecimalAsInt, &signed, vec![tenth])],
            vec![Datum::I64(0)],
            true,
        ),
        (
            "literal-cast-int-unsigned-arrow",
            vec![
                minus_one_unsigned(false),
                minus_one_unsigned(true),
                call(
                    ScalarFuncSig::GtInt,
                    &boolean,
                    vec![minus_one_unsigned(false), int_literal(0)],
                ),
            ],
            vec![Datum::U64(u64::MAX), Datum::U64(0), Datum::I64(1)],
            true,
        ),
        (
            "literal-cast-json-unsigned-arrow",
            vec![call(
                ScalarFuncSig::CastJsonAsInt,
                &unsigned,
                vec![max_literal],
            )],
            vec![Datum::U64(u64::MAX)],
            true,
        ),
        (
            "literal-cast-json-signed-arrow",
            vec![supported_signed],
            vec![Datum::I64(-1)],
            true,
        ),
    ];
    for (tag, outputs, expected, delegates) in cases {
        let fields: Vec<_> = outputs
            .iter()
            .map(|expr| expr.get_field_type().clone())
            .collect();
        let mut dag = DagRequest::default();
        dag.set_output_offsets((0..outputs.len() as u32).collect());
        dag.set_executors(vec![scan.clone(), projection(tag, outputs)].into());
        dag.set_encode_type(EncodeType::TypeDefault);
        let mut literal_request = request.clone();
        literal_request.set_data(dag.write_to_bytes().unwrap());
        let expected = encode_key(&mut EvalContext::default(), &expected)
            .unwrap()
            .repeat(3);
        for enabled in [false, true] {
            let stage = observe(tag);
            let endpoint = make_endpoint(enabled);
            let outer =
                block_on(endpoint.parse_and_handle_unary_request(literal_request.clone(), None));
            assert!(
                !outer.has_region_error() && outer.get_other_error().is_empty(),
                "{tag} {enabled} {outer:?}"
            );
            let response: SelectResponse = protobuf::parse_from_bytes(outer.get_data()).unwrap();
            assert!(!response.has_error(), "{tag} {enabled} {response:?}");
            assert_eq!(response.get_warning_count(), 0);
            let wire: Vec<_> = response
                .get_chunks()
                .iter()
                .flat_map(|chunk| chunk.get_rows_data().iter().copied())
                .collect();
            assert_eq!(wire, expected, "{tag} {enabled}");
            let trace = stage.trace.lock().unwrap();
            assert_eq!(trace.encoded_schema, fields, "{tag} {enabled}");
            let delegated = enabled && delegates;
            assert_eq!(trace.native, usize::from(!delegated), "{tag} {enabled}");
            assert_eq!(trace.opens.len(), usize::from(delegated), "{tag} {enabled}");
            if tag == "literal-cast-decimal-int-arrow" {
                assert!(response.get_warnings().is_empty());
                if enabled {
                    assert_eq!(trace.opens, ["projection"]);
                }
            }
            if tag == "typed-wire-literals" && delegated {
                assert_eq!(
                    trace
                        .arrow_types
                        .iter()
                        .map(|ty| format!("{ty:?}"))
                        .collect::<Vec<_>>(),
                    [
                        "FixedSizeBinary(40)",
                        "Decimal128(1, 1)",
                        "Binary",
                        "Binary",
                        "Binary",
                        "Boolean"
                    ]
                );
            }
            assert_eq!(endpoint.settled_memory_quota_in_use_for_test(), 0);
            println!(
                "{tag} enabled={enabled} native={} bp={:?} rows={}",
                trace.native,
                trace.opens,
                hex::encode(wire)
            );
        }
    }
}

#[test]
fn tiforth_type_representatives_through_endpoint() {
    use codec::prelude::NumberEncoder;
    use tidb_query_datatype::{
        FieldTypeFlag, FieldTypeTp,
        codec::{
            datum::{Datum, encode_key},
            mysql::{Duration, Time, TimeType, VectorFloat32, VectorFloat32Encoder},
            table::{encode_row, encode_row_key},
        },
        expr::{EvalContext, SqlMode},
    };
    use tidb_query_executors::tiforth_projection_test::{native_selections, observe};
    use tikv_util::config::ReadableSize;
    use tipb::{
        ColumnInfo, EncodeType, ExecType, ExprType, FieldType, ScalarFuncSig, SelectResponse,
    };

    use crate::storage::txn::tests::{must_commit, must_prewrite_put};

    fn column(id: i64, kind: FieldTypeTp, width: i32, fsp: i32) -> ColumnInfo {
        let mut c = ColumnInfo::default();
        c.set_column_id(id);
        c.set_tp(kind as i32);
        c.set_column_len(width);
        c.set_decimal(fsp);
        c.set_collation(63);
        c
    }

    fn slot(index: i64, field: &FieldType) -> Expr {
        let mut value = Vec::new();
        value.write_i64(index).unwrap();
        let mut node = Expr::default();
        node.set_tp(ExprType::ColumnRef);
        node.set_val(value);
        node.set_field_type(field.clone());
        node
    }

    fn literal(kind: ExprType, field: &FieldType, value: Vec<u8>) -> Expr {
        let mut node = Expr::default();
        node.set_tp(kind);
        node.set_field_type(field.clone());
        node.set_val(value);
        node
    }

    fn call(signature: ScalarFuncSig, input: Expr, width: i32) -> Expr {
        let mut node = Expr::default();
        node.set_tp(ExprType::ScalarFunc);
        node.set_sig(signature);
        node.mut_field_type().set_tp(FieldTypeTp::LongLong as i32);
        node.mut_field_type().set_flen(width);
        node.mut_field_type().set_decimal(0);
        node.mut_field_type().set_collate(63);
        node.mut_children().push(input);
        node
    }

    let mut handle = column(1, FieldTypeTp::LongLong, 20, 0);
    handle.set_pk_handle(true);
    handle.set_flag(FieldTypeFlag::NOT_NULL.bits() as i32);
    let columns = vec![
        handle,
        column(2, FieldTypeTp::Date, 10, 0),
        column(3, FieldTypeTp::Timestamp, 19, 0),
        column(4, FieldTypeTp::Duration, 17, 6),
        column(5, FieldTypeTp::Float, 12, -1),
        column(6, FieldTypeTp::TiDbVectorFloat32, -1, 0),
    ];
    let packed_date = ((2026u64 * 13 + 1) * 32 + 31) << 41;
    let packed_timestamp = packed_date | ((23 << 12 | 30 << 6) << 24);
    let mut context = EvalContext::default();
    let date = Time::from_packed_u64(&mut context, packed_date, TimeType::Date, 0).unwrap();
    let timestamp =
        Time::from_packed_u64(&mut context, packed_timestamp, TimeType::Timestamp, 0).unwrap();
    let duration = Duration::parse(&mut context, "-31:30:45.001234", 6).unwrap();
    let rows = [
        vec![
            Datum::Time(date),
            Datum::Time(timestamp),
            Datum::Dur(duration),
            Datum::F64(-0.4),
            Datum::VectorFloat32(VectorFloat32::from_f32(vec![1.0, 2.1, 3.3]).unwrap()),
        ],
        vec![Datum::Null; 5],
        vec![
            Datum::Time(date),
            Datum::Null,
            Datum::Null,
            Datum::F64(-0.0),
            Datum::VectorFloat32(VectorFloat32::from_f32(vec![]).unwrap()),
        ],
    ];

    const TABLE: i64 = 1290;
    let mut engine = TestEngineBuilder::new().build().unwrap();
    for (index, values) in rows.into_iter().enumerate() {
        let key = encode_row_key(TABLE, index as i64 + 1);
        let record = encode_row(&mut EvalContext::default(), values, &[2, 3, 4, 5, 6]).unwrap();
        must_prewrite_put(&mut engine, &key, &record, &key, 10);
        must_commit(&mut engine, &key, 10, 20);
    }
    let read_pool = ReadPool::from(build_read_pool_for_test(
        &CoprReadPoolConfig::default_for_test(),
        engine,
    ));
    for (zone, fsp, input_case) in [
        (0, 6, "columns"),
        (8 * 3600, 6, "columns"),
        (0, -1, "columns"),
        (0, 0, "columns"),
        (0, -2, "columns"),
        (0, 7, "columns"),
        (0, 6, "literals"),
        (8 * 3600, 6, "literals"),
        (0, 6, "narrow_float"),
        (0, 0, "fractional_duration"),
        (0, 6, "zero_date_warning"),
    ] {
        let use_literals = input_case != "columns";
        let mut columns = columns.clone();
        columns[3].set_decimal(fsp);
        let fields: Vec<_> = columns
            .iter()
            .map(native_selections::field_type_from_column_info)
            .collect();
        let mut dag = DagRequest::default();
        dag.set_time_zone_offset(zone);
        if input_case == "zero_date_warning" {
            dag.set_sql_mode(SqlMode::NO_ZERO_DATE.bits());
            dag.set_max_warning_count(8);
        }
        let mut scan = Executor::default();
        scan.set_tp(ExecType::TypeTableScan);
        scan.mut_tbl_scan().set_table_id(TABLE);
        scan.mut_tbl_scan().set_columns(columns.into());
        dag.mut_executors().push(scan);
        let mut inputs = (1..6)
            .map(|index| slot(index as i64, &fields[index]))
            .collect::<Vec<_>>();
        if use_literals {
            let mut date_wire = Vec::new();
            let literal_date = if input_case == "zero_date_warning" {
                0
            } else {
                packed_date
            };
            date_wire.write_u64(literal_date).unwrap();
            let mut timestamp_wire = Vec::new();
            timestamp_wire.write_u64(packed_timestamp).unwrap();
            let mut duration_wire = Vec::new();
            duration_wire.write_i64(duration.to_nanos()).unwrap();
            let mut float_wire = Vec::new();
            let float = if input_case == "narrow_float" {
                // Native TiKV still evaluates this payload as a negative Real.
                -f64::MIN_POSITIVE
            } else {
                f64::from(-0.4_f32)
            };
            float_wire.write_f64(float).unwrap();
            let mut vector_wire = Vec::new();
            let vector = VectorFloat32::from_f32(vec![1.0, 2.1, 3.3]).unwrap();
            vector_wire.write_vector_float32(vector.as_ref()).unwrap();
            inputs = vec![
                literal(ExprType::MysqlTime, &fields[1], date_wire),
                literal(ExprType::MysqlTime, &fields[2], timestamp_wire),
                literal(ExprType::MysqlDuration, &fields[3], duration_wire),
                literal(ExprType::Float32, &fields[4], float_wire),
                literal(ExprType::TiDbVectorFloat32, &fields[5], vector_wire),
            ];
        }
        let mut outputs = vec![slot(0, &fields[0])];
        outputs.extend(
            [
                (ScalarFuncSig::Month, 2),
                (ScalarFuncSig::Month, 2),
                (ScalarFuncSig::Hour, 3),
                (ScalarFuncSig::Sign, 20),
                (ScalarFuncSig::VecDimsSig, 20),
            ]
            .into_iter()
            .zip(inputs)
            .map(|((signature, width), input)| call(signature, input, width)),
        );
        let output_fields: Vec<_> = outputs
            .iter()
            .map(|node| node.get_field_type().clone())
            .collect();
        let mut project = Executor::default();
        project.set_tp(ExecType::TypeProjection);
        let label = format!("type-representatives-{zone}-fsp-{fsp}-{input_case}");
        project.set_executor_id(label.clone());
        project.mut_projection().set_exprs(outputs.into());
        dag.mut_executors().push(project);
        dag.set_output_offsets((0..6).collect());
        dag.set_encode_type(EncodeType::TypeDefault);
        dag.set_collect_execution_summaries(true);

        let mut request = coppb::Request::default();
        request
            .mut_context()
            .set_isolation_level(IsolationLevel::Si);
        request.set_tp(REQ_TYPE_DAG);
        request.set_start_ts(100);
        request.set_data(dag.write_to_bytes().unwrap());
        let mut range = coppb::KeyRange::default();
        range.set_start(encode_row_key(TABLE, 1));
        range.set_end(encode_row_key(TABLE, 4));
        request.mut_ranges().push(range);
        let timestamp_month = Some(if zone == 0 { 1 } else { 2 });
        let date_month = if input_case == "zero_date_warning" {
            0
        } else {
            1
        };
        let values = [
            Some(date_month),
            timestamp_month,
            Some(31),
            Some(-1),
            Some(3),
        ];
        let expected = [
            values,
            if use_literals { values } else { [None; 5] },
            if use_literals {
                values
            } else {
                [Some(1), None, None, Some(0), Some(0)]
            },
        ]
        .into_iter()
        .enumerate()
        .flat_map(|(index, row)| {
            let datums: Vec<_> = std::iter::once(Datum::I64(index as i64 + 1))
                .chain(
                    row.into_iter()
                        .map(|value| value.map_or(Datum::Null, Datum::I64)),
                )
                .collect();
            encode_key(&mut EvalContext::default(), &datums).unwrap()
        })
        .collect::<Vec<_>>();

        for enabled in [false, true] {
            let encoder = observe(&label);
            let stages = native_selections::observe_with_projection(dag.get_executors());
            let endpoint = Endpoint::<RocksEngine>::new(
                &Config {
                    end_point_enable_tiforth: enabled,
                    end_point_memory_quota: ReadableSize(64 << 20),
                    ..Config::default()
                },
                read_pool.handle(),
                ConcurrencyManager::new_for_test(1.into()),
                ResourceTagFactory::new_for_test(),
                Arc::new(QuotaLimiter::default()),
                None,
            );
            let outer = block_on(endpoint.parse_and_handle_unary_request(request.clone(), None));
            assert!(!outer.has_region_error(), "{outer:?}");
            let response: SelectResponse = protobuf::parse_from_bytes(outer.get_data()).unwrap();
            let actual = response
                .get_chunks()
                .iter()
                .flat_map(|chunk| chunk.get_rows_data().iter().copied())
                .collect::<Vec<_>>();
            let [(1, projection)] = stages.stages.as_slice() else {
                panic!("expected a single Projection at executor ordinal one");
            };
            let trace = projection.trace.lock().unwrap();
            let invalid_fsp = matches!(fsp, -2 | 7);
            let delegated = enabled && !invalid_fsp;
            assert_eq!(trace.opens.len(), usize::from(delegated), "{trace:?}");
            assert_eq!(trace.native, usize::from(!enabled), "{trace:?}");
            assert_eq!(endpoint.settled_memory_quota_in_use_for_test(), 0);
            if invalid_fsp {
                // No Go plan has this declaration. Native finds it when it
                // decodes the first value, TiForth when it binds the plan.
                assert_eq!(trace.bind_attempts, 0, "{trace:?}");
                assert!(actual.is_empty(), "{label}: {actual:02x?}");
                assert_eq!(response.get_warning_count(), 0, "{label}: {response:?}");
                assert!(response.get_warnings().is_empty(), "{label}: {response:?}");
                let error = response.get_error();
                if enabled {
                    let refusal = outer.get_other_error();
                    let declared = format!("decimal {fsp}");
                    assert!(refusal.contains(&declared), "{label}: {outer:?}");
                    assert!(!response.has_error(), "{label}: {response:?}");
                } else {
                    assert!(outer.get_other_error().is_empty(), "{label}: {outer:?}");
                    assert_eq!(
                        error.get_msg(),
                        "invalid data type: Failed to decode datum payload as duration",
                        "{label}: {response:?}"
                    );
                }
                eprintln!(
                    "TYPE_129_TIKV_FSP fsp={fsp} bp={enabled} native={} opens={} other_error={:?} data_code={} data_error={:?} warnings={} wire={actual:02x?}",
                    trace.native,
                    trace.opens.len(),
                    outer.get_other_error(),
                    error.get_code(),
                    error.get_msg(),
                    response.get_warning_count()
                );
                continue;
            }
            assert!(outer.get_other_error().is_empty(), "{outer:?}");
            assert!(!response.has_error(), "{response:?}");
            // Native checks a zero DATE constant again when it compiles the
            // plan. Go reads a constant as it is (`Constant.EvalTime`).
            let warns = input_case == "zero_date_warning" && !enabled;
            assert_eq!(response.get_warning_count() > 0, warns, "{response:?}");
            assert_eq!(response.get_warnings().is_empty(), !warns, "{response:?}");
            assert_eq!(actual, expected, "{label}, TiForth={enabled}");
            assert_eq!(encoder.trace.lock().unwrap().encoded_schema, output_fields);
            let record = if use_literals {
                assert_eq!(
                    trace.bind_attempts,
                    if enabled { 6 } else { 0 },
                    "{trace:?}"
                );
                "TYPE_129_TIKV_LITERALS"
            } else if fsp == 6 {
                "TYPE_129_TIKV"
            } else {
                "TYPE_129_TIKV_FSP"
            };
            eprintln!(
                "{record} case={input_case} zone={zone} fsp={fsp} bp={enabled} native={} opens={} attempts={} fields={output_fields:?} wire={actual:02x?} warnings={:?}",
                trace.native,
                trace.opens.len(),
                trace.bind_attempts,
                response.get_warnings()
            );
        }
    }
}
