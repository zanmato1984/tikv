// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

#[test]
fn tiforth_projection_outputs_through_endpoint() {
    use codec::prelude::NumberEncoder;
    use tidb_query_datatype::{
        FieldTypeTp,
        codec::{
            datum::{self, Datum},
            mysql::{Duration, Time, TimeType, VectorFloat32},
            table::{encode_row, encode_row_key},
        },
        expr::EvalContext,
    };
    use tidb_query_executors::tiforth_projection_test::{native_selections, observe};
    use tikv_util::config::ReadableSize;
    use tipb::{ColumnInfo, EncodeType, ExecType, ExprType, ScalarFuncSig, SelectResponse};

    use crate::storage::txn::tests::{must_commit, must_prewrite_put};

    // The binder can read every source below. Only a subset can be
    // projected back to TiKV, even if no scalar function is involved.
    let columns: Vec<_> = [
        (FieldTypeTp::Date, 10, 0),
        (FieldTypeTp::Date, 10, 0),
        (FieldTypeTp::DateTime, 19, 0),
        (FieldTypeTp::Timestamp, 19, 0),
        (FieldTypeTp::Duration, 17, 6),
        (FieldTypeTp::Float, 12, -1),
        (FieldTypeTp::Double, 22, -1),
        (FieldTypeTp::TiDbVectorFloat32, -1, 0),
        (FieldTypeTp::LongLong, 20, 0),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (tp, width, scale))| {
        let mut column = ColumnInfo::default();
        column.set_column_id(i as i64 + 1);
        column.set_tp(tp as i32);
        column.set_column_len(width);
        column.set_decimal(scale);
        column.set_collation(63);
        column
    })
    .collect();
    let fields: Vec<_> = columns
        .iter()
        .map(native_selections::field_type_from_column_info)
        .collect();
    let slot = |i: usize| {
        let mut expr = Expr::default();
        expr.set_tp(ExprType::ColumnRef);
        expr.set_field_type(fields[i].clone());
        expr.mut_val().write_i64(i as i64).unwrap();
        expr
    };
    let call = |sig, i: usize, args: Vec<Expr>| {
        let mut expr = Expr::default();
        expr.set_tp(ExprType::ScalarFunc);
        expr.set_sig(sig);
        expr.set_field_type(fields[i].clone());
        expr.set_children(args.into());
        expr
    };

    const TABLE: i64 = 1291;
    const PARTIAL: u64 = ((2024 * 13 + 2) * 32) << 41; // 2024-02-00
    const LEAP: u64 = ((2024 * 13 + 2) * 32 + 29) << 41;
    let mut engine = TestEngineBuilder::new().build().unwrap();
    let mut ctx = EvalContext::default();
    let leap = Datum::Time(Time::from_packed_u64(&mut ctx, LEAP, TimeType::Date, 0).unwrap());
    let zero = Datum::Time(Time::from_packed_u64(&mut ctx, 0, TimeType::Date, 0).unwrap());
    let clock = LEAP | (17 << 36);
    let mut rows = vec![
        vec![
            leap.clone(),
            zero.clone(),
            Datum::Time(Time::from_packed_u64(&mut ctx, clock, TimeType::DateTime, 0).unwrap()),
            Datum::Time(Time::from_packed_u64(&mut ctx, clock, TimeType::Timestamp, 0).unwrap()),
            Datum::Dur(Duration::parse(&mut ctx, "-31:30:45.001234", 6).unwrap()),
            Datum::F64(-0.5),
            Datum::F64(2.75),
            Datum::VectorFloat32(VectorFloat32::from_f32(vec![1.0, 2.0]).unwrap()),
            Datum::I64(-41),
        ],
        vec![Datum::Null; columns.len()],
        vec![Datum::Null; columns.len()],
        vec![Datum::Null; columns.len()],
        vec![Datum::Null; columns.len()],
    ];
    rows[1][1] = leap;
    rows[2][0] = zero;
    rows[4][0] = Datum::Time(Time::from_packed_u64(&mut ctx, PARTIAL, TimeType::Date, 0).unwrap());
    let ids = columns
        .iter()
        .map(ColumnInfo::get_column_id)
        .collect::<Vec<_>>();
    for (i, values) in rows.into_iter().enumerate() {
        let key = encode_row_key(TABLE, i as i64 + 1);
        let record = encode_row(&mut ctx, values, &ids).unwrap();
        must_prewrite_put(&mut engine, &key, &record, &key, 10);
        must_commit(&mut engine, &key, 10, 20);
    }
    let read_pool = ReadPool::from(build_read_pool_for_test(
        &CoprReadPoolConfig::default_for_test(),
        engine,
    ));
    let mut cases = vec![
        ("date", vec![slot(0)], true),
        (
            "ifnull",
            vec![call(ScalarFuncSig::IfNullTime, 0, vec![slot(0), slot(1)])],
            true,
        ),
        (
            "coalesce",
            vec![call(ScalarFuncSig::CoalesceTime, 0, vec![slot(0), slot(1)])],
            true,
        ),
        (
            "cast",
            vec![call(ScalarFuncSig::CastIntAsReal, 6, vec![slot(8)])],
            false,
        ),
        ("mixed", vec![slot(0), slot(6)], false),
    ];
    for (i, name) in [
        "datetime",
        "timestamp",
        "duration",
        "float",
        "double",
        "vector",
    ]
    .into_iter()
    .enumerate()
    {
        cases.push((name, vec![slot(i + 2)], false));
    }
    for (label, exprs, writable) in cases {
        // In the mixed projection the second column must veto the whole stage.
        let expected_fields: Vec<_> = exprs
            .iter()
            .map(|expr| expr.get_field_type().clone())
            .collect();
        let rejected_code = exprs.last().unwrap().get_field_type().get_tp();
        let mut dag = DagRequest::default();
        let mut scan = Executor::default();
        scan.set_tp(ExecType::TypeTableScan);
        scan.mut_tbl_scan().set_table_id(TABLE);
        scan.mut_tbl_scan().set_columns(columns.clone().into());
        dag.mut_executors().push(scan);
        let mut project = Executor::default();
        project.set_tp(ExecType::TypeProjection);
        project.set_executor_id(format!("projection-output-{label}"));
        dag.set_output_offsets((0..exprs.len() as u32).collect());
        project.mut_projection().set_exprs(exprs.into());
        dag.mut_executors().push(project);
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
        range.set_end(encode_row_key(TABLE, 6));
        request.mut_ranges().push(range);
        let mut native = None;
        for enabled in [false, true] {
            let encoder = observe(dag.get_executors().last().unwrap().get_executor_id());
            let stages = native_selections::observe_with_projection(dag.get_executors());
            let endpoint = Endpoint::<RocksEngine>::new(
                &Config {
                    end_point_enable_tiforth_projection: enabled,
                    end_point_tiforth_task_count: tiforth_test_task_count(),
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
            assert!(
                !outer.has_region_error() && outer.get_other_error().is_empty(),
                "{label}: {outer:?}"
            );
            let res: SelectResponse = protobuf::parse_from_bytes(outer.get_data()).unwrap();
            assert!(!res.has_error(), "{label}: {res:?}");
            assert_eq!(res.get_warning_count(), 0, "{label}");
            assert_eq!(res.get_output_counts(), &[5], "{label}");
            let data = res
                .get_chunks()
                .iter()
                .flat_map(|c| c.get_rows_data().iter().copied())
                .collect::<Vec<_>>();
            assert!(!data.is_empty(), "{label}");
            if writable {
                let fallback = if label == "date" {
                    Datum::Null
                } else {
                    Datum::U64(LEAP)
                };
                let expected = [
                    Datum::U64(LEAP),
                    fallback,
                    Datum::U64(0),
                    Datum::Null,
                    Datum::U64(PARTIAL),
                ];
                assert_eq!(
                    datum::decode(&mut data.as_slice()).unwrap(),
                    expected,
                    "{label}"
                );
                // Native direct projection forwards the compact stored value.
                // Materialized columns encode the same packed DATE as a key.
                let wire = if label == "date" && !enabled {
                    datum::encode_value(&mut ctx, &expected)
                } else {
                    datum::encode_key(&mut ctx, &expected)
                }
                .unwrap();
                assert_eq!(data, wire, "{label} enabled={enabled}");
                println!(
                    "DATE {label} enabled={enabled} schema={expected_fields:?} wire={} decoded={expected:?}",
                    hex::encode(&data)
                );
            }
            assert_eq!(
                encoder.trace.lock().unwrap().encoded_schema,
                expected_fields,
                "{label}"
            );
            if enabled && label != "date" {
                assert_eq!(native.as_ref(), Some(&data), "{label}");
            } else if !enabled {
                native = Some(data);
            }
            let [(1, stage)] = stages.stages.as_slice() else {
                panic!("missing projection")
            };
            let trace = stage.trace.lock().unwrap();
            let routed = enabled && writable;
            assert_eq!(trace.opens.len(), usize::from(routed), "{label}: {trace:?}");
            assert_eq!(trace.native, usize::from(!routed), "{label}: {trace:?}");
            if enabled && !writable {
                assert_eq!(
                    trace.catalog_decline.as_deref(),
                    Some(format!("the host cannot write field type code {rejected_code}").as_str()),
                    "{label}: {trace:?}"
                );
                assert_eq!(
                    trace.bind_attempts,
                    usize::from(label == "cast"),
                    "{label}: {trace:?}"
                );
            }
            assert_eq!(endpoint.memory_quota_for_test().in_use(), 0);
            println!(
                "projection output {label}: on={enabled} opens={:?} native={} decline={:?}",
                trace.opens, trace.native, trace.catalog_decline
            );
        }
    }
}
