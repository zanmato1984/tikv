// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

#[test]
fn tiforth_projection_outputs_through_endpoint() {
    use codec::prelude::{NumberDecoder, NumberEncoder};
    use tidb_query_datatype::{
        FieldTypeTp,
        codec::{
            chunk::Chunk,
            datum::{self, Datum},
            mysql::{Duration, Time, TimeType, VectorFloat32},
            table::{encode_row, encode_row_key},
        },
        expr::EvalContext,
    };
    use tidb_query_executors::{
        runner::{BoundaryReceipt, RouteCapture},
        tiforth_projection_test::{native_selections, observe},
    };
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
        (FieldTypeTp::LongLong, 20, 0), // FROM_DAYS input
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
            Datum::I64(739_310),
        ],
        vec![Datum::Null; columns.len()],
        vec![Datum::Null; columns.len()],
        vec![Datum::Null; columns.len()],
        vec![Datum::Null; columns.len()],
    ];
    rows[1][1] = leap;
    rows[2][0] = zero;
    rows[4][0] = Datum::Time(Time::from_packed_u64(&mut ctx, PARTIAL, TimeType::Date, 0).unwrap());
    rows[1][9] = Datum::I64(3_652_425);
    rows[2][9] = Datum::I64(4_294_967_662);
    rows[4][9] = Datum::I64(366);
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
    // A TiForth root encodes its Arrow pages straight into the response. Each
    // encoded batch leaves one `out` receipt; the native route leaves none.
    let assert_out =
        |receipts: &[BoundaryReceipt], rows: u64, bytes: usize, label: &str, aliased: bool| {
            // The scan's conversions into Arrow (`in`) come with the encoder's.
            // An alias reads no column, so its scan converts nothing.
            let (inbound, receipts): (Vec<&BoundaryReceipt>, Vec<_>) =
                receipts.iter().partition(|r| r.direction == "in");
            assert!(
                inbound
                    .iter()
                    .all(|r| r.rows > 0 && if aliased { r.bytes == 0 } else { r.ns > 0 }),
                "{label}: {inbound:?}"
            );
            assert!(!receipts.is_empty(), "{label}: no Arrow encoding");
            assert!(
                receipts.iter().all(|r| r.direction == "out" && r.ns > 0),
                "{label}: {receipts:?}"
            );
            assert_eq!(
                receipts.iter().map(|r| r.rows).sum::<u64>(),
                rows,
                "{label}"
            );
            assert_eq!(
                receipts.iter().map(|r| r.bytes).sum::<u64>(),
                bytes as u64,
                "{label}"
            );
        };
    let mut cases = vec![
        ("date", vec![slot(0)], true),
        (
            "from_days",
            vec![call(ScalarFuncSig::FromDays, 0, vec![slot(9)])],
            true,
        ),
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
            true,
        ),
        (
            "multiply-real",
            vec![call(ScalarFuncSig::MultiplyReal, 6, vec![slot(6), slot(6)])],
            true,
        ),
        ("mixed", vec![slot(0), slot(6)], true),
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
        // Keep the positive list explicit. VectorFloat32 is still input-only.
        let writable = matches!(
            name,
            "datetime" | "timestamp" | "duration" | "float" | "double"
        );
        cases.push((name, vec![slot(i + 2)], writable));
    }
    // A DATETIME column read declared with fsp 3 is still an alias: native
    // and TiForth both type a column read by the column it reads (fsp 0),
    // whatever it declares. No plain column read binds to a type other than
    // its input's, so no column read case here materializes. The one
    // difference the bound path keeps is a binary string read's collation
    // sign (old or new collation framework, `input_field`); native types
    // that read by the column too, so the alias is the native type there.
    let mut datetime_fsp = slot(2);
    datetime_fsp.mut_field_type().set_decimal(3);
    cases.push(("datetime-fsp", vec![datetime_fsp], true));
    // The column a plain column read names, if the expression is one.
    let input = |expr: &Expr| {
        (expr.get_tp() == ExprType::ColumnRef)
            .then(|| &fields[expr.get_val().read_i64().unwrap() as usize])
    };
    for (label, exprs, writable) in cases {
        // Plain column reads only: TiForth forwards them unread as an alias.
        let aliased = exprs.iter().all(|expr| input(expr).is_some());
        // Native RPN types a column read by the column it reads, whatever
        // the read declares; TiForth reports the same schema.
        let expected_fields: Vec<_> = exprs
            .iter()
            .map(|expr| input(expr).unwrap_or(expr.get_field_type()).clone())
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
        let mut native_chunk = None;
        for enabled in [false, true] {
            let encoder = observe(dag.get_executors().last().unwrap().get_executor_id());
            let stages = native_selections::observe_with_projection(dag.get_executors());
            let capture = RouteCapture::new(format!("projection-output-{label}"), "1".into());
            let endpoint = Endpoint::<RocksEngine>::new(
                &Config {
                    end_point_enable_tiforth: enabled,
                    end_point_tiforth_task_count: tiforth_test_task_count(),
                    end_point_memory_quota: ReadableSize(64 << 20),
                    ..Config::default()
                },
                read_pool.handle(),
                ConcurrencyManager::new_for_test(1.into()),
                ResourceTagFactory::new_for_test(),
                Arc::new(QuotaLimiter::default()),
                None,
            )
            .with_route_capture(capture.clone());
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
            // Native forwards these plain column reads as compact table
            // values; so does TiForth where the projection is an alias.
            let flattened = matches!(
                label,
                "date" | "mixed" | "datetime" | "timestamp" | "duration" | "datetime-fsp"
            );
            if writable {
                let date = [
                    Datum::U64(LEAP),
                    Datum::Null,
                    Datum::U64(0),
                    Datum::Null,
                    Datum::U64(PARTIAL),
                ];
                let double = |value| {
                    [
                        Datum::F64(value),
                        Datum::Null,
                        Datum::Null,
                        Datum::Null,
                        Datum::Null,
                    ]
                };
                let expected = match label {
                    "date" => date.to_vec(),
                    "from_days" => {
                        // Go TiDB 455ad14a, builtinFromDaysSig.evalTime.
                        // Native returns zero at year 10000 instead of NULL
                        // and narrows 2^32+366 to 366 before its range check.
                        const FIRST_DAY: u64 = ((13 + 1) * 32 + 1) << 41;
                        vec![
                            Datum::U64(LEAP),
                            if enabled { Datum::Null } else { Datum::U64(0) },
                            Datum::U64(if enabled { 0 } else { FIRST_DAY }),
                            Datum::Null,
                            Datum::U64(FIRST_DAY),
                        ]
                    }
                    "ifnull" | "coalesce" => {
                        let mut expected = date.to_vec();
                        expected[1] = Datum::U64(LEAP);
                        expected
                    }
                    "cast" => double(-41.0).to_vec(),
                    "float" => double(-0.5).to_vec(),
                    "double" => double(2.75).to_vec(),
                    "datetime" | "timestamp" | "datetime-fsp" => {
                        let mut expected = vec![Datum::Null; 5];
                        expected[0] = Datum::U64(clock);
                        expected
                    }
                    "duration" => {
                        let duration = Duration::parse(&mut ctx, "-31:30:45.001234", 6).unwrap();
                        let mut expected = vec![Datum::Null; 5];
                        expected[0] = Datum::I64(duration.to_nanos());
                        expected
                    }
                    "multiply-real" => double(7.5625).to_vec(),
                    "mixed" => date
                        .into_iter()
                        .zip(double(2.75))
                        .flat_map(|(date, real)| [date, real])
                        .collect(),
                    _ => panic!("missing projected rows for {label}"),
                };
                assert_eq!(
                    datum::decode(&mut data.as_slice()).unwrap(),
                    expected,
                    "{label}"
                );
                // An alias forwards the scan's compact table values on both
                // routes: TiForth remaps its slots without reading the
                // columns. A materialized time uses a packed key instead.
                // A bound plain column read keeps no fixed byte form; its
                // values are compared with native's below.
                if !(enabled && flattened && !aliased) {
                    let wire = if flattened {
                        datum::encode_value(&mut ctx, &expected)
                    } else {
                        datum::encode_key(&mut ctx, &expected)
                    }
                    .unwrap();
                    assert_eq!(data, wire, "{label} enabled={enabled}");
                }
                println!(
                    "Projection {label} enabled={enabled} schema={expected_fields:?} wire={} decoded={expected:?}",
                    hex::encode(&data)
                );
            }
            assert_eq!(
                encoder.trace.lock().unwrap().encoded_schema,
                expected_fields,
                "{label}"
            );
            let data_len = data.len();
            if enabled && (aliased || !flattened) && label != "from_days" {
                assert_eq!(native.as_ref(), Some(&data), "{label}");
            } else if enabled && flattened {
                // Bound and materialized: the values are native's, whatever
                // form the bytes take.
                let native = native.as_ref().unwrap();
                assert_eq!(
                    datum::decode(&mut data.as_slice()).unwrap(),
                    datum::decode(&mut native.as_slice()).unwrap(),
                    "{label}"
                );
            } else if !enabled {
                native = Some(data);
            }
            let [(1, stage)] = stages.stages.as_slice() else {
                panic!("missing projection")
            };
            let trace = stage.trace.lock().unwrap();
            let routed = enabled && writable;
            let receipts = capture.take_boundary();
            if routed {
                assert_out(&receipts, 5, data_len, label, aliased);
            } else {
                assert!(receipts.is_empty(), "{label}: {receipts:?}");
            }
            assert_eq!(
                trace.aliases,
                usize::from(routed && aliased),
                "{label}: {trace:?}"
            );
            if routed {
                assert_eq!(trace.opens, ["projection"], "{label}: {trace:?}");
            } else {
                assert!(trace.opens.is_empty(), "{label}: {trace:?}");
            }
            assert_eq!(trace.native, usize::from(!routed), "{label}: {trace:?}");
            if enabled && !writable {
                assert_eq!(
                    trace.catalog_decline.as_deref(),
                    Some(format!("the host cannot write field type code {rejected_code}").as_str()),
                    "{label}: {trace:?}"
                );
                assert_eq!(trace.bind_attempts, 0, "{label}: {trace:?}");
            }
            assert_eq!(endpoint.settled_memory_quota_in_use_for_test(), 0);
            println!(
                "projection output {label}: on={enabled} opens={:?} native={} decline={:?}",
                trace.opens, trace.native, trace.catalog_decline
            );
            // The same rows as TypeChunk, after the observations above.
            drop(trace);
            if writable {
                let mut chunk_dag = dag.clone();
                chunk_dag.set_encode_type(EncodeType::TypeChunk);
                let mut chunk_request = request.clone();
                chunk_request.set_data(chunk_dag.write_to_bytes().unwrap());
                let outer = block_on(endpoint.parse_and_handle_unary_request(chunk_request, None));
                assert!(
                    !outer.has_region_error() && outer.get_other_error().is_empty(),
                    "{label}: {outer:?}"
                );
                let res: SelectResponse = protobuf::parse_from_bytes(outer.get_data()).unwrap();
                assert!(!res.has_error(), "{label}: {res:?}");
                assert_eq!(res.get_encode_type(), EncodeType::TypeChunk, "{label}");
                let mut chunk_data = Vec::new();
                let mut decoded = 0;
                for chunk in res.get_chunks() {
                    let mut bytes = chunk.get_rows_data();
                    decoded += Chunk::decode_for_test(&mut bytes, &expected_fields)
                        .unwrap()
                        .num_rows();
                    assert!(bytes.is_empty(), "{label}");
                    chunk_data.extend_from_slice(chunk.get_rows_data());
                }
                assert_eq!(decoded, 5, "{label}");
                let receipts = capture.take_boundary();
                if enabled {
                    assert_out(&receipts, 5, chunk_data.len(), label, aliased);
                    // A real result has one chunk image on both routes.
                    if matches!(label, "cast" | "multiply-real" | "float" | "double") {
                        assert_eq!(native_chunk.as_ref(), Some(&chunk_data), "{label}");
                    }
                } else {
                    assert!(receipts.is_empty(), "{label}: {receipts:?}");
                    native_chunk = Some(chunk_data);
                }
                assert_eq!(endpoint.settled_memory_quota_in_use_for_test(), 0);
            }
        }
    }
}
