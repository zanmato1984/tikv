// Executes inside the pinned TiKV endpoint test module.
#[test]
#[ignore = "needs the original physical records and legal Go SQL controls"]
fn tiforth_original_mvcc_records() {
    use crate::storage::{
        mvcc::SnapshotReader,
        txn::tests::{must_commit, must_prewrite_put},
    };
    use serde_json::{Value, json};
    use std::{env, fs};
    use tidb_query_datatype::codec::datum;
    use tidb_query_executors::tiforth_projection_test::native_selections;
    use tikv_kv::SnapContext;

    let definitions: Value = serde_json::from_slice(
        &fs::read(env::var_os("TIFORTH_PHYSICAL_REQUESTS").unwrap()).unwrap(),
    )
    .unwrap();
    let mut output = serde_json::Map::new();
    let bytes = |x: &Value| hex::decode(x.as_str().unwrap()).unwrap();
    for (id, item) in definitions.as_object().unwrap() {
        let mut engine = TestEngineBuilder::new().build().unwrap();
        let records = item["records"].as_array().unwrap();
        for r in records {
            let key = bytes(&r["key_hex"]);
            must_prewrite_put(&mut engine, &key, &bytes(&r["value_hex"]), &key, 10);
            must_commit(&mut engine, &key, 10, 20);
        }
        let mut reader = SnapshotReader::new(
            100.into(),
            engine.snapshot(SnapContext::default()).unwrap(),
            true,
        );
        let mut readback = Vec::new();
        for r in records {
            let key = bytes(&r["key_hex"]);
            let value = reader
                .get(&Key::from_raw(&key), 100.into())
                .unwrap()
                .unwrap();
            assert_eq!(
                value,
                bytes(&r["value_hex"]),
                "{id}: native MVCC prewrite or commit rewrote a physical record"
            );
            readback.push(json!({"key_hex":hex::encode(key),"value_hex":hex::encode(value)}));
        }
        let read_pool = ReadPool::from(build_read_pool_for_test(
            &CoprReadPoolConfig::default_for_test(),
            engine,
        ));
        let mut result = json!({"readback":readback,"family":item["family"]});
        for (arm, enabled) in [("off", false), ("on", true)] {
            let config = Config {
                end_point_enable_tiforth_count: enabled,
                end_point_enable_tiforth_projection: enabled,
                end_point_tiforth_task_count: tiforth_test_task_count(),
                end_point_enable_tiforth_selection: enabled,
                ..Config::default()
            };
            let copr = Endpoint::<RocksEngine>::new(
                &config,
                read_pool.handle(),
                ConcurrencyManager::new_for_test(1.into()),
                ResourceTagFactory::new_for_test(),
                Arc::new(QuotaLimiter::default()),
                None,
            );
            let mut plans = vec![
                ("bare_scan", &item["bare_hex"], &item["ranges"]),
                ("selection", &item["dag_hex"], &item["ranges"]),
            ];
            if let Some(historical) = item["historical_scans"].as_object() {
                for (name, scan) in historical {
                    plans.push((name.as_str(), &scan["dag_hex"], &scan["ranges"]));
                }
            }
            for (name, plan, ranges) in plans {
                let mut request = coppb::Request::default();
                request
                    .mut_context()
                    .set_isolation_level(IsolationLevel::Si);
                request.set_start_ts(100);
                request.set_tp(REQ_TYPE_DAG);
                request.set_data(bytes(plan));
                let dag: DagRequest = protobuf::parse_from_bytes(request.get_data()).unwrap();
                let width = dag.get_output_offsets().len();
                for bounds in ranges.as_array().unwrap() {
                    let mut kr = coppb::KeyRange::default();
                    kr.set_start(bytes(&bounds[0]));
                    kr.set_end(bytes(&bounds[1]));
                    request.mut_ranges().push(kr);
                }
                let submitted = request.write_to_bytes().unwrap();
                let observed = native_selections::observe(dag.get_executors());
                let outer = block_on(copr.parse_and_handle_unary_request(request, None));
                let stages = selection_observations(&dag, &observed);
                if name == "selection" {
                    assert_eq!(stages.len(), 1);
                    assert_eq!(
                        stages[0]["opens"],
                        if enabled {
                            json!(["selection"])
                        } else {
                            json!([])
                        }
                    );
                    assert_eq!(stages[0]["native"], usize::from(!enabled));
                } else {
                    assert!(stages.is_empty());
                }
                assert!(
                    !outer.has_region_error() && outer.get_other_error().is_empty(),
                    "{id}/{arm}/{name}: {outer:?}"
                );
                let resp: tipb::SelectResponse =
                    protobuf::parse_from_bytes(outer.get_data()).unwrap();
                let mut rows = Vec::new();
                for chunk in resp.get_chunks() {
                    let mut data = chunk.get_rows_data();
                    while !data.is_empty() {
                        let mut row = Vec::new();
                        for _ in 0..width {
                            let (v, r) = datum::split_datum(data, false).unwrap();
                            row.push(hex::encode(v));
                            data = r;
                        }
                        rows.push(row);
                    }
                }
                let condition =
                    |err: &tipb::Error| json!({"code": err.get_code(), "message": err.get_msg()});
                result[arm][name] = json!({
                    "dag_hex": plan,
                    "ranges": ranges,
                    "datum_hex": rows,
                    "outer_request_hex": hex::encode(submitted),
                    "outer_response_hex": hex::encode(outer.write_to_bytes().unwrap()),
                    "selection_stages": stages,
                    "warning_count": resp.get_warning_count(),
                    "warnings": resp.get_warnings().iter().map(condition).collect::<Vec<_>>(),
                    "error": resp.has_error().then(|| condition(resp.get_error())),
                    "packet_hex": hex::encode(outer.get_data()),
                });
            }
        }
        output.insert(id.clone(), result);
    }
    std::fs::write(
        env::var_os("TIFORTH_PHYSICAL_REPORT").unwrap(),
        serde_json::to_vec(&json!({
            "harness": "Endpoint::parse_and_handle_unary_request",
            "storage": "RocksEngine/MVCC",
            "snapshot_ts": 100,
            "bigint_formats": bigint_format_controls(),
            "legacy_width_controls": legacy_width_controls(),
            "cases": output,
        }))
        .unwrap(),
    )
    .unwrap();
}

fn bigint_format_controls() -> serde_json::Value {
    use serde_json::json;
    use tidb_query_datatype::{
        FieldTypeFlag, FieldTypeTp,
        codec::{
            datum::{self, Datum},
            row::v2::V1CompatibleEncoder,
        },
    };

    let mut observations = Vec::new();
    // These inputs independently exercise signedness, all canonical widths,
    // shorter invalid lengths, trailing bytes and neighboring field types.
    let mut payload = (-2_i64).to_le_bytes().to_vec();
    payload.extend_from_slice(b"control suffix");
    for unsigned in [false, true] {
        let mut field = tipb::FieldType::default();
        field.set_tp(FieldTypeTp::LongLong as i32);
        if unsigned {
            field.set_flag(FieldTypeFlag::UNSIGNED.bits());
        }
        for len in (0..=8).chain(std::iter::once(payload.len())) {
            let mut encoded = Vec::new();
            let result = encoded.write_v2_as_datum(&payload[..len], &field);
            if matches!(len, 1 | 2 | 4 | 8) || len > 8 {
                result.unwrap();
                let bits = match len {
                    1 => u8::MAX as u64 - 1,
                    2 => u16::MAX as u64 - 1,
                    4 => u32::MAX as u64 - 1,
                    _ => u64::MAX - 1,
                };
                let expected = if unsigned {
                    Datum::U64(bits)
                } else {
                    Datum::I64(-2)
                };
                assert_eq!(
                    datum::decode(&mut encoded.as_slice()).unwrap(),
                    vec![expected]
                );
                observations.push(json!({"type":"LongLong","unsigned":unsigned,"payload":hex::encode(&payload[..len]),"datum":hex::encode(encoded)}));
            } else {
                observations.push(json!({"type":"LongLong","unsigned":unsigned,"payload":hex::encode(&payload[..len]),"error":result.unwrap_err().to_string()}));
            }
        }
    }
    for kind in [
        FieldTypeTp::Long,
        FieldTypeTp::Year,
        FieldTypeTp::Duration,
        FieldTypeTp::Date,
    ] {
        let mut field = tipb::FieldType::default();
        field.set_tp(kind as i32);
        let error = Vec::new().write_v2_as_datum(&payload, &field).unwrap_err();
        observations.push(json!({"type":format!("{kind:?}"),"payload":hex::encode(&payload),"error":error.to_string()}));
    }
    json!(observations)
}

fn legacy_width_controls() -> serde_json::Value {
    use serde_json::json;
    use tidb_query_datatype::{
        FieldTypeTp,
        codec::{
            datum::{self, Datum},
            datum_codec::decode_int_datum,
            row::v2::V1CompatibleEncoder,
        },
        expr::EvalContext,
    };

    let mut field = tipb::FieldType::default();
    field.set_tp(FieldTypeTp::LongLong as i32);
    let mut ctx = EvalContext::default();
    let mut observations = Vec::new();
    for width in [0, 3, 5, 6, 7] {
        let raw = datum::encode_value(&mut ctx, &[Datum::Bytes(vec![0x61; width])]).unwrap();
        let mut result = Vec::new();
        result.write_legacy_bigint_datum(&raw, &field).unwrap();
        assert_eq!(result, raw);
        let original_error = decode_int_datum(&raw).unwrap_err().to_string();
        assert_eq!(
            decode_int_datum(&result).unwrap_err().to_string(),
            original_error
        );
        observations.push(json!({"raw":hex::encode(raw),"width":width,"error":original_error}));
    }
    for v in [
        Datum::Null,
        Datum::I64(i64::MIN),
        Datum::I64(i64::MAX),
        Datum::U64(u64::MAX),
    ] {
        let raw = datum::encode_value(&mut ctx, &[v]).unwrap();
        let mut result = Vec::new();
        result.write_legacy_bigint_datum(&raw, &field).unwrap();
        assert_eq!(raw, result);
        observations.push(json!({"raw":hex::encode(&raw),"result":hex::encode(result)}));
    }
    json!(observations)
}
