// Runs complete coprocessor requests captured at the SQL storage boundary.
#[test]
#[ignore = "needs SQL-issued outer requests and their visible MVCC records"]
fn tiforth_sql_storage_requests() {
    use std::{env, fs};

    use serde_json::{Value, json};
    use tidb_query_datatype::{
        codec::{
            chunk::{Chunk as NativeChunk, RowIterator},
            datum,
        },
        expr::EvalContext,
    };
    use tidb_query_executors::tiforth_projection_test::native_selections;
    use tikv_kv::SnapContext;

    use crate::storage::{
        mvcc::SnapshotReader,
        txn::tests::{must_commit, must_prewrite_put},
    };

    fn scan_fields(dag: &DagRequest) -> Option<Vec<tipb::FieldType>> {
        let (scan, rest) = dag.get_executors().split_first()?;
        if scan.get_tp() != tipb::ExecType::TypeTableScan
            || !rest.iter().all(|s| {
                matches!(
                    s.get_tp(),
                    tipb::ExecType::TypeSelection | tipb::ExecType::TypeLimit
                )
            })
        {
            return None;
        }
        dag.get_output_offsets()
            .iter()
            .map(|slot| {
                scan.get_tbl_scan()
                    .get_columns()
                    .get(*slot as usize)
                    .map(native_selections::field_type_from_column_info)
            })
            .collect()
    }

    fn decoded_rows(
        resp: &tipb::SelectResponse,
        fields: &[tipb::FieldType],
    ) -> Option<Vec<Vec<String>>> {
        if fields.is_empty() {
            return None;
        }
        let mut rows = Vec::new();
        let mut ctx = EvalContext::default();
        for chunk in resp.get_chunks() {
            let mut data = chunk.get_rows_data();
            match resp.get_encode_type() {
                tipb::EncodeType::TypeChunk => {
                    let native = NativeChunk::decode_for_test(&mut data, fields).unwrap();
                    assert!(data.is_empty());
                    for row in RowIterator::new(&native) {
                        rows.push(
                            fields
                                .iter()
                                .enumerate()
                                .map(|(i, field)| {
                                    let value = row.get_datum(i, field).unwrap();
                                    hex::encode(datum::encode_value(&mut ctx, &[value]).unwrap())
                                })
                                .collect(),
                        );
                    }
                }
                tipb::EncodeType::TypeDefault => {
                    while !data.is_empty() {
                        let mut row = Vec::new();
                        for _ in fields {
                            let (cell, rest) = datum::split_datum(data, false).unwrap();
                            row.push(hex::encode(cell));
                            data = rest;
                        }
                        rows.push(row);
                    }
                }
                _ => return None,
            }
        }
        Some(rows)
    }

    let input: Value = serde_json::from_slice(
        &fs::read(env::var_os("TIFORTH_RUST_PUSHED_REQUESTS").unwrap()).unwrap(),
    )
    .unwrap();
    let mut cases = Vec::new();
    let decode = |v: &Value| hex::decode(v.as_str().unwrap()).unwrap();
    for case in input["cases"].as_array().unwrap() {
        let id = case["id"].as_str().unwrap();
        let mut requests = Vec::new();
        for (index, spec) in case["requests"].as_array().unwrap().iter().enumerate() {
            let raw = decode(&spec["outer_request_hex"]);
            let request: coppb::Request = protobuf::parse_from_bytes(&raw).unwrap();
            assert_eq!(
                request.get_tp(),
                REQ_TYPE_DAG,
                "{id}/{index}: expected a DAG request"
            );
            let dag: DagRequest = protobuf::parse_from_bytes(request.get_data()).unwrap();
            let read_ts = if request.get_start_ts() == 0 {
                dag.get_start_ts_fallback()
            } else {
                request.get_start_ts()
            };
            if let Some(captured) = spec["read_ts"].as_u64() {
                assert_eq!(
                    read_ts, captured,
                    "{id}/{index}: inconsistent read timestamp"
                );
            }
            if let Some(connection) = spec["connection_id"].as_u64() {
                assert_eq!(
                    request.get_connection_id(),
                    connection,
                    "{id}/{index}: inconsistent connection ID"
                );
            }
            let prewrite = spec["prewrite_ts"].as_u64().unwrap();
            let commit = spec["commit_ts"].as_u64().unwrap();
            let records = spec["records"].as_array().unwrap();
            assert!(
                records.is_empty() || (prewrite > 0 && prewrite < commit && commit <= read_ts),
                "{id}/{index}: supplied records would not be visible at the original snapshot"
            );

            let mut engine = TestEngineBuilder::new().build().unwrap();
            for record in records {
                let key = decode(&record["key_hex"]);
                must_prewrite_put(
                    &mut engine,
                    &key,
                    &decode(&record["value_hex"]),
                    &key,
                    prewrite,
                );
                must_commit(&mut engine, &key, prewrite, commit);
            }
            let mut reader = SnapshotReader::new(
                read_ts.into(),
                engine.snapshot(SnapContext::default()).unwrap(),
                true,
            );
            let mut readback = Vec::new();
            for record in records {
                let key = decode(&record["key_hex"]);
                let value = reader
                    .get(&Key::from_raw(&key), read_ts.into())
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    value,
                    decode(&record["value_hex"]),
                    "{id}/{index}: MVCC changed an input"
                );
                readback.push(json!({"key_hex":hex::encode(key), "value_hex":hex::encode(value)}));
            }
            let read_pool = ReadPool::from(build_read_pool_for_test(
                &CoprReadPoolConfig::default_for_test(),
                engine,
            ));
            let context = request.get_context();
            let fields = scan_fields(&dag);
            let operators: Vec<_> = dag.get_executors().iter().enumerate().map(|(ordinal, ed)|
                json!({"ordinal":ordinal,"type":format!("{:?}",ed.get_tp()),"executor_id":ed.get_executor_id()})
            ).collect();
            let ranges: Vec<_> = request
                .get_ranges()
                .iter()
                .map(|range| json!([hex::encode(range.get_start()), hex::encode(range.get_end())]))
                .collect();
            let mut pair = json!({
                "index":index, "outer_request_hex":hex::encode(&raw),
                "dag_hex":hex::encode(request.get_data()),
                "context_hex":hex::encode(context.write_to_bytes().unwrap()),
                "region_id":context.get_region_id(), "region_epoch":{
                    "conf_ver":context.get_region_epoch().get_conf_ver(),
                    "version":context.get_region_epoch().get_version()},
                "peer_id":context.get_peer().get_id(), "store_id":context.get_peer().get_store_id(),
                "connection_id":request.get_connection_id(), "start_ts":request.get_start_ts(), "read_ts":read_ts,
                "prewrite_ts":prewrite, "commit_ts":commit, "ranges":ranges,
                "flags":dag.get_flags(), "sql_mode":dag.get_sql_mode(), "readback":readback,
                "sql_connection_id":spec["sql_connection_id"], "paging_size":request.get_paging_size(),
                "operators":operators, "request_encode_type":format!("{:?}",dag.get_encode_type()),
                "output_field_hex": fields.as_ref().map(|v| v.iter().map(|f|hex::encode(f.write_to_bytes().unwrap())).collect::<Vec<_>>()),
            });
            for (arm, enabled) in [("off", false), ("on", true)] {
                let config = Config {
                    end_point_enable_tiforth_count: enabled,
                    end_point_enable_tiforth_projection: enabled,
                    end_point_tiforth_task_count: tiforth_test_task_count(),
                    end_point_enable_tiforth_selection: enabled,
                    ..Config::default()
                };
                let endpoint = Endpoint::<RocksEngine>::new(
                    &config,
                    read_pool.handle(),
                    ConcurrencyManager::new_for_test(1.into()),
                    ResourceTagFactory::new_for_test(),
                    Arc::new(QuotaLimiter::default()),
                    None,
                );
                let observed = native_selections::observe_with_projection(dag.get_executors());
                let response =
                    block_on(endpoint.parse_and_handle_unary_request(request.clone(), None));
                let stages = selection_observations(&dag, &observed);
                let projections = stage_observations(&dag, &observed, tipb::ExecType::TypeProjection);
                pair[arm] = json!({
                    "outer_response_hex":hex::encode(response.write_to_bytes().unwrap()),
                    "packet_hex":hex::encode(response.get_data()),
                    "has_region_error":response.has_region_error(),
                    "region_error_hex":response.has_region_error().then(||
                        hex::encode(response.get_region_error().write_to_bytes().unwrap())),
                    "other_error":response.get_other_error(), "selection_stages":stages,
                    "projection_stages":projections,
                    "scanned_range":response.has_range().then(|| [
                        hex::encode(response.get_range().get_start()), hex::encode(response.get_range().get_end())]),
                });
                if !response.get_data().is_empty() {
                    let select: tipb::SelectResponse =
                        protobuf::parse_from_bytes(response.get_data()).unwrap();
                    pair[arm]["response_encode_type"] =
                        json!(format!("{:?}", select.get_encode_type()));
                    pair[arm]["output_counts"] = json!(select.get_output_counts());
                    pair[arm]["row_datum_hex"] =
                        json!(fields.as_deref().and_then(|f| decoded_rows(&select, f)));
                }
            }
            requests.push(pair);
        }
        cases.push(json!({"id":id, "requests":requests}));
    }
    fs::write(
        env::var_os("TIFORTH_RUST_PUSHED_REPORT").unwrap(),
        serde_json::to_vec(&json!({
            "host":"tikv", "storage":"RocksEngine/MVCC",
            "harness":"Endpoint::parse_and_handle_unary_request", "cases":cases,
        }))
        .unwrap(),
    )
    .unwrap();
}

fn selection_observations(
    dag: &DagRequest,
    observed: &tidb_query_executors::tiforth_projection_test::native_selections::Selections,
) -> Vec<serde_json::Value> {
    stage_observations(dag, observed, tipb::ExecType::TypeSelection)
}

fn stage_observations(
    dag: &DagRequest,
    observed: &tidb_query_executors::tiforth_projection_test::native_selections::Selections,
    kind: tipb::ExecType,
) -> Vec<serde_json::Value> {
    use serde_json::json;
    let mut stages = Vec::new();
    for (ordinal, watch) in &observed.stages {
        let stage = &dag.get_executors()[*ordinal];
        if stage.get_tp() != kind {
            continue;
        }
        let trace = watch.trace.lock().unwrap();
        stages.push(json!({
            "ordinal":ordinal, "executor_id":stage.get_executor_id(),
            "executor_hex":hex::encode(stage.write_to_bytes().unwrap()),
            "native":trace.native, "bind_attempts":trace.bind_attempts, "opens":trace.opens,
            "pages":trace.pages, "finishes":trace.finishes, "ordered_inputs":trace.ordered_inputs,
            "child_demands":trace.child_demands, "source_pages":trace.source_pages,
            "warning_messages":trace.sql_conditions.iter()
                .filter_map(|(_, level, _, _, message, _)| (level == "Warning").then_some(message))
                .collect::<Vec<_>>(),
            "selection_fragments":trace.selection_fragments, "pipe_inputs":trace.pipe_inputs,
            "continuations":trace.continuations, "resumes":trace.resumes,
            "core_rejection":trace.core_rejection.as_ref()
                .map(|(code,state,text)| json!({"code":code,"sqlstate":state,"message":text})),
        }));
    }
    stages
}
