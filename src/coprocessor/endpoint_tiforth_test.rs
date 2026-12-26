// Runs inside the pinned TiKV coprocessor endpoint's own unit-test module.
#[test]
#[ignore = "needs the original Go plans and the paired native runner receipt"]
fn tiforth_resolved_calls_through_endpoint() {
    use std::{env, fs};

    use serde_json::{Value, json};
    use tidb_query_datatype::codec::{datum::split_datum, table::encode_row_key};
    use tidb_query_executors::tiforth_projection_test::observe;

    use crate::storage::txn::tests::{must_commit, must_prewrite_put};

    fn input(name: &str) -> Value {
        serde_json::from_slice(&fs::read(env::var_os(name).unwrap()).unwrap()).unwrap()
    }
    fn bytes(value: &Value) -> Vec<u8> {
        hex::decode(value.as_str().unwrap()).unwrap()
    }

    let suites = [
        (
            input("TIFORTH_PORTABLE_PLANS"),
            input("TIFORTH_PORTABLE_REPORT"),
        ),
        (
            input("TIFORTH_PORTABLE_SUBPLANS"),
            input("TIFORTH_PORTABLE_SUBPLAN_REPORT"),
        ),
    ];
    let requests = suites.iter().flat_map(|(definitions, runners)| {
        runners["cases"]
            .as_array()
            .unwrap()
            .iter()
            .map(move |runner| {
                let id = runner["id"].as_str().unwrap();
                (id, &definitions["cases"][id], runner)
            })
    });
    let mut receipts = Vec::new();
    let mut differences = Vec::new();
    for (id, spec, runner) in requests {
        let child = runner["parent_pull"].is_object();
        let diagnostic = |arm: &Value| {
            !arm["error"].is_null() || !arm["warnings"].as_array().unwrap().is_empty()
        };
        // Keep the Selection and its composed SQL control
        // after the shared NEInt implementation produces normal rows.
        let parent_control = matches!(
            id,
            "selection/where_partial_pushdown" | "composition/partial"
        );
        let count_control = matches!(
            id,
            "count/normal"
                | "count/count_key"
                | "count/t"
                | "count/reordered"
                | "count/empty"
                | "count/nullable_control"
                | "count/nullable_t"
        );
        let catalog_fallback = runner["on"]["route"] == "tiforth_declined";
        if !count_control
            && !parent_control
            && !catalog_fallback
            && !diagnostic(&runner["on"])
            && !(child && diagnostic(&runner["off"]))
        {
            continue;
        }
        let paired = count_control
            || child
            || catalog_fallback
            || matches!(
                id,
                "locate/native_hex_result"
                    | "selection/where_partial_pushdown"
                    | "locate/malformed_binary_start_dissent"
                    | "locate/malformed_binary_start_dissent_arguments"
                    | "locate/late_fatal_filter_handoff_read"
            );
        let ranges = if child {
            &spec["ranges"]
        } else {
            &spec["scan_ranges"]
        };
        let table_id = spec["table_id"].as_i64().unwrap();
        let mut engine = TestEngineBuilder::new().build().unwrap();
        let records = spec["records"].as_array().unwrap();
        for record in records {
            let key = encode_row_key(table_id, record["handle_int"].as_i64().unwrap());
            assert!(key.ends_with(&bytes(&record["handle_hex"])));
            must_prewrite_put(&mut engine, &key, &bytes(&record["value_hex"]), &key, 10);
            must_commit(&mut engine, &key, 10, 20);
        }
        let read_pool = ReadPool::from(build_read_pool_for_test(
            &CoprReadPoolConfig::default_for_test(),
            engine,
        ));
        for (mode, enabled) in [("off", false), ("on", true)] {
            if !enabled && !paired {
                continue;
            }
            let config = Config {
                end_point_enable_tiforth: enabled,
                ..Config::default()
            };
            let sql = spec["sql_case"].as_str().unwrap_or(id);
            let capture =
                tidb_query_executors::runner::RouteCapture::new(format!("{sql}:1"), id.to_owned());
            let copr = Endpoint::<RocksEngine>::new(
                &config,
                read_pool.handle(),
                ConcurrencyManager::new_for_test(1.into()),
                ResourceTagFactory::new_for_test(),
                Arc::new(QuotaLimiter::default()),
                None,
            )
            .with_route_capture(capture.clone());
            let mut request = coppb::Request::default();
            request
                .mut_context()
                .set_isolation_level(IsolationLevel::Si);
            request.set_start_ts(100);
            request.set_tp(REQ_TYPE_DAG);
            request.set_data(bytes(&spec["dag_hex"]));
            let submitted: DagRequest = protobuf::parse_from_bytes(request.get_data()).unwrap();
            let aggregate = count_control.then(|| {
                submitted
                    .get_executors()
                    .iter()
                    .find(|exec| exec.get_tp() == tipb::ExecType::TypeAggregation)
                    .expect("Count control has an original HashAgg executor")
            });
            let witness = aggregate.map(|exec| observe(exec.get_executor_id()));
            for bounds in ranges.as_array().unwrap() {
                let mut range = coppb::KeyRange::default();
                range.set_start(bytes(&bounds[0]));
                range.set_end(bytes(&bounds[1]));
                request.mut_ranges().push(range);
            }
            let outer = block_on(copr.parse_and_handle_unary_request(request, None));
            assert!(
                !outer.has_region_error(),
                "{id}/{mode}: {:?}",
                outer.get_region_error()
            );
            let expected = &runner[mode];
            let routes = json!(capture.take_records());
            // The runner and endpoint execute independently. Only their two
            // measured intervals can differ. Preserve both raw receipts.
            fn counts(mut rows: Value) -> Value {
                for row in rows.as_array_mut().unwrap() {
                    if row["record"] == "close" {
                        for key in ["import_ns", "export_ns"] {
                            assert!(row.as_object_mut().unwrap().remove(key).unwrap().is_u64());
                        }
                    }
                }
                rows
            }
            assert_eq!(
                counts(routes.clone()),
                counts(expected["executor_routes"].clone()),
                "{id}/{mode}"
            );
            if id == "locate/native_convert_using" && expected["phase"] == "planning_error" {
                // The Go planner keeps CONVERT at the SQL root. This synthetic
                // request checks that native TiKV rejects it with either setting.
                let message = expected["error"]["message"].as_str().unwrap();
                assert!(outer.get_data().is_empty() && outer.get_other_error().contains(message));
                receipts.push(json!({
                    "id":format!("{id}/{mode}"), "table_id":table_id, "records":records.len(),
                    "dag_hex":spec["dag_hex"], "ranges":ranges,
                    "config":{"enabled":config.end_point_enable_tiforth}, "executor_routes":routes,
                    "outer_response_hex":hex::encode(outer.write_to_bytes().unwrap()),
                    "other_error":outer.get_other_error(), "packet_hex":"", "terminal":true,
                }));
                continue;
            }
            assert!(
                outer.get_other_error().is_empty(),
                "{id}/{mode}: {}",
                outer.get_other_error()
            );
            let actual: tipb::SelectResponse =
                protobuf::parse_from_bytes(outer.get_data()).unwrap();
            let same = if let Some(packet) = expected["error_response_hex"].as_str() {
                hex::encode(outer.get_data()) == packet
            } else {
                let row_bytes = |row: &Value| {
                    row.as_array()
                        .unwrap()
                        .iter()
                        .map(|cell| cell.as_str().unwrap())
                        .collect::<String>()
                };
                let expected_rows = expected["row_datum_hex"].as_array().unwrap();
                let data_matches = if count_control {
                    // A hash aggregate does not promise group encounter order.
                    // Preserve every original datum byte within each row.
                    let width = submitted.get_output_offsets().len();
                    assert!(width > 0);
                    let mut rows = Vec::new();
                    for chunk in actual.get_chunks() {
                        let mut bytes = chunk.get_rows_data();
                        while !bytes.is_empty() {
                            let mut row = String::new();
                            for _ in 0..width {
                                let (cell, rest) = split_datum(bytes, false).unwrap();
                                row.push_str(&hex::encode(cell));
                                bytes = rest;
                            }
                            rows.push(row);
                        }
                    }
                    rows.sort_unstable();
                    let mut expected = expected_rows.iter().map(row_bytes).collect::<Vec<_>>();
                    expected.sort_unstable();
                    rows == expected
                } else {
                    let data = actual
                        .get_chunks()
                        .iter()
                        .map(|chunk| hex::encode(chunk.get_rows_data()))
                        .collect::<String>();
                    data == expected_rows.iter().map(row_bytes).collect::<String>()
                };
                let warnings = actual
                    .get_warnings()
                    .iter()
                    .map(|w| hex::encode(w.write_to_bytes().unwrap()))
                    .collect::<Vec<_>>();
                !actual.has_error()
                    && data_matches
                    && json!(warnings) == expected["warning_wire_hex"]
                    && json!(actual.get_warning_count()) == expected["warning_count"]
            };
            if !same {
                differences.push(format!("{id}/{mode}"));
            }
            let mut receipt = json!({
                "id":format!("{id}/{mode}"), "table_id":table_id, "records":records.len(),
                "dag_hex":spec["dag_hex"], "ranges":ranges,
                "config":{"enabled":config.end_point_enable_tiforth}, "executor_routes":routes,
                "outer_response_hex":hex::encode(outer.write_to_bytes().unwrap()),
                "packet_hex":hex::encode(outer.get_data()), "terminal":actual.has_error(),
            });
            if let Some(witness) = witness {
                // The Go plans leave every executor id empty, so the trace is
                // of the whole request. The route names the aggregate.
                let engines = routes
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|route| route["operator"] == "TypeAggregation")
                    .map(|route| &route["engine"])
                    .collect::<Vec<_>>();
                let engine = if enabled { "tiforth" } else { "native" };
                assert_eq!(engines, [engine], "{id}/{mode}");
                let trace = witness.trace.lock().unwrap();
                assert_eq!(
                    trace
                        .opens
                        .iter()
                        .filter(|name| *name == "hash_agg")
                        .count(),
                    usize::from(enabled),
                    "{id}/{mode}"
                );
                assert_eq!(
                    copr.settled_memory_quota_in_use_for_test(),
                    0,
                    "{id}/{mode}"
                );
                let original = aggregate.unwrap().get_aggregation();
                receipt["hash_agg"] = json!({
                    "id":aggregate.unwrap().get_executor_id(),
                    "mode":original.get_agg_func().iter().map(|call| format!("{:?}", call.get_agg_func_mode())).collect::<Vec<_>>(),
                    "offsets":submitted.get_output_offsets(),
                    "selected":enabled,
                    "quota_after":copr.memory_quota.in_use(),
                    "matched_original_wire_rows":same,
                });
            }
            if child {
                let width = submitted.get_output_offsets().len();
                assert!(width > 0);
                let mut rows = 0;
                for chunk in actual.get_chunks() {
                    let mut data = chunk.get_rows_data();
                    while !data.is_empty() {
                        for _ in 0..width {
                            (_, data) = split_datum(data, false).unwrap();
                        }
                        rows += 1;
                    }
                }
                receipt["sql_case"] = spec["sql_case"].clone();
                receipt["stage"] = spec["stage"].clone();
                receipt["flags"] = json!(submitted.get_flags());
                receipt["sql_mode"] = json!(submitted.get_sql_mode());
                receipt["packet_rows"] = json!(rows);
                // These are the separate, incremental encoder pulls from the same runner and
                // arm.
                receipt["parent_pull"] = runner["parent_pull"][mode].clone();
            }
            receipts.push(receipt);
        }
    }
    fs::write(
        env::var_os("TIFORTH_ENDPOINT_REPORT").unwrap(),
        serde_json::to_vec(&json!({
            "harness":"Endpoint::parse_and_handle_unary_request", "storage":"RocksEngine/MVCC",
            "packets":receipts,
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(
        differences.is_empty(),
        "endpoint and runner differed for {differences:?}"
    );
}
