// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Submit the Go-bound storage plan as captured. SQL-only decisions and the
//! INSERT destination stay in the reference SQL fixture.
use protobuf::Message;

use super::*;

#[path = "meter_read.rs"]
mod meter_read;
#[path = "parent_edge.rs"]
mod parent_edge;

fn wire<M: Message>(message: &M) -> Value {
    json_datum(&Datum::Bytes(message.write_to_bytes().unwrap()))
}

fn bytes(hex: &str) -> Vec<u8> {
    assert_eq!(hex.len() % 2, 0);
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

fn error_value(error: tidb_query_common::error::Error) -> Value {
    match *error.0 {
        tidb_query_common::error::ErrorInner::Evaluate(e) => {
            json!({"code": e.code(), "message": e.to_string()})
        }
        other => panic!("unexpected storage error {other}"),
    }
}

// The actual host warning list determines delivery order and bytes. The core
// callback provides SQLSTATE when that diagnostic originated inside TiForth.
fn warning_value(warning: &tipb::Error) -> (Value, Option<Vec<u8>>) {
    let raw = warning
        .has_mysql_message()
        .then(|| warning.get_mysql_message().to_vec());
    (
        json!({"code":warning.get_code(),"message":warning.get_msg()}),
        raw,
    )
}

fn delivered_conditions(
    warnings: &[Value],
    callbacks: &[Value],
    raw: &[Option<Vec<u8>>],
) -> Vec<Value> {
    assert_eq!(warnings.len(), raw.len());
    warnings.iter().zip(raw).map(|(warning, bytes)| {
        let message = warning["message"].as_str().unwrap();
        let text = bytes.as_deref().map(String::from_utf8_lossy);
        let mut item = json!({"level":"Warning","code":warning["code"],"message":text.as_deref().unwrap_or(message)});
        if let Some(callback) = callbacks.iter().find(|c| {
            c["code"] == warning["code"] && c["level"] == "Warning" && c["message"] == item["message"]
        }) {
            item["sqlstate"] = callback["sqlstate"].clone();
        }
        if let Some(bytes) = bytes {
            item["message_hex"] = json_datum(&Datum::Bytes(bytes.clone()));
        }
        item
    }).collect()
}

fn returned_datums(response: &SelectResponse, width: usize) -> Vec<Vec<Value>> {
    let mut output = Vec::new();
    for chunk in response.get_chunks() {
        let mut data = chunk.get_rows_data();
        while !data.is_empty() {
            let mut row = Vec::with_capacity(width);
            for _ in 0..width {
                let (encoded, rest) = datum::split_datum(data, false).unwrap();
                row.push(json_datum(&Datum::Bytes(encoded.to_vec())));
                data = rest;
            }
            output.push(row);
        }
    }
    output
}

fn run_dag(dag: &DagRequest, store: (FixtureStorage, KeyRange), enabled: bool) -> Value {
    run_ranges(dag, store.0, vec![store.1], enabled, None)
}

fn run_ranges(
    dag: &DagRequest,
    store: FixtureStorage,
    ranges: Vec<KeyRange>,
    enabled: bool,
    capture: Option<RouteCapture>,
) -> Value {
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let options = TiforthOptions {
        quota: enabled.then(|| quota.clone().into()),
        task_count: crate::runner::harness_task_count(),
        capture: capture.clone(),
    };
    // Each watch records real construction or adapter calls at this executor ID.
    let watches: Vec<_> = dag
        .get_executors()
        .iter()
        .map(|exec| observe(exec.get_executor_id()))
        .collect();
    let mut rows = Vec::new();
    let mut row_datums = Vec::new();
    let mut warnings = Vec::new();
    let mut warning_wire = Vec::new();
    let mut sql_messages = Vec::new();
    let mut warning_response = Value::Null;
    let mut warning_count = 0;
    let mut error = Value::Null;
    let mut error_response = Value::Null;
    let mut phase = "completed";
    let mut read_rows = 0;
    match try_fixture_ranges(dag.clone(), store, ranges, options) {
        Err(e) => {
            phase = "planning_error";
            if let tidb_query_common::error::ErrorInner::Evaluate(
                tidb_query_common::error::EvaluateError::SelectResponse { data, .. },
            ) = &*e.0
            {
                let received: SelectResponse = protobuf::parse_from_bytes(data).unwrap();
                assert!(
                    received.has_error()
                        && received.get_chunks().is_empty()
                        && received.get_warnings().is_empty()
                );
                error_response = json_datum(&Datum::Bytes(data.clone()));
            }
            error = error_value(e);
        }
        Ok(mut runner) => {
            let result = block_on(runner.handle_request());
            if result.is_err() {
                runner
                    .out_most_executor
                    .collect_exec_stats(&mut runner.exec_stats);
            }
            let mut scan = tidb_query_common::execute_stats::ExecSummary::default();
            runner.collect_scan_summary(&mut scan);
            read_rows = scan.num_produced_rows;
            match result {
                Err(e) => {
                    phase = "evaluation_error";
                    if let tidb_query_common::error::ErrorInner::Evaluate(ref evaluation) = *e.0 {
                        if !matches!(
                            evaluation,
                            tidb_query_common::error::EvaluateError::DeadlineExceeded
                        ) {
                            error_response = wire(&crate::runner::evaluation_response(evaluation));
                        }
                    }
                    error = error_value(e);
                }
                Ok((response, range)) => {
                    assert!(range.is_none() && !response.has_error());
                    let schema = runner.out_most_executor.schema();
                    let fields: Vec<_> = dag
                        .get_output_offsets()
                        .iter()
                        .map(|&slot| &schema[slot as usize])
                        .collect();
                    rows = decode_rows(&response, fields.len(), &fields);
                    row_datums = returned_datums(&response, dag.get_output_offsets().len());
                    assert_eq!(rows.len(), row_datums.len());
                    warning_count = response.get_warning_count();
                    if warning_count > 0 || !response.get_warnings().is_empty() {
                        let packet = response.write_to_bytes().unwrap();
                        let received: SelectResponse = protobuf::parse_from_bytes(&packet).unwrap();
                        assert_eq!(received.get_warnings(), response.get_warnings());
                        warning_response = json_datum(&Datum::Bytes(packet));
                        for warning in received.get_warnings() {
                            warning_wire.push(wire(warning));
                            let (entry, raw) = warning_value(warning);
                            warnings.push(entry);
                            sql_messages.push(raw);
                        }
                    }
                }
            }
        }
    }
    let mut rejection = Value::Null;
    let mut reported = Vec::new();
    let mut bind_attempts = 0;
    let stages: Vec<_> = dag
        .get_executors()
        .iter()
        .zip(&watches)
        .map(|(exec, watch)| {
            let trace = watch.trace.lock().unwrap();
            for (sequence, level, code, state, message, byte_args) in &trace.sql_conditions {
                let condition =
                    json!({"level":level,"code":code,"sqlstate":state,"message":message});
                let args: Vec<_> = byte_args
                    .iter()
                    .map(|arg| json_datum(&Datum::Bytes(arg.clone())))
                    .collect();
                reported.push((
                    *sequence,
                    condition,
                    json!({"stage":exec.get_executor_id(),"args_hex":args}),
                ));
            }
            bind_attempts += trace.bind_attempts;
            if let Some((code, state, message)) = &trace.core_rejection {
                assert!(enabled && rejection.is_null());
                rejection = json!({"code":code,"sqlstate":state,"message":message});
            }
            json!({"id": exec.get_executor_id(), "type": format!("{:?}", exec.get_tp()),
                   "native": trace.native, "opens":trace.opens, "pages":trace.pages,
                   "catalog_decline":trace.catalog_decline,
                   "child_demands":trace.child_demands, "source_pages":trace.source_pages,
                   "finishes":trace.finishes,"count_key_rows":trace.count_key_rows})
        })
        .collect();
    reported.sort_unstable_by_key(|(sequence, ..)| *sequence);
    let conditions: Vec<_> = reported
        .iter()
        .map(|(_, condition, _)| condition.clone())
        .collect();
    let kernel_conditions: Vec<_> = reported
        .into_iter()
        .map(|(_, condition, mut info)| {
            info["condition"] = condition;
            info
        })
        .collect();
    let diagnostics = delivered_conditions(&warnings, &conditions, &sql_messages);
    let root = watches.last().unwrap().trace.lock().unwrap();
    let route = if !rejection.is_null() {
        assert_eq!(phase, "planning_error");
        assert_eq!(error["code"], rejection["code"]);
        assert_eq!(error["message"], rejection["message"]);
        error["sqlstate"] = rejection["sqlstate"].clone();
        assert!(bind_attempts > 0 && root.native == 0 && root.encoded_schema.is_empty());
        "tiforth_unsupported"
    } else if stages
        .iter()
        .any(|stage| !stage["catalog_decline"].is_null())
    {
        "tiforth_declined"
    } else if phase == "planning_error" {
        assert!(root.encoded_schema.is_empty() && root.opens.is_empty() && root.pages.is_empty());
        "planning_error"
    } else {
        match (root.native, root.opens.len()) {
            (1, 0) => "native",
            (0, 1) => "tiforth",
            _ => panic!("ambiguous root route: {root:?}"),
        }
    };
    if let Some(fatal) = conditions.iter().find(|c| c["level"] == "Error") {
        assert_eq!(error["code"], fatal["code"]);
        assert_eq!(error["message"], fatal["message"]);
        error["sqlstate"] = fatal["sqlstate"].clone();
    }
    let fields: Vec<_> = root.encoded_schema.iter().map(expression_field).collect();
    assert_eq!(
        quota.in_use(),
        0,
        "storage runner retained quota after close"
    );
    let mut result = json!({"dag_hex": wire(dag), "route":route, "phase":phase, "stages":stages,
           "fields":fields, "rows":rows, "row_datum_hex":row_datums, "warnings":warnings, "warning_wire_hex":warning_wire, "warning_response_hex":warning_response, "warning_count":warning_count,
           "error":error, "error_response_hex":error_response, "read_rows":read_rows, "statement_conditions":diagnostics, "conditions":conditions, "quota_after_close":quota.in_use(),
           "witness":{"kernel_conditions":kernel_conditions, "bind_attempts":bind_attempts,"core_rejection":rejection,"native":root.native,
               "opens":root.opens,"pages":root.pages,"finishes":root.finishes}});
    if let Some(capture) = capture {
        result["executor_routes"] = json!(capture.take_records());
    }
    result
}

// A Go statement may open another coprocessor request at the next page key.
// Replaying the whole statement with one runner reads their union once.
fn statement_ranges(mut ranges: Vec<KeyRange>) -> Vec<KeyRange> {
    ranges.sort_unstable_by(|a, b| a.get_start().cmp(b.get_start()));
    let mut merged: Vec<KeyRange> = Vec::new();
    for mut range in ranges {
        assert!(
            range.get_start() < range.get_end(),
            "invalid half-open scan range"
        );
        if let Some(previous) = merged.last_mut() {
            if range.get_start() <= previous.get_end() {
                if range.get_end() > previous.get_end() {
                    previous.set_end(range.take_end());
                }
                continue;
            }
        }
        merged.push(range);
    }
    merged
}

fn captured_case(id: &str, spec: &Value) -> Value {
    let dag: DagRequest =
        protobuf::parse_from_bytes(&bytes(spec["dag_hex"].as_str().unwrap())).unwrap();
    let mut dag = dag;
    let go_plan = spec["origin"]
        .as_str()
        .is_some_and(|name| name.starts_with("go-"));
    // Executor ids are optional on Go's wire. Assign stable observer keys to
    // the disposable request without changing a scan or an expression.
    if go_plan {
        for (i, e) in dag.mut_executors().as_mut_slice().iter_mut().enumerate() {
            if e.get_executor_id().is_empty() {
                e.set_executor_id(format!("{id}/stage_{i}"));
            }
        }
    }
    assert_eq!(dag.get_executors()[0].get_tp(), ExecType::TypeTableScan);
    assert_eq!(dag.get_sql_mode(), spec["sql_mode"].as_u64().unwrap());
    assert_eq!(dag.get_flags(), spec["flags"].as_u64().unwrap());
    if go_plan {
        assert_eq!(
            dag.get_time_zone_offset(),
            spec["timezone_offset"].as_i64().unwrap()
        );
    }
    let columns: Vec<_> = dag.get_executors()[0]
        .get_tbl_scan()
        .get_columns()
        .iter()
        .map(wire)
        .collect();
    assert_eq!(json!(columns), spec["scan_column_hex"], "{id}");
    let mut physical_scan = dag.clone();
    physical_scan.mut_executors().truncate(1);
    physical_scan.set_output_offsets((0..columns.len() as u32).collect());
    let mut scan = physical_scan.clone();
    // The independent whole-table comparison uses the Go input capture's
    // ascending handle order. Keep the original query scan direction intact.
    if go_plan {
        scan.mut_executors()[0].mut_tbl_scan().set_desc(false);
    }
    // Build one store containing the complete original table. The read plan
    // may request a subset such as (lim,id) in its actual TableScan.
    if let Some(full) = spec["table_column_hex"].as_array() {
        let full_columns = full
            .iter()
            .map(|hex| protobuf::parse_from_bytes(&bytes(hex.as_str().unwrap())).unwrap())
            .collect();
        scan.mut_executors()[0]
            .mut_tbl_scan()
            .set_columns(full_columns);
        scan.set_output_offsets((0..full.len() as u32).collect());
    }
    let data = if let Some(encoded) = spec["datum_hex"].as_array() {
        encoded
            .iter()
            .map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|cell| {
                        let encoded = bytes(cell.as_str().unwrap());
                        let mut input = encoded.as_slice();
                        let mut decoded = datum::decode(&mut input).unwrap();
                        assert!(
                            input.is_empty() && decoded.len() == 1,
                            "{id}: one complete Go datum"
                        );
                        decoded.pop().unwrap()
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    } else {
        input_rows(&spec["scan_rows"], &scan_fields(&scan))
    };
    let expected_scan = json!(
        data.iter()
            .map(|row| row.iter().map(json_datum).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    );
    let pk_slot = scan.get_executors()[0]
        .get_tbl_scan()
        .get_columns()
        .iter()
        .position(|c| c.get_pk_handle());
    let handles = spec["handles"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|h| h.as_i64().expect("integer record handle"))
                .collect::<Vec<_>>()
        })
        .or_else(|| {
            pk_slot.map(|slot| {
                data.iter()
                    .map(|row| match &row[slot] {
                        Datum::I64(n) => *n,
                        Datum::U64(n) => *n as i64,
                        other => panic!("{id}: noninteger primary key {other:?}"),
                    })
                    .collect()
            })
        });
    let store = if let Some(records) = spec["records"].as_array() {
        assert_eq!(records.len(), data.len(), "{id}: raw storage row count");
        let table = scan.get_executors()[0].get_tbl_scan().get_table_id();
        let entries = records
            .iter()
            .map(|record| {
                let handle = record["handle_int"]
                    .as_i64()
                    .expect("integer TiKV row handle");
                let key = tidb_query_datatype::codec::table::encode_row_key(table, handle);
                assert!(
                    key.ends_with(&bytes(record["handle_hex"].as_str().unwrap())),
                    "{id}: native record handle encoding"
                );
                (key, bytes(record["value_hex"].as_str().unwrap()))
            })
            .collect::<Vec<_>>();
        (FixtureStorage::from(entries), full_record_range(table))
    } else {
        fixture_storage_handles(&scan, &data, handles.as_deref())
    };
    let ranges = match spec["ranges"].as_array() {
        Some(values) if !values.is_empty() => values
            .iter()
            .map(|v| {
                let mut range = KeyRange::default();
                range.set_start(bytes(
                    v.as_array()
                        .and_then(|x| x.first())
                        .unwrap_or(&v["start_hex"])
                        .as_str()
                        .unwrap(),
                ));
                range.set_end(bytes(
                    v.as_array()
                        .and_then(|x| x.get(1))
                        .unwrap_or(&v["end_hex"])
                        .as_str()
                        .unwrap(),
                ));
                range
            })
            .collect::<Vec<_>>(),
        Some(_) if go_plan => Vec::new(),
        _ => vec![store.1.clone()],
    };
    let ranges = if go_plan {
        statement_ranges(ranges)
    } else {
        ranges
    };
    let mut result = json!({"id":id, "source_dag_hex":spec["dag_hex"], "scan_column_hex":columns,
                            "flags":dag.get_flags(), "sql_mode":dag.get_sql_mode(),
                            "scope": if spec["write"] == true || spec["stage"] == "write_select" {"insert_source"} else {"read"}});
    if handles.is_some() {
        result["handles"] = spec["handles"].clone();
    }
    if spec["ranges"].is_array() {
        result["ranges"] = spec["ranges"].clone();
        result["effective_ranges"] = json!(
            ranges
                .iter()
                .map(|r| [
                    json_datum(&Datum::Bytes(r.get_start().to_vec())),
                    json_datum(&Datum::Bytes(r.get_end().to_vec()))
                ])
                .collect::<Vec<_>>()
        );
    }
    if let Some(expected) = spec["scan_ranges"].as_array() {
        assert_eq!(
            &result["effective_ranges"],
            &json!(expected),
            "{id}: Go scan range union"
        );
    }
    let sql_only = spec["missing_signature"]
        .as_str()
        .is_some_and(|s| !s.is_empty());
    if sql_only {
        assert_eq!(
            (id, &spec["missing_signature"]),
            ("locate/native_declared_charset", &json!("charset"))
        );
        result["scope"] = json!("scan_only");
    }
    for (mode, enabled) in [("off", false), ("on", true)] {
        let bare = run_dag(&scan, store.clone(), enabled);
        assert_eq!(bare["phase"], "completed", "{id} bare scan");
        assert_eq!(bare["rows"], expected_scan, "{id} bare scan");
        result["bare_scan"][mode] = bare;
        if physical_scan != scan {
            result["physical_scan"][mode] = run_ranges(
                &physical_scan,
                store.0.clone(),
                ranges.clone(),
                enabled,
                None,
            );
        }
        if !sql_only {
            let sql = spec["sql_case"].as_str().unwrap_or(id);
            let capture = RouteCapture::new(format!("{sql}:1"), id.to_owned());
            let observed = run_ranges(
                &dag,
                store.0.clone(),
                ranges.clone(),
                enabled,
                Some(capture),
            );
            if enabled && go_plan && observed["route"] != "tiforth_unsupported" {
                if observed["phase"] == "planning_error" {
                    assert_eq!(id, "locate/native_convert_using", "{}", observed["error"]);
                    assert_eq!(observed["route"], "tiforth_declined");
                    assert_eq!(
                        observed["error"], result["off"]["error"],
                        "{id}: native planning error"
                    );
                }
                for stage in observed["stages"].as_array().unwrap() {
                    if matches!(
                        stage["type"].as_str(),
                        Some("TypeProjection" | "TypeSelection" | "TypeAggregation" | "TypeLimit")
                    ) {
                        let declined = stage["catalog_decline"].is_string();
                        assert_eq!(
                            stage["native"],
                            usize::from(declined),
                            "{id}: route at {}",
                            stage["id"]
                        );
                        assert_eq!(
                            stage["opens"].as_array().unwrap().len(),
                            usize::from(!declined),
                            "{id}: TiForth opens at {}",
                            stage["id"]
                        );
                    }
                }
            }
            if go_plan && matches!(id, "count/computed" | "selection/where_computed_parent") {
                let route = if enabled { "tiforth" } else { "native" };
                assert_eq!(
                    observed["route"], route,
                    "{id}/{mode}: resolved arithmetic Projection"
                );
                assert_eq!(
                    observed["phase"], "completed",
                    "{id}/{mode}: terminal delivery"
                );
                compare_go_rows(id, &observed["rows"], true);
                let reference = go_case(id);
                assert_eq!(
                    observed["warnings"], reference["warnings"],
                    "{id}/{mode}: Go warnings"
                );
                assert_eq!(
                    observed["error"], reference["error"],
                    "{id}/{mode}: Go terminal"
                );
                if enabled {
                    assert_eq!(
                        observed["fields"], result["off"]["fields"],
                        "{id}: encoder declarations"
                    );
                    for stage in observed["stages"].as_array().unwrap().iter().skip(1) {
                        assert_eq!(
                            stage["finishes"], 1,
                            "{id}: stage completion at {}",
                            stage["id"]
                        );
                    }
                }
            }
            if spec["parent_demand"].is_object() {
                result["parent_pull"][mode] = parent_edge::pull(
                    &dag,
                    store.0.clone(),
                    ranges.clone(),
                    enabled,
                    &spec["parent_demand"],
                );
            }
            result[mode] = observed;
        }
    }
    result
}

pub(super) fn run() -> Vec<Value> {
    let mut cases = Vec::new();
    for (source, count) in [
        ("host-tests/tiflash/character-locate-go.json", 12),
        ("host-tests/tikv/locate/sql-diagnostics-go.json", 28),
        ("host-tests/tiflash/locate-read-plans-go.json", 9),
    ] {
        let capture = fixture(source);
        let entries = capture.as_object().unwrap();
        assert_eq!(entries.len(), count);
        cases.extend(entries.iter().map(|(id, spec)| captured_case(id, spec)));
    }
    cases
}

#[test]
fn original_expression_subplans() {
    let input = std::env::var_os("TIFORTH_LOCATE_STAGED_INPUT").unwrap();
    let definitions: Value = serde_json::from_slice(&fs::read(input).unwrap()).unwrap();
    let cases: Vec<Value> = definitions
        .as_object()
        .unwrap()
        .iter()
        .map(|(id, spec)| {
            let mut observed = captured_case(id, spec);
            observed["sql_case"] = spec["sql_case"].clone();
            observed["expression_paths"] = spec["paths"].clone();
            observed["stage"] = spec["stage"].clone();
            observed
        })
        .collect();
    let output = std::env::var_os("TIFORTH_LOCATE_STAGED_REPORT").unwrap();
    fs::write(output, serde_json::to_vec(&cases).unwrap()).unwrap();
}

#[test]
fn original_storage_roots() {
    let cases = run();
    assert_eq!(cases.len(), 49);
    let path = std::env::var_os("TIFORTH_LOCATE_ROOTS_REPORT").unwrap();
    fs::write(path, serde_json::to_vec(&cases).unwrap()).unwrap();
}

#[test]
fn portable_scalar_fixture_round_trip() {
    let mut decimal = field(FieldTypeTp::NewDecimal, 22, 0);
    decimal.set_decimal(2);
    let mut duration = field(FieldTypeTp::Duration, 17, 0);
    duration.set_decimal(6);
    let fields = [decimal, duration];
    let portable_rows = json!([
        [{"decimal": "12345678901234567890.00"}, {"duration_nanos": "-3723500000000"}],
        [{"decimal": "-3.25"}, {"duration_nanos": "0"}],
        [null, null]
    ]);
    let scan_case = Case {
        id: "portable_scalar_fixture_round_trip".into(),
        dag: dag(vec![scan(&fields)], vec![0, 1]),
        input: input_rows(&portable_rows, &fields),
        selected: false,
        detail: |_| Value::Null,
    };
    assert_eq!(scan_case.scan_rows(), portable_rows);
}

#[test]
fn portable_bound_plans() {
    let pins: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../tiforth/tests/host-parity/pins.json",
    )))
    .expect("read TiForth host pins");
    let base = pins["tikv"]["base"]
        .as_str()
        .expect("read TiKV upstream base");
    let ancestry = std::process::Command::new("git")
        .args([
            "-C",
            env!("CARGO_MANIFEST_DIR"),
            "merge-base",
            "--is-ancestor",
            base,
            "HEAD",
        ])
        .output()
        .expect("verify TiKV checkout ancestry");
    assert!(
        ancestry.status.success(),
        "TiKV checkout does not descend from pinned base {base}: {}",
        String::from_utf8_lossy(&ancestry.stderr)
    );
    let input = std::env::var_os("TIFORTH_PORTABLE_PLANS").unwrap();
    let definitions: Value = serde_json::from_slice(&fs::read(input).unwrap()).unwrap();
    let mut cases = Vec::new();
    let mut failures = Vec::new();
    for (id, spec) in definitions["cases"].as_object().unwrap() {
        let result = std::panic::catch_unwind(|| captured_case(id, spec));
        match result {
            Ok(mut capture) => {
                capture["origin"] = spec["origin"].clone();
                capture["stage"] = spec["stage"].clone();
                capture["sql_case"] = spec["sql_case"].clone();
                capture["input_sha256"] = spec["input_sha256"].clone();
                cases.push(capture);
            }
            Err(e) => {
                let text = e
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| e.downcast_ref::<&str>().copied())
                    .unwrap_or("unknown panic");
                failures.push(json!({"id":id,"message":text}));
            }
        }
    }
    let path = std::env::var_os("TIFORTH_PORTABLE_REPORT").unwrap();
    fs::write(
        path,
        serde_json::to_vec(
            &json!({"host":"tikv","harness":"tidb_query_executors::runner::BatchExecutorsRunner",
                "storage":"FixtureStorage","os":std::env::consts::OS,"arch":std::env::consts::ARCH,
                "base":base,
                "cases":cases,"harness_failures":failures,"boundaries":definitions["boundaries"]}),
        )
        .unwrap(),
    )
    .unwrap();
    assert!(
        failures.is_empty(),
        "{} physical runners aborted, see report",
        failures.len()
    );
}
