// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use ScalarFuncSig::{GtInt, LogicalAnd, LtInt, NeInt, PlusInt};
use tidb_query_datatype::FieldTypeTp;
use tikv_util::codec::number::NumberEncoder;
use tipb::Expr;

#[path = "integer_fixture.rs"]
mod integer_fixture;
use integer_fixture::*;

use super::*;
use crate::tiforth_projection_test::Trace;

#[path = "civil.rs"]
mod civil;
#[path = "count.rs"]
mod count;
#[path = "grouped.rs"]
mod grouped;
#[path = "paging.rs"]
mod paging;
#[path = "projection_controls.rs"]
mod projection_controls;
#[path = "selection_modes.rs"]
mod selection_modes;

pub(super) fn trace_detail(t: &Trace) -> Value {
    json!({"selection_fragments": t.selection_fragments, "ordered_inputs": t.ordered_inputs})
}

// An arithmetic parent over a delegated child: the resolved-expression binder
// delegates it too (the relational revision kept it native before #52).
fn assert_delegated_computed_parent(pair: &Value, child_operator: &str) {
    let id = &pair["id"];
    let off = &pair["off"];
    let on = &pair["on"];
    assert_eq!(off["dag_hex"], on["dag_hex"], "{id}: original DAG");
    assert_eq!(
        off["fields"], on["fields"],
        "{id}: encoder field declarations"
    );
    for (mode, enabled) in [("off", false), ("on", true)] {
        let result = &pair[mode];
        let parent = if enabled { "tiforth" } else { "native" };
        assert_eq!(result["route"], parent, "{id}/{mode}: arithmetic parent");
        assert_eq!(
            result["witness"]["bind_attempts"],
            // The catalog binder declines; the resolved binder binds.
            if enabled { 2 } else { 0 },
            "{id}/{mode}: binds of the arithmetic parent"
        );
        assert_eq!(
            result["go_row_comparison"],
            json!({"rows":true,"warnings":true,"terminal":true}),
            "{id}/{mode}: Go result"
        );
        let children = result["witness"]["child_routes"].as_array().unwrap();
        let [child] = children.as_slice() else {
            panic!("{id}/{mode}: expected one child stage")
        };
        if enabled {
            assert_eq!(
                child["opens"],
                json!([child_operator]),
                "{id}: delegated child"
            );
            assert_eq!(child["native"], 0, "{id}: native child");
            assert_eq!(child["finishes"], 1, "{id}: delegated child completion");
            let rows: u64 = if child_operator == "selection" {
                child["source_pages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(|source| source[2].as_array().unwrap())
                    .map(|page| page.as_u64().unwrap())
                    .sum()
            } else {
                child["pages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|page| page[0].as_u64().unwrap())
                    .sum()
            };
            assert!(rows > 0, "{id}: delegated child delivered no rows");
            assert_eq!(
                result["rows_produced"][1], rows,
                "{id}: delegated child delivery"
            );
        } else {
            assert_eq!(child["native"], 1, "{id}: native child with delegation off");
            assert_eq!(
                child["opens"],
                json!([]),
                "{id}: child delegated with switches off"
            );
        }
    }
}

fn projections() -> Vec<Value> {
    let catalog = fixture("projection/projection-v1.json");
    catalog["cases"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(id, def)| {
            let table = &catalog["tables"][def["table"].as_str().unwrap()];
            let fs = fields(table);
            let col = |i| column(i, &fs);
            let lt = |a, b| call(LtInt, col(a), col(b));
            let exprs = match id.as_str() {
                "repeated_column" => vec![col(1), lt(0, 1), col(1)],
                "nested_and" => vec![col(0), call(LogicalAnd, lt(1, 2), lt(3, 4))],
                "reordered" => vec![lt(1, 0), col(2), lt(0, 1), col(0)],
                "same_operand" => vec![lt(0, 0)],
                "nonnull_operands" => vec![lt(2, 2)],
                "one_nullable_operand" => vec![lt(0, 2), lt(2, 1)],
                "unsupported_term" => vec![lt(0, 1), col(1), call(GtInt, col(0), col(1))],
                "mixed_signedness" => vec![lt(0, 1), col(1)],
                other => panic!("unknown projection {other}"),
            };
            let offsets = (0..exprs.len() as u32).collect();
            let pair = Case {
                id: format!("projection/{id}"),
                dag: dag(vec![scan(&fs), project(exprs)], offsets),
                input: input_rows(&table["rows"], &fs),
                selected: true,
                detail: trace_detail,
            }
            .pair();
            if id == "repeated_column" {
                assert_eq!(pair["off"]["witness"]["shared_arrow_columns"], json!([]));
                assert_eq!(
                    pair["on"]["witness"]["shared_arrow_columns"],
                    json!([[0, 2]])
                );
            }
            pair
        })
        .collect()
}

fn selection_case(id: &str, table: &Value) -> Case {
    let fs = fields(table);
    let col = |i| column(i, &fs);
    let predicate = |sig, a, b| call(sig, col(a), col(b));
    let mut parent = None;
    let mut out = vec![1];
    let mut nodes = vec![scan(&fs)];
    let case_id;
    if let Some(suffix) = id.strip_prefix("where_composed_") {
        case_id = format!("composition/{suffix}");
        let first = if suffix == "unsupported_filter" {
            GtInt
        } else {
            LtInt
        };
        let mut conditions = vec![predicate(first, 2, 3)];
        match suffix {
            "conjunction" => conditions.push(predicate(LtInt, 0, 3)),
            "partial" => conditions.push(call(NeInt, col(1), literal(867))),
            "pushed" | "local" | "rejected" | "empty" | "unsupported_filter" | "parallel"
            | "cursor" => (),
            _ => panic!("unknown composition {suffix}"),
        }
        nodes.push(selection(conditions));
        parent = Some(project(vec![
            col(1),
            predicate(LtInt, 0, 3),
            col(0),
            col(1),
            predicate(LtInt, 3, 0),
        ]));
        out = (0..5).collect();
    } else {
        case_id = format!("selection/{id}");
        if id.starts_with("where_nested_") {
            let (wire, selected) = match id {
                "where_nested_pushed" | "where_nested_local" => ("on.selection.pb", true),
                "where_nested_unsupported" => ("unsupported-second.pb", true),
                _ => panic!("unknown nested condition {id}"),
            };
            let request = from_wire(&format!(
                "selection/tikv-nested-pushed/fragment/receipts/{wire}"
            ));
            return Case {
                id: case_id,
                dag: request,
                input: input_rows(&table["rows"], &fs),
                selected,
                detail: trace_detail,
            };
        }
        let sig = if id == "where_gt" { GtInt } else { LtInt };
        let mut conditions = vec![predicate(sig, 2, 0)];
        match id {
            "where_00" | "where_01" | "where_10" | "where_11" | "where_all_unknown"
            | "where_pushed" => (),
            "where_gt" | "where_unsigned" => (),
            "where_star" | "where_remap" => {
                let request =
                    from_wire(&format!("selection/tikv-output-offsets/{id}.selection.pb"));
                return Case {
                    id: case_id,
                    dag: request,
                    input: input_rows(&table["rows"], &fs),
                    selected: true,
                    detail: trace_detail,
                };
            }
            "where_partial_pushdown" => {
                conditions.push(call(NeInt, col(1), literal(839)));
            }
            "where_computed_parent" => {
                let mut plus = call(PlusInt, col(1), literal(1));
                plus.set_field_type(field(
                    FieldTypeTp::LongLong,
                    20,
                    (FieldTypeFlag::BINARY | FieldTypeFlag::NOT_NULL).bits(),
                ));
                parent = Some(project(vec![plus]));
                out = vec![0];
            }
            _ => panic!("unknown selection {id}"),
        }
        nodes.push(selection(conditions));
    }
    if let Some(projection) = parent {
        nodes.push(projection);
    }
    Case {
        id: case_id,
        dag: dag(nodes, out),
        input: input_rows(&table["rows"], &fs),
        selected: true,
        detail: trace_detail,
    }
}

fn nullable_payload(mut case: Case) -> Value {
    let null_cells = match case.id.as_str() {
        "selection/where_star" => 41,
        "selection/where_remap" => 82,
        other => panic!("unexpected nullable output shape {other}"),
    };
    case.id.push_str("_nullable");
    assert_eq!(case.input.len(), 243);
    let id_column = case.dag.get_executors()[0].get_tbl_scan().get_columns()[1].clone();
    let condition = &mut case.dag.mut_executors()[1].mut_selection().mut_conditions()[0];
    assert_eq!(condition.get_sig(), LtInt);
    let rhs = &mut condition.mut_children()[1];
    assert_eq!(rhs.get_tp(), ExprType::ColumnRef);
    rhs.mut_val().clear();
    rhs.mut_val().encode_i64(1).unwrap();
    rhs.mut_field_type().set_flag(id_column.get_flag() as u32);
    rhs.mut_field_type().set_flen(id_column.get_column_len());

    // The historical a < id control alternates signed extrema and every third b is
    // NULL.
    for (i, row) in case.input.iter_mut().enumerate() {
        let i = i as i64;
        let a = if i % 2 == 0 { i64::MIN } else { i64::MAX };
        *row = vec![
            if i % 3 == 0 {
                Datum::Null
            } else {
                Datum::I64(-i)
            },
            Datum::I64(1000 + i),
            Datum::I64(a),
        ];
    }
    let result = case.pair();
    let actual_nulls = result["on"]["rows"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap())
        .filter(|cell| cell.is_null())
        .count();
    assert_eq!(actual_nulls, null_cells);
    result
}

// The unary TiKV runner owns both key ranges. This checks exact range
// coverage and records its one executor binding without assuming two workers.
fn selection_over_two_ranges(case: &Case, split: usize, enabled: bool) -> Value {
    let mut request = case.dag.clone();
    let id = format!("{}-two-ranges-{enabled}", case.id);
    request
        .mut_executors()
        .last_mut()
        .unwrap()
        .set_executor_id(id.clone());
    let watch = observe(&id);
    let table_id = request.get_executors()[0].get_tbl_scan().get_table_id();
    let (store, range) = fixture_storage(&request, &case.input);
    let mut left = range.clone();
    let mut right = range;
    let boundary = table::encode_row_key(table_id, split as i64);
    left.set_end(boundary.clone());
    right.set_start(boundary);
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let options = TiforthOptions {
        quota: enabled.then(|| quota.clone().into()),
        ..TiforthOptions::default()
    };
    let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
        request,
        vec![left, right],
        store,
        StubAccessor::none(),
        Deadline::from_now(Duration::from_secs(300)),
        1024,
        false,
        None,
        None,
        None,
        Arc::new(QuotaLimiter::default()),
        options,
    )
    .unwrap();
    let (response, next) = block_on(runner.handle_request()).unwrap();
    assert!(next.is_none() && !response.has_error());
    let counts = response.get_output_counts();
    assert_eq!(counts, &[split as i64, (case.input.len() - split) as i64]);
    let rows = decode(&response, 1);
    let rows_match_go = compare_go_rows(&case.id, &json!(rows), enabled);
    assert_eq!(response.get_warning_count(), 0);
    assert!(response.get_warnings().is_empty());
    drop(runner);
    assert_eq!(quota.in_use(), 0);
    let trace = watch.trace.lock().unwrap();
    assert_eq!(trace.native, usize::from(!enabled));
    assert_eq!(trace.opens.len(), usize::from(enabled));
    json!({"scanned_per_range":counts, "rows":rows,"rows_match_go":rows_match_go, "fields":trace.encoded_schema.iter().map(describe).collect::<Vec<_>>(),
           "native":trace.native, "opens":trace.opens, "warning_count":response.get_warning_count(), "after_close":quota.in_use()})
}

// A public streaming request yields an encoded result the caller may retain
// and then drop. Exercise the same lifetime on the unary runner by
// stopping after it encodes one internal output batch.
fn stop_selection(
    case: &Case,
    full_rows: &Value,
    enabled: bool,
    streaming: bool,
    expire: bool,
) -> Value {
    let mut request = case.dag.clone();
    let root = request.mut_executors().last_mut().unwrap();
    let id = format!("where-stop-{enabled}-{streaming}-{expire}");
    root.set_executor_id(id.clone());
    let watch = observe(&id);
    let (store, range) = fixture_storage(&request, &case.input);
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let options = TiforthOptions {
        quota: enabled.then(|| quota.clone().into()),
        ..TiforthOptions::default()
    };
    let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
        request,
        vec![range],
        store,
        StubAccessor::none(),
        Deadline::from_now(Duration::from_secs(300)),
        7,
        streaming,
        None,
        None,
        None,
        Arc::new(QuotaLimiter::default()),
        options,
    )
    .unwrap();
    let first: Chunk = if streaming {
        let (response, drained) = block_on(runner.handle_streaming_request()).unwrap();
        assert!(!drained);
        let (response, _) = response.expect("one real public response before EOF");
        assert_eq!(response.get_warning_count(), 0);
        assert!(response.get_warnings().is_empty());
        protobuf::parse_from_bytes(response.get_data()).unwrap()
    } else {
        let mut ctx = EvalContext::new(runner.config.clone());
        let mut warnings = runner.config.new_eval_warnings();
        let mut page = Chunk::default();
        while page.get_rows_data().is_empty() {
            let (state, ..) = block_on(runner.internal_handle_request(
                false,
                32,
                &mut page,
                &mut [],
                &mut warnings,
                &mut ctx,
            ))
            .unwrap();
            assert!(state.is_remain());
        }
        assert_eq!(warnings.warning_cnt, 0);
        assert!(warnings.warnings.is_empty());
        page
    };
    let read = || -> Vec<_> {
        let mut bytes = first.get_rows_data();
        let rows = datum::decode(&mut bytes).unwrap();
        assert!(bytes.is_empty());
        rows.iter().map(|id| json!([json_datum(id)])).collect()
    };
    let rows = read();
    let expected = full_rows.as_array().unwrap();
    assert!(!rows.is_empty() && rows.len() < expected.len());
    assert_eq!(rows, expected[..rows.len()]);
    let terminal = if expire {
        runner.deadline = Deadline::from_now(Duration::ZERO);
        let error = if streaming {
            block_on(runner.handle_streaming_request()).unwrap_err()
        } else {
            block_on(runner.handle_request()).unwrap_err()
        };
        assert!(matches!(
            *error.0,
            tidb_query_common::error::ErrorInner::Evaluate(
                tidb_query_common::error::EvaluateError::DeadlineExceeded
            )
        ));
        Some(error.to_string())
    } else {
        None
    };
    drop(runner);
    let retained = read();
    assert_eq!(retained, rows);
    assert_eq!(quota.in_use(), 0);
    let trace = watch.trace.lock().unwrap();
    assert_eq!(trace.native, usize::from(!enabled));
    assert_eq!(trace.opens.len(), usize::from(enabled));
    json!({"rows":rows, "rows_after_close":retained, "error":terminal,
        "native":trace.native, "opens":trace.opens,
        "fields":trace.encoded_schema.iter().map(describe).collect::<Vec<_>>(),
        "after_close":quota.in_use()})
}

fn physical_bare_scan(
    case: &Case,
    submitted: &[u8],
    store: FixtureStorage,
    range: &KeyRange,
    quota: &Arc<MemoryQuota>,
    enabled: bool,
) -> Value {
    let request: DagRequest = protobuf::parse_from_bytes(submitted).unwrap();
    assert_eq!(request.get_executors().len(), 1);
    let scan = &request.get_executors()[0];
    let original = &case.dag.get_executors()[0];
    assert_eq!(scan.get_tp(), ExecType::TypeTableScan);
    assert_eq!(
        scan.get_tbl_scan().get_table_id(),
        original.get_tbl_scan().get_table_id()
    );
    let columns = scan.get_tbl_scan().get_columns();
    let width = columns.len();
    assert_eq!(width, original.get_tbl_scan().get_columns().len());
    assert_eq!(
        request.get_output_offsets(),
        (0..width as u32).collect::<Vec<_>>()
    );
    for (field, original) in columns.iter().zip(original.get_tbl_scan().get_columns()) {
        assert_eq!(
            (
                field.get_column_id(),
                field.get_tp(),
                field.get_flag(),
                field.get_column_len(),
                field.get_decimal(),
                field.get_collation()
            ),
            (
                original.get_column_id(),
                original.get_tp(),
                original.get_flag(),
                original.get_column_len(),
                original.get_decimal(),
                original.get_collation()
            )
        );
    }
    let bytes = |raw| json_datum(&Datum::Bytes(raw));
    let parsed = bytes(request.write_to_bytes().unwrap());
    let options = TiforthOptions {
        quota: enabled.then(|| quota.clone().into()),
        task_count: crate::runner::harness_task_count(),
        ..TiforthOptions::default()
    };
    let mut runner = fixture_runner(request, (store, range.clone()), options);
    let fields: Vec<_> = runner
        .out_most_executor
        .schema()
        .iter()
        .map(describe)
        .collect();
    assert_eq!(width, fields.len());
    let mut result = json!({"dag_hex":bytes(submitted.to_vec()), "parsed_dag_hex":parsed, "route":"native", "fields":fields,
        "range":[bytes(range.get_start().to_vec()),bytes(range.get_end().to_vec())],
        "rows":[], "datum_hex":[], "error":null, "warnings":[], "warning_count":0});
    match block_on(runner.handle_request()) {
        Ok((response, resume)) => {
            assert!(resume.is_none() && !response.has_error());
            result["rows"] = json!(decode(&response, width));
            let mut datums = Vec::new();
            for chunk in response.get_chunks() {
                let mut input = chunk.get_rows_data();
                while !input.is_empty() {
                    let mut row = Vec::with_capacity(width);
                    for _ in 0..width {
                        let (value, rest) = datum::split_datum(input, false).unwrap();
                        row.push(bytes(value.to_vec()));
                        input = rest;
                    }
                    datums.push(row);
                }
            }
            result["datum_hex"] = json!(datums);
            result["warning_count"] = json!(response.get_warning_count());
            result["warnings"] = json!(
                response
                    .get_warnings()
                    .iter()
                    .map(|w| json!({"code":w.get_code(),"message":w.get_msg()}))
                    .collect::<Vec<_>>()
            );
            result["response_hex"] = bytes(response.write_to_bytes().unwrap());
        }
        Err(error) => match *error.0 {
            tidb_query_common::error::ErrorInner::Evaluate(e) => {
                result["error"] = json!({"code": e.code(), "message": e.to_string()});
            }
            other => panic!("unexpected physical scan error: {other}"),
        },
    }
    result
}

fn committed_row_control(
    case: &Case,
    range: &KeyRange,
    source: &Value,
    item: &Value,
    bare: &[u8],
) -> Value {
    assert_eq!(item["dag_hex"], source["dag_hex"]);
    assert_eq!(item["range"], source["fixture_storage"]["range"]);
    let original = item["original"].as_array().unwrap();
    let committed = item["committed"].as_array().unwrap();
    assert_eq!(original.len(), committed.len());
    assert_eq!(original.len(), case.input.len());
    let hex_bytes = |hex: &Value| {
        let s = hex.as_str().unwrap();
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect::<Vec<_>>()
    };
    let entries: Vec<_> = original
        .iter()
        .zip(committed)
        .enumerate()
        .map(|(i, (old, stored))| {
            let input = &source["fixture_storage"]["records"][i];
            assert_eq!(old["key_hex"], input["key_hex"]);
            assert_eq!(old["value_hex"], input["value_hex"]);
            assert_eq!(stored["key_hex"], old["key_hex"]);
            (
                hex_bytes(&stored["key_hex"]),
                hex_bytes(&stored["value_hex"]),
            )
        })
        .collect();
    let store = FixtureStorage::from(entries);
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let mut off = case.execute_storage(false, &quota, (store.clone(), range.clone()));
    let mut on = case.execute_storage(true, &quota, (store.clone(), range.clone()));
    off["bare_scan"] = physical_bare_scan(case, bare, store.clone(), range, &quota, false);
    on["bare_scan"] = physical_bare_scan(case, bare, store, range, &quota, true);
    assert_eq!(quota.in_use(), 0);
    json!({"records":committed,"bare_scan_dag_hex":off["bare_scan"]["dag_hex"],
           "bare_scan":off["bare_scan"],"off":off,"on":on})
}

// Snapshot the actual key/value source of the five deliberately ill-typed DAGs.
fn wire_control(case: &Case) -> Value {
    use tidb_query_common::storage::{IntervalRange, Storage};

    let mut result = json!({"id":case.id});

    let data: Value = serde_json::from_slice(
        &fs::read(std::env::var_os("TIFORTH_COMMITTED_WIRE").unwrap()).unwrap(),
    )
    .unwrap();
    let physical = &data[&case.id];
    let bare = physical["bare_scan_dag_hex"].as_str().unwrap();
    let bare: Vec<_> = (0..bare.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&bare[i..i + 2], 16).unwrap())
        .collect();
    let (store, range) = fixture_storage(&case.dag, &case.input);
    let mut reader = store.clone();
    let interval = IntervalRange {
        lower_inclusive: range.get_start().to_vec(),
        upper_exclusive: range.get_end().to_vec(),
    };
    reader.begin_scan(false, false, false, interval).unwrap();
    let bytes = |raw| json_datum(&Datum::Bytes(raw));
    let mut records = Vec::new();
    while let Some(record) = reader.scan_next_entry().unwrap() {
        let handle = table::decode_int_handle(&record.key).unwrap();
        records.push(
            json!({"key_hex":bytes(record.key), "value_hex":bytes(record.value), "handle":handle}),
        );
    }
    assert_eq!(records.len(), case.input.len());
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    for (setting, enabled) in [("off", false), ("on", true)] {
        result[setting] = case.execute_storage(enabled, &quota, (store.clone(), range.clone()));
        result[setting]["bare_scan"] =
            physical_bare_scan(case, &bare, store.clone(), &range, &quota, enabled);
    }
    assert_eq!(quota.in_use(), 0);
    let scan = case.dag.get_executors()[0].get_tbl_scan();
    let columns: Vec<_> = scan
        .get_columns()
        .iter()
        .map(|c| bytes(c.write_to_bytes().unwrap()))
        .collect();
    result["dag_hex"] = bytes(case.dag.write_to_bytes().unwrap());
    result["fixture_storage"] = json!({
        "table_id":scan.get_table_id(), "columns_hex":columns,
        "range":[bytes(range.get_start().to_vec()),bytes(range.get_end().to_vec())], "records":records,
    });
    result["scan_rows"] = result["off"]["bare_scan"]["rows"].clone();
    result["go_committed_v2"] = committed_row_control(case, &range, &result, physical, &bare);
    result
}

fn condition_order() -> Vec<Value> {
    let controls = fixture("selection/tikv-nested-pushed/fragment/receipts/condition-order.json");
    controls
        .as_object()
        .unwrap()
        .iter()
        .map(|(label, ref_modes)| {
            let reference = &ref_modes["off"];
            let bytes = reference["second_condition_c_datum"] == "Bytes";
            let a = match reference["first_condition"].as_str().unwrap() {
                "FALSE" => Datum::I64(3),
                "TRUE" => Datum::I64(1),
                "UNKNOWN" => Datum::Null,
                other => panic!("unrecognized truth value {other}"),
            };
            let request =
                from_wire("selection/tikv-nested-pushed/fragment/receipts/on.selection.pb");
            let c = if bytes {
                Datum::Bytes(b"not an integer".to_vec())
            } else {
                Datum::I64(1)
            };
            let case = Case {
                id: format!("controls/ordered_{label}"),
                dag: request,
                input: vec![vec![Datum::I64(17), a, Datum::I64(2), c, Datum::I64(2)]],
                selected: true,
                detail: trace_detail,
            };
            if bytes {
                return wire_control(&case);
            }
            assert!(reference["error"].is_null());
            let mut pair = case.pair();
            let encoded = case.dag.write_to_bytes().unwrap();
            pair["source_dag_hex"] = json!(
                encoded
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            );
            assert_eq!(
                pair["on"]["witness"]["adapter"]["ordered_inputs"],
                ref_modes["on"]["ordered_inputs"]
            );
            pair
        })
        .collect()
}

fn competing_cells() -> Value {
    let request = from_wire("selection/tikv-nested-pushed/fragment/receipts/on.selection.pb");
    let input = (0..90)
        .map(|id| {
            let keep = id >= 32 && id % 7 != 0;
            let c = if id == 75 {
                Datum::F64(1.5)
            } else {
                Datum::I64(1)
            };
            let d = if id == 40 {
                Datum::Bytes(b"earlier row, later column".to_vec())
            } else {
                Datum::I64(2)
            };
            vec![
                Datum::I64(id),
                Datum::I64(if keep { 1 } else { 3 }),
                Datum::I64(2),
                c,
                d,
            ]
        })
        .collect();
    let case = Case {
        id: "controls/ordered_competing_cells".into(),
        dag: request,
        input,
        selected: true,
        detail: trace_detail,
    };
    wire_control(&case)
}

fn nonnull_declaration() -> Value {
    let mut request = from_wire("selection/tikv-nested-pushed/fragment/receipts/on.selection.pb");
    let flags = 4097;
    request.mut_executors()[0].mut_tbl_scan().mut_columns()[3].set_flag(flags);
    request.mut_executors()[1].mut_selection().mut_conditions()[1].mut_children()[0]
        .mut_field_type()
        .set_flag(flags as u32);
    let input = [Datum::Null, Datum::I64(1)]
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            vec![
                Datum::I64(17 + i as i64),
                Datum::I64(1),
                Datum::I64(2),
                c,
                Datum::I64(2),
            ]
        })
        .collect();
    let case = Case {
        id: "controls/ordered_nonnull_declaration".into(),
        dag: request,
        input,
        selected: true,
        detail: trace_detail,
    };
    wire_control(&case)
}

pub(super) fn run() -> Vec<Value> {
    let mut cases = count::run();
    cases.extend(projections());
    cases.extend(projection_controls::run());
    let catalog = fixture("selection/selection-v1.json");
    for (id, def) in catalog["cases"].as_object().unwrap() {
        let table = &catalog["tables"][def["table"].as_str().unwrap()];
        let case = selection_case(id, table);
        let mut observed = case.pair();
        if id == "where_computed_parent" {
            assert_delegated_computed_parent(&observed, "selection");
        }
        if id == "where_composed_partial" {
            let child = &observed["on"]["witness"]["child_routes"][0];
            assert_eq!(child["opens"], json!(["selection"]));
            assert_eq!(child["native"], 0);
        }
        if matches!(id.as_str(), "where_00" | "where_nested_local") {
            let split = if id == "where_00" { 96 } else { 32 };
            for (mode, enabled) in [("off", false), ("on", true)] {
                observed[mode]["two_ranges"] = selection_over_two_ranges(&case, split, enabled);
            }
        }
        if id == "where_00" {
            for (mode, enabled) in [("off", false), ("on", true)] {
                for (name, streaming, expire) in [
                    ("streaming_drop", true, false),
                    ("streaming_deadline", true, true),
                    ("unary_drop", false, false),
                    ("unary_deadline", false, true),
                ] {
                    let source = if streaming { "off" } else { mode };
                    let delivery = stop_selection(
                        &case,
                        &observed[source]["rows"],
                        enabled,
                        streaming,
                        expire,
                    );
                    observed[mode]["first_page_controls"][name] = delivery;
                }
            }
        }
        if id.starts_with("where_composed_")
            || matches!(
                id.as_str(),
                "where_nested_local" | "where_computed_parent" | "where_partial_pushdown"
            )
        {
            observed["scope"] = json!(
                "row semantics of the equivalent TiKV DAG; SQL root placement, cursor fetches and parallel workers are TiDB responsibilities"
            );
        }
        cases.push(observed);
        if matches!(id.as_str(), "where_star" | "where_remap") {
            cases.push(nullable_payload(case));
        }
    }
    let changed_path = std::env::var_os("TIFORTH_CHANGED_SELECTION").unwrap();
    let changed: Value = serde_json::from_slice(&fs::read(changed_path).unwrap()).unwrap();
    for id in [
        "where_00",
        "where_01",
        "where_10",
        "where_11",
        "where_all_unknown",
    ] {
        let spec = &changed["cases"][id];
        let table = &changed["tables"][spec["table"].as_str().unwrap()];
        let mut case = selection_case(id, table);
        case.id.push_str("_changed");
        cases.push(case.pair());
    }
    cases.extend(condition_order());
    cases.extend([competing_cells(), nonnull_declaration()]);
    cases
}

#[test]
fn original_integer_projections() {
    let mut pairs = projections();
    assert_eq!(pairs.len(), 8);
    pairs.extend(projection_controls::run());
    assert_eq!(pairs.len(), 26);
    for pair in &pairs {
        let id = pair["id"].as_str().unwrap();
        assert_eq!(pair["off"]["route"], "native", "{id}");
        let on = &pair["on"];
        assert_eq!(on["route"], "tiforth", "{id}");
        assert_eq!(on["witness"]["opens"], json!(["projection"]));
        assert_eq!(on["witness"]["finishes"], 1);
        let pages = on["witness"]["pages"].as_array().unwrap();
        let returned: usize = pages
            .iter()
            .map(|page| page[0].as_u64().unwrap() as usize)
            .sum();
        assert_eq!(
            returned,
            pair["scan_rows"].as_array().unwrap().len(),
            "{id}"
        );
        if matches!(
            id,
            "projection/mixed_signedness" | "projection_control/integer-defaults"
        ) {
            assert_eq!(on["witness"]["arrow_types"], json!(["Boolean", "UInt64"]));
        }
    }
    let path = std::env::var_os("TIFORTH_INTEGER_PROJECTION_REPORT").unwrap();
    fs::write(path, serde_json::to_vec(&pairs).unwrap()).unwrap();
}

/// A paged request runs its TiForth pipelines on one task whatever
/// `server.end-point-tiforth-task-count` says; an unpaged one uses them all.
#[test]
fn paged_request_runs_one_task() {
    let fs = vec![
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
    ];
    let rows: Vec<_> = (0..100)
        .map(|i| vec![Datum::I64(i), Datum::I64(50)])
        .collect();
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    for (paging_size, tasks, survivors) in [(None, 4, 50), (Some(64), 1, 50)] {
        let id = format!("paged-task-count/{}", paging_size.is_some());
        let mut filter = selection(vec![call(LtInt, column(0, &fs), column(1, &fs))]);
        filter.set_executor_id(id.clone());
        let request = dag(vec![scan(&fs), filter], vec![0]);
        let watch = observe(&id);
        let (store, range) = fixture_storage(&request, &rows);
        let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
            request,
            vec![range],
            store,
            StubAccessor::none(),
            Deadline::from_now(Duration::from_secs(300)),
            1024,
            false,
            paging_size,
            None,
            None,
            Arc::new(QuotaLimiter::default()),
            TiforthOptions {
                quota: Some(quota.clone().into()),
                task_count: NonZeroUsize::new(4).unwrap(),
                ..TiforthOptions::default()
            },
        )
        .unwrap();
        let (response, _) = block_on(runner.handle_request()).unwrap();
        let trace = watch.trace.lock().unwrap();
        let compiled: Vec<_> = trace.selection_fragments.iter().map(|f| f.1).collect();
        assert_eq!(compiled, [tasks], "{id}");
        assert_eq!(decode(&response, 1).len(), survivors, "{id}");
        drop(trace);
        drop(runner);
        assert_eq!(quota.in_use(), 0);
    }
}

/// Each call of the runner's batch routine reads one source page on the
/// TiForth route, as natively, at one and at four tasks; so the runner checks
/// the request deadline before every page and an expired deadline stops the
/// route with native's error, before it reads another page.
#[test]
fn deadline_is_checked_before_every_source_page() {
    let fs = vec![
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
    ];
    let rows: Vec<_> = (0..100)
        .map(|i| vec![Datum::I64(i), Datum::I64(50)])
        .collect();
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    for shape in ["selection", "selection-projection"] {
        let mut reference = None;
        for (tasks, enabled) in [(1, false), (1, true), (4, true)] {
            let id = format!("deadline-per-page/{shape}/{tasks}/{enabled}");
            let mut filter = selection(vec![call(LtInt, column(0, &fs), column(1, &fs))]);
            filter.set_executor_id(id.clone());
            let mut nodes = vec![scan(&fs), filter];
            if shape == "selection-projection" {
                let mut sum = project(vec![call(PlusInt, column(0, &fs), column(1, &fs))]);
                sum.set_executor_id(format!("{id}/projection"));
                nodes.push(sum);
            }
            let request = dag(nodes, vec![0]);
            let watch = observe(&id);
            let (store, range) = fixture_storage(&request, &rows);
            let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
                request,
                vec![range],
                store,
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
                    task_count: NonZeroUsize::new(tasks).unwrap(),
                    ..TiforthOptions::default()
                },
            )
            .unwrap();
            let mut ctx = EvalContext::new(runner.config.clone());
            let mut warnings = runner.config.new_eval_warnings();
            let mut scanned = vec![];
            let mut output = vec![];
            for _ in 0..3 {
                let mut chunk = Chunk::default();
                let (state, records, _) = block_on(runner.internal_handle_request(
                    false,
                    16,
                    &mut chunk,
                    &mut [],
                    &mut warnings,
                    &mut ctx,
                ))
                .unwrap();
                assert!(state.is_remain(), "{id}");
                scanned.push(runner.out_most_executor.peek_scanned_rows_sum());
                output.push(records);
            }
            runner.deadline = Deadline::from_now(Duration::ZERO);
            let mut chunk = Chunk::default();
            let error = block_on(runner.internal_handle_request(
                false,
                16,
                &mut chunk,
                &mut [],
                &mut warnings,
                &mut ctx,
            ))
            .unwrap_err();
            assert!(
                matches!(
                    *error.0,
                    tidb_query_common::error::ErrorInner::Evaluate(
                        tidb_query_common::error::EvaluateError::DeadlineExceeded
                    )
                ),
                "{id}"
            );
            assert_eq!(runner.out_most_executor.peek_scanned_rows_sum(), 48, "{id}");
            assert_eq!(scanned, [16, 32, 48], "{id}");
            let trace = watch.trace.lock().unwrap();
            let routed = trace.opens.len();
            drop(trace);
            assert_eq!(routed > 0, enabled, "{id}: route");
            let observed = (output, error.to_string());
            match &reference {
                None => reference = Some(observed),
                Some(native) => assert_eq!(&observed, native, "{id}"),
            }
            drop(runner);
            assert_eq!(quota.in_use(), 0, "{id}");
        }
    }
}

/// TiForth Projection imports only the physical columns its expressions
/// reference: the first page of a projection over two of four BIGINT
/// columns holds those two columns, half the bytes of one over all four.
#[test]
fn projection_imports_only_referenced_columns() {
    let fs: Vec<_> = (0..4)
        .map(|_| field(FieldTypeTp::LongLong, 20, 0))
        .collect();
    let rows: Vec<_> = (0..100)
        .map(|i| (0..4).map(|c| Datum::I64(i * 4 + c)).collect())
        .collect();
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let expected = [
        (vec![(1, 3)], vec!["col_1", "col_3"]),
        (
            vec![(0, 1), (2, 3)],
            vec!["col_0", "col_1", "col_2", "col_3"],
        ),
    ];
    let mut bytes = vec![];
    for (pairs, names) in expected {
        let id = format!("projection-referenced/{}", names.len());
        let exprs = pairs
            .iter()
            .map(|&(a, b)| call(LtInt, column(a, &fs), column(b, &fs)))
            .collect();
        let mut root = project(exprs);
        root.set_executor_id(id.clone());
        let request = dag(vec![scan(&fs), root], (0..pairs.len() as u32).collect());
        let watch = observe(&id);
        let (store, range) = fixture_storage(&request, &rows);
        let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
            request,
            vec![range],
            store,
            StubAccessor::none(),
            Deadline::from_now(Duration::from_secs(300)),
            1024,
            false,
            None,
            None,
            None,
            Arc::new(QuotaLimiter::default()),
            TiforthOptions {
                quota: Some(quota.clone().into()),
                task_count: crate::runner::harness_task_count(),
                ..TiforthOptions::default()
            },
        )
        .unwrap();
        let mut ctx = EvalContext::new(runner.config.clone());
        let mut warnings = runner.config.new_eval_warnings();
        let mut chunk = Chunk::default();
        let (state, records, _) = block_on(runner.internal_handle_request(
            false,
            32,
            &mut chunk,
            &mut [],
            &mut warnings,
            &mut ctx,
        ))
        .unwrap();
        assert!(state.is_remain(), "{id}");
        assert_eq!(records, 32, "{id}");
        let trace = watch.trace.lock().unwrap();
        assert_eq!(trace.opens, ["projection"], "{id}");
        let (schema, page_rows, page_bytes) = trace.projection_input.clone().expect("first page");
        let imported: Vec<_> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(imported, names, "{id}");
        assert_eq!(page_rows, 32, "{id}");
        // 32 BIGINT values per imported column, no validity bitmap.
        assert_eq!(page_bytes, names.len() * 32 * 8, "{id}");
        bytes.push(page_bytes);
        drop(trace);
        drop(runner);
        assert_eq!(quota.in_use(), 0, "{id}");
    }
    assert_eq!(bytes[1], 2 * bytes[0]);
}
