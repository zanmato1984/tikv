// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use super::*;

fn wire_bytes(hex: &str) -> Vec<u8> {
    assert_eq!(hex.len() % 2, 0);
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

fn default_storage(scan: &Executor) -> (FixtureStorage, KeyRange) {
    let table_id = scan.get_tbl_scan().get_table_id();
    let ids: Vec<_> = scan
        .get_tbl_scan()
        .get_columns()
        .iter()
        .map(|c| c.get_column_id())
        .collect();
    let mut context = EvalContext::default();
    // Each storage row omits a different column. The native decoder must use
    // the declared default in that slot and preserve the stored zero in its peer.
    let rows = [(ids[1], Datum::U64(0)), (ids[0], Datum::I64(0))]
        .into_iter()
        .enumerate()
        .map(|(row, (id, value))| {
            (
                table::encode_row_key(table_id, row as i64),
                table::encode_row(&mut context, vec![value], &[id]).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    let mut range = KeyRange::default();
    range.set_start(table::encode_row_key(table_id, i64::MIN));
    range.set_end(table::encode_row_key(table_id, i64::MAX));
    (FixtureStorage::from(rows), range)
}

fn scan_defaults(scan: &Executor, columns: &[FieldType]) -> Value {
    let mut runner = fixture_runner(
        dag(vec![scan.clone()], (0..columns.len() as u32).collect()),
        default_storage(scan),
        TiforthOptions::default(),
    );
    let (response, remaining) = block_on(runner.handle_request()).unwrap();
    assert!(remaining.is_none() && !response.has_error());
    assert_eq!(response.get_warning_count(), 0);
    json!(decode(&response, columns.len()))
}

#[derive(Clone, Copy, PartialEq)]
enum DenseStop {
    End,
    RefusalAfter(usize),
    CallerClose,
}

fn dense_pages(case: &Case, quota: &Arc<MemoryQuota>, enabled: bool, stop: DenseStop) -> Value {
    let mut request = case.dag.clone();
    let scope = "projection-dense-resource-control";
    request
        .mut_executors()
        .last_mut()
        .unwrap()
        .set_executor_id(scope.into());
    let watch = observe(scope);
    let mut runner = case.runner(
        request,
        TiforthOptions {
            quota: enabled.then(|| quota.clone().into()),
            ..TiforthOptions::default()
        },
    );
    let mut ctx = EvalContext::new(runner.config.clone());
    let mut warnings = runner.config.new_eval_warnings();
    let (mut pages, mut page_rows) = (vec![], vec![]);
    let error = loop {
        if stop == DenseStop::RefusalAfter(pages.len()) {
            // Drop the available quota immediately before the next unary batch.
            // The real adapter then receives the host allocator's refusal.
            quota.set_capacity(quota.in_use());
        }
        let mut page = Chunk::default();
        match block_on(runner.internal_handle_request(
            false,
            32,
            &mut page,
            &mut [],
            &mut warnings,
            &mut ctx,
        )) {
            Ok((state, rows, _)) => {
                if rows != 0 {
                    pages.push(page);
                    page_rows.push(rows);
                    if stop == DenseStop::CallerClose {
                        assert!(state.is_remain());
                        break None;
                    }
                }
                if !state.is_remain() {
                    break None;
                }
            }
            Err(err) => match *err.0 {
                tidb_query_common::error::ErrorInner::Evaluate(cause) => {
                    break Some(json!({"code":cause.code(), "message":cause.to_string()}));
                }
                other => panic!("unexpected dense projection error: {other}"),
            },
        }
    };
    drop(runner);
    assert_eq!(quota.in_use(), 0);
    let trace = watch.trace.lock().unwrap();
    if enabled {
        assert_eq!(trace.opens, ["projection"]);
    } else {
        assert!(trace.opens.is_empty());
    }
    assert_eq!(trace.native, usize::from(!enabled));
    assert_eq!(warnings.warning_cnt, 0);
    let mut response = SelectResponse::default();
    response.set_encode_type(EncodeType::TypeDefault);
    response.set_chunks(pages.into());
    // Decode the caller's owned encoded chunks after the executor is gone.
    let rows = decode(&response, trace.encoded_schema.len());
    let fields: Vec<_> = trace.encoded_schema.iter().map(describe).collect();
    json!({"rows":rows, "fields":fields, "page_rows":page_rows, "error":error,
           "warnings":warnings.warning_cnt, "after_close":quota.in_use(),
           "route":if trace.native == 1 { "native" } else { "tiforth" }, "finished":trace.finishes})
}

fn dense_resources(case: &Case, full: &Value) -> Value {
    const BUDGET: usize = 64 << 20;
    let quota = Arc::new(MemoryQuota::new(BUDGET));
    let test = |deny_after: Option<usize>| {
        quota.set_capacity(BUDGET);
        let result = dense_pages(
            case,
            &quota,
            true,
            deny_after.map_or(DenseStop::End, DenseStop::RefusalAfter),
        );
        assert_eq!(result["fields"], full["fields"]);
        let want = full["rows"].as_array().unwrap();
        if let Some(pages) = deny_after {
            assert_eq!(result["rows"], json!(&want[..pages * 32]));
            // The first allocation of the next batch is refused: the scan's
            // staging or decode of a claimed column (tiforth_scan), or the
            // projection's input copy when it claims none.
            assert_eq!(result["error"]["code"], 8001);
            assert_eq!(
                result["error"]["message"],
                crate::tiforth_memory::QUOTA_MESSAGE
            );
        } else {
            assert_eq!(result["rows"], full["rows"]);
        }
        result
    };
    json!({"deny_early":test(Some(0)), "deny_after_prefix":test(Some(1)), "recovery":test(None)})
}

fn execute(spec: &Value) -> Value {
    let wire = spec["dag"].as_str().unwrap();
    let request: DagRequest = protobuf::parse_from_bytes(&wire_bytes(wire)).unwrap();
    assert!(request.has_root_executor() && request.get_executors().is_empty());
    let mut projection = request.get_root_executor().clone();
    assert_eq!(projection.get_tp(), ExecType::TypeProjection);
    let mut scan = projection.mut_projection().take_child();
    assert_eq!(scan.get_tp(), ExecType::TypeTableScan);
    projection.mut_projection().clear_child();

    let source_fields = fields(spec);
    assert_eq!(source_fields.len(), scan.get_tbl_scan().get_columns().len());
    for (column, ty) in scan.get_tbl_scan().get_columns().iter().zip(&source_fields) {
        assert_eq!(column.get_tp(), ty.get_tp());
        assert_eq!(column.get_column_len(), ty.get_flen());
        assert_eq!(column.get_flag(), ty.get_flag() as i32);
    }
    let default_rows = spec["defaults"].as_array().map(|defaults| {
        let mut context = EvalContext::default();
        let values = [
            Datum::I64(defaults[0].as_i64().unwrap()),
            Datum::U64(defaults[1].as_u64().unwrap()),
        ];
        for (column, value) in scan.mut_tbl_scan().mut_columns().iter_mut().zip(values) {
            column.set_default_val(datum::encode_value(&mut context, &[value]).unwrap());
        }
        let rows = scan_defaults(&scan, &source_fields);
        assert_eq!(rows, go_case(spec["id"].as_str().unwrap())["default_rows"]);
        rows
    });

    // The original request uses a tree. TiKV's unary runner consumes an
    // executor list with the same scan, expressions and output offsets.
    let request = dag(
        vec![scan, projection],
        request.get_output_offsets().to_vec(),
    );
    let case = Case {
        id: spec["id"].as_str().unwrap().into(),
        dag: request,
        input: input_rows(&spec["rows"], &source_fields),
        selected: true,
        detail: trace_detail,
    };
    let mut report = case.pair();
    report["source_dag_hex"] = json!(wire);
    if case.id == "projection_control/dense" {
        report["resource_controls"] = dense_resources(&case, &report["on"]);
        let quota = Arc::new(MemoryQuota::new(64 << 20));
        for (mode, enabled) in [("off", false), ("on", true)] {
            report[mode]["caller_close"] =
                dense_pages(&case, &quota, enabled, DenseStop::CallerClose);
        }
    }
    if let Some(rows) = default_rows {
        report["default_rows"] = rows;
        // Submit rows with actually missing values through the original projection too.
        // A bare scan alone cannot prove that mixed comparison used the restored
        // defaults.
        let request = &case.dag;
        let storage = default_storage(&request.get_executors()[0]);
        for (mode, enabled) in [("off", false), ("on", true)] {
            let mut request = request.clone();
            let id = format!("default-mixed-{mode}");
            request.mut_executors()[1].set_executor_id(id.clone());
            let watch = observe(&id);
            let quota = Arc::new(MemoryQuota::new(64 << 20));
            let mut runner = fixture_runner(
                request,
                storage.clone(),
                TiforthOptions {
                    quota: enabled.then(|| quota.clone().into()),
                    ..Default::default()
                },
            );
            let (response, range) = block_on(runner.handle_request()).unwrap();
            assert!(!response.has_error() && range.is_none());
            assert_eq!(response.get_warning_count(), 0);
            let projected = decode(&response, 2);
            assert_eq!(json!(projected), json!([[1, 0], [1, u64::MAX]]));
            drop(runner);
            assert_eq!(quota.in_use(), 0);
            let trace = watch.trace.lock().unwrap();
            assert_eq!(
                (trace.native, trace.opens.len()),
                (usize::from(!enabled), usize::from(enabled))
            );
            report[mode]["default_projection"] = json!({"rows":projected, "fields":trace.encoded_schema.iter().map(describe).collect::<Vec<_>>(),
                "warnings":response.get_warning_count(),"native":trace.native,"opens":trace.opens,"pages":trace.pages,"finishes":trace.finishes});
        }
    }
    report
}

pub(super) fn run() -> Vec<Value> {
    let input = std::env::var_os("TIFORTH_PROJECTION_CONTROLS").unwrap();
    let specs: Vec<Value> =
        serde_json::from_slice(&fs::read(PathBuf::from(input)).unwrap()).unwrap();
    specs.iter().map(execute).collect()
}
