// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The SQL host blacklists LT/GT. Exercise its storage read, then a separate
//! portable relational request over the same real row keys.
use super::*;

fn wire(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn columns() -> Vec<FieldType> {
    let signed = field(FieldTypeTp::LongLong, 20, 0);
    let required = field(FieldTypeTp::LongLong, 20, FieldTypeFlag::NOT_NULL.bits());
    vec![required.clone(), signed.clone(), signed, required]
}

fn request(shape: &str, read: bool, width: usize, comparison: &Value) -> DagRequest {
    let mut fs = columns();
    fs.truncate(width);
    let mut table = scan(&fs);
    let scan = table.mut_tbl_scan();
    scan.set_desc(shape == "ordered");
    for (col, id) in scan.mut_columns().iter_mut().zip([-1, 1, 2, 3]) {
        col.set_column_id(id);
        col.set_pk_handle(id == -1);
    }
    let mut nodes = vec![table];
    let mut offsets = (0..width as u32).collect();
    let col = |slot| column(slot, &fs);
    if !read && !shape.starts_with("source_") {
        if shape != "projection" {
            let value = col(if shape == "handles" { 3 } else { 1 });
            let right = if shape == "fault_predicate" {
                col(2)
            } else {
                literal(0)
            };
            nodes.push(selection(vec![call(LtInt, value, right)]));
        }
        if shape != "predicate" {
            let mut p = match shape {
                "handles" => vec![col(0), call(LtInt, col(3), col(0))],
                "reordered" => vec![col(1), call(LtInt, col(2), col(1)), col(2), col(2)],
                "wrong_projection" | "unsupported" => vec![col(2), call(GtInt, col(1), col(2))],
                _ => vec![col(2), call(LtInt, col(1), col(2))],
            };
            for expression in &mut p {
                if expression.get_tp() == ExprType::ScalarFunc {
                    let header = expression.mut_field_type();
                    header.set_tp(comparison["type"].as_i64().unwrap() as i32);
                    header.set_flag(comparison["flags"].as_u64().unwrap() as u32);
                    header.set_flen(comparison["width"].as_i64().unwrap() as i32);
                    header.set_decimal(comparison["decimal"].as_i64().unwrap() as i32);
                }
            }
            offsets = (0..p.len() as u32).collect();
            nodes.push(project(p));
        }
        if matches!(
            shape,
            "limit" | "wrong_projection" | "reordered" | "offset" | "recovery_limit2"
        ) {
            let mut limit = Executor::default();
            limit.set_tp(ExecType::TypeLimit);
            limit.mut_limit().set_limit(match shape {
                "offset" => 13,
                "recovery_limit2" => 2,
                _ => 10,
            });
            nodes.push(limit);
        }
    }
    for (i, node) in nodes.iter_mut().enumerate() {
        node.set_executor_id(format!("bounded-{shape}-{i}"));
    }
    dag(nodes, offsets)
}

fn storage(table_id: i64, source: &Value) -> FixtureStorage {
    let mut ctx = EvalContext::default();
    let entries: Vec<_> = source
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let values = row.as_array().unwrap();
            let handle = values[0].as_i64().unwrap();
            let payload = values[1..]
                .iter()
                .map(|v| {
                    if v.is_null() {
                        Datum::Null
                    } else {
                        Datum::I64(v.as_i64().unwrap())
                    }
                })
                .collect();
            // Only declared columns enter the stored row value. Slot zero
            // must be decoded from the TiKV record key.
            (
                table::encode_row_key(table_id, handle),
                table::encode_row(&mut ctx, payload, &[1, 2, 3][..values.len() - 1]).unwrap(),
            )
        })
        .collect();
    FixtureStorage::from(entries)
}

fn execute(
    source: &Value,
    comparison: &Value,
    shape: &str,
    pairs: bool,
    read: bool,
    enabled: bool,
) -> Value {
    let request = request(shape, read, source[0].as_array().unwrap().len(), comparison);
    let encoded = wire(&request.write_to_bytes().unwrap());
    let table_id = request.get_executors()[0].get_tbl_scan().get_table_id();
    let (lo, hi) = match shape {
        "restricted" => (200, 306),
        "source_left" => (1, 256),
        "source_right" => (256, 449),
        _ => (1, 449),
    };
    let bounds = if pairs && lo < 256 && 256 < hi {
        vec![(lo, 256), (256, hi)]
    } else {
        vec![(lo, hi)]
    };
    let ranges: Vec<_> = bounds
        .iter()
        .map(|&(start, end)| {
            let mut r = KeyRange::default();
            r.set_start(table::encode_row_key(table_id, start));
            r.set_end(table::encode_row_key(table_id, end));
            r
        })
        .collect();
    let range_keys: Vec<_> = ranges
        .iter()
        .map(|r| [wire(r.get_start()), wire(r.get_end())])
        .collect();
    let watches: Vec<_> = request
        .get_executors()
        .iter()
        .map(|e| (format!("{:?}", e.get_tp()), observe(e.get_executor_id())))
        .collect();
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let options = TiforthOptions {
        count: enabled.then(|| quota.clone()),
        selection: enabled.then(|| quota.clone()),
        projection: enabled.then(|| quota.clone()),
        task_count: crate::runner::harness_task_count(),
    };
    let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
        request,
        ranges,
        storage(table_id, source),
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
    let (response, resume) = block_on(runner.handle_request()).unwrap();
    drop(runner);
    assert!(resume.is_none() && !response.has_error());
    assert_eq!(response.get_warning_count(), 0);
    assert!(response.get_warnings().is_empty());
    assert_eq!(quota.in_use(), 0);
    let warnings: Vec<_> = response
        .get_warnings()
        .iter()
        .map(|warning| json!({"code":warning.get_code(), "message":warning.get_msg()}))
        .collect();
    let summaries = response.get_execution_summaries();
    assert_eq!(summaries.len(), watches.len());
    let mut stages = Vec::new();
    let mut fields = Vec::new();
    let mut fragments = 0;
    for (summary, (kind, watch)) in summaries.iter().zip(&watches) {
        let event = watch.trace.lock().unwrap();
        fragments += event.opens.len();
        stages.push(json!({"kind":kind,"rows":summary.get_num_produced_rows(),
            "iterations":summary.get_num_iterations(),"native_calls":event.native,"opens":event.opens}));
        fields = event.encoded_schema.iter().map(describe).collect();
    }
    assert!(!fields.is_empty());
    let rows = decode(&response, fields.len());
    assert_eq!(
        summaries.last().unwrap().get_num_produced_rows(),
        rows.len() as u64
    );
    if read || !enabled {
        assert_eq!(fragments, 0);
    }
    json!({"request_hex":encoded,"ranges":bounds,"range_keys":range_keys,"scanned_per_range":response.get_output_counts(),"enabled":enabled,"stages":stages,
        "fields":fields,"rows":rows,"warnings":warnings,"warning_count":response.get_warning_count(),
        "route":if fragments == 0 {"native"} else {"tiforth"}, "quota_after":quota.in_use()})
}

#[test]
fn original_sparse_table() {
    let data: Value = serde_json::from_slice(
        &fs::read(std::env::var("TIFORTH_BOUNDED_READ_INPUT").unwrap()).unwrap(),
    )
    .unwrap();
    let mut cases = Vec::new();
    for (name, spec) in data["probes"].as_object().unwrap() {
        let shape = spec["shape"].as_str().unwrap();
        let pairs = spec["ranges"] == 2;
        let source = if spec["table"] == "legacy" {
            &data["legacy_rows"]
        } else {
            &data["rows"]
        };
        let mut case = json!({"id":name});
        for (mode, enabled) in [("off", false), ("on", true)] {
            let read = execute(
                source,
                &data["comparison_field"],
                shape,
                pairs,
                true,
                enabled,
            );
            let portable = execute(
                source,
                &data["comparison_field"],
                shape,
                pairs,
                false,
                enabled,
            );
            case[mode] = json!({"read":read,"portable":portable});
        }
        cases.push(case);
    }
    let report = json!({"host":"tikv","profile":"resolved-bounded-profiles-v2","sql_cases":data["sql_cases"],"sql_tails":data["sql_tails"],"probes":cases});
    fs::write(
        std::env::var("TIFORTH_BOUNDED_READ_REPORT").unwrap(),
        serde_json::to_vec(&report).unwrap(),
    )
    .unwrap();
}
