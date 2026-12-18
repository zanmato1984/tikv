// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Observe incremental returns at the native coprocessor encoder. A unary
//! request that fails does not include previously produced chunks.
use super::*;

pub(super) fn pull(
    child: &DagRequest,
    store: FixtureStorage,
    ranges: Vec<KeyRange>,
    enabled: bool,
    demand: &Value,
) -> Value {
    let mut request = child.clone();
    let required: Vec<usize> = demand["required_rows"]
        .as_array()
        .expect("original Go Next request sizes")
        .iter()
        .map(|n| usize::try_from(n.as_u64().unwrap()).unwrap())
        .collect();
    assert!(!required.is_empty() && required.iter().all(|&n| n > 0));
    let mut budget = None;
    if let Some(limit) = demand["limit"].as_object() {
        // The SQL parent skips an offset after it has read offset + count
        // values. TiKV's native Limit passes precisely that many values.
        let offset = limit["offset"].as_u64().unwrap();
        let count = limit["count"].as_u64().unwrap();
        let mut parent = Executor::default();
        parent.set_tp(ExecType::TypeLimit);
        parent.set_executor_id("storage-parent-prefix".to_owned());
        budget = offset.checked_add(count);
        parent.mut_limit().set_limit(budget.unwrap());
        request.mut_executors().push(parent);
    }
    let width = request.get_output_offsets().len();
    let watches: Vec<_> = request
        .get_executors()
        .iter()
        .map(|exec| observe(exec.get_executor_id()))
        .collect();
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let options = TiforthOptions {
        projection: enabled.then(|| quota.clone()),
        selection: enabled.then(|| quota.clone()),
        count: enabled.then(|| quota.clone()),
        task_count: crate::runner::harness_task_count(),
    };
    let mut runner = try_fixture_ranges(request.clone(), store, ranges, options).unwrap();
    let mut ctx = EvalContext::new(runner.config.clone());
    let mut warnings = runner.config.new_eval_warnings();
    let mut chunks = Vec::new();
    let mut batches = Vec::new();
    let mut error = Value::Null;
    let mut finished = false;
    // A storage filter can return an empty, nonterminal physical batch. The
    // parent still has an outstanding Next request until there are values, EOF
    // or a failure. Every native pull is retained in the trace.
    'next: for (request_index, requested) in required.iter().enumerate() {
        loop {
            let mut chunk = Chunk::default();
            match block_on(runner.internal_handle_request(
                false,
                *requested,
                &mut chunk,
                &mut [],
                &mut warnings,
                &mut ctx,
            )) {
                Ok((state, n, _)) => {
                    // Some stock blocking operators may emit all of their groups
                    // in one pull. Preserve the actual batching on both arms.
                    batches.push(
                        json!({"request_index":request_index,"requested":requested,"returned":n,"drained":!state.is_remain()}),
                    );
                    if n > 0 {
                        chunks.push(chunk);
                    }
                    if !state.is_remain() {
                        finished = true;
                        break 'next;
                    }
                    if n > 0 {
                        break;
                    }
                }
                Err(e) => {
                    error = error_value(e);
                    batches.push(
                        json!({"request_index":request_index,"requested":requested,"error":error}),
                    );
                    break 'next;
                }
            }
        }
    }
    drop(runner);
    let mut response = SelectResponse::default();
    response.set_encode_type(EncodeType::TypeDefault);
    response.set_chunks(chunks.into());
    let rows = decode(&response, width);
    let row_datum_hex = returned_datums(&response, width);
    let mut conditions = Vec::new();
    let stages: Vec<_> = request.get_executors().iter().zip(&watches).map(|(exec, watch)| {
        let t = watch.trace.lock().unwrap();
        for (sequence, level, code, state, message, args) in &t.sql_conditions {
            conditions.push((*sequence,json!({"stage":exec.get_executor_id(),"level":level,"code":code,"sqlstate":state,
                "message":message,"args_hex":args.iter().map(|a|json_datum(&Datum::Bytes(a.clone()))).collect::<Vec<_>>() })));
        }
        json!({"id":exec.get_executor_id(), "type":format!("{:?}",exec.get_tp()),"native":t.native,"opens":t.opens,
               "pages":t.pages,"finishes":t.finishes,"source_pages":t.source_pages,"count_key_rows":t.count_key_rows})
    }).collect();
    conditions.sort_unstable_by_key(|(sequence, _)| *sequence);
    let conditions: Vec<_> = conditions
        .into_iter()
        .map(|(_, condition)| condition)
        .collect();
    if let Some(fatal) = conditions.iter().find(|c| c["level"] == "Error") {
        assert_eq!(error["code"], fatal["code"]);
        assert_eq!(error["message"], fatal["message"]);
        error["sqlstate"] = fatal["sqlstate"].clone();
    }
    let mut pages = Vec::new();
    let mut seen = 0;
    for batch in &mut batches {
        if let Some(n) = batch["returned"].as_u64() {
            let n = n as usize;
            if n > 0 {
                batch["first_row"] = rows[seen].clone();
                batch["last_row"] = rows[seen + n - 1].clone();
                pages.push(n);
            }
            batch["row_offset"] = json!(seen);
            seen += n;
        } else {
            batch["error"] = error.clone();
        }
    }
    assert_eq!(seen, rows.len());
    let (warnings_on_wire, sql_messages): (Vec<_>, Vec<_>) = warnings.warnings.iter().map(warning_value).unzip();
    let delivered = delivered_conditions(&warnings_on_wire, &conditions, &sql_messages);
    let fields: Vec<_> = watches
        .last()
        .unwrap()
        .trace
        .lock()
        .unwrap()
        .encoded_schema
        .iter()
        .map(expression_field)
        .collect();
    let stop = if !error.is_null() {
        "error"
    } else if budget == Some(rows.len() as u64) {
        "parent_limit"
    } else if finished {
        "child_eof"
    } else {
        "parent_closed"
    };
    assert_eq!(quota.in_use(), 0);
    json!({"dag_hex":wire(&request),"demand":demand,"batches":batches,"pages":pages,"rows":rows,"row_datum_hex":row_datum_hex,
           "error":error,"parent_drained":finished,"stop":stop,"eof":stop=="child_eof","fields":fields,"stages":stages,"kernel_conditions":conditions,"conditions":delivered,
           "warning_count":warnings.warning_cnt,"warnings":warnings_on_wire,
           "quota_after_close":quota.in_use()})
}
