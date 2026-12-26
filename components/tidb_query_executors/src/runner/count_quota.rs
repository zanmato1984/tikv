// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Original COUNT keys through the unary DAG runner and its native encoder.
use super::*;

fn execute(case: &Case, quota: &Arc<MemoryQuota>, selected: bool, spec: &Value) -> Value {
    assert_eq!(quota.in_use(), 0);
    let mut request = case.dag.clone();
    request
        .mut_executors()
        .last_mut()
        .unwrap()
        .set_executor_id(case.id.clone());
    let route = observe(&case.id);
    let memory = observe_first_page(quota);
    let options = TiforthOptions {
        quota: selected.then(|| quota.clone().into()),
        ..TiforthOptions::default()
    };
    let refusal = |error: tidb_query_common::error::Error| match *error.0 {
        tidb_query_common::error::ErrorInner::Evaluate(e) => {
            json!({"code":e.code(),"message":e.to_string()})
        }
        other => panic!("unexpected COUNT error: {other}"),
    };
    let mut chunks = Vec::new();
    let mut page_rows = Vec::new();
    let mut warning_count = 0;
    let batch_rows = spec["chunk_rows"].as_u64().unwrap() as usize;
    // The aggregate allocates its state when it binds, so the smallest quotas
    // refuse the request before its first page.
    let storage = fixture_storage(&case.dag, &case.input);
    let (opened, error) = match try_fixture_runner(request, storage, options) {
        Err(error) => (false, Some(refusal(error))),
        Ok(mut runner) => {
            let mut ctx = EvalContext::new(runner.config.clone());
            let mut warnings = runner.config.new_eval_warnings();
            let error = loop {
                let mut batch = Chunk::default();
                match block_on(runner.internal_handle_request(
                    false,
                    batch_rows,
                    &mut batch,
                    &mut [],
                    &mut warnings,
                    &mut ctx,
                )) {
                    Ok((state, rows, _)) => {
                        if rows != 0 {
                            chunks.push(batch);
                            page_rows.push(rows);
                        }
                        if !state.is_remain() {
                            break None;
                        }
                    }
                    Err(error) => {
                        assert!(batch.get_rows_data().is_empty());
                        break Some(refusal(error));
                    }
                }
            };
            warning_count = warnings.warning_cnt;
            (true, error)
        }
    };
    let trace = route.trace.lock().unwrap();
    assert_eq!(trace.native, usize::from(!selected));
    if opened {
        assert_eq!(trace.opens.len(), usize::from(selected));
    }
    let fields: Vec<_> = trace.encoded_schema.iter().map(describe).collect();
    let after_close = quota.in_use();
    let mut response = SelectResponse::default();
    response.set_encode_type(EncodeType::TypeDefault);
    response.set_chunks(chunks.into());
    let rows = if opened {
        decode(&response, fields.len())
    } else {
        Vec::new()
    };
    assert_eq!(rows.len(), page_rows.iter().sum::<usize>());
    let retained = spec["retained_page"].as_u64().and_then(|ordinal| {
        let index = ordinal as usize - 1;
        let count = *page_rows.get(index)?;
        let start: usize = page_rows[..index].iter().sum();
        Some(&rows[start..start + count])
    });
    let view = memory.take().map(|held| {
        let value = held.value(0);
        assert_eq!(Some(value), rows[0][1].as_i64());
        value
    });
    let released = quota.in_use();
    assert_eq!(released, 0);
    let denial = memory.denial().map(|event| {
        assert!(event.in_use + event.layout.charge() > quota.capacity());
        json!({"site":[event.site.version(), event.site.site()],"bytes":event.layout.charge(),
               "in_use":event.in_use,"attempts":event.attempts})
    });
    let rows_match_go = if error.is_some() {
        assert!(selected && denial.is_some());
        None
    } else {
        assert!(denial.is_none());
        Some(compare_go_rows(
            spec["id"].as_str().unwrap(),
            &json!(rows),
            selected,
        ))
    };
    if selected && error.is_none() {
        assert_eq!(json!(warning_count), spec["go"]["warning_count"]);
    }
    json!({"quota":quota.capacity(),"route":if selected {"tiforth"} else {"native"},
           "fields":fields,"rows":rows,"page_rows":page_rows,"retained_after_close":retained,
           "retained_adapter_count":view,"tracker_after_close":after_close,
           "tracker_after_release":released,"error":error,"refusal":denial,
           "warnings":warning_count,"rows_match_go":rows_match_go})
}

#[test]
fn original_count_quotas() {
    let input = std::env::var_os("TIFORTH_COUNT_QUOTA_INPUT").unwrap();
    let fixtures: Vec<Value> = serde_json::from_slice(&fs::read(input).unwrap()).unwrap();
    let mut observations = Vec::new();
    for input in fixtures {
        let id = input["id"].as_str().unwrap();
        let original = count_star(id, &input, false);
        let delegated = count_case(id, &input, false);
        let expected_keys: Vec<_> = input["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| json!([k]))
            .collect();
        let scan_rows = original.scan_rows();
        assert_eq!(scan_rows, json!(expected_keys));
        assert_eq!(delegated.scan_rows(), scan_rows);
        let capped = Arc::new(MemoryQuota::new(
            input["recovery_bytes"].as_u64().unwrap() as usize
        ));
        let native = execute(&original, &capped, false, &input);
        assert!(native["error"].is_null());
        let probes: Vec<_> = input["limits"].as_array().unwrap().iter().map(|limit| {
            capped.set_capacity(limit["bytes"].as_u64().unwrap() as usize);
            json!({"input_control":limit["name"], "result":execute(&delegated, &capped, true, &input)})
        }).collect();
        capped.set_capacity(input["recovery_bytes"].as_u64().unwrap() as usize);
        let recovery = execute(&delegated, &capped, true, &input);
        assert!(recovery["error"].is_null());
        assert_eq!(native["fields"], recovery["fields"]);
        observations.push(json!({"id":id,"scan_rows":scan_rows,"native_count_star":native,
                                  "delegated_count_not_null_key":{"probes":probes,"recovery":recovery}}));
    }
    let result = json!({"host":"tikv","cases":observations});
    fs::write(
        std::env::var_os("TIFORTH_COUNT_QUOTA_OUTPUT").unwrap(),
        result.to_string(),
    )
    .unwrap();
}
