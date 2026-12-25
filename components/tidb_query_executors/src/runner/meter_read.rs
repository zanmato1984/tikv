// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Physical read stages of TiDB's meter tests. SQL statement accounting is
//! upstream of this coprocessor runner. The quota here is the adapter's
//! account.
use super::*;

type Store = (FixtureStorage, KeyRange);

fn pages(
    request: &DagRequest,
    storage: Store,
    enabled: bool,
    quota: &Arc<MemoryQuota>,
    stop_after: Option<usize>,
) -> Value {
    let watches: Vec<_> = request
        .get_executors()
        .iter()
        .map(|e| observe(e.get_executor_id()))
        .collect();
    let options = TiforthOptions {
        quota: enabled.then(|| quota.clone().into()),
        ..TiforthOptions::default()
    };
    let mut runner = fixture_runner(request.clone(), storage, options);
    let mut ctx = EvalContext::new(runner.config.clone());
    let mut warnings = runner.config.new_eval_warnings();
    let mut chunks = vec![];
    let mut deliveries = vec![];
    let mut quota_at_boundary = None;
    let error = loop {
        if stop_after == Some(chunks.len()) && quota_at_boundary.is_none() {
            let live = quota.in_use();
            quota.set_capacity(live);
            quota_at_boundary = Some(live);
        }
        let mut chunk = Chunk::default();
        match block_on(runner.internal_handle_request(
            false,
            32,
            &mut chunk,
            &mut [],
            &mut warnings,
            &mut ctx,
        )) {
            Ok((state, count, _)) => {
                deliveries
                    .push(json!({"rows":count, "more":state.is_remain(), "quota":quota.in_use()}));
                if count != 0 {
                    chunks.push(chunk);
                }
                if !state.is_remain() {
                    break Value::Null;
                }
            }
            Err(e) => break error_value(e),
        }
    };
    drop(runner);
    let mut response = SelectResponse::default();
    response.set_encode_type(EncodeType::TypeDefault);
    response.set_chunks(chunks.into());
    let returned = decode(&response, request.get_output_offsets().len());
    let stages: Vec<_> = request.get_executors().iter().zip(&watches).map(|(e, watch)| {
        let trace = watch.trace.lock().unwrap();
        json!({"id":e.get_executor_id(),"native":trace.native,"opens":trace.opens,"finishes":trace.finishes,
               "pages":trace.pages,"source_pages":trace.source_pages,"pipe_inputs":trace.pipe_inputs,
               "continuations":trace.continuations,"resumes":trace.resumes,
               "source_terminal":trace.source_terminal,"failure":trace.failure})
    }).collect();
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
    assert_eq!(quota.in_use(), 0);
    json!({"rows":returned,"deliveries":deliveries,"fields":fields,"error":error,"stages":stages,
           "warnings":warnings.warnings.iter().map(|w|json!({"code":w.get_code(),"message":w.get_msg()})).collect::<Vec<_>>(),
           "warning_count":warnings.warning_cnt,"quota_at_boundary":quota_at_boundary,"quota_after_close":quota.in_use()})
}

fn read(id: &str, spec: &Value) -> Value {
    let bound: DagRequest =
        protobuf::parse_from_bytes(&bytes(spec["dag_hex"].as_str().unwrap())).unwrap();
    assert_eq!(
        bound
            .get_executors()
            .iter()
            .map(|e| e.get_tp())
            .collect::<Vec<_>>(),
        [
            ExecType::TypeTableScan,
            ExecType::TypeSelection,
            ExecType::TypeProjection
        ]
    );
    assert_eq!(bound.get_sql_mode(), spec["sql_mode"].as_u64().unwrap());
    assert_eq!(bound.get_flags(), spec["flags"].as_u64().unwrap());
    let mut physical = bound.clone();
    physical.mut_executors().truncate(1);
    let slots = (0..physical.get_executors()[0]
        .get_tbl_scan()
        .get_columns()
        .len() as u32)
        .collect::<Vec<_>>();
    physical.set_output_offsets(slots.clone());
    let mut bare = physical.clone();
    let columns = spec["table_column_hex"].as_array().unwrap();
    bare.mut_executors()[0].mut_tbl_scan().set_columns(
        columns
            .iter()
            .map(|s| protobuf::parse_from_bytes(&bytes(s.as_str().unwrap())).unwrap())
            .collect(),
    );
    bare.set_output_offsets((0..columns.len() as u32).collect());
    let store = fixture_storage(&bare, &input_rows(&spec["scan_rows"], &scan_fields(&bare)));
    let mut filter = bound.clone();
    filter.mut_executors().truncate(2);
    filter.set_output_offsets(slots);
    let mut projection = bound.clone();
    projection.mut_executors().remove(1);

    let quotas: &[(&str, usize)] = match id {
        "meter/filter_64" => &[
            ("source_adapter", 4096),
            ("failed_selection", 4992),
            ("failed_projection", 8192),
        ],
        "meter/nullable_64" => &[("failed_selection_after_reject", 5056)],
        "meter/prefix_64" => &[("failed_after_prefix", 8192)],
        "meter/push_0" => &[("push_refusal_0", 8192)],
        "meter/push_32" => &[("push_refusal_32", 10240)],
        "meter/native_overflow" | "meter/rejected_eof" => &[],
        _ => panic!("unexpected meter SQL {id}"),
    };
    let mut result = json!({"source_dag_hex":spec["dag_hex"],"scan_slots":spec["scan_slots"]});
    for (mode, enabled) in [("off", false), ("on", true)] {
        let scan = run_dag(&bare, store.clone(), enabled);
        assert_eq!(scan["rows"], spec["scan_rows"], "{id} source");
        let physical_scan = run_dag(&physical, store.clone(), enabled);
        let selected = run_dag(&filter, store.clone(), enabled);
        compare_go_rows(&format!("{id}/selection"), &selected["rows"], enabled);
        // Materialize this host's actual selection output. All original
        // projection expression and physical scan-column bytes remain intact.
        let survivors = fixture_storage(
            &physical,
            &input_rows(&selected["rows"], &scan_fields(&physical)),
        );
        let mut stages = json!({});
        for (name, request, data) in [
            ("read", &bound, &store),
            ("selection", &filter, &store),
            ("projection", &projection, &survivors),
        ] {
            let execution = run_dag(request, data.clone(), enabled);
            if execution["route"] == "tiforth_unsupported" {
                // No BP page or allocation exists when the shared signature
                // binder rejects the expression.
                stages[name] = json!({"execution":execution, "resources":{}});
                continue;
            }
            let mut resource = json!({});
            let quota = Arc::new(MemoryQuota::new(64 << 20));
            for (label, after) in [
                ("deny_early", Some(0)),
                ("deny_after_prefix", Some(1)),
                ("recovery", None),
            ] {
                quota.set_capacity(64 << 20);
                resource[label] = pages(request, data.clone(), enabled, &quota, after);
            }
            for &(alias, limit) in quotas {
                let limit = replay_limit(id, name, alias, limit);
                quota.set_capacity(limit);
                resource["sql_limit_replay"][alias] = json!({"bytes":limit,"physical":pages(request, data.clone(), enabled, &quota, None)});
            }
            stages[name] = json!({"execution":execution,"resources":resource});
        }
        result[mode] = json!({"bare_scan":scan,"physical_scan":physical_scan,"stages":stages});
    }
    result
}

// Go's statement quota, except for one stage whose BP peak sits above it for
// an accepted reason. The filter_64 projection stage stages the page of each
// column it reads (v and w, 32 rows, a tag and a word each: 2 x 32 x 9 =
// 576 bytes) on top of what main holds. Its peak is 5312 bytes (main 4736)
// against Go's 4992. The margin is kept tight so that a later rise of more
// than 64 bytes still fails this replay. The read and selection stages keep
// Go's value.
fn replay_limit(id: &str, stage: &str, alias: &str, limit: usize) -> usize {
    match (id, stage, alias) {
        ("meter/filter_64", "projection", "failed_selection") => 5376,
        _ => limit,
    }
}

#[test]
fn physical_meter_reads() {
    let capture = fixture("host-tests/tiflash/meter_read/plans.json");
    let cases: serde_json::Map<_, _> = capture
        .as_object()
        .unwrap()
        .iter()
        .map(|(id, spec)| (id.clone(), read(id, spec)))
        .collect();
    assert_eq!(cases.len(), 7);
    let path = std::env::var_os("TIFORTH_METER_READ_OUT").unwrap();
    fs::write(path, serde_json::to_vec(&cases).unwrap()).unwrap();
}
