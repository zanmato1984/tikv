// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.
//! The SQL TableReader and a separate replay of all bound relational expressions.
use super::*;

fn from_hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}
fn wire(request: &DagRequest) -> String {
    request
        .write_to_bytes()
        .unwrap()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn execute(
    mut request: DagRequest,
    layout: &DagRequest,
    input: &[Vec<Datum>],
    enabled: bool,
) -> Value {
    request.mut_executors()[0]
        .mut_tbl_scan()
        .set_table_id(layout.get_executors()[0].get_tbl_scan().get_table_id());
    let original = wire(&request);
    request.set_encode_type(EncodeType::TypeDefault);
    request.set_collect_execution_summaries(true);
    let watches: Vec<_> = request
        .get_executors()
        .iter()
        .map(|e| (format!("{:?}", e.get_tp()), observe(e.get_executor_id())))
        .collect();
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let options = TiforthOptions {
        count: None,
        selection: enabled.then(|| quota.clone()),
        projection: enabled.then(|| quota.clone()),
        task_count: crate::runner::harness_task_count(),
    };
    let mut runner = fixture_runner(request, fixture_storage(layout, input), options);
    let (response, resume) = block_on(runner.handle_request()).unwrap();
    drop(runner);
    assert!(resume.is_none() && !response.has_error());
    assert_eq!(quota.in_use(), 0);
    let mut stages = vec![];
    let mut fields = vec![];
    let mut fragments = 0;
    assert_eq!(watches.len(), response.get_execution_summaries().len());
    for ((kind, watch), summary) in watches.iter().zip(response.get_execution_summaries()) {
        let t = watch.trace.lock().unwrap();
        fragments += t.opens.len();
        fields = t.encoded_schema.iter().map(describe).collect();
        stages.push(json!({"kind":kind,"iterations":summary.get_num_iterations(),"rows":summary.get_num_produced_rows(),
            "native":t.native,"opens":t.opens,"finishes":t.finishes,"pipe_inputs":t.pipe_inputs,"pages":t.pages}));
    }
    assert!(!fields.is_empty());
    let rows = decode(&response, fields.len());
    let warnings: Vec<_> = response
        .get_warnings()
        .iter()
        .map(|w| json!({"code":w.get_code(),"message":w.get_msg()}))
        .collect();
    assert_eq!(
        response
            .get_execution_summaries()
            .first()
            .unwrap()
            .get_num_produced_rows(),
        input.len() as u64
    );
    assert_eq!(
        response
            .get_execution_summaries()
            .last()
            .unwrap()
            .get_num_produced_rows(),
        rows.len() as u64
    );
    assert!(enabled || fragments == 0);
    json!({"dag_hex":original,"fields":fields,"rows":rows,"warnings":warnings,"warning_count":response.get_warning_count(),
        "error":null,"stages":stages,"route": if fragments>0 {"tiforth"} else {"native"},"quota_after":quota.in_use()})
}

#[test]
fn original_queries() {
    let input: Value =
        serde_json::from_slice(&fs::read(std::env::var("TIFORTH_LEGACY_INPUT").unwrap()).unwrap())
            .unwrap();
    let mut cases = json!({});
    for q in input["queries"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|q| q["prepared"] != true)
    {
        let id = q["id"].as_str().unwrap();
        let table = &input["tables"][q["table"].as_str().unwrap()];
        let fs = fields(table);
        let rows = input_rows(&table["rows"], &fs);
        let plan = &input["plans"][id];
        let mut layout: DagRequest =
            protobuf::parse_from_bytes(&from_hex(plan["read_dag"].as_str().unwrap())).unwrap();
        layout.mut_executors().truncate(1);
        let scan = layout.mut_executors()[0].mut_tbl_scan();
        scan.set_table_id(41);
        scan.mut_columns().sort_by_key(|c| c.get_column_id());
        assert_eq!(
            scan.get_columns()
                .iter()
                .map(|c| c.get_column_id())
                .collect::<Vec<_>>(),
            [1, 2]
        );
        layout.set_output_offsets(vec![0, 1]);
        for (mode, enabled) in [("off", false), ("on", true)] {
            let mut arm = json!({});
            arm["table"] = execute(layout.clone(), &layout, &rows, enabled);
            for (label, key) in [("read", "read_dag"), ("portable", "portable_dag")] {
                let request =
                    protobuf::parse_from_bytes(&from_hex(plan[key].as_str().unwrap())).unwrap();
                arm[label] = execute(request, &layout, &rows, enabled);
            }
            cases[id][mode] = arm;
        }
    }
    fs::write(
        std::env::var("TIFORTH_LEGACY_RESULT").unwrap(),
        serde_json::to_vec(&cases).unwrap(),
    )
    .unwrap();
}
