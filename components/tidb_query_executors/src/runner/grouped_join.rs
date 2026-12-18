// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use protobuf::Message;
use tipb::{JoinExecType, JoinType};

use super::*;

fn grouped_child(side: &str, original: &Value) -> Case {
    let mut case = count_star(&format!("joined_{side}_group"), original, false);
    let stages = case.dag.mut_executors();
    stages[0].set_executor_id(format!("{side}_scan"));
    stages[1].set_executor_id(format!("{side}_group"));
    case
}

fn join_request(left: &Case, right: &Case) -> DagRequest {
    // TiKV requests use the leaf-to-root executor list. The left aggregate's
    // explicit parent index skips the second scan/group branch to reach JOIN.
    let mut stages = left.dag.get_executors().to_vec();
    stages[1].set_parent_idx(4);
    stages.extend_from_slice(right.dag.get_executors());
    let left_group = stages[1].get_aggregation();
    let key = left_group.get_group_by()[0].get_field_type().clone();
    let count = left_group.get_agg_func()[0].get_field_type().clone();
    let group_key = column(1, &[count, key.clone()]);
    let mut root = Executor::default();
    root.set_tp(ExecType::TypeJoin);
    root.set_executor_id("inner_join".into());
    let join = root.mut_join();
    join.set_join_type(JoinType::TypeInnerJoin);
    join.set_join_exec_type(JoinExecType::TypeHashJoin);
    join.set_inner_idx(1);
    join.mut_left_join_keys().push(group_key.clone());
    join.mut_right_join_keys().push(group_key);
    join.mut_probe_types().push(key.clone());
    join.mut_build_types().push(key);
    stages.push(root);
    // Each group yields [count, key] before the request's projections.
    dag(stages, vec![1, 0, 2])
}

fn rejected_join(case: &Case, request: &DagRequest, enabled: bool) -> Value {
    let unsupported = BatchExecutorsRunner::check_supported(request.get_executors())
        .expect_err("the ordinary coprocessor cannot execute a hash join")
        .to_string();
    assert!(
        unsupported.contains("Join executor not implemented"),
        "{unsupported}"
    );
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let options = TiforthOptions {
        count: enabled.then(|| quota.clone()),
        selection: enabled.then(|| quota.clone()),
        projection: enabled.then(|| quota.clone()),
        task_count: crate::runner::harness_task_count(),
    };
    let active = options.count.is_some();
    let root_watch = observe("inner_join");
    let result = try_fixture_runner(
        request.clone(),
        fixture_storage(request, &case.input),
        options,
    );
    let Err(error) = result else {
        panic!("ordinary TiKV accepted the two-input join");
    };
    let message = error.to_string();
    assert!(
        message.contains("Unexpected non-first executor TypeJoin"),
        "{message}"
    );
    assert_eq!(quota.in_use(), 0);
    let root = root_watch.trace.lock().unwrap();
    assert!(root.opens.is_empty() && root.pages.is_empty());
    json!({"enabled":active, "check_supported_error":unsupported, "from_request_error":message,
           "bp_opens":root.opens, "bp_pages":root.pages, "quota_after":quota.in_use()})
}

fn wire(request: &DagRequest) -> String {
    request
        .write_to_bytes()
        .unwrap()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn clustered_scan(original: &Value, enabled: bool) -> Value {
    // A signed BIGINT PRIMARY KEY CLUSTERED is the integer row handle. Encode
    // only k in the row value, so returning id requires decoding the key.
    let not_null = FieldTypeFlag::NOT_NULL.bits();
    let signed = field(FieldTypeTp::LongLong, 20, not_null);
    let mut table_scan = scan(&[signed.clone(), signed]);
    table_scan.set_executor_id("clustered_scan".into());
    table_scan.mut_tbl_scan().mut_columns()[0].set_pk_handle(true);
    let request = dag(vec![table_scan], vec![0, 1]);
    let table = request.get_executors()[0].get_tbl_scan();
    let table_id = table.get_table_id();
    let group_id = table.get_columns()[1].get_column_id();
    let mut ctx = EvalContext::default();
    let keys = original["keys"].as_array().unwrap();
    let mut data = Vec::new();
    let mut inputs = Vec::new();
    for (row, key) in keys.iter().enumerate() {
        let handle = row as i64;
        data.push((
            table::encode_row_key(table_id, handle),
            table::encode_row(
                &mut ctx,
                vec![Datum::I64(key.as_i64().unwrap())],
                &[group_id],
            )
            .unwrap(),
        ));
        inputs.push(json!([handle, key]));
    }
    let mut range = KeyRange::default();
    range.set_start(table::encode_row_key(table_id, i64::MIN));
    range.set_end(table::encode_row_key(table_id, i64::MAX));
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let options = TiforthOptions {
        count: enabled.then(|| quota.clone()),
        selection: enabled.then(|| quota.clone()),
        projection: enabled.then(|| quota.clone()),
        task_count: crate::runner::harness_task_count(),
    };
    let active = options.count.is_some();
    let watch = observe("clustered_scan");
    let encoded = wire(&request);
    let mut runner = fixture_runner(request, (FixtureStorage::from(data), range), options);
    let (response, remaining) = block_on(runner.handle_request()).unwrap();
    drop(runner);
    assert!(remaining.is_none() && !response.has_error());
    assert_eq!(quota.in_use(), 0);
    assert_eq!(response.get_warning_count(), 0);
    assert!(response.get_warnings().is_empty());
    let summaries = response.get_execution_summaries();
    assert_eq!(summaries.len(), 1);
    assert_eq!(summaries[0].get_num_produced_rows(), inputs.len() as u64);
    let rows = decode(&response, 2);
    assert_eq!(rows, inputs);
    let trace = watch.trace.lock().unwrap();
    assert!(trace.opens.is_empty());
    let fields: Vec<_> = trace.encoded_schema.iter().map(describe).collect();
    assert_eq!(fields.len(), 2);
    for f in &fields {
        assert_eq!(f["type_code"], FieldTypeTp::LongLong as i32);
        assert_eq!(
            f["flags"].as_u64().unwrap() & u64::from(not_null | FieldTypeFlag::UNSIGNED.bits()),
            u64::from(not_null)
        );
    }
    let warnings: Vec<_> = response
        .get_warnings()
        .iter()
        .map(|warning| json!({"code":warning.get_code(), "message":warning.get_msg()}))
        .collect();
    json!({"enabled":active, "request_wire_hex":encoded, "rows":rows, "fields":fields,
           "warning_count":response.get_warning_count(), "warnings":warnings,
           "rows_produced":[summaries[0].get_num_produced_rows()], "bp_opens":trace.opens})
}

pub(super) fn probes(original: &Value) -> Vec<Value> {
    let left = grouped_child("left", original);
    let right = grouped_child("right", original);
    let joined = join_request(&left, &right);
    let mut left_pair = left.pair();
    let mut right_pair = right.pair();
    left_pair["request_wire_hex"] = json!(wire(&left.dag));
    right_pair["request_wire_hex"] = json!(wire(&right.dag));
    // Keep the complete request's construction failure beside its independently
    // executed children. No rows or encoder fields exist for the rejected join.
    left_pair["join_rejection"] = json!({
        "request_wire_hex":wire(&joined),
        "off":rejected_join(&left, &joined, false),
        "on":rejected_join(&left, &joined, true)
    });
    // The table layout belongs to the SQL case. This is the physical read
    // available at an integer-handle TiKV reader, independent of SQL planning.
    let mut clustered = count_star("clustered_t", original, false);
    let stages = clustered.dag.mut_executors();
    stages[0].set_executor_id("clustered_group_scan".into());
    stages[0].mut_tbl_scan().mut_columns()[0].set_column_id(2);
    stages[1].set_executor_id("clustered_group".into());
    let mut clustered_pair = clustered.pair();
    clustered_pair["request_wire_hex"] = json!(wire(&clustered.dag));
    clustered_pair["clustered_read"] = json!({
        "sql_case":"count/clustered_t",
        "off":clustered_scan(original, false),
        "on":clustered_scan(original, true)
    });
    vec![left_pair, right_pair, clustered_pair]
}
