// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use tikv_util::memory::OwnedAllocated;

use super::*;
use crate::tiforth_count_test::observe_first_page;

#[path = "count_quota.rs"]
mod count_quota;

#[path = "grouped_join.rs"]
mod grouped_join;

// Rows of the first grouped COUNT result page: all groups up to one runner
// batch, whatever the runner asks for.
fn first_page_rows(values: &Value) -> usize {
    values["expected"]
        .as_array()
        .unwrap()
        .len()
        .min(crate::runner::BATCH_MAX_SIZE)
}

fn count_case(id: &str, values: &Value, nullable: bool) -> Case {
    let flags = if nullable {
        0
    } else {
        FieldTypeFlag::NOT_NULL.bits()
    };
    let fields = vec![field(FieldTypeTp::LongLong, 20, flags)];
    let key = column(0, &fields);
    let mut count = Expr::default();
    count.set_tp(ExprType::Count);
    count.set_children(
        vec![if matches!(
            id,
            "count_key" | "nullable_control" | "adversarial_count_arg_extrema"
        ) {
            key.clone()
        } else {
            literal(1)
        }]
        .into(),
    );
    count.set_field_type(field(
        FieldTypeTp::LongLong,
        20,
        FieldTypeFlag::UNSIGNED.bits(),
    ));
    let mut agg = Executor::default();
    agg.set_tp(ExecType::TypeAggregation);
    agg.mut_aggregation().mut_group_by().push(key);
    agg.mut_aggregation().mut_agg_func().push(count);
    Case {
        id: format!("count/{id}"),
        dag: dag(vec![scan(&fields), agg], vec![1, 0]),
        input: values["keys"]
            .as_array()
            .unwrap()
            .iter()
            .map(|k| {
                vec![if k.is_null() {
                    Datum::Null
                } else {
                    Datum::I64(k.as_i64().unwrap())
                }]
            })
            .collect(),
        selected: true,
        detail: trace_detail,
    }
}

fn count_star(id: &str, values: &Value, nullable: bool) -> Case {
    let mut case = count_case(id, values, nullable);
    let aggregate = case.dag.mut_executors()[1].mut_aggregation();
    // The TiKV DAG expresses COUNT(*) as COUNT(1); the NULL grouping key
    // is separate from the always-present count argument.
    aggregate.mut_agg_func()[0].set_children(vec![literal(1)].into());
    case
}

fn count_projection(id: &str, values: &Value) -> Case {
    let mut case = count_star(id, values, false);
    let unsigned = field(FieldTypeTp::LongLong, 0, FieldTypeFlag::UNSIGNED.bits());
    let fields = vec![
        unsigned,
        field(FieldTypeTp::LongLong, 20, FieldTypeFlag::NOT_NULL.bits()),
    ];
    let count = column(0, &fields);
    let key = column(1, &fields);
    let expressions = match id {
        "reordered" => vec![count.clone(), key, count],
        "computed" => {
            // The declarations Go 455ad14a sends for SELECT COUNT(*) + 1
            // (go_sql/row-reference.json.gz, count/computed): COUNT is a
            // signed NOT NULL BIGINT of width 21 (typeInfer4Count), and so is
            // the column that reads it; both literals 1 are width 1 and the
            // PlusInt result is width 20, all binary-collated.
            let go = |width| {
                let mut f = field(
                    FieldTypeTp::LongLong,
                    width,
                    (FieldTypeFlag::NOT_NULL | FieldTypeFlag::BINARY).bits(),
                );
                f.set_collate(-63);
                f.set_charset("binary".to_owned());
                f
            };
            let aggregate = case.dag.mut_executors()[1].mut_aggregation();
            let count_call = &mut aggregate.mut_agg_func()[0];
            count_call.set_field_type(go(21));
            count_call.mut_children()[0].set_field_type(go(1));
            let mut one = literal(1);
            one.set_field_type(go(1));
            let mut plus = call(PlusInt, column(0, &[go(21)]), one);
            plus.set_field_type(go(20));
            vec![key, plus]
        }
        _ => unreachable!(),
    };
    let offsets = (0..expressions.len() as u32).collect();
    let mut executors = case.dag.get_executors().to_vec();
    executors.push(project(expressions));
    case.dag = dag(executors, offsets);
    // The slot projection binds in the catalog binder, the arithmetic one
    // in the resolved-expression binder.
    case.selected = true;
    case
}

fn stream_groups(case: &Case, enabled: bool) -> Value {
    let mut request = case.dag.clone();
    let name = format!("repeated-count-stream-{enabled}");
    request
        .mut_executors()
        .last_mut()
        .unwrap()
        .set_executor_id(name.clone());
    let witness = observe(&name);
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
        64,
        true,
        None,
        None,
        None,
        Arc::new(QuotaLimiter::default()),
        options,
    )
    .unwrap();
    let mut rows = Vec::new();
    let mut pages = Vec::new();
    loop {
        let (result, drained) = block_on(runner.handle_streaming_request()).unwrap();
        if let Some((response, _)) = result {
            assert_eq!(response.get_warning_count(), 0);
            assert!(response.get_warnings().is_empty());
            assert!(!response.has_error());
            let page: Chunk = protobuf::parse_from_bytes(response.get_data()).unwrap();
            let mut bytes = page.get_rows_data();
            let values = datum::decode(&mut bytes).unwrap();
            assert!(bytes.is_empty() && values.len() % 2 == 0);
            pages.push(values.len() / 2);
            rows.extend(
                values
                    .chunks_exact(2)
                    .map(|row| json!([json_datum(&row[0]), json_datum(&row[1])])),
            );
        }
        if drained {
            break;
        }
    }
    drop(runner);
    // Native HashAgg drains its grouped block in one response even when the
    // streaming caller requests 64 rows. Preserve the actual delivery size.
    assert_eq!(pages, [193]);
    assert_eq!(quota.in_use(), 0);
    let trace = witness.trace.lock().unwrap();
    assert_eq!(trace.native + trace.opens.len(), 1);
    json!({"row_limit":64, "page_rows":pages, "rows":rows, "native":trace.native,
           "opens":trace.opens, "refund":quota.in_use()})
}

pub(super) fn run() -> Vec<Value> {
    let data = fixture("grouped-count-v1.json");
    let normal = count_case("normal", &data["normal"], false);
    let pressure = count_case("pressure", &data["refusal"], false);
    let repeated = count_case("repeated", &fixture("grouped-count-repeated.json"), false);
    let sql = fixture("grouped-count-sql.json");
    let extremes = count_case("t", &sql["t"], false);
    let nullable = count_case("nullable_control", &data["refusal"], true);
    let empty = count_case("empty", &json!({"keys":[]}), false);
    let mut repeated_pair = repeated.pair();
    for (mode, enabled) in [("off", false), ("on", true)] {
        repeated_pair[mode]["stream_64"] = stream_groups(&repeated, enabled);
    }
    let mut cases = vec![
        normal.pair(),
        empty.pair(),
        pressure.pair(),
        repeated_pair,
        extremes.pair(),
        nullable.pair(),
        count_star("nullable_t", &sql["nullable_t"], true).pair(),
        count_case("count_key", &data["normal"], false).pair(),
        count_projection("reordered", &sql["t"]).pair(),
    ];
    let computed = count_projection("computed", &sql["t"]).pair();
    assert_delegated_computed_parent(&computed, "grouped_count");
    cases.push(computed);

    cases.extend(grouped_join::probes(&sql["t"]));

    let input = std::env::var_os("TIFORTH_COUNT_REPLAYS").unwrap();
    let edge_cases: Vec<Value> =
        serde_json::from_slice(&fs::read(PathBuf::from(input)).unwrap()).unwrap();
    cases.extend(
        edge_cases
            .iter()
            .map(|spec| count_case(spec["name"].as_str().unwrap(), spec, false).pair()),
    );

    let refusal = count_case("refusal", &data["refusal"], false);
    let capacity = 32 * 1024;
    let quota = Arc::new(MemoryQuota::new(capacity));
    let mut off = refusal.execute(false, &quota);
    refusal.compare_go(&mut off, false);
    assert!(off["error"].is_null());
    assert_eq!(off["warning_count"], 0);
    let observation = observe_first_page(&quota);
    let mut on = refusal.execute(true, &quota);
    assert_eq!(on["error"]["code"], 8001);
    assert_eq!(on["error"]["message"], crate::tiforth_memory::QUOTA_MESSAGE);
    assert_eq!(on["rows"], json!([]));
    assert_eq!(on["warning_count"], 0);
    assert_eq!(off["fields"], on["fields"]);
    assert!(observation.take().is_none());
    assert_eq!(quota.in_use(), 0);
    let denied = observation.denial().unwrap();
    // The 513 keys arrive in one scan page of BATCH_MAX_SIZE rows. The
    // direct scan stages the BIGINT key column at its first cell: one tag
    // byte and one 8-byte word per row, 9 KiB, with every v1 datum (2 or 3
    // bytes) held in its word. That staging and the decoded page stay live
    // while the hash aggregation admits the page's groups. A new group
    // (`Lane::consume_rows`) first pushes its key into HostWordIndex's u64
    // buffer (0xa622), then appends a COUNT state and then a representative
    // slot (GROUP_VALUES, 0xa624); each buffer doubles. At the 129th group
    // the 32 KiB budget admits the key buffer's and the COUNT states' growth
    // to 256, and refuses the representatives' growth from 128 to 256 slots
    // of 16 bytes (an `Arc` and a row index). When the staging also held the
    // datums' 1 536 bytes (tags, ends and bytes per cell), the key buffer's
    // growth was the refused allocation.
    //
    // The pin holds in a narrow window. Let H be the quota left before the
    // 129th group. The key buffer grows (2 080 B, then its old 1 056 B
    // backing is released), the COUNT states grow alike, and the
    // representatives' 4 128 B is refused: 3 104 <= H < 6 176. The parent's
    // refusal of the key buffer with 1 536 B more staging live gave
    // H - 1 536 < 2 080, so H < 3 616: H is within 512 B of the lower edge.
    // An increase of at most 512 B in what is live before the 129th group
    // (the decoded page, the staging, the operator's state) moves the
    // refusal to the COUNT states (0xa626); a decrease of more than 2 560 B
    // moves it past the representatives.
    // Multiple tasks build separate partial tables.
    if crate::runner::harness_task_count().get() == 1 {
        assert_eq!(denied.site, tiforth_operator::hash_agg::GROUP_VALUES_SITE);
        let next_charge = 256 * 16 + tiforth_functions::gather::OVERHEAD;
        assert_eq!(denied.layout.charge(), next_charge);
    }
    assert_eq!(denied.attempts, 1);
    assert!(denied.in_use <= quota.capacity());
    assert!(denied.in_use + denied.layout.charge() > quota.capacity());
    on["resources"] = json!({"quota": quota.capacity(), "denied_bytes": denied.layout.charge(),
        "denied_site": format!("v{}:{:#x}", denied.site.version(), denied.site.site()), "attempts": denied.attempts,
        "already_in_use": denied.in_use, "after_request": quota.in_use()});
    cases.push(json!({"id": refusal.id, "scan_rows": refusal.scan_rows(), "off": off, "on": on}));
    drop(observation);

    let recovery = count_case("recovery", &data["refusal"], false);
    quota.set_capacity(64 << 20);
    let mut off = recovery.execute(false, &quota);
    let mut on = recovery.execute(true, &quota);
    recovery.compare_go(&mut off, false);
    recovery.compare_go(&mut on, true);
    assert_eq!(quota.in_use(), 0);
    cases.push(json!({"id": recovery.id, "scan_rows": recovery.scan_rows(), "off": off, "on": on}));

    let retained = count_case("retained_owner", &data["normal"], false);
    let control = Arc::new(MemoryQuota::new(64 << 20));
    let native_page = observe_first_page(&control);
    let mut off = retained.execute(false, &control);
    retained.compare_go(&mut off, false);
    assert!(native_page.take().is_none());
    let page = observe_first_page(&quota);
    let mut on = retained.execute(true, &quota);
    retained.compare_go(&mut on, true);
    let selected_page = page.take().unwrap();
    assert_eq!(selected_page.len(), 1);
    let first_count = selected_page.value(0);
    assert_eq!(Some(first_count), on["rows"][0][1].as_i64());
    let mut origin_canary = OwnedAllocated::new(quota.clone());
    let mut control_canary = OwnedAllocated::new(control.clone());
    origin_canary.alloc(501).unwrap();
    control_canary.alloc(607).unwrap();
    let origin_before = quota.in_use();
    let other_before = control.in_use();
    let releasing_thread = std::thread::spawn(move || {
        assert_eq!(selected_page.value(0), first_count);
        drop(selected_page);
        std::thread::current().id()
    })
    .join()
    .unwrap();
    assert_ne!(releasing_thread, std::thread::current().id());
    // The retained value keeps its whole result page: every group of the
    // fixture (40), as native aggregation returns them in one batch.
    assert_eq!(
        (origin_before, quota.in_use()),
        (
            501 + first_page_rows(&data["normal"]) * size_of::<i64>() + 32,
            501
        )
    );
    assert_eq!((other_before, control.in_use()), (607, 607));
    on["resources"] = json!({"origin_before": origin_before, "origin_after": quota.in_use(),
        "other_before": other_before, "other_after": control.in_use(), "retained_row": on["rows"][0],
        "retained_count": first_count, "released_on_other_thread": true});
    drop((origin_canary, control_canary));
    assert_eq!((quota.in_use(), control.in_use()), (0, 0));
    cases.push(json!({"id": retained.id, "scan_rows": retained.scan_rows(), "off": off, "on": on}));
    cases
}

// Stage one encoded page through the same single-batch routine handle_request
// uses. Expiring the runner before the next batch is deterministic and keeps a
// genuine in-flight query and its output alive until their distinct owners
// drop.
#[test]
fn deadline_after_first_count_page() {
    let data = fixture("grouped-count-v1.json");
    let case = count_case("deadline", &data["normal"], false);
    let origin = Arc::new(MemoryQuota::new(64 << 20));
    let control = Arc::new(MemoryQuota::new(64 << 20));
    let mut origin_canary = OwnedAllocated::new(origin.clone());
    let mut control_canary = OwnedAllocated::new(control.clone());
    origin_canary.alloc(501).unwrap();
    control_canary.alloc(607).unwrap();
    let page = observe_first_page(&origin);
    let options = TiforthOptions {
        quota: Some(origin.clone().into()),
        ..TiforthOptions::default()
    };
    let mut runner = case.runner(case.dag.clone(), options);
    let mut ctx = EvalContext::new(runner.config.clone());
    let mut warnings = runner.config.new_eval_warnings();
    let mut chunk = Chunk::default();
    while chunk.get_rows_data().is_empty() {
        let (state, ..) = block_on(runner.internal_handle_request(
            false,
            1,
            &mut chunk,
            &mut [],
            &mut warnings,
            &mut ctx,
        ))
        .unwrap();
        assert!(state.is_remain());
    }
    let retained = page.take().unwrap();
    let mut bytes = chunk.get_rows_data();
    // The first chunk carries the whole first result page: every group, two
    // datums per row.
    let row = datum::decode(&mut bytes).unwrap();
    assert_eq!(row.len(), 2 * first_page_rows(&data["normal"]));
    assert_eq!(json_datum(&row[1]).as_i64(), Some(retained.value(0)));

    runner.deadline = Deadline::from_now(Duration::ZERO);
    let error = block_on(runner.handle_request()).unwrap_err();
    assert!(matches!(
        *error.0,
        tidb_query_common::error::ErrorInner::Evaluate(
            tidb_query_common::error::EvaluateError::DeadlineExceeded
        )
    ));
    drop(runner);
    // The retained value keeps its whole result page of values (every group
    // of the fixture; 32 rows before TiForth #refine:#64), plus the 32-byte
    // owner charge.
    assert_eq!(
        (origin.in_use(), control.in_use()),
        (
            501 + first_page_rows(&data["normal"]) * size_of::<i64>() + 32,
            607
        )
    );
    std::thread::spawn(move || drop(retained)).join().unwrap();
    assert_eq!((origin.in_use(), control.in_use()), (501, 607));
    drop((origin_canary, control_canary));
    assert_eq!((origin.in_use(), control.in_use()), (0, 0));
}

#[test]
fn native_grouped_count_preserves_each_equivalent_call_ordinal() {
    let data = fixture("grouped-count-v1.json");
    let mut case = count_case("count_key", &data["normal"], false);
    let aggregate = &mut case.dag.mut_executors()[1];
    let id = "two-count-output-slots";
    aggregate.set_executor_id(id.to_owned());
    let functions = aggregate.mut_aggregation().mut_agg_func();
    let mut count_rows = functions[0].clone();
    count_rows.set_children(vec![literal(1)].into());
    functions.push(count_rows);
    case.dag.set_output_offsets(vec![1, 2, 0, 1]);

    let mut expected = std::collections::BTreeMap::new();
    for input in &case.input {
        let Datum::I64(key) = input[0] else {
            panic!("expected signed group")
        };
        *expected.entry(key).or_insert(0usize) += 1;
    }
    let mut expected = expected
        .iter()
        .map(|(key, count)| json!([count, key, count, count]))
        .collect::<Vec<_>>();
    expected.sort_by_cached_key(Value::to_string);
    for enabled in [false, true] {
        let route = observe(id);
        let quota = Arc::new(MemoryQuota::new(1 << 20));
        let capture = RouteCapture::new(id.into(), "count".into());
        let mut runner = case.runner(
            case.dag.clone(),
            TiforthOptions {
                quota: enabled.then(|| quota.clone().into()),
                capture: Some(capture.clone()),
                ..TiforthOptions::default()
            },
        );
        let (response, range) = block_on(runner.handle_request()).unwrap();
        assert!(range.is_none() && !response.has_error());
        assert_eq!(response.get_warning_count(), 0);
        let mut rows = decode(&response, 4);
        rows.sort_by_cached_key(Value::to_string);
        assert_eq!(rows, expected);
        // The COUNT root encodes its pages itself: each repeated output
        // offset reads its page column, without a cloned TiKV column.
        // The scan's conversions of the keys into Arrow (`in`) come with the
        // encoder's.
        let receipts: Vec<_> = capture
            .take_boundary()
            .into_iter()
            .filter(|r| r.direction == "out")
            .collect();
        let bytes: usize = response
            .get_chunks()
            .iter()
            .map(|chunk| chunk.get_rows_data().len())
            .sum();
        if enabled {
            assert!(!receipts.is_empty());
            assert!(receipts.iter().all(|r| r.direction == "out"));
            let encoded = receipts.iter().map(|r| r.rows).sum::<u64>();
            assert_eq!(encoded, expected.len() as u64);
            let written = receipts.iter().map(|r| r.bytes).sum::<u64>();
            assert_eq!(written, bytes as u64);
        } else {
            assert!(receipts.is_empty(), "{receipts:?}");
        }
        let trace = route.trace.lock().unwrap();
        assert_eq!(
            (trace.opens.len(), trace.native),
            (usize::from(enabled), usize::from(!enabled))
        );
        drop(runner);
        let records = capture.take_records();
        let closed = records
            .iter()
            .filter(|row| row["record"] == "close")
            .collect::<Vec<_>>();
        assert_eq!(closed.len(), usize::from(enabled));
        if enabled {
            assert_eq!(closed[0]["plan_id"], "count/1");
            assert_eq!(closed[0]["imports"], 1);
            assert_eq!(closed[0]["exports"], 1);
            assert_eq!(closed[0]["export_pages"], receipts.len());
        }
        assert_eq!(quota.in_use(), 0);
        println!(
            "enabled={enabled} inputs={} result_rows={} output_offsets={:?}",
            case.input.len(),
            rows.len(),
            case.dag.get_output_offsets()
        );
    }
}
