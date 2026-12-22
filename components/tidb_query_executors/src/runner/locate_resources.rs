// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Read native unary batches at the TiKV runner's encoder boundary.
use ::tiforth_memory::{ScalarLayout, SiteId};
use tikv_util::memory::OwnedAllocated;

use super::*;

/// The scan decodes the LOCATE inputs (`tiforth_scan`): a quota that
/// admits less than two input copies refuses one of the scan's blocks, and
/// every admitted block comes back.
#[test]
fn dual_locate_refunds_first_input_when_second_is_denied() {
    const ORIGIN_CANARY: usize = 501;
    const OTHER_CANARY: usize = 607;
    // The scan's staging, decoded offsets, payload and validity.
    const SCAN_SITES: [SiteId; 4] = [
        SiteId::host(0x4b19),
        SiteId::host(0x4b17),
        SiteId::host(0x4b18),
        SiteId::host(0x4b16),
    ];

    let input = fixture("locate/tikv/binary-literal.json");
    let mut case = binary_case("binary_overloads", &input, true);
    let root = case.dag.mut_executors().last_mut().unwrap();
    let name = "dual-locate-input-rollback";
    root.set_executor_id(name.into());
    let scanned = case.scan_rows();
    assert_eq!(scanned, input["rows"]);

    let [needle, haystack] = [0, 1].map(|slot| {
        let offsets = (case.input.len() + 1) * size_of::<i32>();
        let mut payload = 0;
        let mut has_null = false;
        for row in &case.input {
            match &row[slot] {
                Datum::Bytes(bytes) => payload += bytes.len(),
                Datum::Null => has_null = true,
                other => panic!("expected VARBINARY input, got {other:?}"),
            }
        }
        let validity = if has_null {
            case.input.len().div_ceil(8)
        } else {
            0
        };
        ScalarLayout::<u8>::try_new(offsets + payload + validity, 0)
            .unwrap()
            .retained_layout()
    });

    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let unrelated = Arc::new(MemoryQuota::new(1024));
    let mut origin_canary = OwnedAllocated::new(quota.clone());
    let mut other_canary = OwnedAllocated::new(unrelated.clone());
    origin_canary.alloc(ORIGIN_CANARY).unwrap();
    other_canary.alloc(OTHER_CANARY).unwrap();

    let mut native = case.execute(false, &quota);
    case.compare_go(&mut native, false);
    assert_eq!(native["rows"], json!([[4, 4], [2, 2], [null, null]]));
    assert!(native["error"].is_null());
    assert_eq!(quota.in_use(), ORIGIN_CANARY);

    let cap = ORIGIN_CANARY + needle.charge() + haystack.charge() - 1;
    quota.set_capacity(cap);
    let (denial, error, before_close) = {
        let watch = observe(name);
        let memory = crate::tiforth_count_test::observe_first_page(&quota);
        let mut runner = case.runner(
            case.dag.clone(),
            TiforthOptions {
                quota: Some(quota.clone()),
                ..TiforthOptions::default()
            },
        );
        assert_eq!(quota.in_use(), ORIGIN_CANARY);
        let mut ctx = EvalContext::new(runner.config.clone());
        let mut warnings = runner.config.new_eval_warnings();
        let mut chunk = Chunk::default();
        let failure = block_on(runner.internal_handle_request(
            false,
            case.input.len(),
            &mut chunk,
            &mut [],
            &mut warnings,
            &mut ctx,
        ))
        .unwrap_err();
        let tidb_query_common::error::ErrorInner::Evaluate(error) = *failure.0 else {
            panic!("expected a native evaluation error");
        };
        assert_eq!(error.code(), 8001);
        assert_eq!(error.to_string(), crate::tiforth_memory::QUOTA_MESSAGE);
        assert!(chunk.get_rows_data().is_empty());
        assert_eq!(warnings.warning_cnt, 0);

        let denial = memory.denial().expect("a scan block rejected by TiKV");
        assert!(SCAN_SITES.contains(&denial.site), "{:?}", denial.site);
        assert_eq!(denial.attempts, 1);
        assert!(denial.in_use >= ORIGIN_CANARY);
        assert!(denial.in_use <= cap);
        assert!(denial.in_use + denial.layout.charge() > cap);

        let before_close = quota.in_use();
        assert_eq!(before_close, ORIGIN_CANARY);
        assert_eq!(unrelated.in_use(), OTHER_CANARY);
        drop(runner);
        assert_eq!(quota.in_use(), ORIGIN_CANARY);
        assert_eq!(unrelated.in_use(), OTHER_CANARY);

        let trace = watch.trace.lock().unwrap();
        assert_eq!(trace.opens, ["projection"]);
        assert_eq!(trace.locate_binds, 2);
        assert_eq!(trace.native, 0);
        assert!(trace.locate_calls.is_empty());
        assert!(trace.pages.is_empty());
        (
            denial,
            json!({"code": error.code(), "message": error.to_string()}),
            before_close,
        )
    };

    quota.set_capacity(64 << 20);
    let mut recovered = case.execute(true, &quota);
    case.compare_go(&mut recovered, true);
    assert!(recovered["error"].is_null());
    assert_eq!(recovered["rows"], native["rows"]);
    assert_eq!(recovered["fields"], native["fields"]);
    assert_eq!(recovered["witness"]["finishes"], 1);
    assert_eq!(
        recovered["witness"]["adapter"]["calls"],
        json!([
            {"signature": "Locate2Args", "slots": [0, 1], "rows": 3},
            {"signature": "Locate3Args", "slots": [0, 1, 2], "rows": 3},
        ])
    );
    assert_eq!(quota.in_use(), ORIGIN_CANARY);
    assert_eq!(unrelated.in_use(), OTHER_CANARY);
    drop((origin_canary, other_canary));
    assert_eq!((quota.in_use(), unrelated.in_use()), (0, 0));

    println!(
        "{}",
        json!({
            "case": case.id, "scanned": scanned, "dag_hex": native["dag_hex"],
            "cap": cap, "first_input_charge": needle.charge(), "second_input_charge": denial.layout.charge(),
            "denied_site": [denial.site.version(), denial.site.site()], "denial_attempts": denial.attempts, "at_denial": denial.in_use,
            "origin_before_close": before_close, "unrelated_canary": OTHER_CANARY, "error": error,
            "native_rows": native["rows"], "recovered_rows": recovered["rows"],
            "recovered_fields": recovered["fields"], "calls": recovered["witness"]["adapter"]["calls"],
            "final_accounts": [quota.in_use(), unrelated.in_use()],
        })
    );
}

fn drain(
    name: &str,
    mut dag: DagRequest,
    storage: (FixtureStorage, KeyRange),
    batch_rows: usize,
    retained: usize,
    selected: bool,
    deny: bool,
) -> Value {
    let quota = Arc::new(MemoryQuota::new(if deny { 0 } else { 64 << 20 }));
    let options = TiforthOptions {
        quota: selected.then(|| quota.clone()),
        ..TiforthOptions::default()
    };
    dag.mut_executors()
        .last_mut()
        .unwrap()
        .set_executor_id(name.into());
    let watch = observe(name);
    let mut runner = fixture_runner(dag, storage, options);
    let mut ctx = EvalContext::new(runner.config.clone());
    let mut warnings = runner.config.new_eval_warnings();
    let (mut chunks, mut page_rows) = (vec![], vec![]);
    let error = loop {
        let mut chunk = Chunk::default();
        match block_on(runner.internal_handle_request(
            false,
            batch_rows,
            &mut chunk,
            &mut [],
            &mut warnings,
            &mut ctx,
        )) {
            Ok((state, rows, _)) => {
                if rows != 0 {
                    chunks.push(chunk);
                    page_rows.push(rows);
                }
                if !state.is_remain() {
                    break None;
                }
            }
            Err(error) => match *error.0 {
                tidb_query_common::error::ErrorInner::Evaluate(cause) => {
                    assert!(deny && page_rows.is_empty());
                    break Some(json!({"code":cause.code(),"message":cause.to_string()}));
                }
                other => panic!("unexpected LOCATE resource error: {other}"),
            },
        }
    };
    drop(runner);
    let after_close = quota.in_use();
    assert_eq!(after_close, 0);
    assert_eq!(warnings.warning_cnt, 0);
    assert_eq!(error.is_some(), deny);
    let trace = watch.trace.lock().unwrap();
    assert_eq!(trace.native, usize::from(!selected));
    assert_eq!(
        trace.opens.as_slice(),
        if selected { &["projection"][..] } else { &[] }
    );
    let fields: Vec<_> = trace.encoded_schema.iter().map(describe).collect();

    // TiKV owns the encoded response chunks independently of the input
    // storage and the retired projector.
    let mut response = SelectResponse::default();
    response.set_encode_type(EncodeType::TypeDefault);
    response.set_chunks(chunks.into());
    let rows = decode(&response, fields.len());
    let prefix: Vec<_> = rows.iter().take(retained).collect();
    let adapter = trace_detail(&trace);
    json!({"fields":fields,"rows":rows,"retained_rows_after_close":prefix,"page_rows":page_rows,
           "after_close":after_close,"route":if selected {"tiforth"} else {"native"},
           "locate_binds":adapter["locate_binds"],"distinct_bindings":adapter["distinct_bindings"],
           "error":error,"warnings":warnings.warning_cnt})
}

pub(super) fn retained(case: &Case, batch_rows: usize, first_denial: bool, report: &mut Value) {
    let storage = fixture_storage(&case.dag, &case.input);
    for (mode, selected) in [("off", false), ("on", case.selected)] {
        let name = format!("{}-{mode}-retained", case.id);
        let denial = (first_denial && selected).then(|| {
            drain(
                &name,
                case.dag.clone(),
                storage.clone(),
                batch_rows,
                0,
                selected,
                true,
            )
        });
        let result = drain(
            &name,
            case.dag.clone(),
            storage.clone(),
            batch_rows,
            batch_rows,
            selected,
            false,
        );
        assert_eq!(
            result["rows"], report[mode]["rows"],
            "{name}: retained delivery"
        );
        report[mode]["locate_resources"] = json!({
            "first_denial":denial, "retained":result, "carrier":"caller-owned TiKV encoded chunks"
        });
    }
}

pub(super) fn archived(
    wire: &[u8],
    original: &Value,
    prefix: usize,
    selected: bool,
    pair: &mut Value,
) {
    let outer: kvproto::coprocessor::Request = protobuf::parse_from_bytes(wire).unwrap();
    let dag = protobuf::parse_from_bytes(outer.get_data()).unwrap();
    let input = input_rows(&original["bare_scan"]["rows"], &scan_fields(&dag));
    let case = Case {
        id: pair["id"].as_str().unwrap().into(),
        dag,
        input,
        selected,
        detail: trace_detail,
    };
    retained(&case, prefix.max(1), false, pair);
}

pub(super) fn split(case: &Case, report: &mut Value) {
    let (store, range) = fixture_storage(&case.dag, &case.input);
    let scan = case.dag.get_executors()[0].clone();
    let table_id = scan.get_tbl_scan().get_table_id();
    let cut = table::encode_row_key(table_id, 14);
    let mut left = range.clone();
    let mut right = range;
    left.set_end(cut.clone());
    right.set_start(cut);
    let width = scan.get_tbl_scan().get_columns().len();
    let scan_dag = dag(vec![scan], (0..width as u32).collect());
    let scanned: Vec<_> = [&left, &right]
        .into_iter()
        .map(|range| {
            let mut reader = fixture_runner(
                scan_dag.clone(),
                (store.clone(), range.clone()),
                TiforthOptions::default(),
            );
            let (response, remaining) = block_on(reader.handle_request()).unwrap();
            assert!(remaining.is_none() && !response.has_error());
            assert_eq!(response.get_warning_count(), 0);
            decode(&response, width)
        })
        .collect();
    assert_eq!(scanned.iter().map(Vec::len).collect::<Vec<_>>(), [14, 14]);
    for (mode, selected) in [("off", false), ("on", case.selected)] {
        let start = std::sync::Barrier::new(2);
        let results = std::thread::scope(|threads| {
            [&left, &right]
                .into_iter()
                .enumerate()
                .map(|(index, range)| {
                    let request = case.dag.clone();
                    let fixture = (store.clone(), range.clone());
                    let name = format!("locate-boundaries-{mode}-{index}");
                    let start = &start;
                    threads.spawn(move || {
                        start.wait();
                        drain(&name, request, fixture, 2, 0, selected, false)
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|thread| thread.join().unwrap())
                .collect::<Vec<_>>()
        });
        let full = report[mode]["rows"].as_array().unwrap();
        let partitions: Vec<_> = results
            .into_iter()
            .enumerate()
            .map(|(index, mut result)| {
                assert_eq!(result["rows"], json!(&full[index * 14..(index + 1) * 14]));
                result["scan_rows"] = json!(scanned[index]);
                result
            })
            .collect();
        report[mode]["locate_resources"] = json!({
            "partitions":partitions,"scope":"independent TiKV unary DAGs on two ranges of one fixture"
        });
    }
}
