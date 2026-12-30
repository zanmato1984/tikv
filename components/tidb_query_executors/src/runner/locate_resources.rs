// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Read native unary batches at the TiKV runner's encoder boundary.
use super::*;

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
        quota: selected.then(|| quota.clone().into()),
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
    json!({"fields":fields,"rows":rows,"retained_rows_after_close":prefix,"page_rows":page_rows,
           "after_close":after_close,"route":if selected {"tiforth"} else {"native"},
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
        detail: |_| Value::Null,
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
