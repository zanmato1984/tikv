// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use tidb_query_datatype::expr::Flag;

use super::*;

#[derive(Debug, PartialEq)]
struct Page {
    resume: Option<tidb_query_common::storage::IntervalRange>,
    chunks: Vec<Vec<u8>>,
    summaries: Vec<(u64, u64)>,
    warnings: Vec<(i32, String)>,
}

fn build(
    request: DagRequest,
    store: FixtureStorage,
    range: KeyRange,
    paging: Option<u64>,
    max_keys_read: Option<u64>,
    quota: Option<Arc<MemoryQuota>>,
) -> BatchExecutorsRunner<()> {
    BatchExecutorsRunner::from_request::<_, ApiV1>(
        request,
        vec![range],
        store,
        StubAccessor::none(),
        Deadline::from_now(Duration::from_secs(300)),
        1024,
        false,
        paging,
        max_keys_read,
        None,
        Arc::new(QuotaLimiter::default()),
        TiforthOptions {
            quota,
            task_count: NonZeroUsize::new(4).unwrap(),
            ..TiforthOptions::default()
        },
    )
    .unwrap()
}

fn pages(
    request: &DagRequest,
    input: &[Vec<Datum>],
    enabled: bool,
    limit: u64,
) -> (Vec<Page>, Vec<Value>, Vec<usize>) {
    let id = request.get_executors()[1].get_executor_id();
    let (store, mut range) = fixture_storage(request, input);
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let mut pages = Vec::new();
    let mut output = Vec::new();
    let mut sizes = Vec::new();
    let mut size = limit;
    loop {
        let watch = observe(id);
        let mut runner = build(
            request.clone(),
            store.clone(),
            range.clone(),
            Some(size),
            None,
            enabled.then(|| quota.clone()),
        );
        let (response, resume) = block_on(runner.handle_request()).unwrap();
        drop(runner);
        assert_eq!(quota.in_use(), 0);
        let trace = watch.trace.lock().unwrap();
        assert_eq!(!trace.opens.is_empty(), enabled, "{id}");
        if enabled {
            assert!(!trace.source_pages.is_empty());
            // One predicate page per native batch: these small values never
            // fill a page's Arrow offsets.
            assert_eq!(trace.source_pages.len(), trace.child_demands.len());
            assert!(
                trace
                    .source_pages
                    .iter()
                    .zip(&trace.child_demands)
                    .all(|(page, &demand)| page.0 <= demand)
            );
        }
        assert!(!response.has_error());
        assert_eq!(
            response.get_warning_count() as usize,
            response.get_warnings().len()
        );
        let rows = decode(&response, 1);
        sizes.push(rows.len());
        output.extend(rows);
        assert_eq!(response.get_execution_summaries().len(), 2);
        pages.push(Page {
            resume: resume.clone(),
            warnings: response
                .get_warnings()
                .iter()
                .map(|w| {
                    assert!(!w.has_mysql_message());
                    (w.get_code(), w.get_msg().to_owned())
                })
                .collect(),
            chunks: response
                .get_chunks()
                .iter()
                .map(|c| c.get_rows_data().to_vec())
                .collect(),
            summaries: response
                .get_execution_summaries()
                .iter()
                .map(|s| (s.get_num_iterations(), s.get_num_produced_rows()))
                .collect(),
        });
        let Some(scanned) = resume else { break };
        assert!(scanned.upper_exclusive.as_slice() > range.get_start());
        range.set_start(scanned.upper_exclusive);
        size *= 2;
    }
    (pages, output, sizes)
}

#[test]
fn paged_selection_matches_native_batches_and_resume_keys() {
    let integer = field(FieldTypeTp::LongLong, 20, 0);
    let fs = [integer.clone(), integer.clone()];
    let unary = |sig, child| {
        let mut expr = Expr::default();
        expr.set_tp(ExprType::ScalarFunc);
        expr.set_sig(sig);
        expr.set_field_type(field(
            FieldTypeTp::LongLong,
            1,
            FieldTypeFlag::BINARY.bits(),
        ));
        expr.mut_children().push(child);
        expr
    };
    let present = unary(
        ScalarFuncSig::UnaryNotInt,
        unary(ScalarFuncSig::IntIsNull, column(1, &fs)),
    );
    let less = call(LtInt, column(0, &fs), column(1, &fs));
    // A lazy, non-integer input must still decode the second and later
    // predicate pages from each native batch.
    let real = [integer, field(FieldTypeTp::Double, 22, 0)];
    let real_present = unary(
        ScalarFuncSig::UnaryNotInt,
        unary(ScalarFuncSig::RealIsNull, column(1, &real)),
    );
    for (condition, fields) in [(present, &fs), (less, &fs), (real_present, &real)] {
        let real_input = fields[1].get_tp() == FieldTypeTp::Double as i32;
        let mut filter = selection(vec![condition]);
        filter.set_executor_id("paged-selection".to_owned());
        let request = dag(vec![scan(fields), filter], vec![0]);
        // 128 is 32 rows into the third input batch. At low selectivity
        // the last survivor need not be the last scanned key.
        for (n, stride, limit) in [(200, 1, 128), (400, 1, 128), (3301, 5, 131)] {
            let input: Vec<_> = (0..n)
                .map(|i| {
                    let k = if i % stride != 0 {
                        Datum::Null
                    } else if real_input {
                        Datum::F64(i as f64)
                    } else {
                        Datum::I64(i + 1)
                    };
                    vec![Datum::I64(i), k]
                })
                .collect();
            let expected: Vec<_> = (0..n)
                .filter(|i| i % stride == 0)
                .map(|i| json!([i]))
                .collect();
            let (native, off, sizes) = pages(&request, &input, false, limit);
            let (selected, on, actual) = pages(&request, &input, true, limit);
            assert!(native.iter().all(|p| p.warnings.is_empty()));
            assert_eq!(off, expected);
            assert_eq!(on, expected);
            if n == 200 {
                assert_eq!(sizes, [200]);
            }
            if n == 400 {
                assert_eq!(sizes, [224, 176]);
            }
            assert_eq!(actual, sizes, "{n} rows");
            assert_eq!(selected, native, "{n} rows");
        }
    }
}

fn cast_request(id: &str, project_cast: bool) -> DagRequest {
    let mut text = field(FieldTypeTp::VarString, 16, FieldTypeFlag::BINARY.bits());
    text.set_collate(63);
    text.set_charset("binary".to_owned());
    let fields = [field(FieldTypeTp::LongLong, 20, 0), text];
    let mut cast = Expr::default();
    cast.set_tp(ExprType::ScalarFunc);
    cast.set_sig(ScalarFuncSig::CastStringAsInt);
    cast.set_field_type(field(
        FieldTypeTp::LongLong,
        20,
        FieldTypeFlag::BINARY.bits(),
    ));
    cast.mut_children().push(column(1, &fields));
    let mut filter = selection(vec![cast.clone()]);
    filter.set_executor_id(id.to_owned());
    let mut nodes = vec![scan(&fields), filter];
    if project_cast {
        let mut output = project(vec![cast]);
        output.set_executor_id(format!("{id}-output"));
        nodes.push(output);
    }
    let mut request = dag(nodes, vec![0]);
    request.set_flags(
        (Flag::IN_SELECT_STMT | Flag::TRUNCATE_AS_WARNING | Flag::OVERFLOW_AS_WARNING).bits(),
    );
    request
}

fn cast_rows() -> Vec<Vec<Datum>> {
    (0..400)
        .map(|i| vec![Datum::I64(i), Datum::Bytes(b"1".to_vec())])
        .collect()
}

#[test]
fn warning_batches_follow_the_expression_proof_across_statement_flags() {
    use tiforth_types::statement::pushdown_flags::*;
    let mut input = cast_rows();
    input[110][1] = Datum::Bytes(b"1x".to_vec());
    let id = "statement-warning-pair";
    let base = cast_request(id, true);
    let (store, range) = fixture_storage(&base, &input);
    for kind in [
        FLAG_IN_SELECT_STMT,
        FLAG_IN_INSERT_STMT,
        FLAG_IN_UPDATE_OR_DELETE_STMT,
        FLAG_IN_LOAD_DATA_STMT,
        FLAG_IN_SELECT_STMT | FLAG_IN_RESTRICTED_SQL,
        FLAG_IN_SELECT_STMT | FLAG_IN_SET_OPR_STMT,
    ] {
        for alternate in 0..3 {
            let mut request = base.clone();
            request.set_flags(kind | FLAG_TRUNCATE_AS_WARNING | FLAG_OVERFLOW_AS_WARNING);
            if alternate == 1 {
                request.set_root_executor(base.get_executors().last().unwrap().clone());
            } else if alternate == 2 {
                request.set_is_rpn_expr(true);
            }
            let watch = observe(id);
            let output = observe(&format!("{id}-output"));
            let quota = Arc::new(MemoryQuota::new(64 << 20));
            let mut runner = build(
                request,
                store.clone(),
                range.clone(),
                None,
                None,
                Some(quota.clone()),
            );
            let (response, resume) = block_on(runner.handle_request()).unwrap();
            drop(runner);
            assert_eq!(quota.in_use(), 0);
            assert!(resume.is_none() && !response.has_error());
            let selection = watch.trace.lock().unwrap();
            let projection = output.trace.lock().unwrap();
            assert!(!selection.opens.is_empty() && !projection.opens.is_empty());
            assert_eq!(
                selection.child_demands,
                [32, 64, 128, 256],
                "kind {kind}, alternate {alternate}"
            );
            assert_eq!(response.get_warning_count(), 2);
            assert_eq!(response.get_warnings().len(), 2);
            for w in response.get_warnings() {
                assert_eq!(w.get_code(), 1292);
                assert_eq!(w.get_msg(), "Truncated incorrect INTEGER value: '1x'");
            }
            assert_eq!(decode(&response, 1), vec![json!([1]); 400]);
        }
    }
}

#[test]
fn paged_pair_never_buffers_warning_rows() {
    let id = "paged-warning-pair";
    for desc in [false, true] {
        let mut request = cast_request(id, true);
        request.mut_executors()[0].mut_tbl_scan().set_desc(desc);
        let mut input = cast_rows();
        for (i, row) in input.iter_mut().enumerate() {
            let suffix = if [127, 128, 170, 256].contains(&i) {
                "x"
            } else {
                ""
            };
            row[1] = Datum::Bytes(format!("{}{suffix}", i + 1).into_bytes());
        }
        let (store, first) = fixture_storage(&request, &input);
        for (paging, keys) in [(None, None), (Some(128), None), (None, Some(128))] {
            let paged = paging.is_some() || keys.is_some();
            let mut range = first.clone();
            let quota = Arc::new(MemoryQuota::new(64 << 20));
            let mut rows = Vec::new();
            let mut pages = Vec::new();
            loop {
                let watch = observe(id);
                let output = observe(&format!("{id}-output"));
                let mut runner = build(
                    request.clone(),
                    store.clone(),
                    range.clone(),
                    paging,
                    keys,
                    Some(quota.clone()),
                );
                let (response, resume) = block_on(runner.handle_request()).unwrap();
                drop(runner);
                assert_eq!(quota.in_use(), 0);
                let selection = watch.trace.lock().unwrap();
                let projection = output.trace.lock().unwrap();
                assert_eq!(selection.opens.len(), 1);
                assert_eq!(projection.opens.len(), 1);
                assert_eq!(selection.child_demands, projection.child_demands);
                if paged {
                    // Native batches. The pair delivers each batch whole, so
                    // no row of a page's scanned range is left for later.
                    assert_eq!(selection.child_demands, [32, 64, 128]);
                } else {
                    assert_eq!(selection.child_demands, [32, 64, 128, 256]);
                }
                let page = decode(&response, 1);
                let mut warnings = Vec::new();
                for row in &page {
                    let value = row[0].as_u64().unwrap();
                    if [128, 129, 171, 257].contains(&value) {
                        warnings.push(format!("Truncated incorrect INTEGER value: '{value}x'"));
                    }
                }
                let actual: Vec<_> = response
                    .get_warnings()
                    .iter()
                    .map(|w| {
                        assert_eq!(w.get_code(), 1292);
                        w.get_msg().to_owned()
                    })
                    .collect();
                assert_eq!(response.get_warning_count() as usize, 2 * warnings.len());
                if paged {
                    // Still by row within each batch, as with one-row reads.
                    assert_eq!(
                        actual,
                        warnings
                            .into_iter()
                            .flat_map(|w| [w.clone(), w])
                            .collect::<Vec<_>>()
                    );
                } else {
                    // Unpaged warning batches report a whole Selection
                    // before the corresponding Projection, in scan order.
                    let mut expected = Vec::new();
                    for batch in [0..32, 32..96, 96..224, 224..400] {
                        let block: Vec<_> = page[batch]
                            .iter()
                            .map(|row| row[0].as_u64().unwrap())
                            .filter(|value| [128, 129, 171, 257].contains(value))
                            .map(|value| format!("Truncated incorrect INTEGER value: '{value}x'"))
                            .collect();
                        expected.extend(block.iter().cloned());
                        expected.extend(block);
                    }
                    assert_eq!(actual, expected);
                }
                pages.push(page.len());
                rows.extend(page);
                let Some(scanned) = resume else { break };
                assert!(pages.len() < 4);
                if desc {
                    assert!(scanned.lower_inclusive.as_slice() < range.get_end());
                    range.set_end(scanned.lower_inclusive);
                } else {
                    assert!(scanned.upper_exclusive.as_slice() > range.get_start());
                    range.set_start(scanned.upper_exclusive);
                }
            }
            let mut expected: Vec<_> = (1..=400).map(|i| json!([i])).collect();
            if desc {
                expected.reverse();
            }
            assert_eq!(rows, expected);
            assert_eq!(pages, if paged { vec![224, 176] } else { vec![400] });
        }
    }
}

#[test]
fn paged_pair_matches_native_pages_and_reports_warnings_by_row() {
    let id = "paged-pair-native";
    // Several warning rows share a native batch. Rows 40, 300 and 301 store
    // NULL in the unread NOT NULL column, so their batches are evaluated one
    // row at a time. Row 260 cannot be read as a string at all.
    let bad = [0, 31, 32, 95, 96, 97, 150, 223, 224, 500, 501, 997];
    let odd = [40, 300, 301];
    let input = |error: Option<usize>| -> Vec<Vec<Datum>> {
        (0..1000)
            .map(|i| {
                let suffix = if bad.contains(&i) { "x" } else { "" };
                vec![
                    if odd.contains(&i) {
                        Datum::Null
                    } else {
                        Datum::I64(i as i64)
                    },
                    if error == Some(i) {
                        Datum::I64(7)
                    } else {
                        Datum::Bytes(format!("{}{suffix}", i + 1).into_bytes())
                    },
                ]
            })
            .collect()
    };
    for desc in [false, true] {
        let mut request = cast_request(id, true);
        let table = request.mut_executors()[0].mut_tbl_scan();
        table.set_desc(desc);
        table.mut_columns()[0].set_flag(FieldTypeFlag::NOT_NULL.bits() as i32);
        // TiDB's paging (128 rows, doubling) and a fixed key budget.
        for (paging, keys) in [(Some(128), None), (None, Some(128))] {
            for error in [None, Some(260)] {
                let (store, first) = fixture_storage(&request, &input(error));
                let run = |enabled: bool| {
                    let quota = Arc::new(MemoryQuota::new(64 << 20));
                    let mut range = first.clone();
                    let mut size = paging;
                    let mut pages = Vec::new();
                    let mut single_rows = 0;
                    loop {
                        let watch = observe(id);
                        let output = observe(&format!("{id}-output"));
                        let mut runner = build(
                            request.clone(),
                            store.clone(),
                            range.clone(),
                            size,
                            keys,
                            enabled.then(|| quota.clone()),
                        );
                        let result = block_on(runner.handle_request());
                        drop(runner);
                        assert_eq!(quota.in_use(), 0);
                        let selection = watch.trace.lock().unwrap();
                        assert_eq!(selection.opens.len(), usize::from(enabled));
                        if enabled {
                            // The runner's batches: 32 rows, doubling.
                            let native = (0..6).map(|i| (32usize << i).min(BATCH_MAX_SIZE));
                            let demands = &selection.child_demands;
                            assert!(demands.iter().zip(native).all(|(a, b)| *a == b));
                            assert_eq!(*demands, output.trace.lock().unwrap().child_demands);
                            single_rows +=
                                selection.source_pages.iter().filter(|p| p.0 == 1).count();
                        }
                        let (response, resume) = match result {
                            Ok(page) => page,
                            Err(error) => {
                                pages.push((None, vec![], vec![], Some(format!("{error:?}"))));
                                break;
                            }
                        };
                        let rows = decode(&response, 1);
                        let mut warnings: Vec<_> = response
                            .get_warnings()
                            .iter()
                            .map(|w| {
                                assert_eq!(w.get_code(), 1292);
                                let msg = w.get_msg();
                                msg.strip_prefix("evaluation failed: ")
                                    .unwrap_or(msg)
                                    .to_owned()
                            })
                            .collect();
                        // Go reads one row at a time: Selection, then
                        // Projection, for each row in scan order.
                        let by_row: Vec<_> = rows
                            .iter()
                            .map(|row| row[0].as_u64().unwrap() as usize - 1)
                            .filter(|i| bad.contains(i))
                            .flat_map(|i| {
                                let text =
                                    format!("Truncated incorrect INTEGER value: '{}x'", i + 1);
                                [text.clone(), text]
                            })
                            .collect();
                        if enabled {
                            assert_eq!(warnings, by_row);
                            assert_eq!(response.get_warning_count() as usize, by_row.len());
                        }
                        // Native reports each batch's Selection warnings before
                        // its Projection warnings (and its count repeats
                        // earlier batches). Compare the same warnings.
                        warnings.sort();
                        pages.push((resume.clone(), rows, warnings, None));
                        let Some(scanned) = resume else { break };
                        if desc {
                            range.set_end(scanned.lower_inclusive);
                        } else {
                            range.set_start(scanned.upper_exclusive);
                        }
                        size = size.map(|s| s * 2);
                        assert!(pages.len() < 10);
                    }
                    (pages, single_rows)
                };
                let (native, _) = run(false);
                let (tiforth, single_rows) = run(true);
                assert!(single_rows > 0);
                // The same rows, resume ranges and error, page by page.
                assert_eq!(
                    tiforth, native,
                    "desc {desc}, {paging:?}, {keys:?}, {error:?}"
                );
                let rows: Vec<_> = native.iter().flat_map(|page| page.1.clone()).collect();
                let mut expected: Vec<_> = (1..=1000).map(|i| json!([i])).collect();
                if desc {
                    expected.reverse();
                }
                if error.is_some() {
                    assert!(native.last().unwrap().3.is_some());
                    assert!(expected.starts_with(&rows) && rows.len() < 1000);
                } else {
                    assert_eq!(rows, expected);
                }
            }
        }
    }
}

#[test]
fn paged_pair_under_limit_reads_no_row_past_the_limit() {
    let id = "paged-pair-limit";
    let bad = [0, 31, 32, 95, 96, 97, 150, 223, 224, 500, 501, 997];
    let odd = [40, 300, 301];
    // Selection drops every seventh row, so a block can hold fewer rows than
    // the limit still needs.
    let filtered = |i: usize| i % 7 == 3 && !bad.contains(&i);
    let message = |i: usize| format!("Truncated incorrect INTEGER value: '{}x'", i + 1);
    let unreadable =
        "Error(Evaluate(Other(\"invalid data type: Unsupported datum flag 8 for Bytes vector\")))";
    for desc in [false, true] {
        let order: Vec<usize> = if desc {
            (0..1000).rev().collect()
        } else {
            (0..1000).collect()
        };
        let survivors: Vec<usize> = order.iter().copied().filter(|&i| !filtered(i)).collect();
        for limit in [0, 1, 100, 300, 2000] {
            // Go reads one row at a time and stops at the row that fills the
            // limit. LIMIT 0 still reads the first row, as before.
            let fill = match limit {
                0 => Some(0),
                n => survivors
                    .get(n - 1)
                    .map(|i| order.iter().position(|j| j == i).unwrap()),
            };
            for error_before in [false, true] {
                // A bad row and an unreadable row just past the filling row,
                // or an unreadable row five rows before it.
                let (past_bad, error) = match (fill, error_before) {
                    (Some(f), false) => (order.get(f + 1), order.get(f + 2)),
                    (Some(f), true) if f >= 5 => (None, Some(&order[f - 5])),
                    (None, false) => (None, None),
                    _ => continue,
                };
                let input: Vec<Vec<Datum>> = (0..1000)
                    .map(|i| {
                        let text = if Some(&i) == error {
                            Datum::I64(7)
                        } else if bad.contains(&i) || Some(&i) == past_bad {
                            Datum::Bytes(format!("{}x", i + 1).into_bytes())
                        } else if filtered(i) {
                            Datum::Bytes(b"0".to_vec())
                        } else {
                            Datum::Bytes(format!("{}", i + 1).into_bytes())
                        };
                        let first = if odd.contains(&i) {
                            Datum::Null
                        } else {
                            Datum::I64(i as i64)
                        };
                        vec![first, text]
                    })
                    .collect();
                let mut request = cast_request(id, true);
                let table = request.mut_executors()[0].mut_tbl_scan();
                table.set_desc(desc);
                table.mut_columns()[0].set_flag(FieldTypeFlag::NOT_NULL.bits() as i32);
                request
                    .mut_executors()
                    .push(pushed_limit(&format!("{id}-limit"), limit as u64));
                let (store, first) = fixture_storage(&request, &input);
                // TiDB's paging and a key budget. Each page asks for the rows
                // still missing, or repeats the original LIMIT.
                for (paging, keys) in [(Some(128), None), (None, Some(128))] {
                    for remaining in [true, false] {
                        let run = |enabled: bool| {
                            let quota = Arc::new(MemoryQuota::new(64 << 20));
                            let mut range = first.clone();
                            let mut size = paging;
                            let mut delivered = 0;
                            let mut pages = Vec::new();
                            loop {
                                let mut page_request = request.clone();
                                let count = if remaining {
                                    limit.saturating_sub(delivered)
                                } else {
                                    limit
                                };
                                page_request.mut_executors()[3]
                                    .mut_limit()
                                    .set_limit(count as u64);
                                let watch = observe(id);
                                let mut runner = build(
                                    page_request,
                                    store.clone(),
                                    range.clone(),
                                    size,
                                    keys,
                                    enabled.then(|| quota.clone()),
                                );
                                let result = block_on(runner.handle_request());
                                drop(runner);
                                assert_eq!(quota.in_use(), 0);
                                if enabled {
                                    // No block reaches past the row that fills the limit.
                                    let demands = &watch.trace.lock().unwrap().child_demands;
                                    assert!(demands.iter().all(|&n| n <= count.max(1)));
                                }
                                let (response, resume) = match result {
                                    Ok(page) => page,
                                    Err(error) => {
                                        pages.push((
                                            None,
                                            vec![],
                                            vec![],
                                            Some(format!("{error:?}")),
                                        ));
                                        break;
                                    }
                                };
                                let rows = decode(&response, 1);
                                delivered += rows.len();
                                let mut warnings: Vec<_> = response
                                    .get_warnings()
                                    .iter()
                                    .map(|w| {
                                        let msg = w.get_msg();
                                        msg.strip_prefix("evaluation failed: ")
                                            .unwrap_or(msg)
                                            .to_owned()
                                    })
                                    .collect();
                                if enabled {
                                    // Bad rows pass the filter, so every warning
                                    // belongs to a returned row, in row order.
                                    let mut read: Vec<_> = rows
                                        .iter()
                                        .map(|row| row[0].as_u64().unwrap() as usize - 1)
                                        .collect();
                                    if count == 0 {
                                        // LIMIT 0 ends on its first page.
                                        read.push(order[0]);
                                    }
                                    let by_row: Vec<_> = read
                                        .into_iter()
                                        .filter(|i| bad.contains(i) || Some(i) == past_bad)
                                        .flat_map(|i| [message(i), message(i)])
                                        .collect();
                                    assert_eq!(warnings, by_row);
                                    assert_eq!(response.get_warning_count() as usize, by_row.len());
                                }
                                warnings.sort();
                                pages.push((resume.clone(), rows, warnings, None));
                                let Some(scanned) = resume else { break };
                                if desc {
                                    range.set_end(scanned.lower_inclusive);
                                } else {
                                    range.set_start(scanned.upper_exclusive);
                                }
                                size = size.map(|s| s * 2);
                                assert!(pages.len() < 20);
                            }
                            pages
                        };
                        let tiforth = run(true);
                        let native = run(false);
                        let rows: Vec<_> = tiforth.iter().flat_map(|page| page.1.clone()).collect();
                        let expected: Vec<_> = survivors
                            .iter()
                            .take(limit)
                            .map(|i| json!([i + 1]))
                            .collect();
                        let terminal = &tiforth.last().unwrap().3;
                        if error_before {
                            assert_eq!(terminal.as_deref(), Some(unreadable));
                            assert!(expected.starts_with(&rows));
                        } else if remaining {
                            // The bad and unreadable rows past the limit stay unread.
                            assert_eq!(*terminal, None);
                            assert_eq!(rows, expected);
                        }
                        // Native reads whole batches past the limit and can fail
                        // on the unreadable row. Otherwise the pages agree. For
                        // LIMIT 0 native reads nothing, TiForth its first row.
                        if limit == 0 {
                            assert_eq!(native, [(None, vec![], vec![], None)]);
                        } else if native.last().unwrap().3.is_none() || error_before {
                            assert_eq!(
                                tiforth, native,
                                "desc {desc} limit {limit} {paging:?} {keys:?} {remaining}"
                            );
                        } else {
                            assert!(!error_before && error.is_some());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn sparse_selection_and_projection_forward_byte_key_and_stream_boundaries() {
    let fields = [
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
    ];
    let test = selection(vec![call(LtInt, column(0, &fields), column(1, &fields))]);
    let mut plus = call(PlusInt, column(0, &fields), literal(1));
    plus.mut_field_type().set_flen(20);
    let projection = project(vec![plus]);
    // Force an empty first scan batch in both directions. Scanned keys still
    // count towards the budget, even when no row reaches Projection.
    let keep = |i: i64| (34..302).contains(&i) && i % 3 == 0;
    let input: Vec<_> = (0..340)
        .map(|i| vec![Datum::I64(i), Datum::I64(if keep(i) { i + 1 } else { i })])
        .collect();
    for desc in [false, true] {
        let mut table = scan(&fields);
        table.mut_tbl_scan().set_desc(desc);
        let request = dag(vec![table, test.clone(), projection.clone()], vec![0]);
        let (store, first) = fixture_storage(&request, &input);
        let mut expected: Vec<_> = (0..340)
            .filter(|i| keep(*i))
            .map(|i| json!([i + 1]))
            .collect();
        if desc {
            expected.reverse();
        }
        for (stream, rows, keys, bytes) in [
            (true, None, None, None),
            (false, Some(33), None, None),
            (false, None, Some(31), None),
            (false, None, None, Some(1)),
            (false, Some(11), Some(100), Some(1)),
        ] {
            let run = |enabled: bool| {
                let quota = Arc::new(MemoryQuota::new(64 << 20));
                let mut range = first.clone();
                let mut data = Vec::new();
                let mut pages = Vec::new();
                let capture = RouteCapture::new("pair:1".to_owned(), "src".to_owned());
                loop {
                    let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
                        request.clone(),
                        vec![range.clone()],
                        store.clone(),
                        StubAccessor::none(),
                        Deadline::from_now(Duration::from_secs(300)),
                        17,
                        stream,
                        rows,
                        keys,
                        bytes,
                        Arc::new(QuotaLimiter::default()),
                        TiforthOptions {
                            quota: enabled.then(|| quota.clone()),
                            task_count: NonZeroUsize::new(4).unwrap(),
                            capture: Some(capture.clone()),
                        },
                    )
                    .unwrap();
                    let opens = capture.take();
                    assert_eq!(opens.len(), 3);
                    assert_eq!(opens[0]["engine"], "host");
                    for node in &opens[1..] {
                        assert_eq!(node["engine"], if enabled { "tiforth" } else { "native" });
                        if !enabled {
                            assert_eq!(node["reason"], "switch_off");
                        }
                    }
                    if stream {
                        loop {
                            let (packet, done) =
                                block_on(runner.handle_streaming_request()).unwrap();
                            if let Some((response, scanned)) = packet {
                                assert_eq!(response.get_warning_count(), 0);
                                let mut page = SelectResponse::default();
                                page.mut_chunks()
                                    .push(protobuf::parse_from_bytes(response.get_data()).unwrap());
                                let decoded = decode(&page, 1);
                                assert!(done || decoded.len() == 17);
                                data.extend(decoded);
                                pages.push((
                                    Some(scanned),
                                    data.len(),
                                    response.get_output_counts().to_vec(),
                                ));
                            }
                            if done {
                                break;
                            }
                            assert!(pages.len() < 20);
                        }
                        break;
                    }
                    let (page, resume) = block_on(runner.handle_request()).unwrap();
                    assert!(!page.has_error());
                    assert_eq!(page.get_warning_count(), 0);
                    data.extend(decode(&page, 1));
                    if pages.is_empty() && (keys == Some(31) || bytes.is_some()) {
                        assert!(data.is_empty() && resume.is_some());
                    }
                    pages.push((
                        resume.clone(),
                        data.len(),
                        page.get_output_counts().to_vec(),
                    ));
                    let Some(scanned) = resume else { break };
                    assert!(pages.len() < 20);
                    if desc {
                        assert!(scanned.lower_inclusive.as_slice() < range.get_end());
                        range.set_end(scanned.lower_inclusive);
                    } else {
                        assert!(scanned.upper_exclusive.as_slice() > range.get_start());
                        range.set_start(scanned.upper_exclusive);
                    }
                }
                assert_eq!(quota.in_use(), 0);
                assert_eq!(expected, data);
                assert!(pages.len() > 1);
                pages
            };
            assert_eq!(run(true), run(false));
        }
    }
}

#[test]
fn paged_selection_preserves_cross_slice_diagnostics() {
    let id = "paged-cast";
    let mut request = cast_request(id, false);
    let mut input = cast_rows();
    // Both bad rows are in the third native batch, [96, 224), one page.
    input[110][1] = Datum::Bytes(b"1first".to_vec());
    input[170][1] = Datum::Bytes(b"2second".to_vec());
    let mut native = pages(&request, &input, false, 128);
    let selected = pages(&request, &input, true, 128);
    assert_eq!(native.2, [224, 176]);
    assert_eq!(
        selected.0[0].warnings,
        [
            (
                1292,
                "Truncated incorrect INTEGER value: '1first'".to_owned()
            ),
            (
                1292,
                "Truncated incorrect INTEGER value: '2second'".to_owned()
            ),
        ]
    );
    assert!(native.0[1].warnings.is_empty());
    // TiForth tests/host-parity/host-tests/tikv/diagnostics/README.md:9.
    // Only native warnings carry the display prefix. The enabled packet
    // must match the Go statement verbatim.
    for (_, message) in &mut native.0[0].warnings {
        *message = message
            .strip_prefix("evaluation failed: ")
            .unwrap()
            .to_owned();
    }
    assert_eq!(selected, native);

    request.set_flags(0);
    input[110][1] = Datum::Bytes(b"1".to_vec());
    for enabled in [false, true] {
        let watch = observe(id);
        let (store, range) = fixture_storage(&request, &input);
        let quota = Arc::new(MemoryQuota::new(64 << 20));
        let mut runner = build(
            request.clone(),
            store,
            range,
            Some(128),
            None,
            enabled.then(|| quota.clone()),
        );
        let error = block_on(runner.handle_request()).unwrap_err();
        drop(runner);
        assert_eq!(quota.in_use(), 0);
        let trace = watch.trace.lock().unwrap();
        assert_eq!(!trace.opens.is_empty(), enabled);
        if enabled {
            // The third pull is one page, and it failed.
            assert_eq!(trace.child_demands, [32, 64, 128]);
            assert_eq!(
                trace
                    .source_pages
                    .iter()
                    .map(|page| page.0)
                    .collect::<Vec<_>>(),
                [32, 64]
            );
        }
        let tidb_query_common::error::ErrorInner::Evaluate(e) = *error.0 else {
            panic!("expected a truncation error");
        };
        assert_eq!(e.code(), 1292);
        assert_eq!(
            e.to_string(),
            "Truncated incorrect INTEGER value: '2second'"
        );
    }
}

fn pushed_limit(id: &str, count: u64) -> Executor {
    let mut node = Executor::default();
    node.set_tp(ExecType::TypeLimit);
    node.set_executor_id(id.to_owned());
    node.mut_limit().set_limit(count);
    node
}

#[test]
fn limit_matches_physical_resume_and_summary_in_both_directions() {
    let fields = [field(FieldTypeTp::LongLong, 20, 0); 1];
    let input: Vec<_> = (0..400).map(|i| vec![Datum::I64(i)]).collect();
    let id = "paged-ordinary-limit";
    for desc in [false, true] {
        let mut source = scan(&fields);
        source.mut_tbl_scan().set_desc(desc);
        for count in [0, 32, 110, 128, 224, 225, 300, 400, 401] {
            for remaining in [false, true] {
                let request = dag(vec![source.clone(), pushed_limit(id, count)], vec![0]);
                let (store, range) = fixture_storage(&request, &input);
                let run = |enabled: bool| {
                    let mut range = range.clone();
                    let mut rows = Vec::new();
                    let mut pages = Vec::new();
                    loop {
                        let budget = if remaining {
                            count.saturating_sub(rows.len() as u64)
                        } else {
                            count
                        };
                        let mut req = request.clone();
                        req.mut_executors()[1].mut_limit().set_limit(budget);
                        let watch = observe(id);
                        let quota = Arc::new(MemoryQuota::new(64 << 20));
                        let mut runner = build(
                            req,
                            store.clone(),
                            range.clone(),
                            Some(128),
                            None,
                            enabled.then(|| quota.clone()),
                        );
                        let (response, resume) = block_on(runner.handle_request()).unwrap();
                        drop(runner);
                        assert_eq!(quota.in_use(), 0);
                        let trace = watch.trace.lock().unwrap();
                        assert_eq!(trace.native, usize::from(!enabled));
                        if enabled {
                            assert_eq!(trace.opens, ["limit"]);
                        }
                        assert!(!response.has_error());
                        assert_eq!(response.get_warning_count(), 0);
                        let page = decode(&response, 1);
                        let summaries: Vec<_> = response
                            .get_execution_summaries()
                            .iter()
                            .map(|s| (s.get_num_iterations(), s.get_num_produced_rows()))
                            .collect();
                        assert_eq!(summaries.len(), 2);
                        assert_eq!(summaries[1].1, page.len() as u64);
                        assert_eq!(summaries[0].1, summaries[1].1);
                        if count == 0 {
                            assert_eq!(summaries, [(0, 0), (1, 0)]);
                        }
                        if pages.is_empty() {
                            assert_eq!(page.len(), budget.min(224) as usize);
                            assert_eq!(resume.is_some(), budget > 224);
                        }
                        rows.extend(page);
                        pages.push((resume.clone(), summaries));
                        let Some(scanned) = resume else { break };
                        assert!(pages.len() < 4);
                        if desc {
                            assert!(scanned.lower_inclusive.as_slice() < range.get_end());
                            range.set_end(scanned.lower_inclusive);
                        } else {
                            assert!(scanned.upper_exclusive.as_slice() > range.get_start());
                            range.set_start(scanned.upper_exclusive);
                        }
                    }
                    // Reusing a request leaves the global cap to the SQL parent.
                    let mut expected: Vec<_> = (0..400).map(|i| json!([i])).collect();
                    if desc {
                        expected.reverse();
                    }
                    if remaining || count <= 224 {
                        expected.truncate(count as usize);
                    }
                    assert_eq!(rows, expected);
                    (rows, pages)
                };
                assert_eq!(run(true), run(false));
            }
        }
    }
}

#[test]
fn limit_after_sparse_filter_keeps_scanned_range_and_warnings() {
    let id = "sparse-limit";
    let mut request = cast_request("sparse-limit-selection", false);
    request.mut_executors().push(pushed_limit(id, 300));
    let mut input = cast_rows();
    for (i, row) in input.iter_mut().enumerate() {
        if i % 3 == 1 {
            row[1] = Datum::Bytes(b"0".to_vec());
        }
    }
    input[110][1] = Datum::Bytes(b"1x".to_vec());
    let (store, range) = fixture_storage(&request, &input);
    for (paging, keys) in [(Some(128), None), (None, Some(128)), (None, None)] {
        let run = |enabled: bool| {
            let watch = observe(id);
            let sel = observe("sparse-limit-selection");
            let quota = Arc::new(MemoryQuota::new(64 << 20));
            let mut runner = build(
                request.clone(),
                store.clone(),
                range.clone(),
                paging,
                keys,
                enabled.then(|| quota.clone()),
            );
            let (response, resume) = block_on(runner.handle_request()).unwrap();
            drop(runner);
            assert_eq!(quota.in_use(), 0);
            let trace = watch.trace.lock().unwrap();
            assert_eq!(trace.opens.len(), usize::from(enabled));
            assert_eq!(trace.native, usize::from(!enabled));
            assert!(!response.has_error());
            let paged = paging.is_some() || keys.is_some();
            let delegated = enabled;
            assert_eq!(!sel.trace.lock().unwrap().opens.is_empty(), delegated);
            // Native Selection carries the third batch's count over to
            // the fourth (#126). It still only returns one warning.
            assert_eq!(
                response.get_warning_count(),
                if !enabled && !paged { 2 } else { 1 }
            );
            assert_eq!(response.get_warnings().len(), 1);
            let warning = &response.get_warnings()[0];
            assert_eq!(warning.get_code(), 1292);
            let message = "Truncated incorrect INTEGER value: '1x'";
            if delegated {
                assert_eq!(warning.get_msg(), message);
            } else {
                assert_eq!(warning.get_msg(), format!("evaluation failed: {message}"));
            }
            assert_eq!(resume.is_some(), paging.is_some() || keys.is_some());
            Page {
                resume,
                chunks: response
                    .get_chunks()
                    .iter()
                    .map(|c| c.get_rows_data().to_vec())
                    .collect(),
                warnings: vec![(warning.get_code(), warning.get_msg().to_owned())],
                summaries: response
                    .get_execution_summaries()
                    .iter()
                    .map(|s| (s.get_num_iterations(), s.get_num_produced_rows()))
                    .collect(),
            }
        };
        let mut native = run(false);
        let text = &mut native.warnings[0].1;
        *text = text.strip_prefix("evaluation failed: ").unwrap().to_owned();
        assert_eq!(run(true), native);
    }
}

#[test]
fn stream_callbacks_share_the_limit_and_byte_budget_does_not_split_it() {
    let id = "stream-limit";
    let request = dag(
        vec![
            scan(&[field(FieldTypeTp::LongLong, 20, 0)]),
            pushed_limit(id, 75),
        ],
        vec![0],
    );
    let input: Vec<_> = (0..100).map(|i| vec![Datum::I64(i)]).collect();
    let (store, range) = fixture_storage(&request, &input);
    let expected: Vec<_> = (0..75).map(|i| json!([i])).collect();
    for tasks in [1, 4] {
        for streaming in [false, true] {
            let run = |enabled: bool| {
                let watch = observe(id);
                let quota = Arc::new(MemoryQuota::new(64 << 20));
                let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
                    request.clone(),
                    vec![range.clone()],
                    store.clone(),
                    StubAccessor::none(),
                    Deadline::from_now(Duration::from_secs(300)),
                    32,
                    streaming,
                    None,
                    None,
                    (!streaming).then_some(1),
                    Arc::new(QuotaLimiter::default()),
                    TiforthOptions {
                        quota: enabled.then(|| quota.clone()),
                        task_count: NonZeroUsize::new(tasks).unwrap(),
                        ..TiforthOptions::default()
                    },
                )
                .unwrap();
                let mut delivered = Vec::new();
                if streaming {
                    let mut rows = vec![];
                    for stop in [32, 64, 75] {
                        let (packet, done) = block_on(runner.handle_streaming_request()).unwrap();
                        let (response, scanned) = packet.unwrap();
                        assert_eq!(done, stop == 75);
                        assert_eq!(response.get_warning_count(), 0);
                        let mut page = SelectResponse::default();
                        page.mut_chunks()
                            .push(protobuf::parse_from_bytes(response.get_data()).unwrap());
                        rows.extend(decode(&page, 1));
                        assert_eq!(rows.len(), stop);
                        delivered.push((scanned, response.get_output_counts().to_vec()));
                    }
                    assert_eq!(rows, expected);
                } else {
                    let (packet, next) = block_on(runner.handle_request()).unwrap();
                    assert!(next.is_none());
                    assert_eq!(decode(&packet, 1), expected);
                }
                drop(runner);
                assert_eq!(quota.in_use(), 0);
                let trace = watch.trace.lock().unwrap();
                assert_eq!(trace.native, usize::from(!enabled));
                assert_eq!(trace.opens.len(), usize::from(enabled));
                if enabled {
                    assert_eq!(trace.finishes, 1);
                }
                delivered
            };
            assert_eq!(run(true), run(false));
        }
    }
}
