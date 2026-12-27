// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Inspect a real DAG, including BP task calls. A successful bind at each
//! physical node alone cannot distinguish one pipeline from three wrappers.
use std::{num::NonZeroUsize, sync::Weak};

use super::*;
use crate::tiforth_projection_test::observe;

fn chain(
    id: &str,
    source: Executor,
    fields: &[FieldType],
    condition: Expr,
    key: usize,
    encode: EncodeType,
) -> DagRequest {
    let mut filter = selection(vec![condition]);
    filter.set_executor_id(id.to_owned());
    let mut plus = call(ScalarFuncSig::PlusInt, column(key, fields), literal(1));
    plus.mut_field_type().set_flen(20);
    let mut projection = project(vec![
        column(key, fields),
        call(ScalarFuncSig::LtInt, plus, literal(128)),
    ]);
    projection.set_executor_id(format!("{id}-projection"));
    let mut limit = Executor::default();
    limit.set_tp(ExecType::TypeLimit);
    limit.mut_limit().set_limit(ROWS as u64);
    dag(vec![source, filter, projection, limit], vec![0, 1], encode)
}

fn compare(
    id: &str,
    request: &DagRequest,
    entries: &[(Vec<u8>, Vec<u8>)],
    range: KeyRange,
    budget: Budget,
    expected: u64,
) -> Vec<Page> {
    let width = request.get_executors().len();
    let native = run_pages(
        request,
        entries,
        range.clone(),
        budget,
        TiforthOptions::default(),
    );
    assert!(native.iter().all(|p| p.error.is_none()), "{native:?}");
    assert_eq!(native.iter().flat_map(|p| &p.scanned).sum::<i64>(), ROWS);
    assert_eq!(
        native.iter().map(|p| p.summaries[width - 1].1).sum::<u64>(),
        expected
    );
    let capture = RouteCapture::new("fragment".into(), id.into());
    let pages = run_pages(
        request,
        entries,
        range,
        budget,
        TiforthOptions {
            quota: Some(Arc::new(MemoryQuota::new(64 << 20)).into()),
            capture: Some(capture.clone()),
        },
    );
    assert_eq!(pages, native, "{id} {budget:?}");
    let routes = capture.take();
    assert_eq!(routes.len(), width * pages.len());
    for opened in routes.chunks_exact(width) {
        assert_eq!(opened[0]["engine"], "host");
        for (slot, node) in opened.iter().enumerate().skip(1) {
            assert_eq!(node["plan_id"], format!("{id}/{slot}"));
            assert_eq!(node["engine"], "tiforth", "{node}");
            if slot == width - 1 {
                assert!(node.get("folded_into").is_none());
            } else {
                assert_eq!(node["folded_into"], opened[width - 1]["plan_id"]);
            }
        }
    }
    let closes = capture.take_records();
    assert_eq!(closes.len(), pages.len());
    for close in &closes {
        assert_eq!(close["record"], "close");
        assert_eq!(close["plan_id"], format!("{id}/{}", width - 1));
        for (edge, pages) in [("imports", "import_pages"), ("exports", "export_pages")] {
            assert_eq!(close[edge], u64::from(close[pages].as_u64().unwrap() > 0));
        }
    }
    let receipts = capture.take_boundary();
    for (direction, field) in [("in", "import_pages"), ("out", "export_pages")] {
        let converted = closes
            .iter()
            .map(|close| close[field].as_u64().unwrap())
            .sum::<u64>();
        assert_eq!(
            converted,
            receipts.iter().filter(|r| r.direction == direction).count() as u64,
            "{id} {direction}"
        );
    }
    assert!(receipts.iter().all(|r| matches!(r.direction, "in" | "out")));
    for (direction, count) in [("in", ROWS as u64), ("out", expected)] {
        assert_eq!(
            receipts
                .iter()
                .filter(|r| r.direction == direction)
                .map(|r| r.rows)
                .sum::<u64>(),
            count,
            "{id} {budget:?} {direction}",
        );
    }
    pages
}

/// A request runs on one task here, so the test asks the Builder for two:
/// both must run the pipes one bind made.
#[test]
fn two_tasks_share_the_bound_scan_pipeline() {
    let id = "streaming-table";
    let fields = fields();
    let keep = call(ScalarFuncSig::LtInt, column(5, &fields), literal(0));
    let request = chain(
        id,
        scan(&fields),
        &fields,
        keep,
        HANDLE,
        EncodeType::TypeChunk,
    );
    let nodes = request.get_executors();
    let selection = observe(id);
    let projection = observe(nodes[2].get_executor_id());
    let probe = crate::tiforth_stream::probe::Watch::default();
    selection.trace.lock().unwrap().stream = Some(probe.clone());

    let config = Arc::new(EvalConfig::default());
    let source = build_executors::<_, ApiV1>(
        nodes[..1].to_vec(),
        &[],
        FixtureStorage::from(table_entries(&fields)),
        StubAccessor::none(),
        vec![table_range()],
        config.clone(),
        false,
        TiforthOptions::default(),
    )
    .unwrap();
    let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
    let statement = crate::tiforth_resolved::RequestStatement::new(settings);
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let memory = OperatorMemory::from(quota.clone());
    let two = NonZeroUsize::new(2).unwrap();
    let mut builder = Builder::new(source.schema(), config, memory.host(), two);
    let bound = builder
        .selection(1, id, nodes[1].get_selection(), &statement)
        .unwrap();
    assert!(matches!(bound, Binding::Bound(())));
    let bound = builder
        .projection(
            2,
            nodes[2].get_executor_id(),
            nodes[2].get_projection(),
            &statement,
        )
        .unwrap();
    assert!(matches!(bound, Binding::Bound(())));
    builder.plain_limit(3, "", nodes[3].get_limit().get_limit(), false);
    let mut stream = builder
        .finish(source, None, &Routes::new(true, None))
        .unwrap();

    let mut ctx = EvalContext::default();
    let mut bytes = Vec::new();
    // The four pages hold 80, 80, 80 and 60 scanned rows.
    for last in [false, false, false, true] {
        let batch = block_on(stream.next_batch(80));
        assert_eq!(batch.is_drained.unwrap().stop(), last);
        batch
            .physical_columns
            .encode(
                &batch.logical_rows,
                &[0, 1],
                stream.schema(),
                &mut bytes,
                &mut ctx,
            )
            .unwrap();
    }
    let expected: Vec<_> = (0..ROWS)
        .filter(|&i| matches!(value(i, 5), Datum::I64(n) if n < 0))
        .flat_map(|i| {
            let below = handle(i) + 1 < 128;
            [Datum::I64(handle(i)), Datum::I64(i64::from(below))]
        })
        .collect();
    assert_eq!(prefix_chunks(&[bytes]), expected);
    drop(stream);
    assert_eq!(quota.in_use(), 0);

    let trace = selection.trace.lock().unwrap();
    let tasks: Vec<_> = trace.input_layouts.iter().map(|(task, _)| *task).collect();
    let observed = probe.lock().unwrap();
    let projection = projection.trace.lock().unwrap();
    let calls = projection.resolved_arguments.iter().map(|(call, _)| *call);
    assert!(calls.eq([ScalarFuncSig::PlusInt, ScalarFuncSig::LtInt]));
    assert_eq!(trace.selection_fragments.len(), 1);
    assert_eq!(trace.selection_fragments[0].0, 2);
    assert_eq!(
        trace.selection_fragments[0].1,
        ["selection and projection", "limit"],
        "the stages must share one compiled pipeline",
    );
    assert_eq!(tasks, [0, 1, 0, 1]);
    for name in ["selection and projection", "limit"] {
        let mut calls = observed.calls.iter().filter(|(_, op, _)| op == name);
        let (first, _, shared) = calls.next().unwrap();
        let mut both = false;
        for (task, _, pipe) in calls {
            both |= first != task;
            assert!(Weak::ptr_eq(shared, pipe), "{name} was rebound");
        }
        assert!(both, "only one task ran {name}");
    }
}

#[test]
fn a_sparse_index_resumes_after_the_scanned_batch_in_both_directions() {
    // The index order is 0..ROWS. At both ends the first 32 scanned keys
    // have no survivors. The handle is positive on every second interior row.
    let fields = vec![field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty()); 2];
    let mut ctx = EvalContext::default();
    let entries: Vec<_> = (0..ROWS)
        .map(|i| {
            let handle = if (40..260).contains(&i) && i % 2 == 0 {
                i
            } else {
                -i - 1
            };
            let key = datum::encode_key(&mut ctx, &[Datum::I64(i), Datum::I64(handle)]).unwrap();
            (table::encode_index_seek_key(TABLE, INDEX, &key), vec![b'0'])
        })
        .collect();
    let mut fragments = Vec::new();
    for desc in [true, false] {
        for encode in [EncodeType::TypeChunk, EncodeType::TypeDefault] {
            for (rows, keys, bytes) in [
                (Some(11), None, None),
                (None, Some(31), None),
                (None, None, Some(1)),
                (Some(11), Some(100), Some(1)),
            ] {
                let id = "streaming-index";
                let mut scan = index_scan(&fields);
                scan.mut_idx_scan().set_desc(desc);
                let keep = call(ScalarFuncSig::GtInt, column(1, &fields), literal(0));
                let mut request = chain(id, scan, &fields, keep, 0, encode);
                if bytes.is_some() {
                    // A byte-only resume cannot restore LIMIT's state.
                    // The native request drops this budget with LIMIT.
                    assert!(!can_resume_by_scanned_range_only(request.get_executors()));
                    request.mut_executors().pop().unwrap();
                    assert!(can_resume_by_scanned_range_only(request.get_executors()));
                }
                let width = request.get_executors().len();
                let selection = observe(id);
                let pages = compare(
                    id,
                    &request,
                    &entries,
                    index_range(),
                    Budget { rows, keys, bytes },
                    110,
                );
                assert!(
                    pages.len() >= 4,
                    "desc={desc} rows={rows:?} keys={keys:?} bytes={bytes:?}: {pages:?}"
                );
                assert!(pages[..3].iter().all(|p| p.resume.is_some()));
                assert!(pages.last().unwrap().resume.is_none());
                if keys == Some(31) || bytes.is_some() {
                    assert_eq!(pages[0].scanned, [32]);
                    assert!(pages[0].chunks.is_empty());
                    assert_eq!(pages[0].summaries[width - 1], (1, 0));
                }
                let trace = selection.trace.lock().unwrap();
                assert_eq!(trace.selection_fragments.len(), pages.len());
                for (tasks, pipes) in &trace.selection_fragments {
                    assert_eq!(*tasks, 1);
                    fragments.push((width, pipes.clone()));
                }
            }
        }
    }
    for (width, pipes) in fragments {
        assert_eq!(
            pipes,
            &["selection and projection", "limit"][..width - 2],
            "one compiled pipeline per resumed index request",
        );
    }
}

#[test]
fn every_limit_and_top_n_joins_the_fragment_of_its_scan() {
    // The rank at row 32 continues into the next batch. A partitioned
    // limit needs the same key as Selection even though the root does not.
    let fields = vec![field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty()); 3];
    let mut ctx = EvalContext::default();
    let entries: Vec<_> = (0..96)
        .map(|i| {
            let values = [Datum::I64(i / 40), Datum::I64(i), Datum::I64(1000 - i)];
            let key = datum::encode_key(&mut ctx, &values).unwrap();
            (table::encode_index_seek_key(TABLE, INDEX, &key), vec![b'0'])
        })
        .collect();
    let by = |slot, desc| {
        let mut key = tipb::ByItem::default();
        key.set_expr(column(slot, &fields));
        key.set_desc(desc);
        key
    };
    let mut ordinary = Executor::default();
    ordinary.set_tp(ExecType::TypeLimit);
    ordinary.mut_limit().set_limit(32);
    let mut rank = ordinary.clone();
    rank.mut_limit()
        .mut_truncate_key_expr()
        .push(column(0, &fields));
    let mut partition = ordinary.clone();
    partition.mut_limit().set_limit(9);
    partition.mut_limit().mut_partition_by().push(by(0, false));
    let mut sorted = Executor::default();
    sorted.set_tp(ExecType::TypeTopN);
    sorted.mut_top_n().set_limit(9);
    sorted.mut_top_n().mut_partition_by().push(by(0, false));
    sorted.mut_top_n().mut_order_by().push(by(1, true));
    let filter = selection(vec![call(
        ScalarFuncSig::GeInt,
        column(0, &fields),
        literal(0),
    )]);
    let mut key = call(ScalarFuncSig::PlusInt, column(0, &fields), literal(1));
    key.mut_field_type().set_flen(20);
    // The key is a column of the scan, or a Projection computes it.
    let computed = project(vec![key, column(1, &fields), column(2, &fields)]);
    for ((id, middle, count), below) in [
        ("ordinary", ordinary, 32),
        ("rank", rank, 40),
        ("partition", partition, 27),
        ("partition-sort", sorted, 27),
    ]
    .into_iter()
    .flat_map(|case| [(case.clone(), &filter), (case, &computed)])
    {
        let output = project(vec![column(2, &fields), column(1, &fields)]);
        // Native reads a partitioned input in batches of full size, and a
        // LIMIT returns the rows of a partition in no order.
        let partitioned = id.starts_with("partition");
        let encoding = [EncodeType::TypeChunk, EncodeType::TypeDefault][usize::from(partitioned)];
        let request = dag(
            vec![index_scan(&fields), below.clone(), middle, output],
            vec![0, 1],
            encoding,
        );
        let mut native = pages(&request, &entries, index_range(), None, None, None);
        assert_eq!(native.len(), 1);
        assert!(native[0].error.is_none(), "{id} {native:?}");
        assert_eq!(native[0].summaries[3].1, count, "{id}");
        let capture = RouteCapture::new("scan-claims".into(), id.into());
        let mut enabled = pages(
            &request,
            &entries,
            index_range(),
            None,
            Some(Arc::new(MemoryQuota::new(64 << 20))),
            Some(capture.clone()),
        );
        let routes = capture.take();
        assert_eq!(routes.len(), 4);
        for route in &routes[1..] {
            assert_eq!(route["engine"], "tiforth", "{id} {route}");
        }
        if partitioned {
            for page in enabled.iter_mut().chain(&mut native) {
                page.summaries.iter_mut().for_each(|summary| summary.0 = 0);
                // Two INT cells of nine bytes each.
                page.chunks = page.chunks.concat().chunks(18).map(Vec::from).collect();
                page.chunks.sort_unstable();
            }
        }
        assert_eq!(enabled, native, "native key or output changed for {id}");
        let receipts = capture.take_boundary();
        assert!(receipts.iter().any(|r| r.direction == "in"), "{id}");
    }
}

/// Input is ordered by index key. Even rows survive, except that one
/// addition in the predicate overflows. The projection itself cannot fail.
fn overflow(
    id: &str,
    fault: i64,
    size: i64,
    limit: Option<u64>,
) -> (DagRequest, Vec<(Vec<u8>, Vec<u8>)>) {
    let fields = vec![field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty()); 3];
    let mut ctx = EvalContext::default();
    let entries = (0..size)
        .map(|i| {
            let n = if i == fault {
                i64::MAX
            } else if i % 2 == 0 {
                0
            } else {
                -1
            };
            let values = [Datum::I64(i), Datum::I64(n), Datum::I64(i + 1)];
            let key = datum::encode_key(&mut ctx, &values).unwrap();
            (table::encode_index_seek_key(TABLE, INDEX, &key), vec![b'0'])
        })
        .collect();
    let mut plus = call(ScalarFuncSig::PlusInt, column(1, &fields), literal(1));
    plus.mut_field_type().set_flen(20);
    let mut filter = selection(vec![call(ScalarFuncSig::GtInt, plus, literal(0))]);
    filter.set_executor_id(id.into());
    let projection = project(vec![
        column(0, &fields),
        call(ScalarFuncSig::LtInt, column(0, &fields), literal(64)),
    ]);
    let mut nodes = vec![index_scan(&fields), filter, projection];
    if let Some(count) = limit {
        let mut node = Executor::default();
        node.set_tp(ExecType::TypeLimit);
        node.mut_limit().set_limit(count);
        nodes.push(node);
    }
    (dag(nodes, vec![0, 1], EncodeType::TypeDefault), entries)
}

fn prefix_chunks(chunks: &[Vec<u8>]) -> Vec<Datum> {
    chunks
        .iter()
        .flat_map(|chunk| datum::decode(&mut chunk.as_slice()).unwrap())
        .collect()
}

fn prefix_values(stop: i64) -> Vec<Datum> {
    (0..stop)
        .step_by(2)
        .flat_map(|i| [Datum::I64(i), Datum::I64(i64::from(i < 64))])
        .collect()
}

#[test]
fn next_batch_delivers_the_rows_before_a_predicate_error() {
    let id = "prefix-direct";
    for fault in [70, 0, 64, 127] {
        let (request, entries) = overflow(id, fault, 128, None);
        let watch = observe(id);
        let capture = RouteCapture::new(id.into(), id.into());
        let quota = Arc::new(MemoryQuota::new(64 << 20));
        let mut tree = build_executors::<_, ApiV1>(
            request.get_executors().to_vec(),
            &[],
            FixtureStorage::from(entries),
            StubAccessor::none(),
            vec![index_range()],
            Arc::new(EvalConfig::default()),
            false,
            TiforthOptions {
                quota: Some(quota.clone().into()),
                capture: Some(capture.clone()),
            },
        )
        .unwrap();
        let routes = capture.take();
        assert_eq!(routes.len(), 3);
        assert_eq!(routes[1]["engine"], "tiforth", "{routes:?}");
        assert_eq!(routes[2]["engine"], "tiforth", "{routes:?}");
        let batch = block_on(tree.next_batch(128));
        let mut ctx = EvalContext::default();
        let mut bytes = Vec::new();
        if !batch.logical_rows.is_empty() {
            batch
                .physical_columns
                .encode(
                    &batch.logical_rows,
                    &[0, 1],
                    tree.schema(),
                    &mut bytes,
                    &mut ctx,
                )
                .unwrap();
        }
        assert!(capture.take_records().is_empty());
        drop(tree);
        let closed = capture.take_records();
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0]["import_pages"], 1);
        assert_eq!(closed[0]["export_pages"], u64::from(fault > 0));
        assert_eq!(quota.in_use(), 0);
        assert_eq!(watch.trace.lock().unwrap().child_demands, [128]);
        assert_eq!(batch.warnings.warning_cnt, 0);
        let error = batch.is_drained.unwrap_err();
        let ErrorInner::Evaluate(error) = *error.0 else {
            panic!("expected a SQL error")
        };
        assert_eq!(error.code(), 1690);
        assert_eq!(
            prefix_chunks(&[bytes]),
            prefix_values(fault),
            "next_batch lost the prefix before overflow at {fault}",
        );
    }
}

#[test]
fn limit_can_settle_only_an_error_after_the_rows_it_needs() {
    // The third runner batch starts at 96. The overflow is 70 positions in.
    let id = "prefix-limit";
    for count in [83, 84] {
        let (request, entries) = overflow(id, 166, 224, Some(count));
        let watch = observe(id);
        let capture = RouteCapture::new(id.into(), id.into());
        let pages = run_pages(
            &request,
            &entries,
            index_range(),
            Budget::default(),
            TiforthOptions {
                quota: Some(Arc::new(MemoryQuota::new(64 << 20)).into()),
                capture: Some(capture.clone()),
            },
        );
        let routes = capture.take();
        assert_eq!(routes.len(), 4);
        assert!(
            routes[1..].iter().all(|r| r["engine"] == "tiforth"),
            "{routes:?}"
        );
        let closed = capture.take_records();
        assert_eq!(closed.len(), 1);
        assert_eq!(closed[0]["plan_id"], format!("{id}/3"));
        assert_eq!(closed[0]["import_pages"], 3);
        assert_eq!(closed[0]["export_pages"], if count == 83 { 3 } else { 2 });
        assert_eq!(watch.trace.lock().unwrap().child_demands, [32, 64, 128]);
        assert_eq!(pages.len(), 1);
        if count == 83 {
            assert_eq!(
                pages[0].error, None,
                "LIMIT did not settle the later overflow"
            );
            assert!(pages[0].warnings.is_empty());
            assert_eq!(prefix_chunks(&pages[0].chunks), prefix_values(166));
        } else {
            assert!(
                pages[0]
                    .error
                    .as_ref()
                    .is_some_and(|s| s.starts_with("1690: "))
            );
        }
    }
}

#[test]
fn an_empty_scan_still_closes_the_open_pipeline() {
    let id = "empty-close";
    let (request, entries) = overflow(id, 0, 0, None);
    let capture = RouteCapture::new(id.into(), "empty".into());
    let result = run_pages(
        &request,
        &entries,
        index_range(),
        Budget::default(),
        TiforthOptions {
            quota: Some(Arc::new(MemoryQuota::new(64 << 20)).into()),
            capture: Some(capture.clone()),
        },
    );
    assert_eq!(result.len(), 1);
    assert!(result[0].error.is_none());
    let records = capture.take_records();
    assert_eq!(records.len(), 4);
    assert_eq!(records[3]["record"], "close");
    assert_eq!(records[3]["plan_id"], "empty/2");
    for field in [
        "imports",
        "exports",
        "import_pages",
        "export_pages",
        "import_ns",
        "export_ns",
    ] {
        assert_eq!(records[3][field], 0);
    }
}

mod visits;
mod warnings;
