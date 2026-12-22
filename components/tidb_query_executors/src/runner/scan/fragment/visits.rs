// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Real operators on a batch handed over by a native child. The order in
//! which rows are visited need not be the physical order of the columns.
use tidb_query_datatype::codec::{batch::LazyBatchColumnVec, data_type::VectorValue};

use super::*;
use crate::{tiforth_stream::linear::Builder, util::mock_executor::MockExecutor};

struct Case {
    id: &'static str,
    physical: Vec<[Option<i64>; 2]>,
    visits: Vec<usize>,
    add: bool,
    limit: Option<usize>,
    native_limit: bool,
}

impl Case {
    fn run(&self) -> (Vec<Datum>, Option<String>) {
        let fields = vec![field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty()); 2];
        let config = Arc::new(EvalConfig::default());
        let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
        let plus = |slot, n| {
            let mut expr = call(ScalarFuncSig::PlusInt, column(slot, &fields), literal(n));
            expr.mut_field_type().set_flen(20);
            expr
        };
        let filter = selection(vec![call(ScalarFuncSig::GtInt, plus(1, 1), literal(0))]);
        let second = if self.add {
            plus(0, 17)
        } else {
            call(ScalarFuncSig::LtInt, column(0, &fields), literal(64))
        };
        let projection = project(vec![column(0, &fields), second]);
        let output_id = format!("{}-project", self.id);
        let watch = observe(self.id);
        let output = observe(&output_id);
        let quota = Arc::new(MemoryQuota::new(1 << 20));
        let memory = OperatorMemory::from(quota.clone());
        let values = |i: usize| {
            VectorValue::Int(
                self.physical
                    .iter()
                    .map(|row| row[i])
                    .collect::<Vec<_>>()
                    .into(),
            )
        };
        let source = MockExecutor::new(
            fields.clone(),
            vec![BatchExecuteResult {
                physical_columns: LazyBatchColumnVec::from(vec![values(0), values(1)]),
                logical_rows: self.visits.clone(),
                warnings: EvalWarnings::default(),
                is_drained: Ok(BatchExecIsDrain::Drain),
            }],
        );
        let mut builder = Builder::new(
            &fields,
            config.clone(),
            memory.host(),
            NonZeroUsize::new(2).unwrap(),
        );
        let binding = builder
            .selection(
                1,
                self.id,
                filter.get_selection(),
                config.clone(),
                &settings,
            )
            .unwrap();
        assert!(matches!(binding, Binding::Bound(())));
        let plan = crate::tiforth_projection::Plan::bind_for_runner(
            projection.get_projection(),
            &fields,
            memory,
            config.clone(),
            &settings,
            &output_id,
        )
        .unwrap()
        .into_option()
        .expect("bind the computed projection");
        builder.projection(2, &output_id, plan, projection.get_projection().get_exprs());
        if let Some(n) = self.limit {
            if !self.native_limit {
                builder.limit(3, "limit-visits", n as u64, false);
            }
        }
        let capture = RouteCapture::new(self.id.into(), "after-cut".into());
        let mut dag = vec![scan(&fields), filter, projection];
        if let Some(n) = self.limit {
            let mut limit = Executor::default();
            limit.set_tp(ExecType::TypeLimit);
            limit.mut_limit().set_limit(n as u64);
            dag.push(limit);
        }
        let routes = Routes::new(true, Some((capture.clone(), &dag)));
        let stream = builder.finish(source, None, &routes).unwrap();
        let opened = capture.take();
        let width = if self.limit.is_some() && !self.native_limit {
            3
        } else {
            2
        };
        assert_eq!(opened.len(), width);
        for (i, route) in opened.iter().enumerate() {
            assert_eq!(route["engine"], "tiforth");
            assert_eq!(route["plan_id"], format!("after-cut/{}", i + 1));
            if i + 1 < width {
                assert_eq!(route["folded_into"], format!("after-cut/{width}"));
            } else {
                assert!(route.get("folded_into").is_none());
            }
        }
        let schema = stream.schema().to_vec();
        let result = if self.native_limit {
            let mut native =
                crate::BatchLimitExecutor::new(stream, self.limit.unwrap(), false).unwrap();
            block_on(native.next_batch(128))
        } else {
            let mut stream = stream;
            block_on(stream.next_batch(128))
        };
        assert_eq!(quota.in_use(), 0);
        let mut encoded = Vec::new();
        if !result.logical_rows.is_empty() {
            result
                .physical_columns
                .encode(
                    &result.logical_rows,
                    &[0, 1],
                    &schema,
                    &mut encoded,
                    &mut EvalContext::default(),
                )
                .unwrap();
        }
        let rows = prefix_chunks(&[encoded]);
        let error = match result.is_drained {
            Ok(BatchExecIsDrain::Drain) => None,
            Err(err) => {
                let ErrorInner::Evaluate(e) = *err.0 else {
                    panic!("expected a SQL error")
                };
                assert_eq!(e.code(), 1690);
                Some(e.to_string())
            }
            other => panic!("expected one terminal batch, got {other:?}"),
        };
        let filter_trace = watch.trace.lock().unwrap();
        let output_trace = output.trace.lock().unwrap();
        assert_eq!(filter_trace.child_demands, [128]);
        if !self.add {
            assert_eq!(filter_trace.gathers, [(2, vec![1, 0, 1])]);
        }
        assert_eq!(result.warnings.warning_cnt, 0);
        // At a native cut the child has already reported its own error.
        // Inside BP the satisfied Limit prevents that report altogether.
        let reports = filter_trace
            .sql_conditions
            .iter()
            .chain(&output_trace.sql_conditions)
            .collect::<Vec<_>>();
        assert_eq!(
            reports.len(),
            usize::from(error.is_some() || self.native_limit),
            "{reports:?}"
        );
        if let Some(msg) = &error {
            assert_eq!(&reports[0].4, msg);
            assert_eq!(reports[0].2, 1690);
            assert_eq!(reports[0].3, "22003");
        }
        (rows, error)
    }

    fn check(&self, expected: Vec<Datum>, delta: Option<i64>) {
        let (rows, error) = self.run();
        assert_eq!(
            rows, expected,
            "lost a visit or exposed rows beyond the first error"
        );
        assert_eq!(
            error,
            delta.map(|n| format!("BIGINT value is out of range in '(Column#0 + {n})'"))
        );
    }
}

#[test]
fn native_cut_preserves_every_visit_through_filter_and_projection() {
    for (middle, expected) in [
        (0, vec![74, 0, 1, 1, 74, 0]),
        (-1, vec![74, 0, 74, 0]),
        (i64::MAX, vec![74, 0]),
    ] {
        let case = Case {
            id: "gather-at-native-cut",
            physical: vec![
                [None, Some(i64::MAX)],
                [Some(1), Some(middle)],
                [None, None],
                [None, None],
                [Some(74), Some(0)],
            ],
            visits: vec![4, 1, 4],
            add: false,
            limit: None,
            native_limit: false,
        };
        case.check(
            expected.into_iter().map(Datum::I64).collect(),
            (middle == i64::MAX).then_some(1),
        );
    }
}

#[test]
fn only_the_first_reachable_overflow_is_reported() {
    for (filter, projection, delta) in [(70, 66, 17), (66, 70, 1)] {
        let mut case = Case {
            id: "competing-overflows",
            physical: (0..128)
                .map(|i| {
                    [
                        Some(if i == projection { i64::MAX } else { i }),
                        Some(if i == filter { i64::MAX } else { -(i % 2) }),
                    ]
                })
                .collect(),
            visits: (0..128).collect(),
            add: true,
            limit: None,
            native_limit: false,
        };
        let before = || {
            (0..66)
                .step_by(2)
                .flat_map(|i| [Datum::I64(i), Datum::I64(i + 17)])
                .collect()
        };
        case.check(before(), Some(delta));
        for native in [false, true] {
            case.native_limit = native;
            for n in [33, 34] {
                case.limit = Some(n);
                case.check(before(), (n == 34).then_some(delta));
            }
        }
    }
}

// Force the scan's i32 offset boundary after every two 2-byte cells.
// A storage failure on page two invalidates this entire batch, including
// the page-one survivors, even at a native cut below the response writer.
#[test]
fn first_use_spans_all_arrow_parts_before_exposing_any_survivors() {
    use crate::{
        tiforth_direct::{DirectChain, DirectColumns},
        tiforth_scan::ArrowSink,
    };
    for (visits, expected) in [
        (vec![0, 1, 3, 4], vec![0, 1, 4]),
        (vec![4, 1, 4, 3, 0], vec![4, 1, 4, 0]),
    ] {
        for bad_kept in [false, true] {
            let mut text = field(FieldTypeTp::VarString, 16, 0, FieldTypeFlag::BINARY);
            text.set_charset("binary".into());
            let fields = vec![
                text,
                field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty()),
            ];
            let config = Arc::new(EvalConfig::default());
            let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
            let filter = selection(vec![
                not_null(ScalarFuncSig::StringIsNull, 0, &fields),
                call(ScalarFuncSig::GtInt, column(1, &fields), literal(0)),
                call(ScalarFuncSig::LtInt, column(1, &fields), literal(9)),
            ]);
            let quota = Arc::new(MemoryQuota::new(1 << 20));
            let memory = OperatorMemory::from(quota.clone());
            let capture = RouteCapture::new("split".into(), "parts".into());
            {
                let mut columns = LazyBatchColumnVec::from(
                    (0..2)
                        .map(|_| {
                            tidb_query_datatype::codec::batch::LazyBatchColumn::raw_with_capacity(5)
                        })
                        .collect::<Vec<_>>(),
                );
                for column in columns.as_mut_slice() {
                    column.mut_raw().push_empty_n(5);
                }
                let source = MockExecutor::new(
                    fields.clone(),
                    vec![BatchExecuteResult {
                        physical_columns: columns,
                        logical_rows: visits.clone(),
                        warnings: EvalWarnings::default(),
                        is_drained: Ok(BatchExecIsDrain::Drain),
                    }],
                );
                let mut builder = Builder::new(
                    &fields,
                    config.clone(),
                    memory.host(),
                    NonZeroUsize::new(2).unwrap(),
                );
                let bound = builder
                    .selection(
                        1,
                        "first-use-split",
                        filter.get_selection(),
                        config.clone(),
                        &settings,
                    )
                    .unwrap();
                assert!(matches!(bound, Binding::Bound(())));
                let handle = DirectColumns::default();
                let mut chain = DirectChain::new(handle.clone());
                let mut stream = builder
                    .finish(source, Some(&mut chain), &Routes::new(true, None))
                    .unwrap();
                chain.replace(Vec::new(), false).unwrap();
                chain.finish(&fields, None);
                let mut sink = handle
                    .sink(memory.host(), Some(capture.clone()))
                    .with_part_limit(4);
                sink.begin_page(5);
                for i in 0..5 {
                    if i == 3 && !bad_kept {
                        sink.push_null(0).unwrap();
                    } else {
                        sink.push_v2(0, b"ab").unwrap();
                    }
                    if i == 3 || i == 2 {
                        sink.push_datum(1, &[datum::COMPACT_BYTES_FLAG, 2, b'x'])
                            .unwrap();
                    } else {
                        sink.push_int(1, 1).unwrap();
                    }
                }
                assert!(
                    sink.publish(5, &mut EvalContext::new(config.clone()))
                        .is_none()
                );
                let out = block_on(stream.next_batch(32));
                if bad_kept {
                    assert!(out.logical_rows.is_empty());
                    assert!(
                        format!("{:?}", out.is_drained.unwrap_err())
                            .contains("Unsupported datum flag 2")
                    );
                } else {
                    out.is_drained.unwrap();
                    assert_eq!(out.logical_rows, expected);
                    let direct = handle.take(5).unwrap().unwrap();
                    assert!(direct.split());
                    assert_eq!(
                        direct.demand.as_ref().unwrap().decoded,
                        [(0, 0), (0, 1), (0, 3), (0, 4), (1, 0), (1, 1), (1, 4)]
                    );
                }
            }
            let receipts = capture.take_boundary();
            assert_eq!(receipts.len(), 1);
            assert_eq!(receipts[0].rows, 5);
            if !bad_kept {
                assert_eq!(receipts[0].bytes, 30);
            }
            assert_eq!(quota.in_use(), 0);
        }
    }
}

// Re-enter an earlier Arrow part before revisiting a NULL in a later
// part. A page-local offset is not the dense index handed back by BP.
#[test]
fn receipt_follows_survivors_across_scan_parts() {
    use crate::{
        tiforth_direct::{DirectChain, DirectColumns},
        tiforth_scan::ArrowSink,
    };
    let mut text = field(FieldTypeTp::VarString, 16, 0, FieldTypeFlag::BINARY);
    text.set_charset("binary".into());
    let fields = vec![
        text,
        field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::NOT_NULL),
    ];
    let filter = selection(vec![
        not_null(ScalarFuncSig::StringIsNull, 0, &fields),
        call(
            ScalarFuncSig::NullEqInt,
            column(1, &fields),
            column(1, &fields),
        ),
    ]);
    for limit in [3, 4] {
        let quota = Arc::new(MemoryQuota::new(1 << 20));
        let memory = OperatorMemory::from(quota.clone());
        {
            let config = Arc::new(EvalConfig::default());
            let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
            let mut columns = LazyBatchColumnVec::from(
                (0..2)
                    .map(|_| {
                        tidb_query_datatype::codec::batch::LazyBatchColumn::raw_with_capacity(5)
                    })
                    .collect::<Vec<_>>(),
            );
            for column in columns.as_mut_slice() {
                column.mut_raw().push_empty_n(5);
            }
            let source = MockExecutor::new(
                fields.clone(),
                vec![BatchExecuteResult {
                    physical_columns: columns,
                    logical_rows: vec![4, 0, 4, 3, 3],
                    warnings: EvalWarnings::default(),
                    is_drained: Ok(BatchExecIsDrain::Drain),
                }],
            );
            let mut builder = Builder::new(
                &fields,
                config.clone(),
                memory.host(),
                NonZeroUsize::new(2).unwrap(),
            );
            let bound = builder
                .selection(
                    1,
                    "split",
                    filter.get_selection(),
                    config.clone(),
                    &settings,
                )
                .unwrap();
            assert!(matches!(bound, Binding::Bound(())));
            builder.limit(2, "prefix", limit, false);
            let handle = DirectColumns::default();
            let mut chain = DirectChain::new(handle.clone());
            let mut stream = builder
                .finish(source, Some(&mut chain), &Routes::new(true, None))
                .unwrap();
            chain.replace(Vec::new(), false).unwrap();
            chain.finish(&fields, None);
            let mut sink = handle.sink(memory.host(), None).with_part_limit(4);
            sink.begin_page(5);
            for i in 0..5 {
                sink.push_v2(0, b"ab").unwrap();
                if i == 3 {
                    sink.push_null(1).unwrap();
                } else {
                    sink.push_int(1, i).unwrap();
                }
            }
            assert!(sink.publish(5, &mut EvalContext::new(config)).is_none());
            let output = block_on(stream.next_batch(32));
            if limit == 3 {
                assert_eq!(output.is_drained.unwrap(), BatchExecIsDrain::Drain);
                assert_eq!(output.logical_rows, [4, 0, 4]);
                assert!(handle.take(5).unwrap().unwrap().split());
            } else {
                let err = output.is_drained.unwrap_err().to_string();
                assert!(err.contains("NullabilityViolation"), "{err}");
            }
        }
        assert_eq!(quota.in_use(), 0);
    }
}
