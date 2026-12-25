// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! LIMIT can settle a pending error, but warnings from evaluated rows
//! still count. Limit the returned details only after combining the stages.
use tidb_query_datatype::expr::Flag;

use super::*;

#[test]
fn limit_keeps_warnings_from_the_evaluated_batch_and_caps_only_details() {
    let int = field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty());
    let mut text = field(FieldTypeTp::VarString, 16, 0, FieldTypeFlag::BINARY);
    text.set_charset("binary".to_owned());
    let fields = [int.clone(), text.clone(), text, int.clone(), int];
    let cast = |slot| {
        let mut expr = Expr::default();
        expr.set_tp(ExprType::ScalarFunc);
        expr.set_sig(ScalarFuncSig::CastStringAsInt);
        expr.set_field_type(field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::BINARY));
        expr.mut_children().push(column(slot, &fields));
        expr
    };
    let mut filter = selection(vec![cast(1)]);
    filter.set_executor_id("warning-filter".into());
    let mut plus = call(ScalarFuncSig::PlusInt, column(3, &fields), literal(1));
    plus.mut_field_type().set_flen(20);
    let mut projection = project(vec![plus, cast(2)]);
    projection.set_executor_id("warning-project".into());

    // Row zero warns in both expressions. Row two fails the predicate
    // and must never reach the projection. The last row can overflow.
    for fault in [false, true] {
        let physical = [
            (0, "1s", "11p", 0, 1),
            (1, "1", "12p", 1, 2),
            (2, "0", "13p", 2, 3),
            (3, "1", "14p", 3, 4),
            (4, "1", "15", if fault { i64::MAX } else { 4 }, 5),
        ];
        let mut ctx = EvalContext::default();
        let entries: Vec<_> = physical
            .iter()
            .map(|&(i, a, b, n, handle)| {
                let values = [
                    Datum::I64(i),
                    Datum::Bytes(a.as_bytes().to_vec()),
                    Datum::Bytes(b.as_bytes().to_vec()),
                    Datum::I64(n),
                    Datum::I64(handle),
                ];
                let key = datum::encode_key(&mut ctx, &values).unwrap();
                (table::encode_index_seek_key(TABLE, INDEX, &key), vec![b'0'])
            })
            .collect();
        for limit in [1, 4] {
            let mut stop = Executor::default();
            stop.set_tp(ExecType::TypeLimit);
            stop.mut_limit().set_limit(limit);
            for cap in [1, 2, 3, 8] {
                let flags = Flag::IN_SELECT_STMT | Flag::TRUNCATE_AS_WARNING;
                let mut config = EvalConfig::from_flag(flags);
                config.set_max_warning_cnt(cap);
                let watch = observe(filter.get_executor_id());
                let output = observe(projection.get_executor_id());
                let quota = Arc::new(MemoryQuota::new(64 << 20));
                let capture = RouteCapture::new("warnings".into(), "limit".into());
                let mut tree = build_executors::<_, ApiV1>(
                    vec![
                        index_scan(&fields),
                        filter.clone(),
                        projection.clone(),
                        stop.clone(),
                    ],
                    &[],
                    FixtureStorage::from(entries.clone()),
                    StubAccessor::none(),
                    vec![index_range()],
                    Arc::new(config),
                    false,
                    TiforthOptions {
                        quota: Some(quota.clone().into()),
                        capture: Some(capture.clone()),
                        task_count: NonZeroUsize::new(1).unwrap(),
                    },
                )
                .unwrap();
                let routes = capture.take();
                assert_eq!(routes.len(), 4);
                assert!(
                    routes[1..].iter().all(|node| node["engine"] == "tiforth"),
                    "{routes:?}"
                );
                for node in &routes[1..3] {
                    assert_eq!(node["folded_into"], routes[3]["plan_id"]);
                }
                let batch = block_on(tree.next_batch(32));
                let mut bytes = Vec::new();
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
                drop(tree);
                assert_eq!(quota.in_use(), 0);
                let rows = prefix_chunks(&[bytes]);
                let error = match batch.is_drained {
                    Ok(BatchExecIsDrain::Drain) => None,
                    Err(err) => {
                        let ErrorInner::Evaluate(e) = *err.0 else {
                            panic!("expected SQL error")
                        };
                        assert_eq!(e.code(), 1690);
                        Some(e.to_string())
                    }
                    other => panic!("expected one terminal batch, got {other:?}"),
                };
                let input = watch.trace.lock().unwrap();
                let projected = output.trace.lock().unwrap();
                let mut reports = input
                    .sql_conditions
                    .iter()
                    .chain(&projected.sql_conditions)
                    .collect::<Vec<_>>();
                reports.sort_by_key(|r| r.0);
                let details: Vec<_> = batch
                    .warnings
                    .warnings
                    .iter()
                    .map(|w| (w.get_code(), w.get_msg()))
                    .collect();
                assert_eq!(input.child_demands, [32]);
                assert_eq!(error.is_some(), fault && limit == 4);
                let expected = [1, 11, 2, 12, 4, 14, 5, 15].map(Datum::I64);
                let len = if fault { 3 } else { 4 };
                assert_eq!(rows, &expected[..2 * len.min(limit as usize)]);
                assert_eq!(batch.warnings.warning_cnt, 4, "{reports:?}");
                assert_eq!(
                    reports.len(),
                    4 + usize::from(error.is_some()),
                    "{reports:?}"
                );
                if let Some(msg) = &error {
                    let last = reports.last().unwrap();
                    assert_eq!(
                        (last.1.as_str(), last.2, last.3.as_str(), &last.4),
                        ("Error", 1690, "22003", msg)
                    );
                }
                let mut warnings = Vec::new();
                for (r, value) in reports.iter().zip(["1s", "11p", "12p", "14p"]) {
                    assert_eq!(
                        (r.1.as_str(), r.2, r.3.as_str()),
                        ("Warning", 1292, "22007")
                    );
                    assert_eq!(r.4, format!("Truncated incorrect INTEGER value: '{value}'"));
                    warnings.push((r.2, r.4.as_str()));
                }
                assert_eq!(details, &warnings[..cap.min(warnings.len())]);
            }
        }
    }
}
