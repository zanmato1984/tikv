// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use futures::executor::block_on;
use tidb_query_datatype::{FieldTypeTp, codec::data_type::VectorValue};
use tipb_helper::ExprDefBuilder;

use super::*;
use crate::util::mock_executor::{MockExecutor, MockScanExecutor};

fn plan(src: &impl BatchExecutor, n: NonZeroUsize) -> Builder {
    let memory =
        crate::tiforth_memory::host_memory(Arc::new(tikv_util::memory::MemoryQuota::new(1 << 20)));
    Builder::new(src.schema(), Arc::new(EvalConfig::default()), memory, n)
}

fn page(rows: Vec<usize>, end: Result<BatchExecIsDrain>) -> BatchExecuteResult {
    let mut warnings = EvalWarnings::default();
    warnings.warning_cnt = 1;
    BatchExecuteResult {
        physical_columns: LazyBatchColumnVec::with_columns_and_extra_common_handle_keys(
            vec![VectorValue::Int(vec![Some(3), None, Some(5)].into()).into()],
            Some(vec![vec![1], vec![2], vec![3]]),
        ),
        logical_rows: rows,
        warnings,
        is_drained: end,
    }
}

fn tasks() -> [NonZeroUsize; 2] {
    [NonZeroUsize::MIN, NonZeroUsize::new(4).unwrap()]
}

#[test]
fn only_scans_reduce_demand_including_zero() {
    for n in tasks() {
        for count in [0, 1, 5, 8, 9, u64::MAX] {
            for scan in [false, true] {
                let child =
                    MockScanExecutor::new((0..9).collect(), vec![FieldTypeTp::LongLong.into()]);
                let mut plan = plan(&child, n);
                plan.plain_limit(1, "", count, scan);
                let mut op = plan
                    .finish(
                        child.collect_summary(0),
                        None,
                        &crate::runner::routes::Routes::new(true, None),
                    )
                    .unwrap();
                let mut total = 0;
                loop {
                    let batch = block_on(op.next_batch(4));
                    total += batch.logical_rows.len();
                    if batch.is_drained.unwrap().stop() {
                        break;
                    }
                }
                assert_eq!(total, count.min(9) as usize);
                let mut stats = ExecuteStats::new(2);
                op.collect_exec_stats(&mut stats);
                let calls = total.div_ceil(4);
                let [input, output] = stats.summary_per_executor[..] else {
                    panic!()
                };
                assert_eq!(output.num_iterations, calls.max(1));
                assert_eq!(output.num_produced_rows, total);
                assert_eq!(
                    input.num_iterations,
                    if scan { calls } else { calls.max(1) }
                );
                assert_eq!(
                    input.num_produced_rows,
                    if scan {
                        total
                    } else {
                        (calls.max(1) * 4).min(9)
                    }
                );
            }
        }
    }
}

#[test]
fn logical_prefix_keeps_physical_keys_warnings_and_only_reached_errors() {
    for n in tasks() {
        for count in [0, 1, 2, 3] {
            for status in [
                None,
                Some(BatchExecIsDrain::Drain),
                Some(BatchExecIsDrain::Remain),
                Some(BatchExecIsDrain::PagingDrain),
            ] {
                let end = status.ok_or_else(|| other_err!("tail error"));
                let src = MockExecutor::new(
                    vec![FieldTypeTp::LongLong.into()],
                    vec![page(vec![2, 0], end)],
                );
                let mut plan = plan(&src, n);
                plan.plain_limit(0, "", count, false);
                let mut op = plan
                    .finish(src, None, &crate::runner::routes::Routes::new(true, None))
                    .unwrap();
                let mut result = block_on(op.next_batch(8));
                assert_eq!(result.logical_rows, &[2, 0][..count.min(2) as usize]);
                assert_eq!(result.warnings.warning_cnt, 1);
                assert_eq!(
                    result.physical_columns.take_extra_common_handle_keys(),
                    Some(vec![vec![1], vec![2], vec![3]])
                );
                if count <= 2 {
                    assert_eq!(result.is_drained.unwrap(), BatchExecIsDrain::Drain);
                } else if let Some(status) = status {
                    assert_eq!(result.is_drained.unwrap(), status);
                } else {
                    assert!(
                        result
                            .is_drained
                            .unwrap_err()
                            .to_string()
                            .contains("tail error")
                    );
                }
            }
        }
    }
}

#[test]
fn nested_limits_share_each_budget_across_tasks_and_skip_empty_batches() {
    for n in tasks() {
        let src = MockExecutor::new(
            vec![FieldTypeTp::LongLong.into()],
            [vec![], vec![1], vec![2], vec![2, 1], vec![2, 0]]
                .into_iter()
                .map(|rows| page(rows, Ok(BatchExecIsDrain::Remain)))
                .collect(),
        );
        let mut builder = plan(&src, n);
        builder.plain_limit(0, "", 6, false);
        builder.plain_limit(1, "", 5, false);
        let limits: Vec<_> = builder.limits.iter().map(|(_, at)| at.clone()).collect();
        let mut outer = builder
            .finish(src, None, &crate::runner::routes::Routes::new(true, None))
            .unwrap();
        for rows in [vec![], vec![1], vec![2], vec![2, 1], vec![2]] {
            let batch = block_on(outer.next_batch(8));
            assert_eq!(batch.logical_rows, rows);
            assert_eq!(
                batch.is_drained.unwrap().stop(),
                limits[1].remaining_input() == 0
            );
        }
        assert_eq!(limits[0].remaining_input(), 0);
        assert_eq!(limits[1].remaining_input(), 0);
    }
}

/// Bind a LIMIT that has the only column as a key of its ties, its partitions
/// or both.
fn keyed(builder: &mut Builder, count: u64, ties: bool, runs: bool) -> Result<Binding<()>> {
    let key = ExprDefBuilder::column_ref(0, FieldTypeTp::LongLong).build();
    let mut limit = tipb::Limit::default();
    limit.set_limit(count);
    if ties {
        limit.mut_truncate_key_expr().push(key.clone());
    }
    if runs {
        let mut by = ByItem::default();
        by.set_expr(key);
        limit.mut_partition_by().push(by);
    }
    let settings = crate::tiforth_resolved::statement_settings(&builder.config).unwrap();
    builder.limit(0, "", &limit, &RequestStatement::new(settings), false)
}

#[test]
fn a_keyed_limit_reads_its_rows_in_order_for_any_task_count() {
    // The rows of the source: 3, 3 | 3, 5 | 5, 5 | NULL.
    let source = || {
        let pages = [vec![0, 0], vec![0, 2], vec![2, 2], vec![1]];
        let drain = |at| [BatchExecIsDrain::Remain, BatchExecIsDrain::Drain][usize::from(at == 3)];
        let pages = pages.into_iter().enumerate();
        let pages = pages.map(|(at, rows)| page(rows, Ok(drain(at))));
        MockExecutor::new(vec![FieldTypeTp::LongLong.into()], pages.collect())
    };
    let ties = [
        (0, vec![vec![]]),
        (1, vec![vec![0, 0], vec![0]]),
        (3, vec![vec![0, 0], vec![0]]),
        (4, vec![vec![0, 0], vec![0, 2], vec![2, 2], vec![]]),
    ];
    let runs = [
        (0, vec![vec![]]),
        (1, vec![vec![0], vec![2], vec![], vec![1]]),
        (3, vec![vec![0, 0], vec![0, 2], vec![2, 2], vec![1]]),
    ];
    let cases = ties.into_iter().map(|case| (true, case));
    for (ties, (count, expected)) in cases.chain(runs.into_iter().map(|case| (false, case))) {
        for n in tasks() {
            let src = source();
            let mut builder = plan(&src, n);
            let bound = keyed(&mut builder, count, ties, !ties);
            assert!(matches!(bound, Ok(Binding::Bound(()))));
            let routes = crate::runner::routes::Routes::new(true, None);
            let mut op = builder.finish(src, None, &routes).unwrap();
            for (at, rows) in expected.iter().enumerate() {
                let batch = block_on(op.next_batch(8));
                assert_eq!(&batch.logical_rows, rows, "{ties} {count} {n} {at}");
                let last = at + 1 == expected.len();
                assert_eq!(batch.is_drained.unwrap().stop(), last, "{ties} {count} {n}");
            }
        }
    }
}

#[test]
fn a_limit_has_one_kind_of_key() {
    let src = MockExecutor::new(
        vec![FieldTypeTp::LongLong.into()],
        vec![page(vec![0], Ok(BatchExecIsDrain::Drain))],
    );
    let mut builder = plan(&src, NonZeroUsize::MIN);
    let error = keyed(&mut builder, 1, true, true).err().unwrap();
    assert!(
        error.to_string().contains("both partition_by and"),
        "{error}"
    );
}
