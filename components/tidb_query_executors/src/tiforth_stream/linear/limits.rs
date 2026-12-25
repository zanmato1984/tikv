// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use futures::executor::block_on;
use tidb_query_datatype::{FieldTypeTp, codec::data_type::VectorValue};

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
                plan.limit(1, "", count, scan);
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
                plan.limit(0, "", count, false);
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
        builder.limit(0, "", 6, false);
        builder.limit(1, "", 5, false);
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
