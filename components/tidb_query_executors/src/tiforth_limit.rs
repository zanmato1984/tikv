// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Ordinary pushed LIMIT has no offset. The pipe claims a prefix of the
//! logical rows. Their physical columns and permutation stay in TiKV.
use std::{num::NonZeroUsize, sync::Arc};

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::{ArrowError, Schema};
use async_trait::async_trait;
use tidb_query_common::{
    Result,
    metrics::{ExecutorName, record_executor_work},
    storage::IntervalRange,
};
use tidb_query_datatype::{codec::batch::LazyBatchColumnVec, expr::EvalWarnings};
use tiforth_operator::limit::Limit;
use tipb::FieldType;

use crate::{interface::*, tiforth_stream::Fragment};

pub(crate) struct LimitExec<Src> {
    src: Src,
    scan: bool,
    /// The child is a paged Selection and Projection pair that reads blocks.
    paged_pair: bool,
    limit: Arc<Limit>,
    fragment: Fragment,
    schema: Arc<Schema>,
    /// The logical rows the last batch kept: a prefix of the child's, and so
    /// of the Arrow pages a child root hands over.
    kept: usize,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

impl<Src> LimitExec<Src> {
    pub fn new(src: Src, count: u64, scan: bool, tasks: NonZeroUsize) -> Result<Self> {
        let limit = Arc::new(Limit::new(0, count));
        let fragment =
            Fragment::new(limit.clone(), tasks).map_err(|e| other_err!("TiForth Limit: {}", e))?;
        Ok(Self {
            src,
            scan,
            paged_pair: false,
            limit,
            fragment,
            schema: Arc::new(Schema::empty()),
            kept: 0,
            #[cfg(feature = "testexport")]
            observer: None,
        })
    }

    /// Go evaluates such a pair one row at a time and stops at the row that
    /// fills the limit. Selection only drops rows, so a block of at most the
    /// rows still needed never reaches past that row.
    pub fn over_paged_pair(mut self, paged_pair: bool) -> Self {
        self.paged_pair = paged_pair;
        self
    }

    #[cfg(feature = "testexport")]
    pub fn observe(mut self, observer: Option<crate::tiforth_projection_test::Observer>) -> Self {
        if let Some(watch) = &observer {
            watch.lock().unwrap().opens.push("limit".into());
        }
        self.observer = observer;
        self
    }

    fn apply(&mut self, batch: &mut BatchExecuteResult) -> std::result::Result<(), ArrowError> {
        let rows = batch.logical_rows.len();
        let page = if rows == 0 {
            None
        } else {
            let options = RecordBatchOptions::new().with_row_count(Some(rows));
            Some(Arc::new(RecordBatch::try_new_with_options(
                self.schema.clone(),
                vec![],
                &options,
            )?))
        };
        let last = !matches!(batch.is_drained, Ok(BatchExecIsDrain::Remain));
        let delivery = self.fragment.push(page, last)?;
        let keep = match delivery.pages.as_slice() {
            [] => 0,
            [page] if page.num_rows() <= rows => page.num_rows(),
            _ => {
                return Err(ArrowError::ComputeError(
                    "unexpected TiForth Limit output".into(),
                ));
            }
        };
        #[cfg(feature = "testexport")]
        if let Some(watch) = &self.observer {
            let mut trace = watch.lock().unwrap();
            trace.source_pages.push((
                rows,
                last,
                delivery.pages.iter().map(|page| page.num_rows()).collect(),
            ));
            trace.finishes += usize::from(delivery.finished);
        }
        batch.logical_rows.truncate(keep);
        if self.limit.remaining_input() == 0 {
            // A satisfied limit supersedes paging and errors *after* the
            // returned prefix. Finish the other BP tasks without another read.
            if !last {
                let eof = self.fragment.push(None, true)?;
                if !eof.pages.is_empty() {
                    return Err(ArrowError::ComputeError(
                        "unexpected TiForth Limit drain".into(),
                    ));
                }
                #[cfg(feature = "testexport")]
                if let Some(watch) = &self.observer {
                    watch.lock().unwrap().finishes += usize::from(eof.finished);
                }
            }
            batch.is_drained = Ok(BatchExecIsDrain::Drain);
        }
        Ok(())
    }
}

#[async_trait]
impl<Src: BatchExecutor> BatchExecutor for LimitExec<Src> {
    type StorageStats = Src::StorageStats;

    fn schema(&self) -> &[FieldType] {
        self.src.schema()
    }

    fn intermediate_schema(&self, index: usize) -> Result<&[FieldType]> {
        self.src.intermediate_schema(index)
    }

    fn consume_and_fill_intermediate_results(
        &mut self,
        results: &mut [Vec<BatchExecuteResult>],
    ) -> Result<()> {
        self.src.consume_and_fill_intermediate_results(results)
    }

    async fn next_batch(&mut self, scan_rows: usize) -> BatchExecuteResult {
        // Only a direct scan accepts reduced demand. Other children must
        // still run the native batch, even for LIMIT 0 (warnings and stats).
        let mut batch = if self.scan && self.limit.remaining_input() == 0 {
            BatchExecuteResult {
                physical_columns: LazyBatchColumnVec::empty(),
                logical_rows: Vec::new(),
                warnings: EvalWarnings::default(),
                is_drained: Ok(BatchExecIsDrain::Drain),
            }
        } else {
            let demand = if self.scan {
                self.limit.remaining_input().min(scan_rows as u64) as usize
            } else if self.paged_pair {
                // LIMIT 0 still reads one row, as the one-row reads did.
                self.limit
                    .remaining_input()
                    .clamp(1, scan_rows.max(1) as u64) as usize
            } else {
                scan_rows
            };
            let result = self.src.next_batch(demand).await;
            record_executor_work(ExecutorName::batch_limit, result.logical_rows.len() as u64);
            result
        };
        if let Err(e) = self.apply(&mut batch) {
            batch.logical_rows.clear();
            batch.is_drained = Err(other_err!("TiForth Limit: {}", e));
        }
        self.kept = batch.logical_rows.len();
        batch
    }

    fn collect_exec_stats(&mut self, dest: &mut ExecuteStats) {
        self.src.collect_exec_stats(dest);
    }

    fn peek_scanned_rows_sum(&self) -> usize {
        self.src.peek_scanned_rows_sum()
    }

    fn peek_scanned_bytes_sum(&self) -> usize {
        self.src.peek_scanned_bytes_sum()
    }

    fn collect_storage_stats(&mut self, dest: &mut Self::StorageStats) {
        self.src.collect_storage_stats(dest);
    }

    fn take_scanned_range(&mut self) -> IntervalRange {
        self.src.take_scanned_range()
    }

    fn can_be_cached(&self) -> bool {
        self.src.can_be_cached()
    }

    fn route_arrow_output(&mut self) -> bool {
        self.src.route_arrow_output()
    }

    fn take_arrow_output(&mut self) -> Option<ArrowOutput> {
        let mut output = self.src.take_arrow_output()?;
        output.truncate(self.kept);
        (output.rows() > 0).then_some(output)
    }
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;
    use tidb_query_datatype::{FieldTypeTp, codec::data_type::VectorValue};

    use super::*;
    use crate::util::mock_executor::{MockExecutor, MockScanExecutor};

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
                    let mut op = LimitExec::new(child.collect_summary(0), count, scan, n)
                        .unwrap()
                        .collect_summary(1);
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
                    let mut op = LimitExec::new(src, count, false, n).unwrap();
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
            let inner = LimitExec::new(src, 6, false, n).unwrap();
            let mut outer = LimitExec::new(inner, 5, false, n).unwrap();
            for rows in [vec![], vec![1], vec![2], vec![2, 1], vec![2]] {
                let batch = block_on(outer.next_batch(8));
                assert_eq!(batch.logical_rows, rows);
                assert_eq!(
                    batch.is_drained.unwrap().stop(),
                    outer.limit.remaining_input() == 0
                );
            }
            assert_eq!(outer.src.limit.remaining_input(), 0);
            assert_eq!(outer.limit.remaining_input(), 0);
        }
    }
}
