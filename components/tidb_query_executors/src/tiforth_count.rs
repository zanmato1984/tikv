// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! An opt-in physical executor for a single BIGINT group key and
//! COUNT(key). All TiForth input, group table and output storage uses the
//! endpoint's allocator binding. Only a bounded page is converted back to
//! TiKV's native column representation for the existing response encoder.

use std::{
    future::{Future, poll_fn},
    num::NonZeroUsize,
    sync::{Arc, Mutex},
    task::Poll,
};

use arrow_array::{Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use broken_pipeline::{OpOutput, SharedResumer, SourceOperator, TaskContext, traits::arrow::Batch};
use codec::prelude::NumberDecoder;
use tiforth_functions::aggregate::{CountArgument, CountMode};
use self::product::{Error as HashAggError, Types as HashAggTypes};
use tidb_query_common::{
    Result,
    error::Error,
    metrics::{ExecutorName, record_executor_work},
    storage::IntervalRange,
};
use tidb_query_datatype::{
    codec::{
        batch::{LazyBatchColumn, LazyBatchColumnVec},
        data_type::{ChunkRef, ChunkedVec, ChunkedVecSized, VectorValue},
        datum_codec::decode_int_datum,
    },
    expr::EvalWarnings,
};
use tiforth_memory::HostMemory;
use tikv_util::memory::MemoryQuota;
use tipb::{Aggregation, Expr, ExprType, FieldType};
#[cfg(test)]
use tidb_query_datatype::{FieldTypeFlag, FieldTypeTp, builder::FieldTypeBuilder};
#[cfg(test)]
use tipb::AggFunctionMode;

use crate::{interface::*, runner::BATCH_MAX_SIZE};

const PAGE_ROWS: usize = 32;

#[path = "tiforth_resolved_count.rs"]
mod resolved;
#[path = "tiforth_product_hash_agg.rs"]
mod product;
#[path = "tiforth_prepared_hash_agg.rs"]
mod prepared;
pub(crate) use prepared::PreparedHashAggPlan;
pub(crate) use prepared::simple::{PreparedSimpleAggPlan, ordered_index_prefix};

pub(crate) struct CountPlan {
    key_nullable: bool,
    argument: CountArgument,
    mode: CountMode,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
    key: usize,
    slots: Vec<usize>,
    schema: Vec<FieldType>,
}

impl CountPlan {
    #[cfg(test)]
    fn bind(agg: &Aggregation, schema: &[FieldType]) -> Option<Self> {
        Self::bind_request(agg, schema, "").ok().flatten()
    }

    pub(crate) fn bind_request(
        agg: &Aggregation,
        schema: &[FieldType],
        id: &str,
    ) -> Result<Option<Self>> {
        resolved::bind(agg, schema, id, |f| {
            let (sql, nullable) = crate::tiforth_bigint::integer_type(f)?;
            Some((sql.arrow_data_type().ok()?, nullable))
        })
    }

    pub(crate) fn build<Src: BatchExecutor>(
        self,
        src: Src,
        quota: Arc<MemoryQuota>,
    ) -> Result<CountExec<Src>> {
        let memory = crate::tiforth_memory::host_memory(quota.clone());
        let input = Arc::new(Input {
            slot: Mutex::new(Slot::Empty),
            record_rows_on_consume: true,
            memory: memory.clone(),
            schema: Arc::new(Schema::new(vec![Field::new("key", DataType::Int64, self.key_nullable)])),
        });
        let aggregate = product::bind(input.schema.clone(), self.argument, self.mode).map_err(diagnostic)?;
        let reader = input.clone();
        let pull = tiforth_pipeline::pull::BatchPull::new::<HashAggTypes, _>(|sink| {
            product::run_to(aggregate, reader, memory, sink)
        });
        Ok(CountExec {
            #[cfg(feature = "testexport")]
            observer: self.observer,
            src,
            key: self.key,
            schema: self.schema,
            slots: self.slots,
            input,
            pull,
            #[cfg(feature = "testexport")]
            quota,
        })
    }
}

fn column_offset(expr: &Expr) -> Option<usize> {
    if expr.get_tp() != ExprType::ColumnRef
        || !expr.get_children().is_empty()
        || expr.get_val().len() != 8
    {
        return None;
    }
    usize::try_from(expr.get_val().read_i64().ok()?).ok()
}

fn diagnostic(error: impl std::fmt::Display) -> Error {
    other_err!("TiForth grouped COUNT: {}", error)
}

// BP's source callback is synchronous. Park it, return to the host, then poll
// the real async TiKV scan once. No nested runtime or blocking thread is
// needed.
enum Slot {
    Empty,
    Waiting(SharedResumer),
    Page { keys: Batch, last: bool },
    Consumed { rows: usize, last: bool },
    Eof,
}

struct Input {
    slot: Mutex<Slot>,
    record_rows_on_consume: bool,
    memory: HostMemory,
    schema: Arc<Schema>,
}

impl Input {
    fn waiter(&self) -> Option<SharedResumer> {
        match &*self.slot.lock().unwrap() {
            Slot::Waiting(w) => Some(w.clone()),
            _ => None,
        }
    }

    fn supply(&self, result: BatchExecuteResult, key: usize) -> Result<()> {
        let drained = result.is_drained?;
        // The route is selected only for an unpaged unary request.
        if drained == BatchExecIsDrain::PagingDrain {
            return Err(diagnostic("unexpected paged input"));
        }
        let last = drained == BatchExecIsDrain::Drain;
        let rows = result.logical_rows;
        let page = if rows.is_empty() {
            None
        } else {
            // Decode selected rows directly into the admitted Arrow buffer;
            // don't materialize a second, uncharged vector of keys.
            let column = &result.physical_columns[key];
            let len = rows.len();
            let values = rows.into_iter().map(|row| match column {
                LazyBatchColumn::Raw(raw) => Ok(decode_int_datum(&raw[row])?),
                LazyBatchColumn::Decoded(VectorValue::Int(values)) => Ok(values.get_option_ref(row).copied()),
                _ => Err(diagnostic("non-integer group column")),
            });
            let array = Arc::new(product::input_keys(
                &self.memory, len, self.schema.field(0).is_nullable(), values,
            )?);
            let page = Arc::new(
                RecordBatch::try_new(self.schema.clone(), vec![array]).map_err(diagnostic)?,
            );
            Some(page)
        };
        self.place(page, last);
        Ok(())
    }

    fn place(&self, page: Option<Batch>, last: bool) {
        *self.slot.lock().unwrap() = match page {
            Some(keys) => Slot::Page { keys, last },
            None if last => Slot::Eof,
            None => Slot::Empty,
        };
    }
}

impl SourceOperator<HashAggTypes> for Input {
    fn name(&self) -> &str {
        "TiKV grouped COUNT input"
    }

    fn source(
        &self,
        ctx: &TaskContext<HashAggTypes>,
        _: usize,
    ) -> std::result::Result<OpOutput<Batch>, HashAggError> {
        let mut slot = self.slot.lock().unwrap();
        let waiter = match std::mem::replace(&mut *slot, Slot::Empty) {
            Slot::Page { keys, last } => {
                *slot = Slot::Consumed {
                    rows: keys.num_rows(),
                    last,
                };
                return Ok(OpOutput::SourcePipeHasMore(keys));
            }
            Slot::Consumed { rows, last } => {
                // Single-lane BP reaches the source again only after the sink
                // has consumed this page. Keep TiKV's existing wire RU category
                // for hash aggregation, independent of the selection metric.
                if self.record_rows_on_consume {
                    record_executor_work(ExecutorName::batch_fast_hash_aggr, rows as u64);
                }
                if last {
                    *slot = Slot::Eof;
                    return Ok(OpOutput::Finished(None));
                }
                ctx.make_resumer()?
            }
            Slot::Eof => {
                *slot = Slot::Eof;
                return Ok(OpOutput::Finished(None));
            }
            Slot::Empty => ctx.make_resumer()?,
            Slot::Waiting(waiter) => waiter,
        };
        *slot = Slot::Waiting(waiter.clone());
        Ok(OpOutput::Blocked(waiter))
    }
}

pub(crate) struct CountExec<Src> {
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
    src: Src,
    key: usize,
    schema: Vec<FieldType>,
    slots: Vec<usize>,
    input: Arc<Input>,
    pull: tiforth_pipeline::pull::BatchPull<HashAggError>,
    #[cfg(feature = "testexport")]
    quota: Arc<MemoryQuota>,
}

enum Step {
    Input(SharedResumer),
    Output(Option<Batch>),
}

async fn poll_next(
    pull: &mut tiforth_pipeline::pull::BatchPull<HashAggError>,
    input: &Input,
    scan_rows: usize,
) -> Result<Step> {
    let max_rows = NonZeroUsize::new(scan_rows.max(1)).unwrap();
    let mut next = std::pin::pin!(pull.next(max_rows));
    poll_fn(|cx| match next.as_mut().poll(cx) {
        Poll::Ready(page) => Poll::Ready(page.map(Step::Output).map_err(diagnostic)),
        Poll::Pending => match input.waiter() {
            Some(waiter) => Poll::Ready(Ok(Step::Input(waiter))),
            None => Poll::Pending,
        },
    })
    .await
}

impl<Src: BatchExecutor> CountExec<Src> {
    async fn step(
        &mut self,
        scan_rows: usize,
        warnings: &mut EvalWarnings,
    ) -> Result<(LazyBatchColumnVec, BatchExecIsDrain)> {
        let step = poll_next(&mut self.pull, &self.input, scan_rows).await?;
        match step {
            Step::Input(waiter) => {
                let mut input = self.src.next_batch(BATCH_MAX_SIZE).await;
                *warnings = std::mem::take(&mut input.warnings);
                self.input.supply(input, self.key)?;
                waiter.resume();
                // Let the runner check the request deadline between scan
                // batches.
                Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Remain))
            }
            Step::Output(None) => {
                #[cfg(all(test, feature = "testexport"))]
                crate::tiforth_count_test::record_eof(&self.quota);
                Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Drain))
            }
            Step::Output(Some(page)) => {
                let mut columns = Vec::with_capacity(2);
                for slot in [1, 0] {
                    let array = page
                        .column(slot)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .ok_or_else(|| diagnostic("invalid output type"))?;
                    #[cfg(feature = "testexport")]
                    if slot == 1 {
                        crate::tiforth_count_test::capture(&self.quota, array);
                    }
                    let mut values = ChunkedVecSized::with_capacity(array.len());
                    if array.null_count() == 0 {
                        for &value in array.values() {
                            values.push_data(value);
                        }
                    } else {
                        product::append_nullable_keys(&mut values, array, 0, array.len());
                    }
                    columns.push(LazyBatchColumn::Decoded(VectorValue::Int(values)));
                }
                Ok((columns.into(), BatchExecIsDrain::Remain))
            }
        }
    }
}

#[async_trait]
impl<Src: BatchExecutor> BatchExecutor for CountExec<Src> {
    type StorageStats = Src::StorageStats;

    fn schema(&self) -> &[FieldType] {
        &self.schema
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
        let mut warnings = EvalWarnings::default();
        let (columns, status) = match self.step(scan_rows, &mut warnings).await {
            Ok((columns, drained)) => (columns, Ok(drained)),
            Err(e) => (LazyBatchColumnVec::empty(), Err(e)),
        };
        #[cfg(feature = "testexport")]
        resolved::observe_handoff(
            &self.observer,
            &columns,
            matches!(status, Ok(BatchExecIsDrain::Drain)),
        );
        let columns = if columns.columns_len() > 0 && self.slots.as_slice() != [0, 1] {
            self.slots
                .iter()
                .map(|&slot| columns[slot].clone())
                .collect::<Vec<_>>()
                .into()
        } else {
            columns
        };
        BatchExecuteResult {
            logical_rows: (0..columns.rows_len()).collect(),
            physical_columns: columns,
            warnings,
            is_drained: status,
        }
    }

    fn collect_exec_stats(&mut self, dest: &mut ExecuteStats) {
        self.src.collect_exec_stats(dest)
    }
    fn collect_storage_stats(&mut self, dest: &mut Self::StorageStats) {
        self.src.collect_storage_stats(dest)
    }
    fn peek_scanned_rows_sum(&self) -> usize {
        self.src.peek_scanned_rows_sum()
    }
    fn peek_scanned_bytes_sum(&self) -> usize {
        self.src.peek_scanned_bytes_sum()
    }
    fn take_scanned_range(&mut self) -> IntervalRange {
        self.src.take_scanned_range()
    }
    fn can_be_cached(&self) -> bool {
        self.src.can_be_cached()
    }
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;
    use tipb_helper::ExprDefBuilder;

    use super::*;
    use crate::util::mock_executor::MockExecutor;

    fn key() -> FieldType {
        FieldTypeBuilder::new()
            .tp(FieldTypeTp::LongLong)
            .flag(FieldTypeFlag::NOT_NULL)
            .build()
    }

    fn agg() -> Aggregation {
        let mut agg = Aggregation::default();
        agg.mut_group_by()
            .push(ExprDefBuilder::column_ref(0, FieldTypeTp::LongLong).build());
        agg.mut_agg_func().push(
            ExprDefBuilder::aggr_func(ExprType::Count, FieldTypeTp::LongLong)
                .push_child(ExprDefBuilder::column_ref(0, FieldTypeTp::LongLong))
                .build(),
        );
        agg
    }

    #[test]
    fn bind_grouped_count_preserves_key_and_count_argument() {
        assert!(CountPlan::bind(&agg(), &[key()]).is_some());
        let mut nullable = key();
        nullable.set_flag(0);
        let nullable_plan = CountPlan::bind(&agg(), &[nullable]).unwrap();
        assert!(nullable_plan.key_nullable);
        assert_eq!(nullable_plan.argument, CountArgument::Column(0));
        let mut distinct = agg();
        distinct.mut_agg_func()[0].set_has_distinct(true);
        assert!(CountPlan::bind(&distinct, &[key()]).is_none());
        let mut final_mode = agg();
        final_mode.mut_agg_func()[0].set_agg_func_mode(AggFunctionMode::FinalMode);
        assert!(CountPlan::bind(&final_mode, &[key()]).is_none());
        let mut other_column = agg();
        other_column.mut_agg_func()[0].mut_children()[0] =
            ExprDefBuilder::column_ref(1, FieldTypeTp::LongLong).build();
        assert!(CountPlan::bind(&other_column, &[key(), key()]).is_some());
    }

    fn batch(keys: &[i64], rows: &[usize], drained: BatchExecIsDrain) -> BatchExecuteResult {
        let values = keys.iter().copied().map(Some).collect::<Vec<_>>();
        BatchExecuteResult {
            physical_columns: vec![VectorValue::Int(values.into())].into(),
            logical_rows: rows.to_vec(),
            warnings: EvalWarnings::default(),
            is_drained: Ok(drained),
        }
    }

    #[test]
    fn parked_input_and_unread_output_release_the_original_quota_on_cancel() {
        let quota = Arc::new(MemoryQuota::new(4 * 1024));
        let new_exec = || {
            let src = MockExecutor::new(
                vec![key()],
                vec![
                    batch(&[], &[], BatchExecIsDrain::Remain),
                    batch(&[-5, 8, 9], &[2, 0, 0], BatchExecIsDrain::Remain),
                    batch(&[-5, 8], &[1, 0], BatchExecIsDrain::Drain),
                ],
            );
            CountPlan::bind(&agg(), src.schema())
                .unwrap()
                .build(src, quota.clone())
                .unwrap()
        };
        // A cap that admits the producer but refuses its first nonempty
        // Arrow input with the product HashAgg state present. The original
        // fixed 1 KiB cap was exactly that state before TiForth #37: the lane
        // table (880 bytes) and the call-column table (144). #37 changed both
        // layouts (the lane's workspace, and per-call states boxed and charged
        // with the table), so the cap is the charged state plus less than one
        // 64-byte input page.
        {
            #[cfg(feature = "testexport")]
            let watch = crate::tiforth_count_test::observe_first_page(&quota);
            let mut denied_exec = new_exec();
            let empty = block_on(denied_exec.next_batch(1));
            assert!(empty.is_drained.unwrap().is_remain());
            assert!(empty.logical_rows.is_empty());
            let state = quota.in_use();
            assert!(state > 0, "the HashAgg state is charged before any input");
            quota.set_capacity(state + 63);
            println!("producer state before input={state} cap={}", quota.capacity());
            let refusal = block_on(denied_exec.next_batch(1));
            assert!(refusal.logical_rows.is_empty());
            let error = refusal.is_drained.unwrap_err().to_string();
            assert!(error.ends_with("TiForth grouped COUNT: Denied"), "{error}");
            #[cfg(feature = "testexport")]
            {
                let denial = watch.denial().expect("the first nonempty input was refused");
                assert_eq!((denial.site, denial.layout.charge(), denial.attempts),
                    (product::INPUT_KEYS, 64, 1));
                assert!(denial.in_use + denial.layout.charge() > quota.capacity());
                assert!(watch.take().is_none());
            }
            drop(denied_exec);
            assert_eq!(quota.in_use(), 0);
        }
        // The cancellation checks below need to reach both parked states.
        quota.set_capacity(4 * 1024);
        let mut exec = new_exec();
        for _ in 0..2 {
            let r = block_on(exec.next_batch(1));
            assert!(r.is_drained.unwrap().is_remain());
            assert!(r.logical_rows.is_empty());
        }
        assert!(quota.in_use() > 0);
        drop(exec);
        assert_eq!(quota.in_use(), 0);

        let mut exec = new_exec();
        // Read a single row, abandoning the other groups in the same parked
        // BP page on drop. Group iteration order is not a SQL contract.
        let first = loop {
            let r = block_on(exec.next_batch(1));
            assert!(r.is_drained.unwrap().is_remain());
            if !r.logical_rows.is_empty() {
                break r.physical_columns;
            }
        };
        let counts = first[0].decoded().to_int_vec();
        let keys = first[1].decoded().to_int_vec();
        assert!(matches!(
            (keys.as_slice(), counts.as_slice()),
            ([Some(-5)], [Some(3)]) | ([Some(8 | 9)], [Some(1)])
        ));
        assert!(quota.in_use() > 0);
        drop(exec);
        assert_eq!(quota.in_use(), 0);
    }
}
