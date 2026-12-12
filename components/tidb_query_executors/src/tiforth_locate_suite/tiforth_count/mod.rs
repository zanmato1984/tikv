// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! An opt-in physical executor for a single BIGINT group key and
//! COUNT(key). All TiForth input, group table and output storage uses the
//! endpoint's allocator binding. Only a bounded page is converted back to
//! TiKV's native column representation for the existing response encoder.

mod output;

use std::{
    future::{Future, poll_fn},
    pin::Pin,
    sync::{Arc, Mutex},
    task::Poll,
};

use arrow_array::{Int64Array, RecordBatch};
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
    FieldTypeAccessor, FieldTypeFlag,
    codec::{
        batch::{LazyBatchColumn, LazyBatchColumnVec},
        data_type::{ChunkRef, VectorValue},
        datum_codec::decode_int_datum,
    },
    expr::EvalWarnings,
};
use tiforth_memory::HostMemory;
use tikv_util::memory::MemoryQuota;
use tipb::{Aggregation, Expr, ExprType, FieldType};
#[cfg(test)]
use tidb_query_datatype::{FieldTypeTp, builder::FieldTypeBuilder};
#[cfg(test)]
use tipb::AggFunctionMode;

use crate::{interface::*, runner::BATCH_MAX_SIZE};

const PAGE_ROWS: usize = 32;

#[path = "../../tiforth_resolved_count.rs"]
mod resolved;
#[path = "../../tiforth_product_hash_agg.rs"]
mod product;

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
            let sql = crate::tiforth_projection::resolved::field_type(f).ok()?;
            Some((
                sql.arrow_data_type().ok()?,
                !f.as_accessor().flag().contains(FieldTypeFlag::NOT_NULL),
            ))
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
            memory: memory.clone(),
            schema: Arc::new(Schema::new(vec![Field::new("key", DataType::Int64, self.key_nullable)])),
        });
        let output = Arc::new(output::Output::new(
            #[cfg(feature = "testexport")]
            quota,
        ));
        let sink = Arc::clone(&output);
        let aggregate = product::bind(input.schema.clone(), self.argument, self.mode).map_err(diagnostic)?;
        let run = Box::pin(product::run_to(aggregate, input.clone(), memory, sink));
        Ok(CountExec {
            #[cfg(feature = "testexport")]
            observer: self.observer,
            src,
            key: self.key,
            schema: self.schema,
            slots: self.slots,
            input,
            run: Some(run),
            output,
            pending_error: None,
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
        let slot = if rows.is_empty() {
            if last { Slot::Eof } else { Slot::Empty }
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
            Slot::Page { keys: page, last }
        };
        *self.slot.lock().unwrap() = slot;
        Ok(())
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
                record_executor_work(ExecutorName::batch_fast_hash_aggr, rows as u64);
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
    run: Option<Run>,
    output: Arc<output::Output>,
    pending_error: Option<Error>,
}

type Run = Pin<Box<dyn Future<Output = std::result::Result<(), HashAggError>> + Send>>;
enum Step {
    Input(SharedResumer),
    Full,
    Finished(std::result::Result<(), HashAggError>),
}

impl<Src: BatchExecutor> CountExec<Src> {
    async fn step(
        &mut self,
        scan_rows: usize,
        warnings: &mut EvalWarnings,
    ) -> Result<(LazyBatchColumnVec, BatchExecIsDrain)> {
        if let Some(error) = self.pending_error.take() {
            return Err(error);
        }
        self.output.begin(scan_rows);
        let run = self
            .run
            .as_mut()
            .ok_or_else(|| diagnostic("COUNT output is closed"))?;
        let step = poll_fn(|cx| {
            if let Poll::Ready(result) = run.as_mut().poll(cx) {
                return Poll::Ready(Step::Finished(result));
            }
            match self.output.after_poll() {
                Ok(output::Handoff::Full) => Poll::Ready(Step::Full),
                Ok(output::Handoff::Resume(waiter)) => {
                    waiter.resume();
                    Poll::Pending
                }
                Ok(output::Handoff::Pending) => match self.input.waiter() {
                    Some(waiter) => Poll::Ready(Step::Input(waiter)),
                    None => Poll::Pending,
                },
                Err(error) => Poll::Ready(Step::Finished(Err(error))),
            }
        })
        .await;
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
            Step::Full => Ok((self.output.take_columns(), BatchExecIsDrain::Remain)),
            Step::Finished(result) => {
                self.run.take();
                self.output.close();
                let columns = self.output.take_columns();
                match result {
                    Ok(()) => Ok((columns, BatchExecIsDrain::Drain)),
                    Err(error) if columns.rows_len() == 0 => Err(diagnostic(error)),
                    Err(error) => {
                        // Earlier valid pages precede a later output failure.
                        self.pending_error = Some(diagnostic(error));
                        Ok((columns, BatchExecIsDrain::Remain))
                    }
                }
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
    fn bind_only_non_null_count_of_group_key() {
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
    fn native_demand_spans_bp_output_pages_and_stops_at_the_final_row() {
        let keys: Vec<_> = (0..97_i64).collect();
        let rows: Vec<_> = (0..keys.len()).collect();
        let src = MockExecutor::new(
            vec![key()],
            vec![batch(&keys, &rows, BatchExecIsDrain::Drain)],
        );
        let quota = Arc::new(MemoryQuota::new(128 * 1024));
        let mut exec = CountPlan::bind(&agg(), src.schema())
            .unwrap()
            .build(src, quota.clone())
            .unwrap();

        let input = block_on(exec.next_batch(49));
        assert!(input.logical_rows.is_empty() && input.is_drained.unwrap().is_remain());
        let mut received = Vec::new();
        for (len, drained) in [
            (49, BatchExecIsDrain::Remain),
            (48, BatchExecIsDrain::Drain),
        ] {
            let output = block_on(exec.next_batch(49));
            assert_eq!(output.logical_rows.len(), len);
            assert_eq!(output.is_drained.unwrap(), drained);
            for i in output.logical_rows {
                let VectorValue::Int(keys) = output.physical_columns[1].decoded() else {
                    panic!()
                };
                let VectorValue::Int(counts) = output.physical_columns[0].decoded() else {
                    panic!()
                };
                assert_eq!(counts.get_option_ref(i), Some(&1));
                received.push(*keys.get_option_ref(i).unwrap());
            }
        }
        received.sort_unstable();
        assert_eq!(received, keys);
        // Four real BP backing pairs served two native requests. The second
        // page crossed the first 49-row budget and parked the only waiter.
        assert_eq!(exec.output.counts(), [4, 1, 1]);
        drop(exec);
        assert_eq!(quota.in_use(), 0);
    }

    #[cfg(feature = "testexport")]
    #[test]
    fn late_output_quota_error_follows_its_valid_native_prefix() {
        let keys: Vec<_> = (0..97_i64).collect();
        let rows: Vec<_> = (0..keys.len()).collect();
        let src = MockExecutor::new(
            vec![key()],
            vec![batch(&keys, &rows, BatchExecIsDrain::Drain)],
        );
        let quota = Arc::new(MemoryQuota::new(128 * 1024));
        let mut exec = CountPlan::bind(&agg(), src.schema())
            .unwrap()
            .build(src, quota.clone())
            .unwrap();
        assert!(block_on(exec.next_batch(32)).logical_rows.is_empty());
        let first = block_on(exec.next_batch(32));
        assert_eq!(first.logical_rows.len(), 32);
        assert_eq!(first.is_drained.unwrap(), BatchExecIsDrain::Remain);

        // The next underlying page fits this real quota. A client takes a
        // one-row slice of that actual count allocation. When BP tries to
        // build its following page, the second output allocation is refused.
        let payload = PAGE_ROWS * size_of::<i64>();
        // Replay the original 512-byte allowance. The product accounts
        // for 32 bytes of ownership overhead on each 256-byte buffer.
        let product_buffer = payload + 32;
        let legacy = 2 * payload;
        let live = quota.in_use();
        quota.set_capacity(live + legacy);
        let watch = crate::tiforth_count_test::observe_first_page(&quota);
        let refused = block_on(exec.next_batch(64));
        assert!(refused.logical_rows.is_empty());
        assert!(refused.is_drained.unwrap_err().to_string().contains("Denied"));
        let denial = watch.denial().expect("original cap refused a product output backing");
        assert_eq!((denial.site, denial.layout.charge(), denial.in_use - live),
            (tiforth_functions::aggregate::COUNT_VALUES, product_buffer, product_buffer));
        assert!(watch.take().is_none());
        drop(watch);
        drop(exec);
        assert_eq!(quota.in_use(), 0);
        println!("original allowance={legacy} output_rows=0 denied_site={} denied_charge={} admitted_since_limit={}",
            denial.site, denial.layout.charge(), denial.in_use - live);

        let src = MockExecutor::new(
            vec![key()],
            vec![batch(&keys, &rows, BatchExecIsDrain::Drain)],
        );
        quota.set_capacity(128 * 1024);
        let mut exec = CountPlan::bind(&agg(), src.schema()).unwrap().build(src, quota.clone()).unwrap();
        assert!(block_on(exec.next_batch(32)).logical_rows.is_empty());
        let first = block_on(exec.next_batch(32));
        assert_eq!(first.logical_rows.len(), 32);
        assert_eq!(first.is_drained.unwrap(), BatchExecIsDrain::Remain);
        let live = quota.in_use();
        let allowance = 2 * product_buffer;
        quota.set_capacity(live + allowance);
        let watch = crate::tiforth_count_test::observe_first_page(&quota);
        let prefix = block_on(exec.next_batch(64));
        assert_eq!(prefix.logical_rows.len(), 32);
        assert_eq!(prefix.is_drained.unwrap(), BatchExecIsDrain::Remain);
        let keys = prefix.physical_columns[1].decoded().to_int_vec();
        assert!(keys.iter().all(Option::is_some));
        let slice = watch.take().expect("actual backing observed");
        assert_eq!(slice.value(0), 1);
        let failed = block_on(exec.next_batch(64));
        assert!(failed.logical_rows.is_empty());
        assert!(failed.is_drained.unwrap_err().to_string().contains("Denied"));
        let denial = watch.denial().expect("next product page refused after native prefix");
        assert_eq!((denial.site, denial.layout.charge()), (tiforth_functions::aggregate::COUNT_VALUES, product_buffer));
        drop(exec);
        assert_eq!(quota.in_use(), product_buffer);
        drop(slice);
        assert_eq!(quota.in_use(), 0);
        println!("product allowance={allowance} prefix_rows=32 denied_site={} denied_charge={} retained_charge={product_buffer} final_charge=0",
            denial.site, denial.layout.charge());
    }

    #[test]
    fn parked_input_and_unread_output_release_the_original_quota_on_cancel() {
        // Both parked states need the producer and its first nonempty input
        // admitted. The original fixed 1 KiB cap no longer holds even the
        // producer's state (TiForth #37), so each state's cap is measured,
        // plus one more input page as margin.
        const AMPLE: usize = 1 << 30;
        let quota = Arc::new(MemoryQuota::new(AMPLE));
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
        // The first nonempty input page: three keys.
        let page = tiforth_memory::ScalarLayout::<i64>::try_new(3, 0)
            .unwrap()
            .retained_layout()
            .charge();
        // The producer's state after its first step, and the most charged
        // after any step until the parked input (two steps) or the first
        // output row.
        let measure = |until_output: bool| {
            quota.set_capacity(AMPLE);
            let mut exec = new_exec();
            let (mut steps, mut state, mut peak) = (0, 0, 0);
            loop {
                let r = block_on(exec.next_batch(1));
                assert!(r.is_drained.unwrap().is_remain());
                steps += 1;
                if steps == 1 {
                    state = quota.in_use();
                }
                peak = peak.max(quota.in_use());
                if if until_output { !r.logical_rows.is_empty() } else { steps == 2 } {
                    break;
                }
            }
            drop(exec);
            assert_eq!(quota.in_use(), 0);
            (state, peak)
        };
        let (state, parked) = measure(false);
        assert_eq!(parked, state + page, "the parked input is the producer plus its page");
        quota.set_capacity(parked + page);
        println!("parked input: producer state={state} page={page} cap={}", quota.capacity());
        let mut exec = new_exec();
        for _ in 0..2 {
            let r = block_on(exec.next_batch(1));
            assert!(r.is_drained.unwrap().is_remain());
            assert!(r.logical_rows.is_empty());
        }
        assert!(quota.in_use() > 0);
        drop(exec);
        assert_eq!(quota.in_use(), 0);

        // The unread output's allocations peak inside a step, so its cap is
        // the least that admits every step to the first output row, bisected
        // from the most charged after any step.
        let admits = |cap: usize| {
            quota.set_capacity(cap);
            let mut exec = new_exec();
            let admitted = loop {
                let r = block_on(exec.next_batch(1));
                match r.is_drained {
                    Err(_) => break false,
                    Ok(_) if !r.logical_rows.is_empty() => break true,
                    Ok(_) => {}
                }
            };
            drop(exec);
            assert_eq!(quota.in_use(), 0);
            admitted
        };
        let (state, peak) = measure(true);
        let (mut least, mut most) = (peak, peak + (1 << 16));
        assert!(admits(most));
        while least < most {
            let cap = (least + most) / 2;
            if admits(cap) {
                most = cap;
            } else {
                least = cap + 1;
            }
        }
        quota.set_capacity(most + page);
        println!(
            "unread output: producer state={state} after-step peak={peak} least cap={most} cap={}",
            quota.capacity()
        );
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
