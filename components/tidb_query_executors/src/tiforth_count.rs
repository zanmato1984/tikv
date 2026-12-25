// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! A physical executor for a single BIGINT group key and
//! COUNT(key). All TiForth input, group table and output storage uses the
//! endpoint's allocator binding. Only a bounded page is converted back to
//! TiKV's native column representation for the existing response encoder.

use std::{num::NonZeroUsize, sync::Arc};

use arrow_array::{Array, ArrayRef, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use codec::prelude::NumberDecoder;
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
        data_type::{ChunkRef, ChunkedVec, ChunkedVecSized, VectorValue},
        datum_codec::decode_int_datum,
    },
    expr::EvalWarnings,
};
#[cfg(test)]
use tidb_query_datatype::{FieldTypeTp, builder::FieldTypeBuilder};
use tiforth_functions::aggregate::{CountArgument, CountMode};
use tiforth_memory::HostMemory;
use tiforth_operator::{Batch, batch_rows::Page, hash_agg::HashAgg};
use tiforth_pipeline::push::Breaker;
#[cfg(any(test, feature = "testexport"))]
use tikv_util::memory::MemoryQuota;
#[cfg(test)]
use tipb::AggFunctionMode;
use tipb::{Aggregation, Expr, ExprType, FieldType};

use self::{
    product::Types as HashAggTypes,
    run::{Run, Step},
};
use crate::{
    interface::*,
    runner::{BATCH_MAX_SIZE, routes::Routes},
    tiforth_direct::DirectColumns,
    tiforth_memory::OperatorMemory,
    tiforth_stream::linear::{Compiled, Stages},
    tiforth_wire::WriteBack,
};

/// Result page of the grouped COUNT route: up to one runner batch, whatever
/// the runner asks for. Native aggregation returns all of its groups in one
/// batch regardless of the requested rows; this route returns them in pages
/// of at most this many rows.
const COUNT_OUTPUT_ROWS: usize = BATCH_MAX_SIZE;

#[path = "tiforth_grouped.rs"]
mod grouped;
pub(crate) use grouped::{AggregateKind, BlockingExec, BlockingHead, host_output_schema};
#[path = "tiforth_budget.rs"]
mod budget;
#[path = "tiforth_product_hash_agg.rs"]
pub(crate) mod product;
#[path = "tiforth_run.rs"]
mod run;
pub(crate) use budget::Budget;
pub(crate) use run::failure;
#[path = "tiforth_resolved_count.rs"]
pub(crate) mod resolved;

pub(crate) struct CountPlan {
    time_zone: tiforth_functions::cast::CivilTimeZone,
    key_nullable: bool,
    argument: CountArgument,
    mode: CountMode,
    #[cfg(feature = "testexport")]
    pub(crate) observer: Option<crate::tiforth_projection_test::Observer>,
    key: usize,
    pub(crate) slots: Vec<usize>,
    pub(crate) schema: Vec<FieldType>,
}

impl CountPlan {
    #[cfg(test)]
    fn bind(agg: &Aggregation, schema: &[FieldType]) -> Option<Self> {
        let settings = crate::tiforth_resolved::statement_settings(&Default::default()).unwrap();
        Self::bind_request(agg, schema, &settings, "")
            .ok()
            .flatten()
    }

    pub(crate) fn bind_request(
        agg: &Aggregation,
        schema: &[FieldType],
        settings: &tiforth_functions::statement::StatementSettings,
        id: &str,
    ) -> Result<Option<Self>> {
        // Any column the catalog maps may sit beside the BIGINT key.
        resolved::bind(agg, schema, id, settings, |f| {
            let sql = crate::tiforth_projection::resolved::field_type(f).ok()?;
            Some((
                sql,
                !f.as_accessor().flag().contains(FieldTypeFlag::NOT_NULL),
            ))
        })
    }

    /// The key slot, read from the scan as a 64-bit word.
    pub(crate) fn direct_needs(&self) -> Vec<crate::tiforth_direct::Need> {
        let word = Field::new("key", DataType::Int64, true);
        vec![(self.key, Some(Arc::new(word)))]
    }

    #[cfg(test)]
    fn build<Src: BatchExecutor>(
        self,
        src: Src,
        quota: impl Into<OperatorMemory>,
        tasks: NonZeroUsize,
        budget: Budget,
    ) -> Result<CountExec<Src>> {
        let head = CountHead::new(self, quota.into(), tasks, budget)?;
        crate::tiforth_stream::linear::Builder::after_count(0, head, Default::default())?
            .finish_count(src, None, &Routes::new(true, None))
    }
}

/// The grouped COUNT at the scan side of a fragment.
pub(crate) struct CountHead {
    pub(crate) plan: CountPlan,
    pub(crate) aggregate: HashAgg,
    pub(crate) quota: OperatorMemory,
    /// The one-column input of the aggregate.
    input: Arc<Schema>,
    tasks: NonZeroUsize,
    budget: Budget,
}

impl CountHead {
    pub(crate) fn new(
        plan: CountPlan,
        quota: OperatorMemory,
        tasks: NonZeroUsize,
        budget: Budget,
    ) -> Result<Self> {
        let input = Arc::new(Schema::new(vec![Field::new(
            "key",
            DataType::Int64,
            plan.key_nullable,
        )]));
        let aggregate = product::bind(
            input.clone(),
            plan.argument,
            plan.mode,
            plan.time_zone,
            tasks,
        )
        .map_err(diagnostic)?;
        Ok(Self {
            plan,
            aggregate,
            quota,
            input,
            tasks,
            budget,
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

pub(crate) fn diagnostic(error: impl std::fmt::Display) -> Error {
    other_err!("TiForth grouped COUNT: {}", error)
}

/// Today's write-back of a result page: TiKV's `[count, key]` columns, from
/// page columns 1 and 0. Each result slot then reads one of them.
pub(crate) fn count_columns(page: &RecordBatch) -> Result<LazyBatchColumnVec> {
    let mut columns = Vec::with_capacity(2);
    for slot in [1, 0] {
        let array = page
            .column(slot)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| diagnostic("invalid output type"))?;
        let mut values = ChunkedVecSized::with_capacity(array.len());
        if array.null_count() == 0 {
            values.extend_valid_from_slice(array.values());
        } else {
            product::append_nullable_keys(&mut values, array, 0, array.len());
        }
        columns.push(LazyBatchColumn::Decoded(VectorValue::Int(values)));
    }
    Ok(columns.into())
}

pub(crate) struct CountExec<Src> {
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
    src: Src,
    key: usize,
    schema: Vec<FieldType>,
    /// Where each result slot is among TiKV's `[count, key]`. Empty once a
    /// Projection made the pages.
    slots: Vec<usize>,
    /// What the pages are declared to hold.
    declared: Arc<Schema>,
    input: Arc<Schema>,
    memory: HostMemory,
    stages: Stages,
    run: Result<Run>,
    #[cfg(any(test, feature = "testexport"))]
    boundary: crate::runner::routes::boundary::Boundary,
    /// The key column the scan decodes for this COUNT.
    direct: DirectColumns,
    /// The pages of this batch when the COUNT is the DAG root; the runner
    /// encodes each slot from its page column (`take_arrow_output`).
    arrow: Option<ArrowOutput>,
    #[cfg(feature = "testexport")]
    quota: Arc<MemoryQuota>,
}

impl<Src> CountExec<Src> {
    /// `declared` is `None` when the pages are the aggregate's own.
    pub(crate) fn new(
        src: Src,
        head: CountHead,
        compiled: Compiled,
        declared: Option<Arc<Schema>>,
        direct: DirectColumns,
        _routes: &Routes,
    ) -> Result<Self> {
        let CountHead {
            plan,
            aggregate,
            #[cfg(feature = "testexport")]
            quota,
            input,
            tasks,
            budget,
            ..
        } = head;
        let memory = compiled.memory;
        let declared = declared.unwrap_or_else(|| {
            let output = aggregate.output_schema();
            // A permutation can remove the non-null key from host delivery.
            let key_nullable = plan.slots.iter().zip(&plan.schema).all(|(&slot, field)| {
                slot != 1 || crate::tiforth_field::wire(field).declared_nullable()
            });
            Arc::new(Schema::new(vec![
                output.field(0).clone().with_nullable(key_nullable),
                output.field(1).clone(),
            ]))
        });
        let (breakers, suffix) = (compiled.breakers, compiled.suffix);
        // A refused allocation is the first page's error, not one of the plan.
        let run = aggregate
            .sink::<HashAggTypes>(memory.clone())
            .map_err(diagnostic)
            .map(|sink| {
                let count = Breaker {
                    pipes: Vec::new(),
                    sink,
                };
                Run::new(
                    "TiKV grouped count",
                    tasks.get(),
                    std::iter::once(count).chain(breakers).collect(),
                    suffix,
                    budget,
                    memory.clone(),
                )
            });
        Ok(Self {
            #[cfg(feature = "testexport")]
            observer: plan.observer,
            #[cfg(any(test, feature = "testexport"))]
            boundary: _routes.boundary(compiled.root),
            src,
            key: plan.key,
            schema: plan.schema,
            slots: plan.slots,
            declared,
            input,
            memory,
            stages: compiled.stages,
            run,
            direct,
            arrow: None,
            #[cfg(feature = "testexport")]
            quota: quota.pool().clone(),
        })
    }

    fn run(&mut self) -> Result<&mut Run> {
        let stopped = || diagnostic("operator already stopped");
        self.run
            .as_mut()
            .map_err(|error| std::mem::replace(error, stopped()))
    }
}

/// The keys of a scan page, and whether it is the last page.
fn keys(
    result: BatchExecuteResult,
    key: usize,
    mut direct: Option<crate::tiforth_direct::DirectPage>,
    schema: &Arc<Schema>,
    memory: &HostMemory,
) -> Result<(Option<Batch>, bool)> {
    let drained = result.is_drained?;
    // The route is selected only for an unpaged unary request.
    if drained == BatchExecIsDrain::PagingDrain {
        return Err(diagnostic("unexpected paged input"));
    }
    let last = drained == BatchExecIsDrain::Drain;
    let rows = result.logical_rows;
    if let Some(page) = direct.as_mut() {
        // The dedicated COUNT input binds an integer word, which
        // consults neither session settings nor warning state.
        page.activate(
            key,
            &rows,
            &mut crate::tiforth_projection::resolved::input_context(Default::default()),
        )?;
    }
    if rows.is_empty() {
        return Ok((None, last));
    }
    let len = rows.len();
    let array: ArrayRef = if let Some(page) = direct.as_ref().filter(|page| page.has(key)) {
        page.read(key, &rows, &DataType::Int64, memory)?
    } else {
        // Decode selected rows directly into the admitted Arrow buffer;
        // don't materialize a second, uncharged vector of keys.
        let column = &result.physical_columns[key];
        let values = rows.into_iter().map(|row| match column {
            LazyBatchColumn::Raw(raw) => Ok(decode_int_datum(&raw[row])?),
            LazyBatchColumn::Decoded(VectorValue::Int(values)) => {
                Ok(values.get_option_ref(row).copied())
            }
            _ => Err(diagnostic("non-integer group column")),
        });
        let nullable = schema.field(0).is_nullable();
        Arc::new(product::input_keys(memory, len, nullable, values)?)
    };
    let page = tiforth_types::record_batch_with_source_validity(schema, vec![array], len)
        .map_err(diagnostic)?;
    // As in FastHashAgg, a key error incurs no grouped work, and the work
    // counts before the group table changes.
    record_executor_work(ExecutorName::batch_fast_hash_aggr, len as u64);
    Ok((Some(Batch::from(page)), last))
}

impl<Src: BatchExecutor> CountExec<Src> {
    async fn step(
        &mut self,
        warnings: &mut EvalWarnings,
    ) -> Result<(LazyBatchColumnVec, BatchExecIsDrain)> {
        if self.stages.empty() {
            return Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Drain));
        }
        let mut step = self.run()?.next().await?;
        if let Step::Input = step {
            let mut input = self.src.next_batch(BATCH_MAX_SIZE).await;
            *warnings = std::mem::take(&mut input.warnings);
            let page = self.direct.take(input.physical_columns.rows_len())?;
            let (page, last) = {
                #[cfg(any(test, feature = "testexport"))]
                let mut meter = self.boundary.input();
                #[cfg(any(test, feature = "testexport"))]
                let _interval =
                    meter.interval(input.is_drained.is_ok() && !input.logical_rows.is_empty());
                keys(input, self.key, page, &self.input, &self.memory)?
            };
            self.run()?.supply(page, last)?;
            if !last {
                // Let the runner check the request deadline between scan
                // batches.
                return Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Remain));
            }
            // No scan batch follows the last one: take the first result page
            // in the same call, as native aggregation returns its result with
            // the last source batch.
            step = self.run()?.next().await?;
        }
        match step {
            Step::Input => Err(diagnostic("input requested after the last source page")),
            Step::Output(None) => {
                #[cfg(all(test, feature = "testexport"))]
                crate::tiforth_count_test::record_eof(&self.quota);
                Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Drain))
            }
            Step::Output(Some(page)) => {
                tiforth_types::check_declared_at(&self.declared, &page, 0..page.num_rows())
                    .map_err(diagnostic)?;
                #[cfg(feature = "testexport")]
                if self.stages.emitted().is_none() {
                    if let Some(counts) = page.column(1).as_any().downcast_ref::<Int64Array>() {
                        crate::tiforth_count_test::capture(&self.quota, counts);
                    }
                }
                let columns = match &mut self.arrow {
                    Some(arrow) => {
                        arrow.push(page);
                        LazyBatchColumnVec::empty()
                    }
                    None => {
                        #[cfg(any(test, feature = "testexport"))]
                        let _export = self.boundary.export(1);
                        if self.slots.is_empty() {
                            crate::tiforth_projection::output_columns(&page, &self.schema)?
                        } else {
                            count_columns(&page)?
                        }
                    }
                };
                Ok((columns, BatchExecIsDrain::Remain))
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

    async fn next_batch(&mut self, _scan_rows: usize) -> BatchExecuteResult {
        if let Some(arrow) = &mut self.arrow {
            arrow.clear();
        }
        let mut warnings = EvalWarnings::default();
        self.stages.begin();
        let (columns, mut status) = match self.step(&mut warnings).await {
            Ok((columns, drained)) => (columns, Ok(drained)),
            Err(e) => (LazyBatchColumnVec::empty(), Err(e)),
        };
        #[cfg(feature = "testexport")]
        let consumed = self.stages.emitted().is_some();
        let rows = self
            .arrow
            .as_ref()
            .map_or(columns.rows_len(), ArrowOutput::rows);
        let rows = self.stages.finish(rows, &mut warnings, &mut status);
        if status.is_err() {
            if let Some(arrow) = &mut self.arrow {
                arrow.clear();
            }
        }
        #[cfg(feature = "testexport")]
        if consumed {
            if let Some(observer) = &self.observer {
                observer.lock().unwrap().finishes +=
                    usize::from(matches!(status, Ok(BatchExecIsDrain::Drain)));
            }
        } else {
            match &self.arrow {
                Some(arrow) => resolved::observe_arrow_handoff(
                    &self.observer,
                    arrow,
                    matches!(status, Ok(BatchExecIsDrain::Drain)),
                ),
                None => resolved::observe_handoff(
                    &self.observer,
                    &columns,
                    matches!(status, Ok(BatchExecIsDrain::Drain)),
                ),
            }
        }
        let columns = if columns.columns_len() > 0
            && !self.slots.is_empty()
            && self.slots.as_slice() != [0, 1]
        {
            self.slots
                .iter()
                .map(|&slot| columns[slot].clone())
                .collect::<Vec<_>>()
                .into()
        } else {
            columns
        };
        BatchExecuteResult {
            logical_rows: (0..rows).collect(),
            physical_columns: columns,
            warnings,
            is_drained: status,
        }
    }

    fn collect_exec_stats(&mut self, dest: &mut ExecuteStats) {
        self.stages.collect(dest);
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
    fn route_arrow_output(&mut self) -> bool {
        // TiKV's write-back builds `[count, key]` from page columns 1 and 0,
        // and each result slot reads one of them. Read the page column
        // instead of cloning the column.
        if self.slots.is_empty() {
            self.arrow = Some(ArrowOutput::new(WriteBack::Projection));
            return true;
        }
        let permutation = self.slots.iter().map(|&slot| usize::from(slot == 0));
        self.arrow = Some(ArrowOutput::new(WriteBack::Count).permuted(permutation.collect()));
        true
    }
    fn take_arrow_output(&mut self) -> Option<ArrowOutput> {
        let output = self.arrow.as_mut()?;
        #[cfg(any(test, feature = "testexport"))]
        {
            output.boundary = self.boundary.clone();
        }
        output.take()
    }
}

#[cfg(test)]
mod tests {
    use std::task::Poll;

    use futures::executor::block_on;
    use tiforth_pipeline::push::Turn;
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

    fn long_count(budget: Budget, quota: Arc<MemoryQuota>) -> CountExec<MockExecutor> {
        let slots: Vec<_> = (0..1024).collect();
        let keys: Vec<_> = slots.iter().map(|i| (i % 32) as i64).collect();
        let src = MockExecutor::new(
            vec![key()],
            (0..128)
                .map(|i| {
                    batch(
                        &keys,
                        &slots,
                        if i == 127 {
                            BatchExecIsDrain::Drain
                        } else {
                            BatchExecIsDrain::Remain
                        },
                    )
                })
                .collect(),
        );
        CountPlan::bind(&agg(), src.schema())
            .unwrap()
            .build(src, quota, NonZeroUsize::MIN, budget)
            .unwrap()
    }

    #[test]
    fn a_long_aggregate_yields_the_only_worker_to_a_short_request() {
        use std::{sync::mpsc, time::Duration};
        let watchdog = Duration::from_secs(20);
        let pool = yatp::pool::Builder::new("aggregate-fairness")
            .max_thread_count(1)
            .build_future_pool();
        let (started, ready) = mpsc::channel();
        let (go, resume) = mpsc::channel();
        let (sent, results) = mpsc::channel();
        let large = sent.clone();
        pool.spawn(async move {
            let quota = Arc::new(MemoryQuota::new(16 << 20));
            let budget = Budget::default();
            let mut exec = long_count(budget.clone(), quota.clone());
            assert_eq!(
                exec.next_batch(32).await.is_drained.unwrap(),
                BatchExecIsDrain::Remain
            );
            assert_eq!(exec.src.results.len(), 127);
            // Queue the short request only after the large one is running.
            started.send(()).unwrap();
            resume.recv_timeout(watchdog).unwrap();
            budget.expire_slice();
            let mut counts = Vec::new();
            loop {
                let result = exec.next_batch(32).await;
                if !result.logical_rows.is_empty() {
                    let values = result.physical_columns[0].decoded().to_int_vec();
                    counts.extend(result.logical_rows.iter().map(|&i| values[i].unwrap()));
                }
                if result.is_drained.unwrap() == BatchExecIsDrain::Drain {
                    break;
                }
            }
            assert_eq!(counts, vec![4096; 32]);
            drop(exec);
            assert_eq!(quota.in_use(), 0);
            large.send("long").unwrap();
        });
        ready.recv_timeout(watchdog).unwrap();
        pool.spawn(async move {
            let quota = Arc::new(MemoryQuota::new(1 << 20));
            let src = MockExecutor::new(
                vec![key()],
                vec![batch(&[9], &[0], BatchExecIsDrain::Drain)],
            );
            let mut exec = CountPlan::bind(&agg(), src.schema())
                .unwrap()
                .build(src, quota.clone(), NonZeroUsize::MIN, Budget::default())
                .unwrap();
            let page = exec.next_batch(1).await;
            page.is_drained.unwrap();
            assert_eq!(page.logical_rows, [0]);
            assert_eq!(page.physical_columns[0].decoded().to_int_vec()[0], Some(1));
            drop(exec);
            assert_eq!(quota.in_use(), 0);
            sent.send("short").unwrap();
        });
        go.send(()).unwrap();
        assert_eq!(results.recv_timeout(watchdog).unwrap(), "short");
        assert_eq!(results.recv_timeout(watchdog).unwrap(), "long");
    }

    #[test]
    fn aggregate_deadline_during_cpu_yield_stops_before_the_next_source_read() {
        use std::{future::Future, task::Context, time::Duration};

        use tikv_util::deadline::Deadline;
        let quota = Arc::new(MemoryQuota::new(16 << 20));
        let deadline = Deadline::from_now(Duration::from_millis(250));
        let budget = Budget::new(Some(deadline));
        let mut exec = long_count(budget.clone(), quota.clone());
        let first = block_on(exec.next_batch(32));
        assert_eq!(first.is_drained.unwrap(), BatchExecIsDrain::Remain);
        assert_eq!(exec.src.results.len(), 127);
        budget.expire_slice();
        // The slice ends inside the run, before its next BP step.
        assert!(matches!(exec.run().unwrap().turn(), Ok(Turn::Yielded)));
        {
            let mut next = std::pin::pin!(exec.run().unwrap().next());
            let mut cx = Context::from_waker(futures::task::noop_waker_ref());
            assert!(next.as_mut().poll(&mut cx).is_pending());
            assert!(budget.yielding());
            std::thread::sleep(deadline.remaining_duration() + Duration::from_millis(5));
            assert!(deadline.check().is_err());
            assert!(matches!(next.as_mut().poll(&mut cx), Poll::Ready(Err(_))));
        }
        // The deadline ended the run, which released what it held. It has no
        // result to give after that.
        assert_eq!(quota.in_use(), 0);
        assert!(exec.run().unwrap().turn().is_err());
        assert_eq!(exec.src.results.len(), 127);
        drop(exec);
    }

    #[test]
    fn draining_a_result_rechecks_the_request_slice() {
        use std::{future::Future, task::Context};
        let keys: Vec<_> = (0..2 * COUNT_OUTPUT_ROWS as i64).collect();
        let rows: Vec<_> = (0..keys.len()).collect();
        let quota = Arc::new(MemoryQuota::new(16 << 20));
        let budget = Budget::default();
        let src = MockExecutor::new(
            vec![key()],
            vec![batch(&keys, &rows, BatchExecIsDrain::Drain)],
        );
        let mut exec = CountPlan::bind(&agg(), src.schema())
            .unwrap()
            .build(src, quota.clone(), NonZeroUsize::MIN, budget.clone())
            .unwrap();
        let first = block_on(exec.next_batch(1));
        assert_eq!(first.logical_rows.len(), COUNT_OUTPUT_ROWS);
        budget.expire_slice();
        {
            let mut next = std::pin::pin!(exec.next_batch(1));
            let mut cx = Context::from_waker(futures::task::noop_waker_ref());
            assert!(next.as_mut().poll(&mut cx).is_pending());
            assert!(budget.yielding());
            assert_eq!(block_on(next).logical_rows.len(), COUNT_OUTPUT_ROWS);
        }
        let end = block_on(exec.next_batch(1));
        assert_eq!(end.is_drained.unwrap(), BatchExecIsDrain::Drain);
        drop(exec);
        assert_eq!(quota.in_use(), 0);
    }

    #[test]
    fn count_key_keeps_a_late_physical_null_until_host_receipt() {
        let mut page = batch(
            &[5; 12],
            &(0..12).collect::<Vec<_>>(),
            BatchExecIsDrain::Drain,
        );
        let mut values = vec![Some(5); 12];
        values[9] = None;
        page.physical_columns = vec![VectorValue::Int(values.into())].into();
        let src = MockExecutor::new(vec![key()], vec![page]);
        let quota = Arc::new(MemoryQuota::new(1024 * 1024));
        let mut exec = CountPlan::bind(&agg(), src.schema())
            .unwrap()
            .build(src, quota.clone(), NonZeroUsize::MIN, Budget::default())
            .unwrap();

        let result = block_on(exec.next_batch(32));
        let error = result.is_drained.unwrap_err().to_string();
        assert!(error.contains("NullabilityViolation"), "{error}");
        assert!(result.logical_rows.is_empty());
        drop(exec);
        assert_eq!(quota.in_use(), 0);
    }

    #[test]
    fn count_asks_for_a_page_without_waiting_for_it() {
        for width in [1, 4] {
            for cancelled in [true, false] {
                let src = MockExecutor::new(
                    vec![key()],
                    vec![
                        batch(&[3, 9, 9], &[0, 1, 2], BatchExecIsDrain::Remain),
                        batch(&[3, 9], &[0, 1], BatchExecIsDrain::Drain),
                    ],
                );
                let quota = Arc::new(MemoryQuota::new(1024 * 1024));
                let mut exec = CountPlan::bind(&agg(), src.schema())
                    .unwrap()
                    .build(
                        src,
                        quota.clone(),
                        NonZeroUsize::new(width).unwrap(),
                        Budget::default(),
                    )
                    .unwrap();
                // Asking again changes nothing, and an empty page that is not
                // the last one is no page.
                for _ in 0..2 {
                    assert!(matches!(
                        block_on(exec.run().unwrap().next()),
                        Ok(Step::Input)
                    ));
                    assert!(quota.in_use() > 0);
                    exec.run().unwrap().supply(None, false).unwrap();
                }
                if !cancelled {
                    let (mut rows, _) = drain_counts(&mut exec, 32);
                    rows.sort_unstable();
                    assert_eq!(rows, [(3, 2), (9, 3)]);
                }
                drop(exec);
                assert_eq!(quota.in_use(), 0);
            }
        }
    }

    #[test]
    fn count_first_page_error_precedes_payload_and_releases_lanes() {
        for width in [1, 4] {
            let mut input = batch(&[3], &[0], BatchExecIsDrain::Drain);
            input.is_drained = Err(diagnostic("first page failure"));
            input.physical_columns = LazyBatchColumnVec::empty();
            let src = MockExecutor::new(vec![key()], vec![input]);
            let quota = Arc::new(MemoryQuota::new(1024 * 1024));
            let mut exec = CountPlan::bind(&agg(), src.schema())
                .unwrap()
                .build(
                    src,
                    quota.clone(),
                    NonZeroUsize::new(width).unwrap(),
                    Default::default(),
                )
                .unwrap();
            let failed = block_on(exec.next_batch(32));
            assert!(failed.logical_rows.is_empty());
            assert!(
                failed
                    .is_drained
                    .unwrap_err()
                    .to_string()
                    .contains("first page failure")
            );
            drop(exec);
            assert_eq!(quota.in_use(), 0);
        }
    }

    #[test]
    fn count_first_quota_failure_never_reads_the_source() {
        for width in [1, 4] {
            let mut page = batch(&[1], &[0], BatchExecIsDrain::Drain);
            page.is_drained = Err(diagnostic("source must not be polled"));
            let src = MockExecutor::new(vec![key()], vec![page]);
            let quota = Arc::new(MemoryQuota::new(1));
            let mut exec = CountPlan::bind(&agg(), src.schema())
                .unwrap()
                .build(
                    src,
                    quota.clone(),
                    NonZeroUsize::new(width).unwrap(),
                    Default::default(),
                )
                .unwrap();
            let failed = block_on(exec.next_batch(32));
            assert!(failed.logical_rows.is_empty());
            let error = failed.is_drained.unwrap_err().to_string();
            assert!(error.contains("Denied"), "{error}");
            assert_eq!(exec.src.results.len(), 1);
            drop(exec);
            assert_eq!(quota.in_use(), 0);
        }
    }

    #[test]
    fn count_reads_one_batch_per_call_even_an_empty_one() {
        for width in [1, 4] {
            let mut pages = Vec::new();
            for key in 0..=width {
                pages.push(batch(&[], &[], BatchExecIsDrain::Remain));
                pages.push(batch(&[key as i64], &[0], BatchExecIsDrain::Remain));
            }
            pages.push(batch(&[], &[], BatchExecIsDrain::Drain));
            let src = MockExecutor::new(vec![key()], pages);
            let quota = Arc::new(MemoryQuota::new(1024 * 1024));
            let mut exec = CountPlan::bind(&agg(), src.schema())
                .unwrap()
                .build(
                    src,
                    quota.clone(),
                    NonZeroUsize::new(width).unwrap(),
                    Default::default(),
                )
                .unwrap();
            for _ in 0..2 * (width + 1) {
                let before = exec.src.results.len();
                let output = block_on(exec.next_batch(32));
                assert_eq!(exec.src.results.len(), before - 1);
                assert!(output.is_drained.unwrap().is_remain());
                assert!(output.logical_rows.is_empty());
            }
            let (mut rows, _) = drain_counts(&mut exec, 32);
            rows.sort_unstable();
            let expected: Vec<_> = (0..=width).map(|k| (k as i64, 1)).collect();
            assert_eq!(rows, expected);
            assert_eq!(exec.src.results.len(), 0);
            drop(exec);
            assert_eq!(quota.in_use(), 0);
        }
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
        // Both columns carry NOT NULL declarations. Only the group key
        // is present in the specialized carrier.
        assert!(!CountPlan::one_word(&other_column, &[key(), key()]));
        assert!(CountPlan::bind(&other_column, &[key(), key()]).is_none());
        assert!(CountPlan::one_word(&agg(), &[key()]));
        assert_eq!(
            CountPlan::bind(&agg(), &[key()]).unwrap().argument,
            CountArgument::Column(0)
        );
    }

    // TiForth stores an INT at its declared width (#bootstrap:#130). A signed
    // key of any width still routes, as it did when every signed integer was
    // stored as Int64, and crosses as a BIGINT word; an unsigned key is still
    // refused.
    #[test]
    fn narrow_signed_keys_route_as_before() {
        use FieldTypeTp::{Int24, Long, Short, Tiny};
        for tp in [Tiny, Short, Int24, Long] {
            let key = FieldTypeBuilder::new()
                .tp(tp)
                .flag(FieldTypeFlag::NOT_NULL)
                .build();
            let mut agg = agg();
            agg.mut_group_by()[0] = ExprDefBuilder::column_ref(0, tp).build();
            agg.mut_agg_func()[0].mut_children()[0] = ExprDefBuilder::column_ref(0, tp).build();
            let src = MockExecutor::new(
                vec![key.clone()],
                vec![batch(&[-5, 8, -5], &[0, 1, 2], BatchExecIsDrain::Drain)],
            );
            let quota = Arc::new(MemoryQuota::new(1024 * 1024));
            let mut exec = CountPlan::bind(&agg, src.schema())
                .unwrap_or_else(|| panic!("{tp:?} key declined"))
                .build(src, quota.clone(), NonZeroUsize::MIN, Default::default())
                .unwrap();
            let (mut received, _) = drain_counts(&mut exec, 32);
            received.sort_unstable();
            assert_eq!(received, [(-5, 2), (8, 1)], "{tp:?}");
            drop(exec);
            assert_eq!(quota.in_use(), 0);
            let mut unsigned = key;
            unsigned.set_flag((FieldTypeFlag::NOT_NULL | FieldTypeFlag::UNSIGNED).bits());
            let settings =
                crate::tiforth_resolved::statement_settings(&Default::default()).unwrap();
            assert!(
                CountPlan::bind_request(&agg, &[unsigned], &settings, "").is_err(),
                "{tp:?}"
            );
        }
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

    /// Drains the route at one runner demand; returns the (key, count) rows
    /// and the size of each non-empty result page.
    fn drain_counts(
        exec: &mut CountExec<MockExecutor>,
        demand: usize,
    ) -> (Vec<(i64, i64)>, Vec<usize>) {
        let mut received = Vec::new();
        let mut pages = Vec::new();
        loop {
            let output = block_on(exec.next_batch(demand));
            let drained = output.is_drained.unwrap();
            assert!(output.logical_rows.len() <= COUNT_OUTPUT_ROWS);
            if !output.logical_rows.is_empty() {
                pages.push(output.logical_rows.len());
                let counts = output.physical_columns[0].decoded().to_int_vec();
                let keys = output.physical_columns[1].decoded().to_int_vec();
                for i in output.logical_rows {
                    received.push((keys[i].unwrap(), counts[i].unwrap()));
                }
            }
            if drained == BatchExecIsDrain::Drain {
                return (received, pages);
            }
        }
    }

    // Native aggregation returns all of its groups in one batch whatever the
    // runner asks for. This route returns pages of up to one runner batch,
    // also regardless of the demand, without losing or repeating a group.
    #[test]
    fn result_pages_ignore_the_runner_demand_up_to_one_batch() {
        // One full result page and 65 more groups.
        let keys: Vec<_> = (0..COUNT_OUTPUT_ROWS as i64 + 65).collect();
        let rows: Vec<_> = (0..keys.len()).collect();
        for demand in [49, 20, 1] {
            let src = MockExecutor::new(
                vec![key()],
                vec![batch(&keys, &rows, BatchExecIsDrain::Drain)],
            );
            let quota = Arc::new(MemoryQuota::new(128 * 1024));
            let mut exec = CountPlan::bind(&agg(), src.schema())
                .unwrap()
                .build(
                    src,
                    quota.clone(),
                    std::num::NonZeroUsize::MIN,
                    Default::default(),
                )
                .unwrap();
            let (mut received, pages) = drain_counts(&mut exec, demand);
            assert_eq!(pages, [COUNT_OUTPUT_ROWS, 65], "demand {demand}");
            received.sort_unstable();
            assert_eq!(received, keys.iter().map(|&k| (k, 1)).collect::<Vec<_>>());
            drop(exec);
            assert_eq!(quota.in_use(), 0);
        }
    }

    // 513 groups come back as one page, as native returns them; 4096 groups
    // as four full pages. The source arrives in runner-sized scan batches and
    // the runner starts by asking for 32 rows.
    #[test]
    fn grouped_count_pages_for_513_and_4096_groups() {
        for (groups, expected) in [(513_usize, vec![513]), (4096, vec![COUNT_OUTPUT_ROWS; 4])] {
            for tasks in [1, 4] {
                let keys: Vec<_> = (0..groups as i64).rev().collect();
                let mut batches = Vec::new();
                let mut start = 0;
                let mut size = 32;
                while start < keys.len() {
                    let end = (start + size).min(keys.len());
                    let drained = if end == keys.len() {
                        BatchExecIsDrain::Drain
                    } else {
                        BatchExecIsDrain::Remain
                    };
                    let rows: Vec<_> = (0..end - start).collect();
                    batches.push(batch(&keys[start..end], &rows, drained));
                    start = end;
                    size = (size * 2).min(BATCH_MAX_SIZE);
                }
                let src = MockExecutor::new(vec![key()], batches);
                let quota = Arc::new(MemoryQuota::new(1024 * 1024));
                let mut exec = CountPlan::bind(&agg(), src.schema())
                    .unwrap()
                    .build(
                        src,
                        quota.clone(),
                        std::num::NonZeroUsize::new(tasks).unwrap(),
                        Default::default(),
                    )
                    .unwrap();
                let (mut received, pages) = drain_counts(&mut exec, 32);
                assert_eq!(pages, expected, "{groups} groups, {tasks} tasks");
                received.sort_unstable();
                let mut want: Vec<_> = keys.iter().map(|&k| (k, 1)).collect();
                want.sort_unstable();
                assert_eq!(received, want, "{groups} groups, {tasks} tasks");
                drop(exec);
                assert_eq!(quota.in_use(), 0);
            }
        }
    }

    #[test]
    fn late_output_quota_error_follows_its_valid_native_prefix() {
        // One full result page, then a second page of 65 groups.
        let keys: Vec<_> = (0..COUNT_OUTPUT_ROWS as i64 + 65).collect();
        let rows: Vec<_> = (0..keys.len()).collect();
        let src = MockExecutor::new(
            vec![key()],
            vec![batch(&keys, &rows, BatchExecIsDrain::Drain)],
        );
        let quota = Arc::new(MemoryQuota::new(128 * 1024));
        let mut exec = CountPlan::bind(&agg(), src.schema())
            .unwrap()
            .build(
                src,
                quota.clone(),
                std::num::NonZeroUsize::MIN,
                Default::default(),
            )
            .unwrap();
        // The only source batch is the last one, so its call already
        // returns the first result page, as native aggregation does.
        let first = block_on(exec.next_batch(COUNT_OUTPUT_ROWS));
        assert_eq!(first.logical_rows.len(), COUNT_OUTPUT_ROWS);
        assert_eq!(
            first.is_drained.as_ref().unwrap(),
            &BatchExecIsDrain::Remain
        );
        // The valid prefix was delivered. The next BP output page cannot be
        // admitted, and the request fails after that prefix.
        quota.set_capacity(quota.in_use());
        let failed = block_on(exec.next_batch(COUNT_OUTPUT_ROWS));
        assert!(failed.logical_rows.is_empty());
        let error = failed.is_drained.unwrap_err().to_string();
        assert!(error.contains("Denied"), "{error}");
        drop(first);
        drop(exec);
        assert_eq!(quota.in_use(), 0);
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
                .build(
                    src,
                    quota.clone(),
                    std::num::NonZeroUsize::MIN,
                    Default::default(),
                )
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
            println!(
                "producer state before input={state} cap={}",
                quota.capacity()
            );
            let refusal = block_on(denied_exec.next_batch(1));
            assert!(refusal.logical_rows.is_empty());
            let error = refusal.is_drained.unwrap_err().to_string();
            assert!(error.ends_with("TiForth grouped COUNT: Denied"), "{error}");
            #[cfg(feature = "testexport")]
            {
                let denial = watch
                    .denial()
                    .expect("the first nonempty input was refused");
                assert_eq!(
                    (denial.site, denial.layout.charge(), denial.attempts),
                    (product::INPUT_KEYS, 64, 1)
                );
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
        // The first result page holds all three groups whatever the runner
        // asks for, as native aggregation returns them; the end of the output
        // is not read yet. Group iteration order is not a SQL contract.
        let first = loop {
            let r = block_on(exec.next_batch(1));
            assert!(r.is_drained.unwrap().is_remain());
            if !r.logical_rows.is_empty() {
                break r.physical_columns;
            }
        };
        let counts = first[0].decoded().to_int_vec();
        let keys = first[1].decoded().to_int_vec();
        let mut groups: Vec<_> = keys
            .iter()
            .zip(&counts)
            .map(|(k, c)| (k.unwrap(), c.unwrap()))
            .collect();
        groups.sort_unstable();
        assert_eq!(groups, [(-5, 3), (8, 1), (9, 1)]);
        drop(first);
        // That page was the whole result: nothing stays charged before the
        // end of the output is read.
        assert_eq!(quota.in_use(), 0);
        drop(exec);
        assert_eq!(quota.in_use(), 0);

        // Unread output: the second result page stays parked when the request
        // is dropped after the first page.
        quota.set_capacity(1024 * 1024);
        let keys: Vec<_> = (0..COUNT_OUTPUT_ROWS as i64 + 3).collect();
        let rows: Vec<_> = (0..keys.len()).collect();
        let src = MockExecutor::new(
            vec![key()],
            vec![batch(&keys, &rows, BatchExecIsDrain::Drain)],
        );
        let mut exec = CountPlan::bind(&agg(), src.schema())
            .unwrap()
            .build(
                src,
                quota.clone(),
                std::num::NonZeroUsize::MIN,
                Default::default(),
            )
            .unwrap();
        let first = block_on(exec.next_batch(1));
        assert_eq!(first.logical_rows.len(), COUNT_OUTPUT_ROWS);
        assert!(first.is_drained.unwrap().is_remain());
        drop(first.physical_columns);
        assert!(quota.in_use() > 0);
        drop(exec);
        assert_eq!(quota.in_use(), 0);
    }
}
