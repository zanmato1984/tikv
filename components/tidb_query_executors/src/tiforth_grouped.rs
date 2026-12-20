// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! TiForth grouped aggregation over a TiKV batch source. The scanner owns
//! ranges and continuation. We stop feeding at a batch boundary and finish
//! every group in this request before returning that boundary to the runner.

use tidb_query_datatype::{FieldTypeTp, builder::FieldTypeBuilder, expr::EvalConfig};
use tiforth_functions::statement::StatementSettings;
use tiforth_host_binding::{AggregateArgument, AggregateBinding, WireAggregate, bind_aggregate};
use tiforth_operator::{
    expression_program::ExpressionConfig,
    hash_agg::{HashAgg, HashAggColumn, HashAggOutput, HashAggPlan, HashAggProgress},
    projection::Projection,
};
use tiforth_types::{LogicalField, LogicalSchema};
use tikv_util::memory::OwnedAllocated;
use tipb::AggFunctionMode;

use super::*;
use crate::tiforth_projection::resolved::{Binding, BoundInputs, TypedInputs};

#[derive(Default)]
struct Arguments {
    exprs: Vec<Expr>,
    columns: Vec<(usize, usize)>,
}

impl Arguments {
    fn add(&mut self, expr: &Expr) -> Result<usize> {
        let next = self.exprs.len();
        if expr.get_tp() == ExprType::ColumnRef {
            let offset = crate::tiforth_bigint::column_offset(expr)
                .ok_or_else(|| diagnostic("invalid aggregate column offset"))?;
            if let Some((_, slot)) = self.columns.iter().find(|(i, _)| *i == offset) {
                return Ok(*slot);
            }
            self.columns.push((offset, next));
        }
        self.exprs.push(expr.clone());
        Ok(next)
    }
}

fn count_field() -> FieldType {
    FieldTypeBuilder::new()
        .tp(FieldTypeTp::LongLong)
        .flag(FieldTypeFlag::UNSIGNED)
        .build()
}

fn field(expr: &Expr, native: &[FieldType]) -> Result<FieldType> {
    if let Some(slot) = crate::tiforth_bigint::column_offset(expr) {
        return native
            .get(slot)
            .cloned()
            .ok_or_else(|| diagnostic("unknown group column"));
    }
    Ok(expr.get_field_type().clone())
}

fn descriptor(
    request: &Aggregation,
    native: &[FieldType],
    settings: &StatementSettings,
) -> Result<(Vec<Expr>, HashAggPlan, Vec<FieldType>)> {
    let mut inputs = Arguments::default();
    let groups = request
        .get_group_by()
        .iter()
        .map(|expr| inputs.add(expr))
        .collect::<Result<Vec<_>>>()?;
    let mut calls = Vec::new();
    let mut outputs = Vec::new();
    let mut fields = Vec::new();
    for (ordinal, def) in request.get_agg_func().iter().enumerate() {
        let mut args = Vec::new();
        for child in def.get_children() {
            if def.get_tp() == ExprType::Count
                && !def.get_has_distinct()
                && child.get_children().is_empty()
                && matches!(
                    def.get_agg_func_mode(),
                    AggFunctionMode::CompleteMode | AggFunctionMode::Partial1Mode
                )
                && (child.get_tp() == ExprType::Null
                    || (matches!(child.get_tp(), ExprType::Int64 | ExprType::Uint64)
                        && child.get_val().len() == 8))
            {
                args.push(AggregateArgument::Constant {
                    null: child.get_tp() == ExprType::Null,
                });
            } else {
                args.push(AggregateArgument::Column(inputs.add(child)?));
            }
        }
        // Legacy TiKV plans omit the phase. Its native AVG emits a count
        // followed by a subtotal, even when the mode field is absent.
        let mode = if def.get_tp() == ExprType::Avg && !def.has_agg_func_mode() {
            AggFunctionMode::Partial1Mode
        } else {
            def.get_agg_func_mode()
        };
        let mut result = crate::tiforth_field::wire(def.get_field_type());
        // As in rewrite_exp_for_sum_avg, widen integer values to DECIMAL.
        // Only infer a missing width. Preserve the native output descriptor
        // as received, including any explicit precision and scale.
        if matches!(def.get_tp(), ExprType::Sum | ExprType::Avg)
            && result.ty.code == FieldTypeTp::NewDecimal as i32
            && !def.get_field_type().has_flen()
            && def.get_children().len() == 1
            && matches!(
                field(&def.get_children()[0], native)?.as_accessor().tp(),
                FieldTypeTp::Tiny
                    | FieldTypeTp::Short
                    | FieldTypeTp::Int24
                    | FieldTypeTp::Long
                    | FieldTypeTp::LongLong
            )
        {
            result.ty.flen = tidb_query_datatype::MAX_DECIMAL_WIDTH as i32;
        }
        let wire = WireAggregate {
            name: &format!("{:?}", def.get_tp()),
            mode: crate::tiforth_resolved::aggregate_mode(mode)
                .ok_or_else(|| diagnostic("unsupported aggregate phase"))?,
            distinct: def.get_has_distinct(),
            arguments: &args,
            result,
            ordered: !def.get_order_by().is_empty(),
            grouping_id: 0,
        };
        let column = match bind_aggregate(&wire, &groups, settings.div_precision_increment)
            .map_err(diagnostic)?
        {
            AggregateBinding::GroupKey(index) => HashAggColumn::Group(index),
            AggregateBinding::Call(call) => {
                let index = calls.len();
                if def.get_tp() == ExprType::Avg
                    && matches!(
                        mode,
                        AggFunctionMode::Partial1Mode | AggFunctionMode::Partial2Mode
                    )
                {
                    outputs.push(HashAggOutput {
                        name: format!("partial_count_{ordinal}"),
                        column: HashAggColumn::PartialCount(index),
                    });
                    fields.push(count_field());
                }
                calls.push(call);
                HashAggColumn::Aggregate(index)
            }
        };
        outputs.push(HashAggOutput {
            name: format!("aggregate_{ordinal}"),
            column,
        });
        fields.push(match def.get_tp() {
            ExprType::Count => count_field(),
            ExprType::First | ExprType::Min | ExprType::Max if !def.has_field_type() => {
                field(&def.get_children()[0], native)?
            }
            _ => def.get_field_type().clone(),
        });
    }
    for (index, key) in request.get_group_by().iter().enumerate() {
        outputs.push(HashAggOutput {
            name: format!("key_{index}"),
            column: HashAggColumn::Group(index),
        });
        fields.push(field(key, native)?);
    }
    Ok((
        inputs.exprs,
        HashAggPlan {
            groups,
            calls,
            outputs,
        },
        fields,
    ))
}

pub(crate) struct GroupedPlan {
    output: Vec<FieldType>,
    projection: Projection,
    typed: TypedInputs,
    raw: Arc<Schema>,
    input: Arc<Input>,
    progress: Option<HashAggProgress>,
    pull: tiforth_pipeline::pull::BatchPull<HashAggError>,
    config: Arc<EvalConfig>,
    quota: Arc<MemoryQuota>,
}

impl GroupedPlan {
    pub(crate) fn bind(
        request: &Aggregation,
        native: &[FieldType],
        config: Arc<EvalConfig>,
        settings: &StatementSettings,
        quota: Arc<MemoryQuota>,
        tasks: NonZeroUsize,
        id: &str,
    ) -> Result<Option<Self>> {
        if request.get_group_by().is_empty()
            || request.get_streamed()
            || !request.get_rpn_group_by().is_empty()
            || !request.get_rpn_agg_func().is_empty()
            || request.get_agg_func().iter().any(|def| {
                !matches!(
                    def.get_tp(),
                    ExprType::Count
                        | ExprType::First
                        | ExprType::Avg
                        | ExprType::Sum
                        | ExprType::SumInt
                        | ExprType::Min
                        | ExprType::Max
                        | ExprType::AggBitAnd
                        | ExprType::AggBitOr
                        | ExprType::AggBitXor
                        | ExprType::VarPop
                        | ExprType::VarSamp
                )
            })
        {
            return Ok(None);
        }
        let (exprs, plan, output) = descriptor(request, native, settings)?;
        let inputs = match BoundInputs::bind(&exprs, native, config.clone(), settings, id, false)? {
            Binding::Bound(inputs) => inputs,
            Binding::Native(_) => return Ok(None),
        };
        let fields = BoundInputs::fields(&inputs.logical);
        let outputs = inputs
            .bound
            .iter()
            .enumerate()
            .map(|(i, b)| (format!("input_{i}"), b.clone()))
            .collect::<Vec<_>>();
        let memory = crate::tiforth_memory::host_memory(quota.clone());
        let projection: Projection =
            Projection::build_bound(&outputs, inputs.logical_schema(&fields)?, memory.clone(), 0)
                .map_err(diagnostic)?
                .with_output_effect_order(tiforth_expression::OutputEffectOrder::RowMajor)
                .with_config(
                    ExpressionConfig::default()
                        .context(inputs.statement())
                        .diagnostics(inputs.reporter()),
                )
                .map_err(diagnostic)?;
        let schema = Arc::new(
            Projection::<broken_pipeline::traits::arrow::ArrowTypes>::bound_output_schema(&outputs)
                .map_err(diagnostic)?,
        );
        let logical = outputs
            .iter()
            .enumerate()
            .map(|(i, (name, b))| LogicalField {
                id: i as u64,
                name,
                sql_type: b.result_type().sql_type,
                nullable: b.result_type().nullable,
            })
            .collect::<Vec<_>>();
        let layouts = outputs
            .iter()
            .map(|(_, b)| b.physical_layout())
            .collect::<Vec<_>>();
        let logical = LogicalSchema::new(&logical)
            .and_then(|s| s.with_layouts(&layouts))
            .map_err(diagnostic)?;
        let bound = HashAgg::bind(
            schema.clone(),
            logical,
            plan,
            settings.time_zone,
            tasks,
            NonZeroUsize::new(BATCH_MAX_SIZE).unwrap(),
        )
        .map_err(diagnostic)?;
        let input = Arc::new(Input::new(tasks, false, memory.clone(), schema));
        let reader = input.clone();
        let (sink, progress) = if config.paging_size.is_some() || config.max_keys_read.is_some() {
            let (sink, progress) = bound
                .sink_with_group_progress::<HashAggTypes>(memory, || Ok(()))
                .map_err(diagnostic)?;
            (sink, Some(progress))
        } else {
            (
                bound.sink::<HashAggTypes>(memory).map_err(diagnostic)?,
                None,
            )
        };
        let pull = tiforth_pipeline::pull::BatchPull::new::<HashAggTypes, _>(move |output| {
            product::run_breaker_to(sink, reader, output)
        });
        Ok(Some(Self {
            output,
            projection,
            typed: inputs.typed,
            raw: inputs.arrow,
            input,
            progress,
            pull,
            config,
            quota,
        }))
    }

    pub(crate) fn build<Src: BatchExecutor>(self, src: Src, _id: &str) -> GroupedExec<Src> {
        GroupedExec {
            src,
            plan: self,
            waiter: None,
            #[cfg(feature = "testexport")]
            observer: crate::tiforth_projection_test::lookup(_id),
        }
    }
    fn project(
        &mut self,
        columns: &mut LazyBatchColumnVec,
        rows: &[usize],
        warnings: &mut EvalWarnings,
    ) -> Result<Option<Batch>> {
        if rows.is_empty() {
            return Ok(None);
        }
        let result = (|| {
            let arrays = self
                .typed
                .arrays(columns, rows, &self.raw, &self.input.memory, None)?;
            let schema = crate::tiforth_bigint::observed_schema(&self.raw, &arrays);
            let options = arrow_array::RecordBatchOptions::new().with_row_count(Some(rows.len()));
            let raw =
                RecordBatch::try_new_with_options(schema, arrays, &options).map_err(diagnostic)?;
            let projected = self.projection.project(&raw).map_err(diagnostic)?;
            record_executor_work(ExecutorName::batch_fast_hash_aggr, rows.len() as u64);
            Ok(Some(Arc::new(projected)))
        })();
        self.typed.take_warnings(warnings);
        if let Some(err) = self.typed.take_error() {
            return Err(err);
        }
        result
    }
}

pub(crate) struct GroupedExec<Src: BatchExecutor> {
    src: Src,
    plan: GroupedPlan,
    waiter: Option<SharedResumer>,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

impl<Src: BatchExecutor> GroupedExec<Src> {
    async fn next(&mut self) -> Result<Step> {
        poll_next(&mut self.plan.pull, &self.plan.input, BATCH_MAX_SIZE).await
    }

    // The runner stops on its own key/row budget even on Remain. Once
    // that budget can fire, expose all the accumulated groups together.
    async fn finish_page(&mut self, groups: usize) -> Result<LazyBatchColumnVec> {
        let mut result = LazyBatchColumnVec::empty();
        let mut charge = OwnedAllocated::new(self.plan.quota.clone());
        let mut count = 0usize;
        loop {
            let page = match self.next().await? {
                Step::Output(Some(page)) => page,
                Step::Output(None) => break,
                Step::Input(_) => return Err(diagnostic("aggregate requested input after EOF")),
            };
            count = count
                .checked_add(page.num_rows())
                .filter(|&n| n <= groups)
                .ok_or_else(|| diagnostic("group count exceeded at page handoff"))?;
            // Pre-admit the row indices, validity and fixed-width columns;
            // Binary payloads are admitted as their pages become available.
            if result.columns_len() == 0 {
                let mut width = std::mem::size_of::<usize>();
                for col in page.columns() {
                    let bytes = match col.data_type() {
                        DataType::Decimal128(..)
                        | DataType::Decimal256(..)
                        | DataType::FixedSizeBinary(_) => {
                            std::mem::size_of::<tidb_query_datatype::codec::mysql::Decimal>()
                        }
                        _ => 8,
                    };
                    width = width
                        .checked_add(bytes + 1)
                        .ok_or_else(|| diagnostic("group page too wide"))?;
                }
                charge
                    .alloc(
                        groups
                            .checked_mul(width)
                            .ok_or_else(|| diagnostic("group page too large"))?,
                    )
                    .map_err(diagnostic)?;
            }
            for col in page.columns() {
                if let Some(bytes) = col.as_any().downcast_ref::<arrow_array::BinaryArray>() {
                    charge
                        .alloc(
                            bytes
                                .value_data()
                                .len()
                                .checked_mul(2)
                                .ok_or_else(|| diagnostic("group payload too large"))?,
                        )
                        .map_err(diagnostic)?;
                }
            }
            let mut values = crate::tiforth_projection::output_columns(&page, &self.plan.output)?;
            if result.columns_len() == 0 {
                result = if count == groups {
                    values
                } else {
                    let mut dest = values.clone_empty(groups);
                    append(&mut dest, &mut values);
                    dest
                };
            } else {
                append(&mut result, &mut values);
            }
        }
        if count != groups {
            return Err(diagnostic("aggregate lost rows before page handoff"));
        }
        Ok(result)
    }

    async fn step(
        &mut self,
        warnings: &mut EvalWarnings,
    ) -> Result<(LazyBatchColumnVec, BatchExecIsDrain)> {
        let step = match self.waiter.take() {
            Some(waiter) => Step::Input(waiter),
            None => self.next().await?,
        };
        let waiter = match step {
            Step::Input(waiter) => waiter,
            Step::Output(Some(page)) => {
                return Ok((
                    crate::tiforth_projection::output_columns(&page, &self.plan.output)?,
                    BatchExecIsDrain::Remain,
                ));
            }
            Step::Output(None) => {
                return Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Drain));
            }
        };
        let mut child = self.src.next_batch(BATCH_MAX_SIZE).await;
        *warnings = child.warnings;
        let drained = child.is_drained?;
        let page = self
            .plan
            .project(&mut child.physical_columns, &child.logical_rows, warnings)?;
        let budget = self.plan.progress.is_some();
        self.plan.input.place(page, !budget && drained.stop());
        waiter.resume();
        if !budget {
            return Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Remain));
        }
        // In a single-task pipeline, the next source park acknowledges
        // consumption by the sink, even for an empty selection. Never pull
        // a speculative batch to find out if this page is complete.
        let Step::Input(next) = self.next().await? else {
            return Err(diagnostic("aggregate output before page close"));
        };
        let groups = self.plan.progress.as_ref().unwrap().group_count();
        let config = &self.plan.config;
        let end = if drained == BatchExecIsDrain::PagingDrain
            || config
                .paging_size
                .is_some_and(|limit| groups as u64 >= limit)
            || (drained == BatchExecIsDrain::Remain
                && config
                    .max_keys_read
                    .is_some_and(|limit| self.src.peek_scanned_rows_sum() as u64 >= limit))
        {
            BatchExecIsDrain::PagingDrain
        } else if drained == BatchExecIsDrain::Drain {
            BatchExecIsDrain::Drain
        } else {
            self.waiter = Some(next);
            return Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Remain));
        };
        self.plan.input.place(None, true);
        next.resume();
        Ok((self.finish_page(groups).await?, end))
    }
}

fn append(dest: &mut LazyBatchColumnVec, src: &mut LazyBatchColumnVec) {
    for (out, part) in dest.as_mut_slice().iter_mut().zip(src.as_mut_slice()) {
        out.mut_decoded().append(part.mut_decoded());
    }
}

#[async_trait]
impl<Src: BatchExecutor> BatchExecutor for GroupedExec<Src> {
    type StorageStats = Src::StorageStats;

    fn schema(&self) -> &[FieldType] {
        &self.plan.output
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
        let mut warnings = EvalWarnings::default();
        let (columns, status) = match self.step(&mut warnings).await {
            Ok((columns, drained)) => (columns, Ok(drained)),
            Err(error) => (LazyBatchColumnVec::empty(), Err(error)),
        };
        if !matches!(status, Ok(BatchExecIsDrain::Remain)) {
            self.waiter = None;
            self.plan.input.place(None, true);
        }
        #[cfg(feature = "testexport")]
        if let Some(observer) = &self.observer {
            let mut trace = observer.lock().unwrap();
            let drained = matches!(
                status,
                Ok(BatchExecIsDrain::Drain | BatchExecIsDrain::PagingDrain)
            );
            trace.pages.push((columns.rows_len(), drained));
            trace.finishes += usize::from(drained);
        }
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
