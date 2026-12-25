// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Bind the consumers of a blocking operator before installing its result
//! source. Its BP output channel runs on one task, independent of feed lanes.
use arrow_array::{Array, Int64Array, UInt64Array};
use arrow_schema::DataType;
use tikv_util::time::Instant;

use super::*;
use crate::{
    runner::routes::Routes,
    tiforth_count::{
        BlockingPlan, Budget, CountPlan,
        product::{Error as ProductError, Types},
    },
    tiforth_memory::OperatorMemory,
};

pub(super) struct Pending {
    slot: usize,
    prefix: Option<Box<Builder>>,
    producer: Producer,
}

enum Producer {
    Count {
        plan: CountPlan,
        quota: OperatorMemory,
        tasks: NonZeroUsize,
        budget: Budget,
    },
    General {
        plan: Box<BlockingPlan>,
        tp: ExecType,
        #[cfg(feature = "testexport")]
        id: String,
    },
}

impl Pending {
    pub(super) fn physical(&self, slot: usize) -> usize {
        match &self.producer {
            // The dedicated COUNT source emits [key, count] and maps
            // multiple SQL references to either physical slot.
            Producer::Count { plan, .. } => usize::from(plan.slots[slot] == 0),
            Producer::General { .. } => slot,
        }
    }
}

// The grouped count subtotal is a nonnegative Int64 word. TiKV names
// the same word unsigned for an unsigned COUNT operand of the next pipe.
pub(super) fn column(array: &ArrayRef, field: &FieldRef) -> ArrayRef {
    if field.data_type() == &DataType::UInt64 {
        if let Some(input) = array.as_any().downcast_ref::<Int64Array>() {
            // ScalarBuffer already describes the visible slice. Reuse
            // both buffers, including the validity offset, without copying.
            return Arc::new(UInt64Array::new(
                input.values().inner().clone().into(),
                input.nulls().cloned(),
            ));
        }
    }
    array.clone()
}

impl Builder {
    pub(crate) fn after_count(
        slot: usize,
        count: CountPlan,
        config: Arc<EvalConfig>,
        quota: OperatorMemory,
        tasks: NonZeroUsize,
        budget: Budget,
    ) -> Self {
        let mut builder = Self::new(&count.schema, config, quota.host(), NonZeroUsize::MIN);
        builder.result = Some(Box::new(Pending {
            slot,
            prefix: None,
            producer: Producer::Count {
                plan: count,
                quota,
                tasks,
                budget,
            },
        }));
        builder
    }

    pub(crate) fn after_blocker(
        slot: usize,
        tp: ExecType,
        mut plan: BlockingPlan,
        _id: &str,
        mut prefix: Option<Builder>,
    ) -> Self {
        let mut builder = plan.result_builder();
        if let Some(mut child) = prefix.take_if(|b| b.result.is_some()) {
            // Resolve aliases while the child still describes its result
            // channel. No slot of this consumer reads the scan directly.
            let rows = Arc::default();
            let meter = child.stages.is_empty().then(|| Arc::clone(&rows));
            plan.read_result(&mut child, meter);
            let mut pending = child.result.take().unwrap();
            let Producer::General {
                plan: head,
                tp: previous,
                ..
            } = &mut pending.producer
            else {
                unreachable!("specialized COUNT has no downstream sink");
            };
            head.follow(
                *previous,
                ResultStages {
                    stages: child.stages,
                    nodes: child.nodes,
                    limits: child.limits,
                    summary: ExecSummaryCollectorEnabled::new(pending.slot),
                    rows,
                },
                plan,
            );
            pending.slot = slot;
            *previous = tp;
            builder.result = Some(pending);
            return builder;
        }
        builder.result = Some(Box::new(Pending {
            slot,
            prefix: prefix.map(Box::new),
            producer: Producer::General {
                plan: Box::new(plan),
                tp,
                #[cfg(feature = "testexport")]
                id: _id.to_owned(),
            },
        }));
        builder
    }

    pub(crate) fn finish_dag<Src: BatchExecutor + 'static>(
        mut self,
        src: Src,
        chain: Option<&mut DirectChain>,
        routes: &Routes,
    ) -> Result<Box<dyn BatchExecutor<StorageStats = Src::StorageStats>>> {
        let Some(pending) = self.result.take() else {
            return Ok(Box::new(self.finish(src, chain, routes)?));
        };
        let Pending {
            slot,
            producer,
            prefix,
        } = *pending;
        let root = self
            .nodes
            .last()
            .map_or(slot, |n| n.summary.get_output_index());
        let tail = (root != slot).then(|| {
            Box::new(ResultStages {
                stages: self.stages,
                nodes: self.nodes,
                limits: self.limits,
                summary: ExecSummaryCollectorEnabled::new(slot),
                rows: Arc::default(),
            })
        });
        let record = |tp, tail: Option<&ResultStages>| {
            if let Some(result) = tail {
                result.record(routes, tp, root);
            } else {
                routes.stream(slot, tp, root);
            }
        };
        match producer {
            Producer::Count {
                mut plan,
                quota,
                tasks,
                budget,
            } => {
                plan.schema = self.fields;
                if self.projected {
                    plan.slots.clear();
                } else if let Some(aliases) = self.aliases {
                    plan.slots = aliases.iter().map(|&i| plan.slots[i]).collect();
                }
                let exec = plan.build_result(src, quota, tasks, budget, tail)?;
                let exec = match chain.and_then(|c| c.replace(exec.direct_needs(), true)) {
                    Some(handle) => exec.read_direct(handle),
                    None => exec,
                };
                #[cfg(any(test, feature = "testexport"))]
                let exec = exec.with_boundary(routes.boundary(root));
                record(ExecType::TypeAggregation, exec.result.as_deref());
                if exec.result.is_some() {
                    Ok(Box::new(exec))
                } else {
                    Ok(Box::new(exec.collect_summary(slot)))
                }
            }
            Producer::General {
                mut plan,
                tp,
                #[cfg(feature = "testexport")]
                id,
            } => {
                #[cfg(feature = "testexport")]
                let id = id.as_str();
                #[cfg(not(feature = "testexport"))]
                let id = "";
                plan.output(self.fields, self.aliases, self.projected)?;
                let exec = plan.build_result(src, id, tail, prefix.map(|src| (src, root, routes)));
                let exec = match chain.and_then(|c| c.replace(exec.direct_needs(), false)) {
                    Some(handle) => exec.read_direct(handle),
                    None => exec,
                };
                #[cfg(any(test, feature = "testexport"))]
                let exec = exec.with_boundary(routes.boundary(root));
                exec.record_channels(routes, root);
                record(tp, exec.result.as_deref());
                if exec.result.is_some() {
                    Ok(Box::new(exec))
                } else {
                    Ok(Box::new(exec.collect_summary(slot)))
                }
            }
        }
    }
}

#[cfg(feature = "testexport")]
pub(crate) struct CountTrace {
    pub(crate) observer: Option<crate::tiforth_projection_test::Observer>,
    pub(crate) quota: Arc<tikv_util::memory::MemoryQuota>,
}

pub(super) struct FromResult {
    rows: Arc<AtomicUsize>,
    #[cfg(feature = "testexport")]
    count: Option<CountTrace>,
}

// Stage already owns the streaming pipe and its continuation. Only the
// context and error types differ from the blocker's PipelineTypes.
struct ResultPipe {
    first: Option<FromResult>,
    stage: SharedPipeOp<TiForthTypes>,
    context: Arc<Context>,
}

impl PipeOperator<Types> for ResultPipe {
    fn name(&self) -> &str {
        self.stage.name()
    }

    fn pipe(
        &self,
        _: &TaskContext<Types>,
        task: usize,
        input: Option<Batch>,
    ) -> std::result::Result<OpOutput<Batch>, ProductError> {
        if let (Some(first), Some(batch)) = (&self.first, &input) {
            first.rows.fetch_add(batch.len(), Ordering::Relaxed);
            #[cfg(feature = "testexport")]
            if let Some(first) = &first.count {
                let page = batch.page();
                if let Some(counts) = page.column(1).as_any().downcast_ref::<Int64Array>() {
                    crate::tiforth_count_test::capture(&first.quota, counts);
                }
                if first.observer.is_some() {
                    let mut output = ArrowOutput::new(WriteBack::Count);
                    output.push(page.clone());
                    crate::tiforth_count::resolved::observe_arrow_handoff(
                        &first.observer,
                        &output,
                        false,
                    );
                }
            }
        }
        self.stage
            .pipe(&self.context, task, input)
            .map_err(ProductError::Stream)
    }
}

pub(crate) struct ResultStages {
    stages: Vec<SharedPipeOp<TiForthTypes>>,
    nodes: Vec<Node>,
    limits: Vec<Arc<Limit>>,
    summary: ExecSummaryCollectorEnabled,
    rows: Arc<AtomicUsize>,
}

pub(super) fn adapt(
    stages: Vec<SharedPipeOp<TiForthTypes>>,
    nodes: &[Node],
    mut first: Option<FromResult>,
) -> Vec<SharedPipeOp<Types>> {
    #[cfg(not(feature = "testexport"))]
    let _ = nodes;
    #[cfg(feature = "testexport")]
    for node in nodes {
        if let Some(watch) = &node.observer {
            watch
                .lock()
                .unwrap()
                .opens
                .push(stages[node.stage].name().to_owned());
        }
    }
    // A streaming pipe never waits: its host reads happen on this thread.
    let waits = || invalid("a streaming pipe waited");
    let ctx = Arc::new(TaskContext::new(
        (),
        Arc::new(move || Err(waits())),
        Arc::new(move |_| Err(waits())),
    ));
    stages
        .into_iter()
        .map(|stage| {
            Arc::new(ResultPipe {
                first: first.take(),
                stage,
                context: ctx.clone(),
            }) as SharedPipeOp<Types>
        })
        .collect()
}

impl ResultStages {
    pub(crate) fn record(&self, routes: &Routes, tp: ExecType, root: usize) {
        routes.stream(self.summary.get_output_index(), tp, root);
        for node in &self.nodes {
            routes.stream(node.summary.get_output_index(), node.tp, root);
        }
    }

    pub(crate) fn pipes(
        &mut self,
        #[cfg(feature = "testexport")] count: Option<CountTrace>,
    ) -> Vec<SharedPipeOp<Types>> {
        let first = Some(FromResult {
            rows: self.rows.clone(),
            #[cfg(feature = "testexport")]
            count,
        });
        adapt(std::mem::take(&mut self.stages), &self.nodes, first)
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows.load(Ordering::Relaxed)
    }

    pub(crate) fn satisfied(&self) -> bool {
        self.limits.iter().any(|limit| limit.remaining_input() == 0)
    }

    pub(crate) fn begin(&mut self) -> Instant {
        for node in &mut self.nodes {
            node.summary.on_start_iterate();
        }
        self.summary.on_start_iterate()
    }

    pub(crate) fn finish(
        &mut self,
        start: Instant,
        warnings: &mut EvalWarnings,
        status: &mut Result<BatchExecIsDrain>,
    ) {
        self.summary
            .on_finish_iterate(start, self.rows.swap(0, Ordering::Relaxed));
        if self.satisfied() && status.is_ok() {
            *status = Ok(BatchExecIsDrain::Drain);
        }
        for node in &mut self.nodes {
            let rows = node.produced.swap(0, Ordering::Relaxed);
            node.summary.on_finish_iterate(start, rows);
            for typed in &node.typed {
                typed.take_warnings(warnings);
                if let Some(error) = typed.take_error() {
                    *status = Err(error);
                }
            }
            #[cfg(feature = "testexport")]
            if let Some(watch) = &node.observer {
                watch.lock().unwrap().finishes +=
                    usize::from(matches!(status, Ok(BatchExecIsDrain::Drain)));
            }
        }
    }

    pub(crate) fn collect(&mut self, dest: &mut ExecuteStats) {
        self.summary.collect(&mut dest.summary_per_executor);
        for node in &mut self.nodes {
            node.summary.collect(&mut dest.summary_per_executor);
        }
    }
}
