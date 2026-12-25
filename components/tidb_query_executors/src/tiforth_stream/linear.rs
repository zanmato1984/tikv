// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Consecutive streaming DAG operators share a BP source, sink and lanes.
//! Only the source reads TiKV columns. Between operators, a slot mapping
//! changes the view of the Arrow arrays, preserving the batch's traversal,
//! input origin and error. Selection passes the full page to its parent.
mod feed;
#[cfg(test)]
mod limits;
pub(crate) use feed::{Feed, InputView};
mod result;
#[cfg(test)]
mod selection;
mod split;
#[cfg(feature = "testexport")]
pub(crate) use result::CountTrace;
pub(crate) use result::ResultStages;
#[cfg(test)]
mod typed;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::{FieldRef, Schema};
use async_trait::async_trait;
use broken_pipeline::PipeOperator;
use split::{Read, Split};
use tidb_query_common::{
    Result,
    execute_stats::ExecSummaryCollectorEnabled,
    metrics::{ExecutorName, record_executor_work},
    storage::IntervalRange,
};
use tidb_query_datatype::{
    codec::{batch::LazyBatchColumnVec, data_type::LogicalRows},
    expr::{EvalConfig, EvalWarnings},
};
use tiforth_memory::{HostMemory, HostVec, ScalarLayout, SiteId};
use tiforth_operator::{
    expression_program::ExpressionConfig,
    limit::Limit,
    selection::{SelectionPipe, SelectionPlan},
};
use tiforth_pipeline::types::{Origin, Page};
use tiforth_types::RecordBatchRows;
use tipb::{ExecType, Expr, ExprType, FieldType, Selection};

use super::*;
use crate::{
    interface::*,
    tiforth_bigint::observed_schema,
    tiforth_direct::{DirectChain, DirectColumns, DirectPage},
    tiforth_projection::{
        Plan, diagnostic, output_columns,
        resolved::{Binding, BoundInputs, SourceColumns, TypedInputs, input_context},
    },
    tiforth_resolved::RequestStatement,
    tiforth_wire::WriteBack,
};

fn page(
    schema: &Arc<Schema>,
    columns: Vec<ArrayRef>,
    n: usize,
) -> std::result::Result<Page, ArrowError> {
    let schema = observed_schema(schema, &columns);
    let options = RecordBatchOptions::new().with_row_count(Some(n));
    Ok(Arc::new(RecordBatch::try_new_with_options(
        schema, columns, &options,
    )?))
}

/// The only source batch in flight. A BP input carries the traversal,
/// not placeholders for unrequested columns. Views bind against one
/// immutable layout and ask for the columns they use, at first evaluation.
type Source = Arc<Mutex<Option<SourceBatch>>>;

// Selection returns positions into the source, not a projected page.
// Preserve the view of each input whose physical validity was relaxed.
// Until all filters and limits have run, these NULLs are ordinary values.
struct Receipt {
    base: usize,
    declared: Arc<Schema>,
    page: Page,
}

impl Receipt {
    fn check(&self, survivors: &Batch) -> Result<()> {
        let rows = (0..survivors.len()).filter_map(|i| {
            let row = split::index(survivors.rows(), i);
            row.checked_sub(self.base)
                .filter(|&r| r < self.page.num_rows())
        });
        tiforth_types::check_declared_at(&self.declared, &self.page, rows)
            .map_err(|e| diagnostic(format!("{e:?}")))
    }
}

struct SourceBatch {
    #[cfg(any(test, feature = "testexport"))]
    input_page: crate::runner::routes::boundary::InputPage,
    inputs: SourceColumns,
    fields: Arc<Schema>,
    memory: HostMemory,
    physical: Vec<usize>,
    columns: LazyBatchColumnVec,
    direct: Option<DirectPage>,
    ready: Vec<Option<ArrayRef>>,
    receipts: Option<HostVec<Receipt>>,
    /// The child slots the host receives when the fragment ends in a plain
    /// column Projection (`Stream::aliases`); `None` delivers every slot.
    delivered: Option<Vec<usize>>,
    failure: Option<tidb_query_common::error::Error>,
}

/// Resolve only active visits when a new source column becomes live.
/// A ready column uses the Arrow traversal without allocating row IDs.
fn active_rows<'a>(
    physical: &'a [usize],
    ready: &[Option<ArrayRef>],
    slots: &[usize],
    rows: &RecordBatchRows,
    gathered: &'a mut HostVec<usize>,
) -> Result<&'a [usize]> {
    Ok(match rows {
        RecordBatchRows::All => physical,
        RecordBatchRows::Slice { offset, len } => &physical[*offset..*offset + *len],
        RecordBatchRows::Gather(indices) => {
            if slots.iter().any(|&i| ready[i].is_none()) {
                gathered.try_reserve(indices.len()).map_err(diagnostic)?;
                for &row in indices.values() {
                    gathered
                        .try_push(physical[row as usize])
                        .map_err(diagnostic)?;
                }
            }
            &gathered[..]
        }
    })
}

impl SourceBatch {
    fn input_page(
        &mut self,
        view: &View,
        arrays: Vec<ArrayRef>,
        base: usize,
        len: usize,
    ) -> Result<Page> {
        let input = page(&view.fields, arrays, len).map_err(diagnostic)?;
        // observed_schema reuses the declaration unless a NOT NULL
        // field actually contains NULL. No receipt storage on that path.
        if !Arc::ptr_eq(&view.fields, input.schema_ref()) {
            if let Some(receipts) = &mut self.receipts {
                // The declaration is checked only for slots the host
                // receives (requirements.md, "Declared NOT NULL at the
                // host-receipt boundary"). A column only a filter reads
                // keeps its NULLs, which the kernel reads by validity.
                let declared = match &self.delivered {
                    None => view.fields.clone(),
                    Some(delivered) => Arc::new(Schema::new_with_metadata(
                        view.fields
                            .fields()
                            .iter()
                            .zip(&view.slots)
                            .map(|(field, &i)| {
                                if delivered.contains(&self.inputs.slots[i]) {
                                    field.clone()
                                } else {
                                    Arc::new(arrow_schema::Field::clone(field).with_nullable(true))
                                }
                            })
                            .collect::<Vec<_>>(),
                        view.fields.metadata().clone(),
                    )),
                };
                let violated = declared
                    .fields()
                    .iter()
                    .zip(input.columns())
                    .any(|(field, column)| !field.is_nullable() && column.null_count() > 0);
                if violated {
                    receipts
                        .try_push(Receipt {
                            base,
                            declared,
                            page: input.clone(),
                        })
                        .map_err(diagnostic)?;
                }
            }
        }
        Ok(input)
    }

    fn read(&mut self, view: &View, batch: &Batch, selection: bool) -> Result<Read> {
        let slots = &view.slots;
        let mut gathered =
            tiforth_memory::HostVec::new(self.memory.clone(), SiteId::host(0x4b04), 0);
        let active = active_rows(
            &self.physical,
            &self.ready,
            slots,
            batch.rows(),
            &mut gathered,
        )?;

        for &i in view.reads.as_deref().unwrap_or(slots) {
            if self.ready[i].is_none() {
                let slot = self.inputs.slots[i];
                #[cfg(any(test, feature = "testexport"))]
                let _interval = self.input_page.interval(!active.is_empty());
                self.inputs.activate(slot, active, self.direct.as_mut())?;
                if self
                    .direct
                    .as_ref()
                    .is_some_and(|p| p.split() && p.has(slot))
                {
                    continue;
                }
                if !self.direct.as_ref().is_some_and(|d| d.has(slot))
                    && !matches!(batch.rows(), RecordBatchRows::All)
                {
                    self.columns[slot].ensure_decoded(
                        &mut self.inputs.context,
                        &self.inputs.native[i],
                        LogicalRows::from_slice(active),
                    )?;
                }
                self.ready[i] = Some(self.inputs.array(
                    i,
                    &mut self.columns,
                    &self.physical,
                    &self.fields,
                    &self.memory,
                    self.direct.as_ref(),
                )?);
            }
        }
        if self.direct.as_ref().is_some_and(DirectPage::split) {
            return Split::new(self, view, batch, selection);
        }
        let arrays = slots
            .iter()
            .map(|&i| self.ready[i].as_ref().unwrap().clone())
            .collect();
        let input = self.input_page(view, arrays, 0, self.physical.len())?;
        Ok(Read::One(
            batch
                .with_page(input)
                .map_err(|e| diagnostic(format!("{e:?}")))?,
        ))
    }
}

/// Input columns in the order a pipe bound them. Before the first
/// Projection, these slots address the union imported from the source.
/// After it, they address the preceding Projection's outputs.
struct View {
    fields: Arc<Schema>,
    slots: Vec<usize>,
    // Present when evaluation order differs from the pipe's input layout.
    reads: Option<Vec<usize>>,
    source: Option<Source>,
}

impl View {
    fn read(&self, input: &Batch, selection: bool) -> std::result::Result<Read, ArrowError> {
        let source = input.page();
        let columns = if let Some(handle) = &self.source {
            let mut guard = handle.lock().unwrap();
            let source = guard.as_mut().expect("source in flight");
            return source.read(self, input, selection).map_err(|error| {
                source.failure = Some(error);
                invalid("failed to import source column")
            });
        } else {
            self.slots
                .iter()
                .zip(self.fields.fields())
                .map(|(&slot, field)| result::column(source.column(slot), field))
                .collect()
        };
        let view = page(&self.fields, columns, source.num_rows())?;
        input
            .with_page(view)
            .map(Read::One)
            .map_err(|e| invalid(&format!("{e:?}")))
    }
}

// A non-repeating projection of input references remaps the bound
// slots without reading the columns. This BP pipe forwards the traversal
// (including any deferred SQL error) to the next view of those slots.
struct Aliases;
impl PipeOperator<TiForthTypes> for Aliases {
    fn name(&self) -> &str {
        "projection"
    }
    fn pipe(&self, _: &Context, _: usize, input: Option<Batch>) -> Output {
        Ok(OpOutput::PipeEven(
            input.ok_or_else(|| invalid("missing alias input"))?,
        ))
    }
}

enum Kind {
    Selection { work: u64, first: bool, last: bool },
    Projection,
    Limit,
}

/// Only one input batch is in flight. Keep the page across a BP
/// continuation only for a Selection which must restore its full input.
struct Stage {
    pipe: SharedPipeOp<TiForthTypes>,
    view: Option<View>,
    kind: Kind,
    pending: Vec<Mutex<Option<Batch>>>,
    split: Mutex<Option<Box<Split>>>,
    memory: HostMemory,
    produced: Arc<AtomicUsize>,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

#[cfg(feature = "testexport")]
impl Stage {
    fn observe_input(&self, task: usize, batch: &Batch) {
        let selection = matches!(self.kind, Kind::Selection { .. });
        if let Some(observer) = &self.observer {
            let mut trace = observer.lock().unwrap();
            #[cfg(test)]
            trace
                .stage_inputs
                .push(batch.page().columns().iter().map(Arc::downgrade).collect());
            if matches!(self.kind, Kind::Selection { first: true, .. }) {
                trace.pipe_inputs += 1;
                trace.input_layouts.push((task, batch.schema()));
                #[cfg(test)]
                if let RecordBatchRows::Gather(visits) = batch.rows() {
                    trace
                        .gathers
                        .push((batch.page().num_rows(), visits.values().to_vec()));
                }
            } else if !selection && trace.projection_input.is_none() {
                let bytes = batch
                    .page()
                    .columns()
                    .iter()
                    .map(|c| c.get_buffer_memory_size())
                    .sum();
                trace.projection_input = Some((batch.schema(), batch.len(), bytes));
            }
        }
    }
}

impl PipeOperator<TiForthTypes> for Stage {
    fn name(&self) -> &str {
        self.pipe.name()
    }

    fn pipe(&self, ctx: &Context, task: usize, input: Option<Batch>) -> Output {
        let output = self.pipe_input(ctx, task, input);
        // The error came from this executor's own work: reading or
        // decoding its input page, a split part, or its pipe. meter_read
        // reports it as the stage's failure, so the checker can name the
        // operator that refused without reading the error text.
        #[cfg(feature = "testexport")]
        if output.is_err() {
            if let Some(observer) = &self.observer {
                observer.lock().unwrap().failure.get_or_insert("own");
            }
        }
        output
    }
}

impl Stage {
    fn pipe_input(&self, ctx: &Context, task: usize, input: Option<Batch>) -> Output {
        let selection = matches!(self.kind, Kind::Selection { .. });
        let mut original = None;
        let mut split = None;
        let input = match (input, &self.view) {
            (Some(input), Some(view)) => {
                // A Selection sees a projection of its own input page. Use
                // that page's domain, even if it came from a Projection.
                #[cfg(feature = "testexport")]
                if matches!(self.kind, Kind::Selection { first: true, .. }) {
                    if let Some(observer) = &self.observer {
                        let mut trace = observer.lock().unwrap();
                        let last = trace.source_terminal;
                        trace.source_pages.push((input.len(), last, Vec::new()));
                    }
                }
                let batch = match view.read(&input, selection)? {
                    Read::One(batch) => Some(
                        batch
                            .with_origin(if selection {
                                Origin::Input
                            } else {
                                Origin::Detached
                            })
                            .map_err(|e| invalid(&format!("{e:?}")))?,
                    ),
                    Read::Split(parts) => {
                        split = Some(parts);
                        None
                    }
                };
                if let Kind::Selection { work, .. } = self.kind {
                    record_executor_work(
                        ExecutorName::batch_selection,
                        work.saturating_mul(input.len() as u64),
                    );
                    original = Some(input);
                }
                #[cfg(feature = "testexport")]
                if let Some(batch) = batch.as_ref() {
                    self.observe_input(task, batch);
                }
                batch
            }
            (Some(input), None) if matches!(self.kind, Kind::Projection) => Some(input),
            (Some(input), None) => {
                record_executor_work(ExecutorName::batch_limit, input.len() as u64);
                #[cfg(feature = "testexport")]
                if let Some(observer) = &self.observer {
                    let mut trace = observer.lock().unwrap();
                    let last = trace.source_terminal;
                    trace.source_pages.push((input.len(), last, Vec::new()));
                }
                Some(input)
            }
            (None, _) => {
                split = self.split.lock().unwrap().take();
                if selection {
                    original = self.pending[task].lock().unwrap().take();
                }
                #[cfg(feature = "testexport")]
                if let Some(observer) = &self.observer {
                    observer.lock().unwrap().continuations += 1;
                }
                None
            }
        };
        let mut output = if let Some(mut split) = split {
            let output = split.step(self, ctx, task)?;
            if matches!(
                output,
                OpOutput::SourcePipeHasMore(_) | OpOutput::Blocked(_)
            ) {
                *self.split.lock().unwrap() = Some(split);
            }
            output
        } else {
            self.pipe.pipe(ctx, task, input)?
        };
        #[cfg(feature = "testexport")]
        if matches!(
            self.kind,
            Kind::Selection {
                first: true,
                last: false,
                ..
            }
        ) {
            if let (Some(observer), Some(input)) = (&self.observer, &original) {
                let rows = match &output {
                    OpOutput::PipeEven(batch) | OpOutput::SourcePipeHasMore(batch) => {
                        Some(batch.len())
                    }
                    OpOutput::PipeSinkNeedsMore => Some(0),
                    _ => None,
                };
                if let Some(rows) = rows {
                    observer
                        .lock()
                        .unwrap()
                        .ordered_inputs
                        .push((input.len(), rows));
                }
            }
        }
        let more = matches!(
            output,
            OpOutput::SourcePipeHasMore(_) | OpOutput::Blocked(_)
        );
        if let OpOutput::PipeEven(batch) | OpOutput::SourcePipeHasMore(batch) = &mut output {
            if let Some(source) = &original {
                let active = tiforth_operator::batch_rows::input_rows(batch, &self.memory)?
                    .ok_or_else(|| invalid("Selection lost its input rows"))?;
                *batch = source
                    .with_rows(active)
                    .map_err(|e| invalid(&format!("{e:?}")))?
                    .with_deferred_error(batch.deferred_error().cloned());
            }
            #[cfg(feature = "testexport")]
            if let Some(observer) = &self.observer {
                let mut trace = observer.lock().unwrap();
                if matches!(self.kind, Kind::Projection) {
                    let last = trace.source_terminal;
                    trace.observe_projection(batch.page(), batch.len(), last);
                } else if !matches!(self.kind, Kind::Selection { last: false, .. }) {
                    trace
                        .source_pages
                        .last_mut()
                        .expect("input for this output")
                        .2
                        .push(batch.len());
                }
            }
            self.produced.fetch_add(batch.len(), Ordering::Relaxed);
        }
        if selection && more {
            *self.pending[task].lock().unwrap() = original;
        }
        Ok(output)
    }
}

struct Node {
    tp: ExecType,
    summary: ExecSummaryCollectorEnabled,
    produced: Arc<AtomicUsize>,
    typed: Vec<TypedInputs>,
    #[cfg(feature = "testexport")]
    stage: usize,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

/// One physical binding, kept while the runner visits adjacent DAG nodes.
pub(crate) struct Builder {
    result: Option<Box<result::Pending>>,
    fields: Vec<FieldType>,
    imports: SourceColumns,
    layouts: Vec<FieldRef>,
    source: Source,
    memory: HostMemory,
    tasks: NonZeroUsize,
    projected: bool,
    /// After a Projection, the bound field of each of its output slots: the
    /// actual type and nullability a later stage imports.
    upstream: Option<Vec<FieldRef>>,
    aliases: Option<Vec<usize>>,
    stages: Vec<SharedPipeOp<TiForthTypes>>,
    nodes: Vec<Node>,
    limits: Vec<Arc<Limit>>,
    scan_limit: Option<Arc<Limit>>,
}

impl Builder {
    pub(crate) fn new(
        fields: &[FieldType],
        config: Arc<EvalConfig>,
        memory: HostMemory,
        tasks: NonZeroUsize,
    ) -> Self {
        Self {
            result: None,
            fields: fields.to_vec(),
            imports: SourceColumns {
                slots: Vec::new(),
                native: Vec::new(),
                context: input_context(config),
            },
            layouts: Vec::new(),
            source: Arc::default(),
            memory,
            tasks,
            projected: false,
            upstream: None,
            aliases: None,
            nodes: Vec::new(),
            stages: Vec::new(),
            limits: Vec::new(),
            scan_limit: None,
        }
    }

    pub(crate) fn schema(&self) -> &[FieldType] {
        &self.fields
    }

    /// The bound output fields of the Projection a next stage reads, if one
    /// precedes it in this fragment.
    pub(crate) fn upstream(&self) -> Option<&[FieldRef]> {
        self.upstream.as_deref()
    }

    fn view(&mut self, fields: Arc<Schema>, mut slots: Vec<usize>) -> View {
        if !self.projected {
            for (slot, field) in slots.iter_mut().zip(fields.fields()) {
                let position = *slot;
                if let Some(mapping) = &self.aliases {
                    *slot = mapping[position];
                }
                if let Some(result) = &self.result {
                    *slot = result.physical(*slot);
                    continue;
                }
                let at =
                    self.imports
                        .slots
                        .iter()
                        .zip(&self.layouts)
                        .position(|(&input, layout)| {
                            input == *slot
                                && layout.data_type() == field.data_type()
                                && layout.metadata() == field.metadata()
                        });
                *slot = at.unwrap_or_else(|| {
                    let next = self.layouts.len();
                    self.layouts.push(field.clone());
                    self.imports.slots.push(*slot);
                    self.imports.native.push(self.fields[position].clone());
                    next
                });
            }
        }
        View {
            fields,
            slots,
            reads: None,
            source: (!self.projected && self.result.is_none()).then(|| self.source.clone()),
        }
    }

    fn append(
        &mut self,
        slot: usize,
        _id: &str,
        kind: Kind,
        pipe: SharedPipeOp<TiForthTypes>,
        view: Option<View>,
        typed: Option<TypedInputs>,
    ) {
        #[cfg(feature = "testexport")]
        let observer = crate::tiforth_projection_test::lookup(_id);
        let produced = Arc::new(AtomicUsize::new(0));
        let pending = if matches!(kind, Kind::Selection { .. }) {
            (0..self.tasks.get()).map(|_| Mutex::new(None)).collect()
        } else {
            Vec::new()
        };
        let tp = match kind {
            Kind::Selection { .. } => ExecType::TypeSelection,
            Kind::Projection => ExecType::TypeProjection,
            Kind::Limit => ExecType::TypeLimit,
        };
        let next_condition = matches!(kind, Kind::Selection { first: false, .. });
        self.stages.push(Arc::new(Stage {
            pipe,
            kind,
            view,
            pending,
            split: Mutex::default(),
            memory: self.memory.clone(),
            produced: produced.clone(),
            #[cfg(feature = "testexport")]
            observer: observer.clone(),
        }));
        if next_condition {
            let node = self.nodes.last_mut().expect("preceding condition");
            node.produced = produced;
            node.typed.extend(typed);
            return;
        }
        self.nodes.push(Node {
            #[cfg(feature = "testexport")]
            stage: self.stages.len() - 1,
            tp,
            summary: ExecSummaryCollectorEnabled::new(slot),
            produced,
            typed: typed.into_iter().collect(),
            #[cfg(feature = "testexport")]
            observer,
        });
    }

    pub(crate) fn selection(
        &mut self,
        slot: usize,
        id: &str,
        desc: &Selection,
        config: Arc<EvalConfig>,
        statement: &RequestStatement,
    ) -> Result<Binding<()>> {
        let conditions = desc.get_conditions();
        fn work(expr: &Expr) -> u64 {
            1 + u64::from(expr.get_tp() == ExprType::ColumnRef)
                + expr.get_children().iter().map(work).sum::<u64>()
        }
        let memory = self.memory.clone();
        let tasks = self.tasks.get();
        let build = |inputs: BoundInputs, condition: &Expr| -> Result<_> {
            let fields = BoundInputs::fields(&inputs.logical);
            let logical = inputs.logical_schema(&fields)?;
            let plan = SelectionPlan::compile_local(&inputs.bound, logical).map_err(diagnostic)?;
            let config = ExpressionConfig::default()
                .context(inputs.statement())
                .diagnostics(inputs.reporter());
            let pipe = SelectionPipe::from_bound(plan, memory.clone(), tasks)
                .with_config(config)
                .map_err(diagnostic)?;
            Ok((inputs, pipe, work(condition)))
        };
        #[cfg(test)]
        let legacy = crate::tiforth_construction_test::legacy();
        #[cfg(not(test))]
        let legacy = false;
        // Admit the entire descriptor before building any of its pipes, and
        // build them all before committing one. A refusal must leave the
        // preceding fragment untouched.
        let mut admitted = Vec::new();
        let mut plans = Vec::new();
        for condition in conditions {
            let inputs = match BoundInputs::admit_after(
                std::slice::from_ref(condition),
                &self.fields,
                self.upstream.as_deref(),
                config.clone(),
                statement,
                id,
                true,
            )? {
                Binding::Native(reason) => return Ok(Binding::Native(reason)),
                Binding::Bound(inputs) => inputs,
            };
            if legacy {
                // The order before bind once built each condition's pipe
                // before the next condition was admitted.
                plans.push(build(inputs.finish(id), condition)?);
            } else {
                admitted.push((inputs, condition));
            }
        }
        for (inputs, condition) in admitted {
            plans.push(build(inputs.finish(id), condition)?);
        }
        if plans.is_empty() {
            return Ok(Binding::Native("K28".into()));
        }
        crate::tiforth_resolved::attempt(id);
        for (i, (inputs, pipe, work)) in plans.into_iter().enumerate() {
            let view = self.view(inputs.arrow, inputs.typed.slots().to_vec());
            let kind = Kind::Selection {
                work,
                first: i == 0,
                last: i + 1 == conditions.len(),
            };
            self.append(
                slot,
                id,
                kind,
                Arc::new(pipe),
                Some(view),
                Some(inputs.typed),
            );
        }
        Ok(Binding::Bound(()))
    }

    pub(crate) fn aliases(&mut self, slot: usize, id: &str, exprs: &[Expr]) -> bool {
        if self.projected || exprs.is_empty() {
            return false;
        }
        let Some(offsets) = exprs
            .iter()
            .map(crate::tiforth_bigint::column_offset)
            .collect::<Option<Vec<_>>>()
        else {
            return false;
        };
        let mut seen = vec![false; self.fields.len()];
        for &i in &offsets {
            if i >= seen.len() || std::mem::replace(&mut seen[i], true) {
                return false;
            }
        }
        // A plain column read takes its input's type on every route: native
        // RPN and Go type it by the child schema, whatever it declares, and
        // so does the bound path. Forwarding the column needs no type check.
        #[cfg(feature = "testexport")]
        if let Some(observer) = crate::tiforth_projection_test::lookup(id) {
            observer.lock().unwrap().aliases += 1;
        }
        self.fields = offsets.iter().map(|&i| self.fields[i].clone()).collect();
        self.aliases = Some(match &self.aliases {
            None => offsets,
            Some(prior) => offsets.iter().map(|&i| prior[i]).collect(),
        });
        self.append(slot, id, Kind::Projection, Arc::new(Aliases), None, None);
        true
    }

    pub(crate) fn projection(&mut self, slot: usize, id: &str, plan: Plan, exprs: &[Expr]) {
        #[cfg(test)]
        crate::tiforth_construction_test::projection_attached();
        let upstream = plan.output_fields();
        let (input, slots, fields, pipe, typed) = plan.into_pipe(id, &mut self.tasks);
        // Specialized plans can lay out operands in call order or in a
        // compact schema. The native RPN instead visits expressions in
        // declaration order, with ascending offsets inside each expression.
        // Compute that order before aliases translate offsets to scan slots.
        let order = if !self.projected && slots.len() > 1 && typed.is_none() {
            fn mark(expr: &Expr, at: usize, first: &mut [usize]) {
                if let Some(slot) = crate::tiforth_bigint::column_offset(expr) {
                    first[slot] = first[slot].min(at);
                }
                for arg in expr.get_children() {
                    mark(arg, at, first);
                }
            }
            let mut first = vec![usize::MAX; self.fields.len()];
            for (at, expr) in exprs.iter().enumerate() {
                mark(expr, at, &mut first);
            }
            let key = |i: usize| (first[slots[i]], slots[i]);
            let positions = 0..slots.len();
            (!positions.clone().map(key).is_sorted()).then(|| {
                let mut sorted: Vec<_> = positions.collect();
                sorted.sort_unstable_by_key(|&i| key(i));
                sorted
            })
        } else {
            None
        };
        let mut view = self.view(input, slots);
        view.reads = order.map(|indices| indices.into_iter().map(|i| view.slots[i]).collect());
        self.projected = true;
        self.upstream = Some(upstream);
        self.fields = fields;
        self.append(slot, id, Kind::Projection, pipe, Some(view), typed);
    }

    pub(crate) fn limit(&mut self, slot: usize, id: &str, count: u64, over_scan: bool) {
        let limit = Arc::new(Limit::new(0, count));
        if over_scan {
            self.scan_limit = Some(limit.clone());
        }
        self.limits.push(limit.clone());
        self.append(slot, id, Kind::Limit, limit, None, None);
    }

    pub(crate) fn finish<Src: BatchExecutor>(
        self,
        src: Src,
        chain: Option<&mut DirectChain>,
        routes: &crate::runner::routes::Routes,
    ) -> Result<Stream<Src>> {
        let input = Arc::new(Schema::new(self.layouts));
        let direct = chain
            .and_then(|chain| {
                let needs = self.imports.direct_needs(&input);
                if self.projected {
                    chain.replace(needs, false)
                } else {
                    let result = chain.pass(Some(needs));
                    if let Some(offsets) = &self.aliases {
                        chain.aliases(offsets);
                    }
                    result
                }
            })
            .unwrap_or_default();
        #[cfg(feature = "testexport")]
        let observers: Vec<_> = self
            .nodes
            .iter()
            .filter_map(|node| {
                node.observer
                    .as_ref()
                    .map(|observer| (node.stage, observer))
            })
            .collect();
        let fragment = Fragment::compile_pipes(
            self.stages,
            self.tasks,
            #[cfg(feature = "testexport")]
            &observers,
        )
        .map_err(diagnostic)?;
        let root = self
            .nodes
            .last()
            .expect("nonempty pipeline")
            .summary
            .get_output_index();
        for node in &self.nodes {
            routes.stream(node.summary.get_output_index(), node.tp, root);
        }
        Ok(Stream {
            #[cfg(any(test, feature = "testexport"))]
            boundary: routes.boundary(root),
            src,
            input,
            fragment,
            direct,
            fields: self.fields,
            source: self.source,
            imports: Some(self.imports),
            memory: self.memory,
            projected: self.projected,
            aliases: self.aliases.filter(|_| !self.projected),
            limits: self.limits,
            scan_limit: self.scan_limit,
            nodes: self.nodes,
            arrow: None,
            root: false,
        })
    }
}

pub(crate) struct Stream<Src> {
    #[cfg(any(test, feature = "testexport"))]
    boundary: crate::runner::routes::boundary::Boundary,
    src: Src,
    input: Arc<Schema>,
    fields: Vec<FieldType>,
    source: Source,
    imports: Option<SourceColumns>,
    memory: HostMemory,
    direct: DirectColumns,
    fragment: Fragment,
    projected: bool,
    aliases: Option<Vec<usize>>,
    limits: Vec<Arc<Limit>>,
    scan_limit: Option<Arc<Limit>>,
    nodes: Vec<Node>,
    root: bool,
    arrow: Option<ArrowOutput>,
}

/// Native operators can return arbitrary visits to a physical column.
/// Read each referenced row once, without decoding any inactive cell.
/// Preserve the traversal separately, including repeated occurrences.
fn native_rows<'a>(
    active: &'a [usize],
    memory: &HostMemory,
) -> Result<(std::borrow::Cow<'a, [usize]>, RecordBatchRows)> {
    if active.windows(2).all(|pair| pair[0] < pair[1]) {
        return Ok((active.into(), RecordBatchRows::All));
    }
    let mut physical = active.to_vec();
    physical.sort_unstable();
    physical.dedup();
    let mut positions = ScalarLayout::<u32>::try_new(active.len(), 0)
        .and_then(|layout| layout.try_allocate(memory, SiteId::host(0x4b04)))
        .map_err(diagnostic)?;
    for (visit, bytes) in active
        .iter()
        .zip(positions.as_mut_bytes().chunks_exact_mut(4))
    {
        let index = physical
            .binary_search(visit)
            .expect("member of reference set");
        bytes.copy_from_slice(&u32::try_from(index).map_err(diagnostic)?.to_ne_bytes());
    }
    let indices = arrow_array::UInt32Array::new(positions.freeze(), None);
    Ok((physical.into(), RecordBatchRows::Gather(indices)))
}

impl<Src: BatchExecutor> Stream<Src> {
    fn satisfied(&self) -> bool {
        self.limits.iter().any(|l| l.remaining_input() == 0)
    }

    fn emit(
        &mut self,
        batch: Batch,
        source: &[usize],
        columns: &mut LazyBatchColumnVec,
        rows: &mut Vec<usize>,
    ) -> Result<()> {
        if !self.projected {
            match batch.rows() {
                RecordBatchRows::All => rows.extend_from_slice(source),
                RecordBatchRows::Slice { offset, len } => {
                    rows.extend_from_slice(&source[*offset..*offset + *len])
                }
                RecordBatchRows::Gather(selection) => {
                    rows.extend(selection.values().iter().map(|&row| source[row as usize]))
                }
            }
        } else {
            let start = rows.len();
            rows.extend(start..start + batch.len());
            if let Some(arrow) = &mut self.arrow {
                arrow.push_selected(batch);
            } else {
                #[cfg(any(test, feature = "testexport"))]
                let _export = self.boundary.export(1);
                // Only a native consumer needs a dense TiKV column here.
                let page = tiforth_operator::batch_rows::materialize(&batch, &self.memory)
                    .map_err(diagnostic)?;
                let mut part = output_columns(&page, &self.fields)?;
                if columns.columns_len() == 0 {
                    *columns = part;
                } else {
                    for (into, from) in columns.as_mut_slice().iter_mut().zip(part.as_mut_slice()) {
                        into.mut_decoded().append(from.mut_decoded());
                    }
                }
            }
        }
        Ok(())
    }

    /// The source's physical batch is the unit of paging and statistics,
    /// including when the scan had to divide a variable-width column.
    fn run(&mut self, child: &mut BatchExecuteResult) -> Result<()> {
        let direct = self.direct.take(child.physical_columns.rows_len())?;
        let terminal = !matches!(child.is_drained, Ok(BatchExecIsDrain::Remain));
        let source = std::mem::take(&mut child.logical_rows);
        let mut rows = Vec::new();
        let mut columns = LazyBatchColumnVec::empty();
        if self.projected && self.root {
            self.arrow = Some(ArrowOutput::new(WriteBack::Projection));
        }

        let mut failure = None;
        let last = terminal;
        let (physical, visits) = native_rows(&source, &self.memory)?;
        let batch = if source.is_empty() {
            None
        } else {
            let input =
                page(&Arc::new(Schema::empty()), Vec::new(), physical.len()).map_err(diagnostic)?;
            Some(Batch::new(input, visits).map_err(|e| diagnostic(format!("{e:?}")))?)
        };
        let physical = match physical {
            std::borrow::Cow::Borrowed(_) => source,
            std::borrow::Cow::Owned(sorted) => sorted,
        };
        *self.source.lock().unwrap() = Some(SourceBatch {
            #[cfg(any(test, feature = "testexport"))]
            input_page: self.boundary.input(),
            inputs: self.imports.take().expect("one source page in flight"),
            fields: self.input.clone(),
            memory: self.memory.clone(),
            physical,
            columns: std::mem::replace(&mut child.physical_columns, LazyBatchColumnVec::empty()),
            direct,
            ready: vec![None; self.input.fields().len()],
            receipts: (!self.projected)
                .then(|| HostVec::new(self.memory.clone(), SiteId::host(0x4b04), 0)),
            delivered: self.aliases.clone(),
            failure: None,
        });
        #[cfg(feature = "testexport")]
        for watch in self.nodes.iter().filter_map(|node| node.observer.as_ref()) {
            watch.lock().unwrap().source_terminal = last;
        }
        // A LIMIT above a non-scan must pull its child even at zero.
        // It then drops the child's failure with its entire row set
        // (limit_executor.rs, next_batch, ordinary LIMIT branch).
        let discard = self.satisfied();
        let delivery = self.fragment.feed(batch, last);
        let mut loaded = self.source.lock().unwrap().take().unwrap();
        child.physical_columns = loaded.columns;
        loaded.inputs.take_warnings(&mut child.warnings);
        self.imports = Some(loaded.inputs);
        let physical = loaded.physical;
        let direct = loaded.direct;
        // The nodes are in visit order, scan side first. A stage whose feed
        // ends in an error has not finished, as a native executor that
        // returns the error: the child's failure (which also ends the feed
        // above, as `last`), the scan's or the fragment's ends every stage,
        // and a typed error ends its node and the nodes above it. The nodes
        // below returned their last batch before it, so they finished. A
        // LIMIT that discards the child's error below does not change how
        // the child ended. A NOT NULL receipt, checked on the fragment's
        // output after every filter, has no owner node either: as the
        // fragment's failure, it ends every stage.
        #[cfg(feature = "testexport")]
        let child_failed = child.is_drained.is_err();
        #[cfg(feature = "testexport")]
        let receipt_failed = loaded.receipts.as_ref().is_some_and(|receipts| {
            delivery
                .pages
                .iter()
                .any(|page| receipts.iter().any(|input| input.check(page).is_err()))
        });
        for node in &self.nodes {
            for typed in &node.typed {
                typed.take_warnings(&mut child.warnings);
                if let Some(error) = typed.take_error() {
                    #[cfg(feature = "testexport")]
                    if let Some(observer) = &node.observer {
                        observer.lock().unwrap().failure.get_or_insert("own");
                    }
                    failure = Some(error);
                }
            }
            #[cfg(feature = "testexport")]
            if let Some(observer) = &node.observer {
                let mut trace = observer.lock().unwrap();
                // The child below the fragment (the scan) returned the
                // error, so no stage's own work did.
                if child_failed {
                    trace.failure.get_or_insert("input");
                }
                trace.finishes += usize::from(
                    delivery.finished
                        && !child_failed
                        && !receipt_failed
                        && loaded.failure.is_none()
                        && delivery.error.is_none()
                        && failure.is_none(),
                );
                trace.resumes += usize::from(delivery.resumed);
            }
        }
        if discard && (loaded.failure.is_some() || delivery.error.is_some() || failure.is_some()) {
            child.is_drained = Ok(BatchExecIsDrain::Drain);
            child.logical_rows.clear();
            self.arrow = None;
            return Ok(());
        }
        if let Some(error) = loaded.failure {
            return Err(error);
        }
        // No per-input row-count check here (main's ProjectionExec failed
        // with "BP projection output row count changed", and main's Limit
        // with "unexpected TiForth Limit output"). The fragment runs on
        // several tasks, so one feed can deliver pages of earlier inputs, and
        // a page holds positions into the source batch that `emit` indexes.
        // The paging tests compare the delivered rows with native instead.
        for page in delivery.pages {
            if let Some(receipts) = &loaded.receipts {
                for input in receipts.iter() {
                    input.check(&page)?;
                }
            }
            self.emit(page, &physical, &mut columns, &mut rows)?;
        }
        if let Some(error) = delivery.error {
            failure.get_or_insert_with(|| {
                diagnostic(crate::tiforth_resolved::projection_failure(error))
            });
        }
        if failure.is_none() && self.satisfied() {
            if !last {
                let end = self.fragment.feed(None, true);
                if let Some(error) = end.error {
                    return Err(diagnostic(error));
                }
                if !end.pages.is_empty() {
                    return Err(diagnostic("unexpected output after satisfied LIMIT"));
                }
                // As above: a typed error the end feed left, which the
                // result's finish then returns, ends its node and the nodes
                // above it.
                #[cfg(feature = "testexport")]
                {
                    let mut failed = false;
                    for node in &self.nodes {
                        failed |= node.typed.iter().any(|typed| typed.has_error());
                        if let Some(watch) = &node.observer {
                            watch.lock().unwrap().finishes += usize::from(end.finished && !failed);
                        }
                    }
                }
            }
            // A native child can return an error after this valid
            // prefix. Satisfying LIMIT makes that error unreachable.
            child.is_drained = Ok(BatchExecIsDrain::Drain);
        }
        let mut direct = direct;
        if let Some(offsets) = &self.aliases {
            if let Some(page) = direct.as_mut() {
                page.aliases(offsets);
            }
            if !self.root && child.physical_columns.columns_len() > 0 {
                let source = &mut child.physical_columns;
                let output = offsets
                    .iter()
                    .map(|&i| {
                        std::mem::replace(
                            &mut source[i],
                            tidb_query_datatype::codec::batch::LazyBatchColumn::raw_with_capacity(
                                0,
                            ),
                        )
                    })
                    .collect();
                child.physical_columns =
                    LazyBatchColumnVec::with_columns_and_extra_common_handle_keys(
                        output,
                        source.take_extra_common_handle_keys(),
                    );
            }
        }
        if self.projected {
            child.physical_columns = columns;
        } else if self.root {
            if let Some(page) = direct {
                self.arrow = Some(page.output(&rows)?);
                child.physical_columns = LazyBatchColumnVec::empty();
                rows = (0..rows.len()).collect();
            }
        } else {
            self.direct.put(direct);
        }
        child.logical_rows = rows;
        if let Some(error) = failure {
            child.is_drained = Err(error);
        }
        Ok(())
    }
}

#[async_trait]
impl<Src: BatchExecutor> BatchExecutor for Stream<Src> {
    type StorageStats = Src::StorageStats;

    fn schema(&self) -> &[FieldType] {
        &self.fields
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
        self.arrow = None;
        let timers: Vec<_> = self
            .nodes
            .iter_mut()
            .map(|node| node.summary.on_start_iterate())
            .collect();
        let demand = self.scan_limit.as_ref().map_or(scan_rows, |l| {
            l.remaining_input().min(scan_rows as u64) as usize
        });
        let mut result = if self.scan_limit.is_some() && demand == 0 {
            BatchExecuteResult {
                physical_columns: LazyBatchColumnVec::empty(),
                logical_rows: Vec::new(),
                warnings: EvalWarnings::default(),
                is_drained: Ok(BatchExecIsDrain::Drain),
            }
        } else {
            #[cfg(feature = "testexport")]
            for node in &self.nodes {
                if let Some(observer) = &node.observer {
                    observer.lock().unwrap().child_demands.push(demand);
                }
            }
            let mut child = self.src.next_batch(demand).await;
            if let Err(error) = self.run(&mut child) {
                child.is_drained = child.is_drained.and(Err(error));
                child.logical_rows.clear();
                self.arrow = None;
            }
            child
        };
        for (node, timer) in self.nodes.iter_mut().zip(timers) {
            let produced = node.produced.swap(0, Ordering::Relaxed);
            node.summary.on_finish_iterate(timer, produced);
        }
        if result.is_drained.is_err() && self.root {
            // The external coprocessor response drops failed request data.
            // A native parent, in contrast, receives the rows and failure.
            self.arrow = None;
            result.logical_rows.clear();
        }
        result
    }

    fn collect_exec_stats(&mut self, dest: &mut ExecuteStats) {
        for node in &mut self.nodes {
            node.summary.collect(&mut dest.summary_per_executor);
        }
        self.src.collect_exec_stats(dest);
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
        self.root = self.projected || self.direct.route_root();
        self.root
    }

    fn take_arrow_output(&mut self) -> Option<ArrowOutput> {
        #[cfg(any(test, feature = "testexport"))]
        if let Some(output) = &mut self.arrow {
            output.boundary = self.boundary.clone();
        }
        self.arrow.take()
    }
}

#[cfg(test)]
pub(crate) fn selection_for_test(
    desc: &Selection,
    fields: &[FieldType],
    quota: Arc<tikv_util::memory::MemoryQuota>,
    config: Arc<EvalConfig>,
    id: &str,
    tasks: NonZeroUsize,
) -> Result<Builder> {
    let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
    let statement = RequestStatement::new(settings);
    let mut builder = Builder::new(
        fields,
        config.clone(),
        crate::tiforth_memory::host_memory(quota),
        tasks,
    );
    match builder.selection(0, id, desc, config, &statement)? {
        Binding::Bound(()) => Ok(builder),
        Binding::Native(reason) => Err(diagnostic(reason)),
    }
}
