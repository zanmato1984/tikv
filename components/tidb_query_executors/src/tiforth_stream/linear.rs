// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Consecutive DAG executors that TiForth runs as one fragment.
//!
//! The runner offers the executors above a scan to a [`Builder`] one by one.
//! The builder binds each against its child and records what its pipes do.
//! When the fragment is complete it builds the pipes: the Selections and the
//! Projection or breaker input after them become one program, which asks for
//! the columns of the scan page when a stage first uses them.
//!
//! A segment is what the executors that read one page share: the scan's, a
//! Projection's or a breaker's. Its programs bind one column list.
#[cfg(test)]
mod limits;
mod pipes;
#[cfg(test)]
mod selection;
mod source;
mod stages;
mod stream;
#[cfg(test)]
mod typed;
#[cfg(feature = "testexport")]
mod watch;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, FieldRef, Schema, SchemaRef};
use async_trait::async_trait;
use broken_pipeline::SharedSinkOp;
use pipes::{Entry, LimitPipe, ProgramPipe, View};
pub(crate) use source::Charge;
use source::{Counter, Shared, Source, index};
pub(crate) use stages::Stages;
use stages::{Head, Node};
pub(crate) use stream::Stream;
use tidb_query_common::{
    Result,
    error::Error,
    execute_stats::ExecSummaryCollectorEnabled,
    metrics::{ExecutorName, record_executor_work},
    storage::IntervalRange,
};
use tidb_query_datatype::{
    codec::batch::{LazyBatchColumn, LazyBatchColumnVec},
    expr::{EvalConfig, EvalWarnings},
};
use tiforth_expression::BoundExpression;
use tiforth_functions::statement::StatementContext;
use tiforth_memory::{HostMemory, ScalarLayout, SiteId};
use tiforth_operator::{
    expression_program::ExpressionConfig,
    limit::{KeyedLimit, Limit},
    row_program::{RowInput, RowOutput, RowProgram},
};
use tiforth_pipeline::push::Breaker;
use tiforth_types::{RecordBatchRows, record_batch_with_source_validity};
use tipb::{ByItem, ExecType, Expr, ExprType, FieldType, Selection};
#[cfg(feature = "testexport")]
use watch::{Role as Watched, Watch};

use super::*;
#[cfg(feature = "testexport")]
use crate::tiforth_projection_test::{Observer, lookup};
use crate::{
    interface::*,
    runner::routes::Routes,
    tiforth_direct::{DirectChain, DirectColumns, DirectPage},
    tiforth_grouped::{BlockingExec, BlockingHead, count_field},
    tiforth_projection::{
        diagnostic,
        resolved::{
            Binding, BoundColumns, Conditions, InputColumns, Operand, Role, Scope, SourceColumns,
            moved_layouts, projection_fields, reported,
        },
    },
    tiforth_resolved::RequestStatement,
    tiforth_wire::WriteBack,
};

/// The executors that read one page.
#[derive(Default)]
struct Segment {
    input: InputColumns,
    /// The columns of `input`, once its first program is built.
    bound: Option<BoundColumns>,
    /// The schema of the page, unless it is the scan's.
    page: Option<SchemaRef>,
    /// A Projection made the page: its fields say what each slot holds, which
    /// can be a BOOLEAN under a BIGINT declaration.
    projected: bool,
}

impl Segment {
    /// The columns its programs read.
    fn bound(&mut self) -> Result<BoundColumns> {
        if self.bound.is_none() {
            self.bound = Some(self.input.finish()?);
        }
        Ok(self.bound.clone().expect("finished above"))
    }
}

/// What one pipe does. Later executors can extend the last one.
enum Step {
    Program(Program),
    Limit {
        limit: Arc<Limit>,
        /// What evaluates the keys it counts by.
        keys: Option<Program>,
        stage: usize,
        entry: Option<usize>,
    },
    /// An ordered aggregate or a partitioned TopN: a pipe of its input stage.
    Pipe(SharedPipeOp<Types>),
    /// Another breaker. It ends the input stage.
    Sink(SharedSinkOp<Types>),
}

/// Selections, then what hands their rows on. The conditions and the parts
/// of the output are the stages from `first` on.
struct Program {
    segment: usize,
    first: usize,
    /// The breaker whose rows this is the first pipe to take: see [`Entry`].
    entry: Option<usize>,
    predicates: Vec<BoundExpression>,
    output: Output,
}

enum Output {
    Rows,
    Project {
        outputs: Vec<BoundExpression>,
        schema: SchemaRef,
    },
    /// The input of a breaker.
    Consume {
        parts: Vec<Vec<BoundExpression>>,
        schema: SchemaRef,
    },
}

/// The adjacent DAG nodes bound so far.
pub(crate) struct Builder {
    /// The columns of the scan, and those the last node hands on.
    native: Arc<[FieldType]>,
    /// The scan itself hands over its rows, as they are stored.
    stored: bool,
    fields: Arc<[FieldType]>,
    /// Which of `fields` hold a COUNT: see [`Self::handed`]. Empty for the
    /// scan.
    counts: Vec<bool>,
    config: Arc<EvalConfig>,
    memory: HostMemory,
    /// The tasks of the input stage.
    tasks: NonZeroUsize,
    context: Option<Arc<StatementContext>>,
    segments: Vec<Segment>,
    /// The slot of the page each column of `fields` is, once a Projection of
    /// plain columns moved them.
    aliases: Option<Vec<usize>>,
    steps: Vec<Step>,
    nodes: Vec<Node>,
    /// The breakers so far, and each LIMIT with those below it.
    depth: usize,
    limits: Vec<(usize, Arc<Limit>)>,
    scan_limit: Option<Arc<Limit>>,
    /// No row can leave the last node, whatever the scan returns.
    empty: bool,
    /// What each stage charges the request: see [`Shared`].
    counters: Vec<Counter>,
    #[cfg(feature = "testexport")]
    watched: Vec<Option<(Observer, Watched)>>,
    /// The breaker whose rows no pipe takes yet.
    uncounted: Option<usize>,
    /// The first breaker. Without one the fragment streams over the scan.
    producer: Option<BlockingHead>,
    head: Head,
}

impl Builder {
    pub(crate) fn new(
        fields: &[FieldType],
        config: Arc<EvalConfig>,
        memory: HostMemory,
        tasks: NonZeroUsize,
    ) -> Self {
        let native: Arc<[FieldType]> = fields.into();
        Self {
            fields: native.clone(),
            counts: Vec::new(),
            native,
            stored: false,
            config,
            memory,
            tasks,
            context: None,
            segments: vec![Segment::default()],
            aliases: None,
            steps: Vec::new(),
            nodes: Vec::new(),
            depth: 0,
            limits: Vec::new(),
            scan_limit: None,
            empty: false,
            counters: vec![Counter::new(None)],
            #[cfg(feature = "testexport")]
            watched: vec![None],
            uncounted: None,
            producer: None,
            head: Head::default(),
        }
    }

    /// Whether the executor below is the scan itself, not a native executor
    /// over it: the scan's DECIMALs have the digits of their columns.
    pub(crate) fn over_stored(mut self, stored: bool) -> Self {
        self.stored = stored;
        self
    }

    /// The columns of the last node, as the next one reads them.
    pub(crate) fn schema(&self) -> &[FieldType] {
        &self.fields
    }

    /// [`Self::schema`], for a node that hands on the columns it reads.
    pub(crate) fn fields(&self) -> Arc<[FieldType]> {
        self.fields.clone()
    }

    /// Which of [`Self::fields`] hold a COUNT, for the same node.
    pub(crate) fn take_counts(&mut self) -> Vec<bool> {
        std::mem::take(&mut self.counts)
    }

    /// Whether `expr` is a plain column that holds a COUNT.
    pub(crate) fn is_count(&self, expr: &Expr) -> bool {
        crate::tiforth_field::column_offset(expr)
            .is_some_and(|slot| self.counts.get(slot) == Some(&true))
    }

    /// The columns of the last node, as the fragment hands them on. A COUNT is
    /// a signed BIGINT to Go and to the nodes of the fragment, but unsigned to
    /// native executors and in the response of a native request.
    pub(crate) fn handed(&self) -> Arc<[FieldType]> {
        if !self.counts.contains(&true) {
            return self.fields.clone();
        }
        let fields = self.fields.iter().zip(&self.counts);
        fields
            .map(|(field, &count)| if count { count_field() } else { field.clone() })
            .collect()
    }

    pub(crate) fn config(&self) -> &Arc<EvalConfig> {
        &self.config
    }

    /// The tasks that read the page of the last node.
    pub(crate) fn input_tasks(&self) -> NonZeroUsize {
        if self.depth == 0 {
            self.tasks
        } else {
            NonZeroUsize::MIN
        }
    }

    fn segment(&self) -> &Segment {
        self.segments.last().expect("the scan is the first segment")
    }

    /// How many columns the segment has. A refusal drops those it bound.
    pub(crate) fn mark(&self) -> usize {
        self.segment().input.len()
    }

    pub(crate) fn restore(&mut self, mark: usize) {
        let segment = self.segments.last_mut().expect("a segment");
        segment.input.truncate(mark);
    }

    /// Bind expressions over the page of the last node.
    pub(crate) fn bind<'a, E>(
        &mut self,
        exprs: E,
        statement: &RequestStatement,
        id: &str,
        role: Role,
    ) -> Result<Binding<Vec<BoundExpression>>>
    where
        E: IntoIterator,
        E::Item: Into<Operand<'a>>,
        E::IntoIter: Clone,
    {
        let segment = self.segments.last_mut().expect("a segment");
        let scope = Scope {
            native: &self.fields,
            aliases: self.aliases.as_deref(),
            page: segment.page.as_ref().map(|page| &page.fields()[..]),
            projected: segment.projected,
            stored: self.stored && segment.page.is_none(),
            config: &self.config,
            statement,
            id,
        };
        let result = segment.input.bind(exprs, &scope, role)?;
        if self.context.is_none() {
            self.context = Some(statement.context()?);
        }
        Ok(result)
    }

    /// The columns of a page that holds `outputs`, bound over that page.
    pub(crate) fn outputs<'a>(
        &self,
        outputs: impl Iterator<Item = &'a BoundExpression>,
    ) -> Result<BoundColumns> {
        self.segment().input.outputs(outputs)
    }

    /// A new stage. Stage 0 is the scan page.
    fn stage(&mut self, charge: Option<Charge>) -> usize {
        self.counters.push(Counter::new(charge));
        #[cfg(feature = "testexport")]
        self.watched.push(None);
        self.counters.len() - 1
    }

    fn node(&mut self, slot: usize, tp: ExecType, stage: usize, breaker: bool, _id: &str) {
        self.nodes.push(Node {
            tp,
            summary: ExecSummaryCollectorEnabled::new(slot),
            stage,
            depth: self.depth,
            breaker,
            #[cfg(feature = "testexport")]
            observer: lookup(_id),
        });
    }

    /// The program the next stage belongs to. The next stage id is its next.
    fn program(&mut self) -> &mut Program {
        let open = matches!(
            self.steps.last(),
            Some(Step::Program(Program {
                output: Output::Rows,
                ..
            }))
        );
        if !open {
            self.steps.push(Step::Program(Program {
                segment: self.segments.len() - 1,
                first: self.counters.len(),
                entry: self.uncounted.take(),
                predicates: Vec::new(),
                output: Output::Rows,
            }));
        }
        let Some(Step::Program(program)) = self.steps.last_mut() else {
            unreachable!("pushed above");
        };
        program
    }

    pub(crate) fn selection(
        &mut self,
        slot: usize,
        id: &str,
        desc: &Selection,
        statement: &RequestStatement,
    ) -> Result<Binding<()>> {
        fn work(expr: &Expr) -> u64 {
            1 + u64::from(expr.get_tp() == ExprType::ColumnRef)
                + expr.get_children().iter().map(work).sum::<u64>()
        }
        let conditions = desc.get_conditions();
        if conditions.is_empty() {
            // As native does, it forwards its rows: it has no pipe.
            let stage = self.counters.len() - 1;
            self.node(slot, ExecType::TypeSelection, stage, false, id);
            return Ok(Binding::Bound(()));
        }
        // Bind every condition before recording one. A refusal must leave
        // the preceding fragment untouched.
        let mark = self.mark();
        let mut predicates = Vec::with_capacity(conditions.len());
        for condition in conditions {
            match self.bind([condition], statement, id, Role::Predicate)? {
                Binding::Bound(bound) => predicates.extend(bound),
                Binding::Native(reason) => {
                    self.restore(mark);
                    return Ok(Binding::Native(reason));
                }
            }
        }
        crate::tiforth_resolved::attempt(id);
        let program = self.program();
        if program.predicates.is_empty() {
            program.predicates = predicates;
        } else {
            program.predicates.append(&mut predicates);
        }
        for condition in conditions {
            self.stage(Some(Charge {
                name: ExecutorName::batch_selection,
                per_row: work(condition),
                after: false,
            }));
        }
        let last = self.counters.len() - 1;
        #[cfg(feature = "testexport")]
        for at in 0..conditions.len() {
            let role = Watched::Condition {
                first: at == 0,
                last: at + 1 == conditions.len(),
            };
            self.watched[last + 1 - conditions.len() + at] = lookup(id).map(|watch| (watch, role));
        }
        self.node(slot, ExecType::TypeSelection, last, false, id);
        Ok(Binding::Bound(()))
    }

    pub(crate) fn projection(
        &mut self,
        slot: usize,
        id: &str,
        desc: &tipb::Projection,
        statement: &RequestStatement,
    ) -> Result<Binding<()>> {
        let exprs = desc.get_exprs();
        let counts = exprs.iter().map(|expr| self.is_count(expr)).collect();
        if let Some(offsets) = self.moved(exprs) {
            let layouts = moved_layouts(exprs, &self.fields, statement)?;
            let fields = projection_fields(desc, &self.fields, layouts, id)?;
            self.counts = counts;
            self.alias(slot, id, offsets, fields);
            return Ok(Binding::Bound(()));
        }
        let outputs = match self.bind(exprs, statement, id, Role::Output)? {
            Binding::Bound(outputs) => outputs,
            Binding::Native(reason) => return Ok(Binding::Native(reason)),
        };
        let layouts = outputs.iter().map(BoundExpression::physical_layout);
        let fields = projection_fields(desc, &self.fields, layouts, id)?;
        self.counts = counts;
        let schema = outputs
            .iter()
            .zip(&fields)
            .map(|(output, field)| {
                let declared = crate::tiforth_field::wire(field).declared_nullable();
                let input = &self.segment().input;
                input.output_field(output, output.result_type().nullable || declared)
            })
            .collect::<Result<Vec<_>>>()?;
        let schema = Arc::new(Schema::new(schema));
        self.program().output = Output::Project {
            outputs,
            schema: schema.clone(),
        };
        let stage = self.stage(None);
        self.projected(slot, id, stage, schema, fields);
        Ok(Binding::Bound(()))
    }

    /// A Projection with `stage` made the page the next node reads.
    fn projected(
        &mut self,
        slot: usize,
        id: &str,
        stage: usize,
        page: SchemaRef,
        fields: Vec<FieldType>,
    ) {
        #[cfg(feature = "testexport")]
        {
            self.watched[stage] = lookup(id).map(|watch| (watch, Watched::Projection));
        }
        self.node(slot, ExecType::TypeProjection, stage, false, id);
        self.turn(page, true, fields);
    }

    /// The next node reads another page, which holds `fields`.
    fn turn(&mut self, page: SchemaRef, projected: bool, fields: Vec<FieldType>) {
        self.fields = fields.into();
        self.aliases = None;
        self.segments.push(Segment {
            page: Some(page),
            projected,
            ..Segment::default()
        });
    }

    /// The columns `exprs` move, if they are plain columns of the scan or of
    /// a breaker, each read once. A Projection's page has one writer for each
    /// slot, so its columns are not moved.
    fn moved(&self, exprs: &[Expr]) -> Option<Vec<usize>> {
        if self.segment().projected || exprs.is_empty() {
            return None;
        }
        let mut seen = vec![false; self.fields.len()];
        // A plain column read takes its input's type on every route: native
        // RPN and Go type it by the child schema, whatever it declares, and
        // so does the bound path. Forwarding the column needs no type check.
        exprs
            .iter()
            .map(|expr| {
                let slot = crate::tiforth_field::column_offset(expr)?;
                (!std::mem::replace(seen.get_mut(slot)?, true)).then_some(slot)
            })
            .collect()
    }

    /// A Projection that only moves columns has no pipe.
    fn alias(&mut self, slot: usize, id: &str, mut offsets: Vec<usize>, fields: Vec<FieldType>) {
        self.fields = fields.into();
        if let Some(prior) = &self.aliases {
            offsets.iter_mut().for_each(|slot| *slot = prior[*slot]);
        }
        self.aliases = Some(offsets);
        let stage = self.counters.len() - 1;
        self.node(slot, ExecType::TypeProjection, stage, false, id);
    }

    /// Bind a LIMIT over the rows of the last node. One with keys reads its
    /// rows in order, so its stage has one task.
    pub(crate) fn limit(
        &mut self,
        slot: usize,
        id: &str,
        request: &tipb::Limit,
        statement: &RequestStatement,
        over_scan: bool,
    ) -> Result<Binding<()>> {
        let count = request.get_limit();
        let ties = request.get_truncate_key_expr();
        let partition = request.get_partition_by();
        let (limit, keys) = if ties.is_empty() && partition.is_empty() {
            (Limit::new(0, count), None)
        } else {
            let (rule, exprs): (_, Vec<&Expr>) = if partition.is_empty() {
                (KeyedLimit::WithTies, ties.iter().collect())
            } else if ties.is_empty() {
                let exprs = partition.iter().map(ByItem::get_expr);
                (KeyedLimit::PerRun, exprs.collect())
            } else {
                return Err(other_err!(
                    "Limit with both partition_by and truncate_key_expr"
                ));
            };
            let bound = match self.bind(exprs, statement, id, Role::Input)? {
                Binding::Bound(bound) => bound,
                Binding::Native(reason) => return Ok(Binding::Native(reason)),
            };
            let input = self.outputs(bound.iter())?;
            let limit = Limit::keyed(
                input.schema.clone(),
                &input.partition_keys(0..bound.len()),
                rule,
                count,
                self.memory.clone(),
            )
            .map_err(diagnostic)?;
            if self.depth == 0 {
                self.tasks = NonZeroUsize::MIN;
            }
            let keys = Program {
                segment: self.segments.len() - 1,
                first: self.stage(None),
                entry: None,
                predicates: Vec::new(),
                output: Output::Consume {
                    parts: vec![bound],
                    schema: input.schema,
                },
            };
            (limit, Some(keys))
        };
        let limit = Arc::new(limit);
        if over_scan {
            self.scan_limit = Some(limit.clone());
        }
        self.empty |= count == 0 && self.depth > 0;
        self.limits.push((self.depth, limit.clone()));
        let entry = self.uncounted.take();
        // Native counts no work for a partitioned LIMIT.
        let charge = partition.is_empty().then_some(Charge {
            name: ExecutorName::batch_limit,
            per_row: 1,
            after: false,
        });
        let stage = self.stage(charge);
        #[cfg(feature = "testexport")]
        {
            self.watched[stage] = lookup(id).map(|watch| (watch, Watched::Limit));
        }
        self.steps.push(Step::Limit {
            limit,
            keys,
            stage,
            entry,
        });
        self.node(slot, ExecType::TypeLimit, stage, false, id);
        Ok(Binding::Bound(()))
    }

    /// Feed the breaker that follows with `parts`, whose columns are those of
    /// `schema`. `grouped` parts are an aggregate's keys and arguments.
    pub(crate) fn consume(
        &mut self,
        parts: Vec<(Vec<BoundExpression>, Option<Charge>)>,
        schema: SchemaRef,
        _grouped: Option<&str>,
    ) {
        let mut outputs = Vec::with_capacity(parts.len());
        if self.depth == 0 {
            self.head.fed = self.counters.len() - 1;
        }
        // The program comes first: its stages start at the next id.
        self.program();
        for (part, charge) in parts {
            let _stage = self.stage(charge);
            #[cfg(feature = "testexport")]
            if let Some(watch) = _grouped.and_then(lookup) {
                self.watched[_stage] = Some((watch, Watched::Grouped));
            }
            outputs.push(part);
        }
        self.program().output = Output::Consume {
            parts: outputs,
            schema,
        };
    }

    /// End the input stage with `sink`, whose pages hold `fields` as `page`
    /// lays them out. The first breaker of the fragment sets how its executor
    /// reads the scan.
    pub(crate) fn sink(
        &mut self,
        (slot, tp, id): (usize, ExecType, &str),
        sink: SharedSinkOp<Types>,
        page: SchemaRef,
        (fields, counts): (Arc<[FieldType]>, Vec<bool>),
        head: BlockingHead,
    ) {
        self.steps.push(Step::Sink(sink));
        self.breaker((slot, tp, id), page, (fields, counts), head);
    }

    /// Like [`Self::sink`], for an ordered aggregate or a partitioned TopN,
    /// which hands on a group or a partition once the next one starts.
    pub(crate) fn ordered(
        &mut self,
        (slot, tp, id): (usize, ExecType, &str),
        pipe: SharedPipeOp<Types>,
        page: SchemaRef,
        (fields, counts): (Arc<[FieldType]>, Vec<bool>),
        head: BlockingHead,
    ) {
        self.steps.push(Step::Pipe(pipe));
        self.breaker((slot, tp, id), page, (fields, counts), head);
    }

    fn breaker(
        &mut self,
        (slot, tp, id): (usize, ExecType, &str),
        page: SchemaRef,
        (fields, counts): (Arc<[FieldType]>, Vec<bool>),
        head: BlockingHead,
    ) {
        if self.depth == 0 {
            self.tasks = head.tasks;
            self.producer = Some(head);
        }
        self.fields = fields;
        self.counts = counts;
        self.aliases = None;
        let stage = self.stage(None);
        self.node(slot, tp, stage, true, id);
        if self.depth == 0 {
            self.head.emitted = stage;
        }
        self.depth += 1;
        self.uncounted = Some(stage);
        self.segments.push(Segment {
            page: Some(page),
            ..Segment::default()
        });
    }

    /// A TopN that keeps no row.
    pub(crate) fn keeps_nothing(&mut self) {
        self.empty = true;
    }

    /// Build the pipes.
    fn compile(self, routes: &Routes) -> Result<Compiled> {
        let Self {
            native,
            config,
            memory,
            tasks,
            context,
            mut segments,
            steps,
            nodes,
            depth,
            limits,
            scan_limit,
            empty,
            counters,
            #[cfg(feature = "testexport")]
            watched,
            uncounted,
            head,
            ..
        } = self;
        let root = nodes.last().expect("nonempty pipeline").slot();
        for node in &nodes {
            routes.stream(node.slot(), node.tp, root);
        }
        let scan = segments[0].bound()?;
        let shared = Arc::new(Shared::new(
            Source::new(
                SourceColumns::new(native, config.clone()),
                std::mem::take(&mut segments[0].input.columns),
                scan.schema,
                memory.clone(),
                Conditions::new(&config),
            ),
            counters,
            #[cfg(feature = "testexport")]
            Watch::new(watched),
        ));
        let programs = context.map(|context| {
            let shared = shared.clone();
            ExpressionConfig::default()
                .context(context)
                .diagnostics(move |_, level, condition| {
                    let error = reported(
                        #[cfg(feature = "testexport")]
                        level,
                        condition,
                        #[cfg(feature = "testexport")]
                        shared.watch.observer(),
                    )?;
                    shared.source().conditions.report(level, error);
                    Ok(())
                })
        });
        let entry = |stage: Option<usize>| Entry {
            shared: shared.clone(),
            stage,
        };
        let mut build = |program: Program, tasks: usize| {
            let segment = &mut segments[program.segment];
            let bound = segment.bound()?;
            let entry = entry(program.entry);
            let config = programs.clone().expect("a program was bound");
            program.build(segment, bound, entry, config, &memory, tasks)
        };
        let mut breakers = Vec::new();
        let mut pipes: Vec<SharedPipeOp<Types>> = Vec::with_capacity(steps.len());
        for step in steps {
            let pipe: SharedPipeOp<Types> = match step {
                Step::Program(program) => {
                    let tasks = if breakers.is_empty() { tasks.get() } else { 1 };
                    Arc::new(build(program, tasks)?)
                }
                Step::Limit {
                    limit,
                    keys,
                    stage,
                    entry: from,
                } => Arc::new(LimitPipe {
                    limit,
                    keys: keys.map(|program| build(program, 1)).transpose()?,
                    stage,
                    entry: entry(from),
                }),
                Step::Pipe(pipe) => pipe,
                Step::Sink(sink) => {
                    breakers.push(Breaker {
                        pipes: std::mem::take(&mut pipes),
                        sink,
                    });
                    continue;
                }
            };
            pipes.push(pipe);
        }
        #[cfg(all(test, feature = "testexport"))]
        let pipes = {
            let mut watches = nodes.iter().filter_map(|node| node.observer.as_ref());
            let probe = watches.find_map(|watch| watch.lock().unwrap().stream.clone());
            probe::observe(pipes, &probe)
        };
        #[cfg(feature = "testexport")]
        for node in nodes.iter().filter(|node| !node.breaker) {
            if let Some(watch) = &node.observer {
                let mut trace = watch.lock().unwrap();
                trace.opens.push(node.name().to_owned());
                if breakers.is_empty() && depth == 0 {
                    let names = pipes.iter().map(|pipe| pipe.name().to_owned()).collect();
                    trace.selection_fragments.push((tasks.get(), names));
                }
            }
        }
        Ok(Compiled {
            breakers,
            suffix: pipes,
            tasks,
            memory,
            stages: Stages::new(
                shared, nodes, limits, scan_limit, depth, empty, uncounted, head,
            ),
            #[cfg(any(test, feature = "testexport"))]
            root,
        })
    }

    fn direct_needs(&self) -> Vec<crate::tiforth_direct::Need> {
        let input = &self.segments[0].input;
        input
            .columns
            .iter()
            .zip(&input.arrow)
            .map(|(column, field)| (column.slot, field.clone()))
            .collect()
    }

    /// Run a fragment without a breaker over `src`.
    pub(crate) fn finish<Src: BatchExecutor>(
        mut self,
        src: Src,
        chain: Option<&mut DirectChain>,
        routes: &Routes,
    ) -> Result<Stream<Src>> {
        let projected = self.segment().projected;
        let direct = chain
            .and_then(|chain| {
                let needs = self.direct_needs();
                if projected {
                    return chain.replace(needs);
                }
                let handle = chain.pass(needs);
                if let Some(offsets) = &self.aliases {
                    chain.aliases(offsets);
                }
                handle
            })
            .unwrap_or_default();
        let fields = self.handed();
        let aliases = self.aliases.take();
        let compiled = self.compile(routes)?;
        Ok(Stream::new(
            src, compiled, fields, projected, aliases, direct, routes,
        ))
    }

    /// Run a fragment with a breaker over `src`.
    pub(crate) fn finish_blocking<Src: BatchExecutor>(
        mut self,
        src: Src,
        chain: Option<&mut DirectChain>,
        routes: &Routes,
    ) -> Result<BlockingExec<Src>> {
        let Some(head) = self.producer.take() else {
            return Err(diagnostic("a fragment without a breaker"));
        };
        let direct = chain
            .and_then(|chain| chain.replace(self.direct_needs()))
            .unwrap_or_default();
        let fields = self.handed();
        let aliases = self.aliases.take();
        let compiled = self.compile(routes)?;
        Ok(BlockingExec::new(
            src, head, compiled, fields, aliases, direct, routes,
        ))
    }

    pub(crate) fn finish_dag<Src: BatchExecutor + 'static>(
        self,
        src: Src,
        chain: Option<&mut DirectChain>,
        routes: &Routes,
    ) -> Result<Box<dyn BatchExecutor<StorageStats = Src::StorageStats>>> {
        Ok(match self.producer {
            None => Box::new(self.finish(src, chain, routes)?),
            Some(_) => Box::new(self.finish_blocking(src, chain, routes)?),
        })
    }
}

/// A fragment whose pipes are built.
pub(crate) struct Compiled {
    pub(crate) breakers: Vec<Breaker<Types>>,
    pub(crate) suffix: Vec<SharedPipeOp<Types>>,
    pub(crate) tasks: NonZeroUsize,
    pub(crate) memory: HostMemory,
    pub(crate) stages: Stages,
    /// The DAG slot of the last node.
    #[cfg(any(test, feature = "testexport"))]
    pub(crate) root: usize,
}

impl Program {
    fn build(
        self,
        segment: &Segment,
        BoundColumns { layout, schema }: BoundColumns,
        entry: Entry,
        config: ExpressionConfig,
        memory: &HostMemory,
        tasks: usize,
    ) -> Result<ProgramPipe> {
        let logical = layout.logical();
        let mut view = None;
        let input = match &segment.page {
            None => RowInput::OnDemand(logical, &schema),
            Some(page) => {
                let slots = segment.input.columns.iter().map(|column| column.slot);
                let whole = page.fields().len() == slots.len()
                    && slots.clone().enumerate().all(|(at, slot)| at == slot)
                    && page.fields().iter().zip(schema.fields()).all(|(a, b)| {
                        a.data_type() == b.data_type() && a.metadata() == b.metadata()
                    });
                if !whole {
                    view = Some(View {
                        slots: slots.collect(),
                        schema: schema.clone(),
                        memory: memory.clone(),
                    });
                }
                RowInput::Page(logical)
            }
        };
        let filters = !self.predicates.is_empty();
        let name = match (&self.output, filters) {
            (Output::Rows, _) => "selection",
            (Output::Project { .. }, false) => "projection",
            (Output::Project { .. }, true) => "selection and projection",
            (Output::Consume { .. }, false) => "aggregate and sort expressions",
            (Output::Consume { .. }, true) => "selection, aggregate and sort expressions",
        };
        let forwards = matches!(self.output, Output::Rows);
        #[cfg(feature = "testexport")]
        let projection = matches!(self.output, Output::Project { .. })
            .then_some(self.first + self.predicates.len());
        let parts: Vec<&[BoundExpression]>;
        let output = match &self.output {
            Output::Rows => RowOutput::Rows,
            Output::Project { outputs, schema } => RowOutput::Project {
                outputs,
                schema: schema.clone(),
            },
            Output::Consume {
                parts: consumed,
                schema,
            } => {
                parts = consumed.iter().map(Vec::as_slice).collect();
                RowOutput::Consume {
                    parts: &parts,
                    schema: schema.clone(),
                }
            }
        };
        let program = RowProgram::new(
            input,
            &self.predicates,
            output,
            Some(entry.shared.clone()),
            memory.clone(),
            config,
            tasks,
        )
        .map_err(diagnostic)?
        .with_first_stage(self.first);
        Ok(ProgramPipe {
            program,
            name,
            view,
            forwards,
            entry,
            #[cfg(feature = "testexport")]
            first: self.first,
            #[cfg(feature = "testexport")]
            projection,
        })
    }
}

#[cfg(test)]
impl Builder {
    pub(crate) fn plain_limit(&mut self, slot: usize, id: &str, count: u64, over_scan: bool) {
        let settings = crate::tiforth_resolved::statement_settings(&self.config).unwrap();
        let mut request = tipb::Limit::default();
        request.set_limit(count);
        let statement = RequestStatement::new(settings);
        let bound = self.limit(slot, id, &request, &statement, over_scan);
        assert!(matches!(bound, Ok(Binding::Bound(()))));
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
        config,
        crate::tiforth_memory::host_memory(quota),
        tasks,
    );
    match builder.selection(0, id, desc, &statement)? {
        Binding::Bound(()) => Ok(builder),
        Binding::Native(reason) => Err(diagnostic(reason)),
    }
}
