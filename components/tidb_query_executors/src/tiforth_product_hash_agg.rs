// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Native unary demand over compiled HashAgg and global TopN pipelines.

use std::{num::NonZeroUsize, sync::Arc};

use arrow_array::{Array, Int64Array};
use arrow_buffer::NullBuffer;
use arrow_schema::SchemaRef;
use broken_pipeline::{
    CompileError, Pipeline, PipelineChannel, PipelineTypes, SharedAwaiter, SharedPipeOp,
    SharedResumer, SharedSinkOp, SharedSourceOp, TaskContext, TaskGroup,
};
use broken_pipeline_schedule::detail::{SingleThreadAwaiter, SingleThreadResumer};
use tidb_query_common::Result as NativeResult;
use tidb_query_datatype::codec::data_type::{ChunkedVec, ChunkedVecSized};
use tiforth_functions::{
    aggregate::{AggregateCall, CountArgument, CountMode},
    cast::CivilTimeZone,
};
use tiforth_memory::{BitmapLayout, HostMemory, ScalarLayout, SiteId};
use tiforth_operator::{
    Batch,
    aggregate::AggregateError,
    expression_program::ProgramError,
    hash_agg::{HashAgg, HashAggColumn, HashAggOutput, HashAggPlan, HashAggShape},
    ordering::OrderingError,
};
use tiforth_pipeline::{
    SinkProducer, SinkProducerError, SourceStageError,
    cpu::{CpuGroupRun, CpuRunError, GroupNotify, GroupWait},
    pull::PullError,
};
use tiforth_types::{LogicalField, LogicalSchema, SqlKind, SqlType};

use super::{Budget, Input, diagnostic};

#[derive(Debug)]
pub(crate) enum Error {
    Stream(arrow_schema::ArrowError),
    Operator(AggregateError),
    Expression(ProgramError),
    Ordering(OrderingError),
    Protocol(&'static str),
    /// An operator output broke the BP protocol
    /// (`PipelineTypes::protocol_error`).
    ProtocolViolation(String),
    /// BP's `compile` rejected an aggregate pipeline.
    Compile(CompileError),
    Deadline(tikv_util::deadline::DeadlineError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stream(error) => error.fmt(f),
            Self::Deadline(error) => error.fmt(f),
            Self::Operator(error) => error.fmt(f),
            Self::Expression(error) => error.fmt(f),
            Self::Ordering(error) => error.fmt(f),
            Self::Protocol(error) => f.write_str(error),
            Self::ProtocolViolation(message) => {
                write!(f, "operator protocol violation: {message}")
            }
            Self::Compile(error) => write!(f, "BP rejected the pipeline: {error}"),
        }
    }
}

impl From<ProgramError> for Error {
    fn from(error: ProgramError) -> Self {
        Self::Expression(error)
    }
}

impl From<CompileError> for Error {
    fn from(error: CompileError) -> Self {
        Self::Compile(error)
    }
}

impl From<CpuRunError<Error>> for Error {
    fn from(error: CpuRunError<Error>) -> Self {
        match error {
            CpuRunError::Callback(cause) => cause,
            _ => Self::Protocol("HashAgg CPU group failed"),
        }
    }
}

impl From<OrderingError> for Error {
    fn from(error: OrderingError) -> Self {
        Self::Ordering(error)
    }
}

impl From<AggregateError> for Error {
    fn from(error: AggregateError) -> Self {
        Self::Operator(error)
    }
}

impl From<SinkProducerError> for Error {
    fn from(error: SinkProducerError) -> Self {
        match error {
            SinkProducerError::Compile(error) => Self::Compile(error),
            SinkProducerError::BackendUnsupported => Self::Protocol("unexpected HashAgg backend"),
        }
    }
}

impl From<SourceStageError> for Error {
    fn from(_: SourceStageError) -> Self {
        Self::Protocol("unsupported source preparation")
    }
}

impl From<PullError> for Error {
    fn from(error: PullError) -> Self {
        match error {
            PullError::Closed => Self::Protocol("aggregate pull has closed"),
            PullError::PageStillParked => Self::Protocol("previous aggregate page is parked"),
        }
    }
}

pub(crate) struct Types;
impl PipelineTypes for Types {
    type Batch = Batch;
    type Error = Error;
    type Context = ();

    fn protocol_error(message: &str) -> Option<Error> {
        Some(Error::ProtocolViolation(message.to_owned()))
    }
}

fn awaiter(wait: &SharedAwaiter) -> Result<&SingleThreadAwaiter, Error> {
    wait.as_any()
        .downcast_ref()
        .ok_or(Error::Protocol("unexpected aggregate awaiter"))
}

impl GroupWait<Error> for Budget {
    fn poll_proceed(&self, cx: &mut std::task::Context<'_>) -> std::task::Poll<Result<(), Error>> {
        self.poll_slice(cx).map(Ok)
    }

    fn watch(&self, wait: &SharedAwaiter, notify: GroupNotify) -> Result<(), Error> {
        for resumer in awaiter(wait)?.resumers() {
            let signal = resumer
                .as_any()
                .downcast_ref::<SingleThreadResumer>()
                .ok_or(Error::Protocol("unexpected aggregate resumer"))?;
            let notify = notify.clone();
            signal.add_callback(move || notify.notify());
        }
        Ok(())
    }

    fn is_ready(&self, wait: &SharedAwaiter) -> Result<bool, Error> {
        Ok(awaiter(wait)?.is_ready())
    }
}

fn context() -> TaskContext<Types> {
    TaskContext::new(
        (),
        Arc::new(|| Ok(Arc::new(SingleThreadResumer::default()) as SharedResumer)),
        Arc::new(|signals| {
            SingleThreadAwaiter::new(1, signals)
                .map(|wait| wait as SharedAwaiter)
                .map_err(|_| Error::Protocol("failed to make HashAgg awaiter"))
        }),
    )
}

async fn run(group: TaskGroup<Types>, budget: Budget) -> Result<(), Error> {
    CpuGroupRun::<{ crate::tiforth_stream::MAX_TASKS }>::default()
        .run(&group, &context(), &budget, || {
            budget.check().map_err(Error::Deadline)
        })
        .await
        .map_err(Error::from)
}

type Channels = Vec<PipelineChannel<Types>>;

pub(super) fn serial(
    name: &'static str,
    budget: &Budget,
    prepare: impl std::future::Future<Output = Result<Channels, Error>> + Send + 'static,
) -> tiforth_pipeline::pull::BatchPull<Error> {
    let active = budget.clone();
    tiforth_pipeline::pull::BatchPull::serial_cpu::<Types, { crate::tiforth_stream::MAX_TASKS }>(
        name,
        prepare,
        context(),
        budget.clone(),
        move || active.check().map_err(Error::Deadline),
    )
}

pub(super) fn bind(
    input: SchemaRef,
    argument: CountArgument,
    mode: CountMode,
    time_zone: CivilTimeZone,
    tasks: NonZeroUsize,
) -> Result<HashAgg, Error> {
    let field = [LogicalField {
        id: 0,
        name: "key",
        nullable: input.field(0).is_nullable(),
        sql_type: SqlType::new(SqlKind::Signed {
            original_bits: 64,
            display_width: None,
        })
        .map_err(AggregateError::from)?,
    }];
    let plan = HashAggPlan {
        groups: vec![0],
        calls: vec![AggregateCall::Count { mode, argument }],
        outputs: vec![
            HashAggOutput {
                column: HashAggColumn::Group(0),
                name: "key".into(),
            },
            HashAggOutput {
                column: HashAggColumn::Aggregate(0),
                name: "count".into(),
            },
        ],
    };
    Ok(HashAgg::bind_plan(
        input,
        LogicalSchema::new(&field).map_err(AggregateError::from)?,
        plan,
        time_zone,
        NonZeroUsize::new(super::COUNT_OUTPUT_ROWS).unwrap(),
    )?
    .with_shape(HashAggShape::resident(tasks))?)
}

pub(super) const INPUT_KEYS: SiteId = SiteId::host(0x4b01);
const INPUT_KEY_VALIDITY: SiteId = SiteId::host(0x4b06);

pub(super) fn input_keys(
    memory: &HostMemory,
    len: usize,
    nullable: bool,
    values: impl Iterator<Item = NativeResult<Option<i64>>>,
) -> NativeResult<Int64Array> {
    let mut keys = ScalarLayout::<i64>::try_new(len, 0)
        .and_then(|layout| layout.try_allocate(memory, INPUT_KEYS))
        .map_err(diagnostic)?;
    let allocate_validity = || {
        BitmapLayout::try_new(len, 0)
            .and_then(|layout| layout.try_allocate(memory, INPUT_KEY_VALIDITY))
            .map_err(diagnostic)
    };
    let mut validity = nullable.then(allocate_validity).transpose()?;
    for (index, (value, dest)) in values
        .zip(keys.as_mut_bytes().chunks_exact_mut(8))
        .enumerate()
    {
        match value? {
            Some(value) => {
                dest.copy_from_slice(&value.to_ne_bytes());
                if let Some(bits) = &mut validity {
                    bits.as_mut_bytes()[index / 8] |= 1 << (index % 8);
                }
            }
            None => {
                dest.fill(0);
                if validity.is_none() {
                    let mut bitmap = allocate_validity()?;
                    let (prefix, rest) = bitmap.as_mut_bytes().split_at_mut(index / 8);
                    prefix.fill(u8::MAX);
                    rest[0] = ((1u16 << (index % 8)) - 1) as u8;
                    validity = Some(bitmap);
                }
            }
        }
    }
    Ok(Int64Array::new(
        keys.freeze(),
        validity.map(|bitmap| NullBuffer::new(bitmap.freeze())),
    ))
}

pub(super) fn append_nullable_keys(
    column: &mut ChunkedVecSized<i64>,
    values: &Int64Array,
    offset: usize,
    end: usize,
) {
    for row in offset..end {
        column.push(values.is_valid(row).then(|| values.value(row)));
    }
}

pub(super) async fn prepare_count(
    bound: HashAgg,
    input: Arc<Input>,
    memory: HostMemory,
    output: Vec<SharedPipeOp<Types>>,
) -> Result<Channels, Error> {
    let sink = bound.sink::<Types>(memory)?;
    // The host supplies the first scan page to lane zero. Compile the feed,
    // validate source preparation and check task shape before asking for it.
    // After supply every input task still runs, even on a one-page request.
    let mut first = Some(input.clone());
    let budget = input.budget.clone();
    let source = prepare_with(
        sink,
        input.tasks(),
        input,
        vec![],
        budget.clone(),
        |groups| {
            if groups.is_empty() {
                Ok(())
            } else {
                Err(Error::Protocol("unexpected native source frontend"))
            }
        },
        move |group| {
            let budget = budget.clone();
            let reader = first.take();
            async move {
                if let Some(reader) = reader.filter(|reader| {
                    group.num_tasks() == reader.tasks()
                        && group.num_tasks() <= crate::tiforth_stream::MAX_TASKS
                        && group.task().hint().kind == broken_pipeline::TaskHintType::Cpu
                        && group.continuation().is_none()
                }) {
                    first_demand(&reader).await?;
                }
                run(group, budget).await
            }
        },
    )
    .await?;
    Ok(vec![PipelineChannel::new(source, output)])
}

async fn first_demand(input: &Input) -> Result<(), Error> {
    use std::{future::poll_fn, task::Poll};

    use broken_pipeline::Resumer;
    use futures::task::AtomicWaker;

    let ready = Arc::new(AtomicWaker::new());
    let weak = Arc::downgrade(&ready);
    let signal = Arc::new(SingleThreadResumer::default());
    signal.add_callback(move || {
        if let Some(ready) = weak.upgrade() {
            ready.wake();
        }
    });
    {
        let turn = input.turn.lock().unwrap();
        let mut slot = input.slots[*turn].lock().unwrap();
        if *turn != 0 || !matches!(*slot, super::Slot::Empty) {
            return Err(Error::Protocol("unexpected initial aggregate input"));
        }
        *slot = super::Slot::Waiting(signal.clone());
    }
    poll_fn(|cx| {
        ready.register(cx.waker());
        if signal.is_resumed() {
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    })
    .await
}

pub(super) async fn prepare_projected(
    sink: SharedSinkOp<Types>,
    tasks: usize,
    input: SharedSourceOp<Types>,
    pipes: Vec<SharedPipeOp<Types>>,
    budget: Budget,
) -> Result<SharedSourceOp<Types>, Error> {
    prepare_with(
        sink,
        tasks,
        input,
        pipes,
        budget.clone(),
        |_| Ok(()),
        move |group| run(group, budget.clone()),
    )
    .await
}

async fn prepare_with<F>(
    sink: SharedSinkOp<Types>,
    tasks: usize,
    input: SharedSourceOp<Types>,
    pipes: Vec<SharedPipeOp<Types>>,
    budget: Budget,
    check: impl FnMut(&[TaskGroup<Types>]) -> Result<(), Error>,
    feed_group: impl FnMut(TaskGroup<Types>) -> F,
) -> Result<SharedSourceOp<Types>, Error>
where
    F: std::future::Future<Output = Result<(), Error>>,
{
    let feed = Pipeline::new(
        "TiKV blocking input",
        vec![PipelineChannel::new(input, pipes)],
        sink,
    );
    // The input stage runs on the input's tasks; the result stage on one.
    let producer = SinkProducer::compile(&feed, tasks)?;
    drop(feed);
    // A previous sink can yield a source with preparation groups
    // (e.g. TopN merge). Dispatch them on the same CPU runner.
    producer
        .feed(check, feed_group)
        .await?
        .complete(move |group| run(group, budget.clone()))
        .await?
        .into_source()
        .ok_or(Error::Protocol("bound operator has no result"))
}
