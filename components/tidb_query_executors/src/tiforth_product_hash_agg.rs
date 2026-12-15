// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Native unary COUNT demand over the compiled product HashAgg.

use super::{Input, diagnostic};
use arrow_array::{Array, Int64Array};
use arrow_buffer::NullBuffer;
use arrow_schema::SchemaRef;
use broken_pipeline::traits::arrow::Batch;
use broken_pipeline::{
    CompileError, Pipeline, PipelineChannel, PipelineTypes, SharedAwaiter, SharedResumer, SharedSinkOp,
    TaskContext, TaskGroup, compile,
};
use broken_pipeline_schedule::detail::{SingleThreadAwaiter, SingleThreadResumer};
use std::num::NonZeroUsize;
use std::sync::Arc;
use tidb_query_common::Result as NativeResult;
use tidb_query_datatype::codec::data_type::{ChunkedVec, ChunkedVecSized};
use tiforth_functions::{
    aggregate::{AggregateCall, CountArgument, CountMode},
    cast::CivilTimeZone,
};
use tiforth_memory::{BitmapLayout, HostMemory, ScalarLayout, SiteId};
use tiforth_operator::{
    aggregate::AggregateError,
    hash_agg::{HashAgg, HashAggColumn, HashAggOutput, HashAggPlan},
};
use tiforth_pipeline::cpu::{CpuGroupRun, CpuRunError, GroupNotify, GroupWait};
use tiforth_pipeline::pull::PullError;
use tiforth_pipeline::{SinkProducer, SinkProducerError, SourceStageError};
use tiforth_types::{LogicalField, LogicalSchema, SqlKind, SqlType};

#[derive(Debug)]
pub(super) enum Error {
    Operator(AggregateError),
    Protocol(&'static str),
    /// An operator output broke the BP protocol (`PipelineTypes::protocol_error`).
    ProtocolViolation(String),
    /// BP's `compile` rejected an aggregate pipeline.
    Compile(CompileError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Operator(error) => error.fmt(f),
            Self::Protocol(error) => f.write_str(error),
            Self::ProtocolViolation(message) => {
                write!(f, "operator protocol violation: {message}")
            }
            Self::Compile(error) => write!(f, "BP rejected the pipeline: {error}"),
        }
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
        Self::Protocol("unexpected aggregate source preparation")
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

pub(super) struct Types;
impl PipelineTypes for Types {
    type Batch = Batch;
    type Error = Error;
    type Context = ();

    fn protocol_error(message: &str) -> Option<Error> {
        Some(Error::ProtocolViolation(message.to_owned()))
    }
}

struct Wait;
fn awaiter(wait: &SharedAwaiter) -> Result<&SingleThreadAwaiter, Error> {
    wait.as_any()
        .downcast_ref()
        .ok_or(Error::Protocol("unexpected aggregate awaiter"))
}

impl GroupWait<Error> for Wait {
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

async fn run(group: TaskGroup<Types>) -> Result<(), Error> {
    let ctx = TaskContext::new(
        (),
        Arc::new(|| Ok(Arc::new(SingleThreadResumer::default()) as SharedResumer)),
        Arc::new(|signals| {
            SingleThreadAwaiter::new(1, signals)
                .map(|wait| wait as SharedAwaiter)
                .map_err(|_| Error::Protocol("failed to make HashAgg awaiter"))
        }),
    );
    // Every task of the group is polled inline in the request's future.
    CpuGroupRun::<{ crate::tiforth_stream::MAX_TASKS }>::default()
        .run(&group, &ctx, &Wait, || Ok(()))
        .await
        .map_err(|error| match error {
            CpuRunError::Callback(cause) => cause,
            _ => Error::Protocol("HashAgg CPU group failed"),
        })
}

pub(super) fn bind(
    input: SchemaRef,
    argument: CountArgument,
    mode: CountMode,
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
    Ok(HashAgg::bind(
        input,
        LogicalSchema::new(&field).map_err(AggregateError::from)?,
        plan,
        CivilTimeZone::UTC,
        tasks,
        NonZeroUsize::new(super::COUNT_OUTPUT_ROWS).unwrap(),
    )?)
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
    let mut validity = if nullable {
        Some(
            BitmapLayout::try_new(len, 0)
                .and_then(|layout| layout.try_allocate(memory, INPUT_KEY_VALIDITY))
                .map_err(diagnostic)?,
        )
    } else {
        None
    };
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
            None if nullable => dest.fill(0),
            None => return Err(diagnostic("NULL in non-null group column")),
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

pub(super) async fn run_to(
    bound: HashAgg,
    input: Arc<Input>,
    memory: HostMemory,
    downstream: SharedSinkOp<Types>,
) -> Result<(), Error> {
    let sink = bound.sink::<Types>(memory)?;
    run_breaker_to(sink, input, downstream).await
}

pub(super) async fn run_breaker_to(
    sink: SharedSinkOp<Types>,
    input: Arc<Input>,
    downstream: SharedSinkOp<Types>,
) -> Result<(), Error> {
    let tasks = input.tasks();
    let feed = Pipeline::new(
        "TiKV HashAgg input",
        vec![PipelineChannel::new(input, vec![])],
        sink,
    );
    // The input stage runs on the input's tasks; the result stage on one.
    let producer = SinkProducer::compile(&feed, tasks)?;
    drop(feed);
    let fed = producer
        .feed(
            |groups| {
                if groups.is_empty() {
                    Ok(())
                } else {
                    Err(Error::Protocol("unexpected native source frontend"))
                }
            },
            run,
        )
        .await?;
    let output = fed
        .complete(run)
        .await?
        .into_source()
        .ok_or(Error::Protocol("bound HashAgg has no result"))?;
    let pipeline = Pipeline::new(
        "TiKV HashAgg result",
        vec![PipelineChannel::new(output, vec![])],
        downstream,
    );
    run_pipeline(&pipeline).await
}

pub(super) async fn run_pipeline(pipeline: &Pipeline<Types>) -> Result<(), Error> {
    let compiled = compile(pipeline, 1).map_err(Error::Compile)?;
    let [stage] = compiled.pipelinexes() else {
        return Err(Error::Protocol("unexpected HashAgg result stage"));
    };
    run(stage.pipe_exec().task_group()).await
}
