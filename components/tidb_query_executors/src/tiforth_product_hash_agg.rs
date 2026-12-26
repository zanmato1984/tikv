// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Native unary demand over compiled HashAgg and global TopN pipelines.

use std::num::NonZeroUsize;

use arrow_array::{Array, Int64Array};
use arrow_buffer::NullBuffer;
use arrow_schema::SchemaRef;
use broken_pipeline::PipelineTypes;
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
use tiforth_pipeline::push::PushError;
use tiforth_types::{LogicalField, LogicalSchema, SqlKind, SqlType};

use super::diagnostic;

#[derive(Debug)]
pub(crate) enum Error {
    Stream(arrow_schema::ArrowError),
    Operator(AggregateError),
    Expression(ProgramError),
    Ordering(OrderingError),
    /// An operator output broke the BP protocol
    /// (`PipelineTypes::protocol_error`).
    ProtocolViolation(String),
    /// The run itself failed, not an operator.
    Run(PushError),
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
            Self::ProtocolViolation(message) => {
                write!(f, "operator protocol violation: {message}")
            }
            Self::Run(error) => error.fmt(f),
        }
    }
}

impl From<arrow_schema::ArrowError> for Error {
    fn from(error: arrow_schema::ArrowError) -> Self {
        Self::Stream(error)
    }
}

impl From<ProgramError> for Error {
    fn from(error: ProgramError) -> Self {
        Self::Expression(error)
    }
}

impl From<PushError> for Error {
    fn from(error: PushError) -> Self {
        Self::Run(error)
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

pub(crate) struct Types;
impl PipelineTypes for Types {
    type Batch = Batch;
    type Error = Error;
    type Context = ();

    fn protocol_error(message: &str) -> Option<Error> {
        Some(Error::ProtocolViolation(message.to_owned()))
    }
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
