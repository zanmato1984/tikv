// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use arrow_array::{FixedSizeBinaryArray, Float64Array};
use arrow_buffer::{BooleanBuffer, NullBuffer};
use broken_pipeline::{Pipeline, PipelineChannel};
use tidb_query_aggr::{AggrDefinitionParser, AllAggrDefinitionParser};
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeFlag, FieldTypeTp,
    codec::{
        data_type::Real,
        datum_codec::{decode_decimal_datum, decode_real_datum},
        mysql::Decimal,
    },
    expr::{EvalConfig, EvalContext},
};
use tidb_query_expr::{RpnExpression, RpnExpressionBuilder};
use tiforth_functions::aggregate::{
    AggregateCall, RealAggregate, RealAggregateInput, RealAggregateOutput,
};
use tiforth_host_binding::{AggregateArgument, AggregateBinding, WireAggregate, bind_aggregate};
use tiforth_memory::{BitmapLayout, ScalarLayout, SiteId};
use tiforth_operator::hash_agg::{HashAggColumn, HashAggOutput};
use tiforth_types::{
    DecimalIntermediate, DecimalIntermediateLayout, LogicalField, LogicalSchema, SqlKind, SqlType,
    mysql::FieldPurpose,
};
use tipb::AggFunctionMode;

use super::*;
use crate::{BatchProjectionExecutor, tiforth_wire::WriteBack};

#[path = "tiforth_prepared_simple_agg.rs"]
pub(super) mod simple;

const DECIMAL_INPUT: SiteId = SiteId::host(0x4b08);

pub(super) enum PreparedAggregate {
    Scalar(tiforth_operator::scalar_agg::ScalarAgg, usize),
    Ordered(tiforth_operator::ordered_agg::OrderedAgg),
}

#[derive(Clone, Copy)]
enum Work {
    Scalar(usize),
    Ordered,
}

impl PreparedAggregate {
    fn work(&self) -> Work {
        match self {
            Self::Scalar(_, calls) => Work::Scalar(*calls),
            Self::Ordered(_) => Work::Ordered,
        }
    }
}

pub(super) struct PreparedOutput {
    pub(super) schema: Vec<FieldType>,
    pub(super) input: Arc<Schema>,
    pub(super) projection: Vec<RpnExpression>,
    pub(super) aggregate: PreparedAggregate,
    /// Tasks of the input stage. An ordered aggregate reads on one task.
    pub(super) tasks: NonZeroUsize,
}

const REAL_INPUT: SiteId = SiteId::host(0x4b07);

pub(super) fn input_type(field: &FieldType) -> Option<SqlType> {
    let accessor = field.as_accessor();
    match accessor.tp() {
        FieldTypeTp::Double => {}
        FieldTypeTp::LongLong if !accessor.is_unsigned() => {}
        _ => return None,
    }
    crate::tiforth_field::sql_type(field, FieldPurpose::InputColumn).ok()
}

/// Bind a descriptor whose argument TiKV evaluates into input column
/// `argument` through the shared aggregate binding. `groups` are the input
/// columns of the grouping keys.
pub(super) fn bind_descriptor(
    definition: &Expr,
    argument: usize,
    groups: &[usize],
    div_precision_increment: u8,
) -> Option<AggregateCall> {
    let name = format!("{:?}", definition.get_tp());
    let binding = bind_aggregate(
        &WireAggregate {
            name: &name,
            mode: crate::tiforth_resolved::aggregate_mode(definition.get_agg_func_mode())?,
            distinct: definition.get_has_distinct(),
            arguments: &[AggregateArgument::Column(argument)],
            result: crate::tiforth_field::wire(definition.get_field_type()),
            ordered: !definition.get_order_by().is_empty(),
            grouping_id: 0,
        },
        groups,
        div_precision_increment,
    )
    .ok()?;
    match binding {
        AggregateBinding::Call(call) => Some(call),
        AggregateBinding::GroupKey(_) => None,
    }
}

impl PreparedOutput {
    pub(super) fn build<Src: BatchExecutor>(
        self,
        config: Arc<EvalConfig>,
        src: Src,
        quota: impl Into<crate::tiforth_memory::OperatorMemory>,
        _id: &str,
    ) -> PreparedAggregateExec<Src> {
        let work = self.aggregate.work();
        let memory = quota.into().host();
        let input = Arc::new(Input::new(self.tasks, false, memory.clone(), self.input));
        let reader = input.clone();
        let pull = tiforth_pipeline::pull::BatchPull::new::<HashAggTypes, _>(|sink| async move {
            match self.aggregate {
                PreparedAggregate::Scalar(bound, _) => {
                    let scalar = bound.sink::<HashAggTypes>(memory)?;
                    product::run_breaker_to(scalar, reader, sink).await
                }
                PreparedAggregate::Ordered(bound) => {
                    let pipe = bound.pipe(0, memory, || Ok(()))?;
                    let pipeline = Pipeline::new(
                        "TiKV ordered aggregate",
                        vec![PipelineChannel::new(reader, vec![pipe])],
                        sink,
                    );
                    product::run_pipeline(&pipeline).await
                }
            }
        });
        PreparedAggregateExec {
            work,
            src: BatchProjectionExecutor::from_rpn(EvalContext::new(config), src, self.projection),
            output: self.schema,
            input,
            pull: Some(pull),
            arrow: None,
            #[cfg(feature = "testexport")]
            observer: crate::tiforth_projection_test::lookup(_id),
        }
    }
}

fn arrow_real(
    input: &Input,
    len: usize,
    values: impl Iterator<Item = Result<Option<f64>>>,
) -> Result<Float64Array> {
    let mut data = ScalarLayout::<f64>::try_new(len, 0)
        .and_then(|layout| layout.try_allocate(&input.memory, REAL_INPUT))
        .map_err(diagnostic)?;
    let mut valid = BitmapLayout::try_new(len, 0)
        .and_then(|layout| layout.try_allocate(&input.memory, REAL_INPUT))
        .map_err(diagnostic)?;
    for (row, (value, bytes)) in values
        .zip(data.as_mut_bytes().chunks_exact_mut(8))
        .enumerate()
    {
        if let Some(value) = value? {
            bytes.copy_from_slice(&value.to_ne_bytes());
            valid.as_mut_bytes()[row / 8] |= 1 << (row % 8);
        }
    }
    Ok(Float64Array::new(
        data.freeze(),
        Some(NullBuffer::new(valid.freeze())),
    ))
}

fn arrow_decimal(
    input: &Input,
    len: usize,
    values: impl Iterator<Item = Result<Option<Decimal>>>,
) -> Result<FixedSizeBinaryArray> {
    let width = DecimalIntermediate::WIDTH;
    let data_len = len
        .checked_mul(width)
        .ok_or_else(|| diagnostic("DECIMAL input length overflow"))?;
    let bytes = data_len
        .checked_add(len.div_ceil(8))
        .ok_or_else(|| diagnostic("DECIMAL validity length overflow"))?;
    let mut storage = ScalarLayout::<u8>::try_new(bytes, 0)
        .and_then(|layout| layout.try_allocate(&input.memory, DECIMAL_INPUT))
        .map_err(diagnostic)?;
    let (data, validity) = storage.as_mut_bytes().split_at_mut(data_len);
    for (row, (value, dest)) in values.zip(data.chunks_exact_mut(width)).enumerate() {
        if let Some(value) = value? {
            let (negative, integer, fraction, result, words) = value.tiforth_words();
            let value = DecimalIntermediate::from_words(negative, integer, fraction, result, words)
                .map_err(diagnostic)?;
            dest.copy_from_slice(&value.encode());
            validity[row / 8] |= 1 << (row % 8);
        }
    }
    let buffer = storage.freeze().into_inner();
    let nulls = NullBuffer::new(BooleanBuffer::new(buffer.slice(data_len), 0, len));
    FixedSizeBinaryArray::try_new(
        width as i32,
        buffer.slice_with_length(0, data_len),
        Some(nulls),
    )
    .map_err(diagnostic)
}

fn native_decimal(values: &FixedSizeBinaryArray, rows: usize) -> Result<VectorValue> {
    let mut output = ChunkedVecSized::with_capacity(rows);
    for cell in values {
        output.push(cell.map(aggregate_decimal).transpose()?);
    }
    Ok(VectorValue::Decimal(output))
}

/// The native image of one working DECIMAL aggregate result. The write-back
/// below and the response encoder (`tiforth_wire`) share it.
pub(crate) fn aggregate_decimal(cell: &[u8]) -> Result<Decimal> {
    let value =
        DecimalIntermediate::decode(cell, DecimalIntermediateLayout::Words).map_err(diagnostic)?;
    let (negative, integer, fraction, result, words) = value
        .words()
        .ok_or_else(|| diagnostic("invalid aggregate DECIMAL words"))?;
    Decimal::from_tiforth_words(negative, integer, fraction, result, words)
        .ok_or_else(|| diagnostic("aggregate DECIMAL exceeds the native working image"))
}

/// A DOUBLE aggregate result as TiKV's `Real`, which has no NaN. The
/// write-back below and the response encoder (`tiforth_wire`) share it.
pub(crate) fn aggregate_real(value: f64) -> Result<Real> {
    Real::new(value).map_err(diagnostic)
}

fn input_page(
    input: &Input,
    columns: &LazyBatchColumnVec,
    logical_rows: &[usize],
    native: &[FieldType],
) -> Result<Page> {
    let len = logical_rows.len();
    let arrays = input
        .schema
        .fields()
        .iter()
        .enumerate()
        .map(|(i, field)| {
            let array: Arc<dyn Array> = match (&columns[i], field.data_type()) {
                (LazyBatchColumn::Decoded(VectorValue::Real(values)), DataType::Float64) => {
                    Arc::new(arrow_real(
                        input,
                        len,
                        logical_rows.iter().map(|&row| {
                            Ok(values.get_option_ref(row).map(|value| value.into_inner()))
                        }),
                    )?)
                }
                (LazyBatchColumn::Decoded(VectorValue::Int(values)), DataType::Int64) => {
                    Arc::new(product::input_keys(
                        &input.memory,
                        len,
                        field.is_nullable(),
                        logical_rows
                            .iter()
                            .map(|&row| Ok(values.get_option_ref(row).copied())),
                    )?)
                }
                (LazyBatchColumn::Raw(raw), DataType::Float64) => Arc::new(arrow_real(
                    input,
                    len,
                    logical_rows.iter().map(|&row| {
                        Ok(decode_real_datum(&raw[row], &native[i])?.map(Real::into_inner))
                    }),
                )?),
                (LazyBatchColumn::Raw(raw), DataType::Int64) => Arc::new(product::input_keys(
                    &input.memory,
                    len,
                    field.is_nullable(),
                    logical_rows
                        .iter()
                        .map(|&row| Ok(decode_int_datum(&raw[row])?)),
                )?),
                (
                    LazyBatchColumn::Decoded(VectorValue::Decimal(values)),
                    DataType::FixedSizeBinary(_),
                ) => Arc::new(arrow_decimal(
                    input,
                    len,
                    logical_rows
                        .iter()
                        .map(|&row| Ok(values.get_option_ref(row).cloned())),
                )?),
                (LazyBatchColumn::Raw(raw), DataType::FixedSizeBinary(_)) => {
                    Arc::new(arrow_decimal(
                        input,
                        len,
                        logical_rows
                            .iter()
                            .map(|&row| Ok(decode_decimal_datum(&raw[row])?)),
                    )?)
                }
                _ => {
                    return Err(diagnostic(
                        "projected aggregate input differs from the bound Arrow type",
                    ));
                }
            };
            Ok(array)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Arc::new(
        RecordBatch::try_new(input.schema.clone(), arrays).map_err(diagnostic)?,
    ))
}

/// Convert the final Arrow page to TiKV columns for a native consumer.
pub(crate) fn output_columns(page: &RecordBatch) -> Result<LazyBatchColumnVec> {
    let mut columns = Vec::with_capacity(page.num_columns());
    for array in page.columns() {
        let values = match array.data_type() {
            DataType::Int64 => {
                let values = array
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| diagnostic("invalid HashAgg integer output"))?;
                let mut native = ChunkedVecSized::with_capacity(page.num_rows());
                product::append_nullable_keys(&mut native, values, 0, values.len());
                VectorValue::Int(native)
            }
            DataType::Float64 => {
                let values = array
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| diagnostic("invalid HashAgg real output"))?;
                let mut native = ChunkedVecSized::with_capacity(page.num_rows());
                for value in values.iter() {
                    native.push(value.map(aggregate_real).transpose()?);
                }
                VectorValue::Real(native)
            }
            DataType::FixedSizeBinary(width) if *width == DecimalIntermediate::WIDTH as i32 => {
                let values = array
                    .as_any()
                    .downcast_ref::<FixedSizeBinaryArray>()
                    .ok_or_else(|| diagnostic("invalid aggregate DECIMAL output"))?;
                native_decimal(values, page.num_rows())?
            }
            _ => return Err(diagnostic("unbound aggregate output type")),
        };
        columns.push(LazyBatchColumn::Decoded(values));
    }
    Ok(columns.into())
}

pub(crate) struct PreparedAggregateExec<Src: BatchExecutor> {
    work: Work,
    src: BatchProjectionExecutor<Src>,
    output: Vec<FieldType>,
    input: Arc<Input>,
    pull: Option<tiforth_pipeline::pull::BatchPull<HashAggError>>,
    /// The page of this batch when the aggregate is the DAG root; the
    /// runner encodes it (`take_arrow_output`).
    arrow: Option<ArrowOutput>,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

impl<Src: BatchExecutor> PreparedAggregateExec<Src> {
    async fn step(
        &mut self,
        scan_rows: usize,
        warnings: &mut EvalWarnings,
    ) -> Result<(LazyBatchColumnVec, BatchExecIsDrain)> {
        let pull = self
            .pull
            .as_mut()
            .expect("aggregate is polled before completion");
        match poll_next(pull, &self.input, scan_rows).await? {
            Step::Input(waiter) => {
                let result = match self.work {
                    Work::Scalar(calls) => {
                        self.src
                            .next_batch_with_input_rows(scan_rows, |rows| {
                                record_executor_work(
                                    ExecutorName::batch_simple_aggr,
                                    (rows as u64).saturating_mul(calls as u64),
                                );
                            })
                            .await
                    }
                    Work::Ordered => self.src.next_batch(scan_rows).await,
                };
                *warnings = result.warnings;
                let drained = result.is_drained?;
                if drained == BatchExecIsDrain::PagingDrain {
                    return Err(diagnostic("unexpected paged input for prepared aggregate"));
                }
                let page = if result.logical_rows.is_empty() {
                    None
                } else {
                    Some(input_page(
                        &self.input,
                        &result.physical_columns,
                        &result.logical_rows,
                        self.src.schema(),
                    )?)
                };
                self.input.place(page, drained == BatchExecIsDrain::Drain);
                waiter.resume();
                Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Remain))
            }
            Step::Output(Some(page)) => {
                let columns = match &mut self.arrow {
                    Some(arrow) => {
                        arrow.push(page);
                        LazyBatchColumnVec::empty()
                    }
                    None => output_columns(&page)?,
                };
                Ok((columns, BatchExecIsDrain::Remain))
            }
            Step::Output(None) => Ok((LazyBatchColumnVec::empty(), BatchExecIsDrain::Drain)),
        }
    }
}

#[async_trait]
impl<Src: BatchExecutor> BatchExecutor for PreparedAggregateExec<Src> {
    type StorageStats = Src::StorageStats;

    fn schema(&self) -> &[FieldType] {
        &self.output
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
        if let Some(arrow) = &mut self.arrow {
            arrow.clear();
        }
        let mut warnings = EvalWarnings::default();
        let (columns, status) = match self.step(scan_rows, &mut warnings).await {
            Ok((columns, drained)) => (columns, Ok(drained)),
            Err(error) => (LazyBatchColumnVec::empty(), Err(error)),
        };
        let rows = match &mut self.arrow {
            Some(arrow) if status.is_err() => {
                arrow.clear();
                0
            }
            Some(arrow) => arrow.rows(),
            None => columns.rows_len(),
        };
        if !matches!(status, Ok(BatchExecIsDrain::Remain)) {
            self.pull = None;
            self.input.place(None, true);
        }
        #[cfg(feature = "testexport")]
        if let Some(observer) = &self.observer {
            let mut trace = observer.lock().unwrap();
            let drained = matches!(status, Ok(BatchExecIsDrain::Drain));
            trace.pages.push((rows, drained));
            trace.finishes += usize::from(drained);
        }
        BatchExecuteResult {
            logical_rows: (0..rows).collect(),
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

    fn route_arrow_output(&mut self) -> bool {
        self.arrow = Some(ArrowOutput::new(WriteBack::Aggregate));
        true
    }

    fn take_arrow_output(&mut self) -> Option<ArrowOutput> {
        self.arrow.as_mut().and_then(ArrowOutput::take)
    }
}

#[cfg(test)]
#[path = "tiforth_prepared_hash_agg_decode_tests.rs"]
mod decode_tests;
