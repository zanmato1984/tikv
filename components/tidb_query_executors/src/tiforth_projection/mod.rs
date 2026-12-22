// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Transitional TiKV column codecs around the request's one compiled BP pipe.
mod binary;
mod bind;
mod column_values;
mod dual;
pub(crate) mod resolved;
use std::{num::NonZeroUsize, sync::Arc};

use arrow_array::{
    Array, BinaryArray, BooleanArray, Decimal128Array, Decimal256Array, Float64Array, RecordBatch,
};
use arrow_schema::{ArrowError, DataType, Schema};
use async_trait::async_trait;
pub(crate) use binary::BinaryLocate;
pub(crate) use bind::Plan;
use broken_pipeline::PipeOperator;
pub(crate) use column_values::{
    civil_cell, civil_column, civil_time, coefficient, decimal_digits, fitted_decimal, json_cell,
    working_decimal, working_decimal_cell,
};
pub(crate) use dual::bind_dual_locate;
use tidb_query_common::{Result, error::Error, storage::IntervalRange};
use tidb_query_datatype::codec::{
    batch::{LazyBatchColumn, LazyBatchColumnVec},
    data_type::{ChunkedVec, ChunkedVecSized, Real, VectorValue},
    mysql::Duration as NativeDuration,
};
use tiforth_memory::HostMemory;
use tiforth_operator::{
    TiForthTypes,
    batch_rows::{Page, materialize},
    projection::Projection as ProjectionOperator,
};
use tiforth_types::{DecimalIntermediateLayout, IntegerStorage, binary_json::JsonEncoding};
use tipb::FieldType;

use crate::{
    interface::*,
    tiforth_bigint::input_column,
    tiforth_stream::{
        Delivery, Fragment,
        locate::{LocateFragment, LocateTypes},
    },
    tiforth_wire::WriteBack,
};

enum BoundPipe {
    Projection(ProjectionOperator<TiForthTypes>),
    Locate(ProjectionOperator<LocateTypes>),
    Dual(dual::DualProjection),
}

impl BoundPipe {
    fn name(&self) -> &str {
        match self {
            Self::Projection(op) => op.name(),
            Self::Locate(op) => op.name(),
            Self::Dual(op) => op.name(),
        }
    }

    /// A program that enters TiForth's ordered lane (invocation services
    /// with a host statement or a suspendable call) runs on one task.
    fn tasks(&self, tasks: NonZeroUsize) -> NonZeroUsize {
        let ordered = match self {
            Self::Projection(op) => op.requires_ordered_lane(),
            Self::Locate(op) => op.requires_ordered_lane(),
            Self::Dual(_) => false,
        };
        if ordered { NonZeroUsize::MIN } else { tasks }
    }

    fn open(self, tasks: NonZeroUsize) -> std::result::Result<ProjectionFragment, ArrowError> {
        let tasks = self.tasks(tasks);
        Ok(match self {
            Self::Projection(op) => {
                ProjectionFragment::General(Fragment::new(Arc::new(op), tasks)?)
            }
            Self::Locate(op) => ProjectionFragment::Locate(LocateFragment::new(op, tasks)?),
            Self::Dual(op) => ProjectionFragment::General(Fragment::new(Arc::new(op), tasks)?),
        })
    }
}

enum ProjectionFragment {
    General(Fragment),
    Locate(LocateFragment),
}

impl ProjectionFragment {
    fn push(
        &mut self,
        page: Option<Page>,
        last: bool,
    ) -> std::result::Result<Delivery, ArrowError> {
        match self {
            Self::General(fragment) => fragment.push(page, last),
            Self::Locate(fragment) => fragment.push(page, last),
        }
    }
}

pub(crate) fn diagnostic(error: impl std::fmt::Display) -> Error {
    other_err!("TiForth projection: {}", error)
}

impl Plan {
    pub(crate) fn build<Src: BatchExecutor>(
        self,
        src: Src,
        _id: &str,
        tasks: NonZeroUsize,
    ) -> Result<ProjectionExec<Src>> {
        debug_assert_eq!(self.pipe.name(), "projection");
        #[cfg(feature = "testexport")]
        let observer = crate::tiforth_projection_test::lookup(_id);
        #[cfg(feature = "testexport")]
        if let Some(watch) = &observer {
            watch.lock().unwrap().opens.push(self.pipe.name().into());
        }
        let pipe = self.pipe;
        #[cfg(feature = "testexport")]
        let pipe = match pipe {
            BoundPipe::Dual(mut dual) => {
                dual.observe(observer.clone());
                BoundPipe::Dual(dual)
            }
            other => other,
        };
        Ok(ProjectionExec {
            src,
            input: self.input,
            slots: self.slots,
            typed: self.typed,
            binary: self.binary,
            dual_binary: self.dual_binary,
            result: self.result,
            memory: self.memory,
            fragment: pipe.open(tasks).map_err(diagnostic)?,
            direct: Default::default(),
            arrow: None,
            #[cfg(feature = "testexport")]
            observer,
        })
    }
}

pub(crate) struct ProjectionExec<Src> {
    src: Src,
    input: Arc<Schema>,
    slots: Vec<usize>,
    typed: Option<resolved::TypedInputs>,
    binary: Option<Box<binary::BinaryInput>>,
    dual_binary: Option<Box<[binary::BinaryInput; 2]>>,
    result: Vec<FieldType>,
    memory: HostMemory,
    fragment: ProjectionFragment,
    /// The scan columns this projection reads as Arrow (`tiforth_scan`).
    direct: crate::tiforth_direct::DirectColumns,
    /// The pages of this batch when the projection is the DAG root; the
    /// runner encodes them (`take_arrow_output`).
    arrow: Option<ArrowOutput>,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

impl<Src> ProjectionExec<Src> {
    /// What each input slot needs from the scan (see `tiforth_direct`): its
    /// column decoded into the Arrow field this projection binds.
    pub(crate) fn direct_needs(&self) -> Vec<crate::tiforth_direct::Need> {
        let field = |i: usize| Some(self.input.fields()[i].clone());
        if let Some(typed) = &self.typed {
            typed.direct_needs(&self.input)
        } else if self.binary.is_some() {
            vec![(self.slots[0], field(0))]
        } else if self.dual_binary.is_some() {
            vec![
                (self.slots[0], field(0)),
                (self.slots[1], field(1)),
                (self.slots[2], field(2)),
            ]
        } else {
            self.slots
                .iter()
                .enumerate()
                .map(|(i, &slot)| (slot, field(i)))
                .collect()
        }
    }

    pub(crate) fn read_direct(mut self, direct: crate::tiforth_direct::DirectColumns) -> Self {
        self.direct = direct;
        self
    }
}

fn integer_column(len: usize, values: impl Iterator<Item = Option<i64>>) -> LazyBatchColumn {
    let mut output = ChunkedVecSized::with_capacity(len);
    for value in values {
        output.push(value);
    }
    VectorValue::Int(output).into()
}

/// A Float32 or Float64 result as TiKV's `Real`, which has no NaN. The
/// write-back below and the response encoder (`tiforth_wire`) share it.
pub(crate) fn real(value: f64) -> Result<Real> {
    Real::new(value).map_err(diagnostic)
}

/// The fractional precision of a TIME result: its TiKV declaration's.
pub(crate) fn duration_fsp(native: &FieldType) -> Result<u8> {
    let tiforth_types::SqlKind::Duration { fsp } = resolved::field_type(native)?.kind else {
        return Err(diagnostic("unexpected duration type"));
    };
    Ok(fsp)
}

/// A TIME result in nanoseconds, rounded to `fsp` and range checked.
pub(crate) fn duration(nanos: i64, fsp: u8) -> Result<NativeDuration> {
    Ok(NativeDuration::from_nanos(nanos, fsp as i8)?)
}

pub(crate) fn output_columns(
    page: &RecordBatch,
    result: &[FieldType],
) -> Result<LazyBatchColumnVec> {
    if page.num_columns() != result.len() {
        return Err(diagnostic("unexpected projection result count"));
    }
    page.columns()
        .iter()
        .zip(page.schema_ref().fields())
        .zip(result)
        .map(|((column, field), native)| {
            let output = match column.data_type() {
                // An integer result arrives at its declared width. TiKV's
                // column holds the 64-bit word: sign-extended from a signed
                // storage, zero-extended (UInt64: the same bits) otherwise.
                DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64 => {
                    let storage = IntegerStorage::of_array(column.as_ref())
                        .map_err(|e| diagnostic(format!("{e:?}")))?;
                    tiforth_types::with_integer_storage!(storage, T => {
                        let array = tiforth_types::integer_array::<T>(column.as_ref())
                            .map_err(|e| diagnostic(format!("{e:?}")))?;
                        integer_column(array.len(), array.iter().map(|value| value.map(T::word)))
                    })
                }
                // TiKV's native result encoder expects Boolean results in BIGINT slots.
                DataType::Boolean => {
                    let array = column.as_any().downcast_ref::<BooleanArray>().unwrap();
                    integer_column(array.len(), array.iter().map(|value| value.map(i64::from)))
                }
                DataType::Float32 | DataType::Float64 => {
                    let mut native = ChunkedVecSized::with_capacity(column.len());
                    if let Some(array) = column.as_any().downcast_ref::<Float64Array>() {
                        for value in array.iter() {
                            native.push(value.map(real).transpose()?);
                        }
                    } else {
                        let array = column
                            .as_any()
                            .downcast_ref::<arrow_array::Float32Array>()
                            .unwrap();
                        for value in array.iter() {
                            native.push(value.map(|x| real(f64::from(x))).transpose()?);
                        }
                    }
                    VectorValue::Real(native).into()
                }
                DataType::Duration(arrow_schema::TimeUnit::Nanosecond) => {
                    let fsp = duration_fsp(native)?;
                    let array = column
                        .as_any()
                        .downcast_ref::<arrow_array::DurationNanosecondArray>()
                        .unwrap();
                    let mut native = ChunkedVecSized::with_capacity(array.len());
                    for value in array.iter() {
                        native.push(value.map(|v| duration(v, fsp)).transpose()?);
                    }
                    VectorValue::Duration(native).into()
                }
                DataType::FixedSizeBinary(_) => {
                    if !DecimalIntermediateLayout::from_arrow_field(field)
                        .map_err(diagnostic)?
                        .is_some_and(|(layout, _)| layout == DecimalIntermediateLayout::Words)
                    {
                        return Err(diagnostic("unexpected working DECIMAL output"));
                    }
                    let array = column
                        .as_any()
                        .downcast_ref::<arrow_array::FixedSizeBinaryArray>()
                        .ok_or_else(|| diagnostic("unexpected working DECIMAL array"))?;
                    return column_values::write_decimal_intermediate(array);
                }
                DataType::Decimal128(..) => {
                    let array = column.as_any().downcast_ref::<Decimal128Array>().unwrap();
                    return column_values::write_decimal(array);
                }
                DataType::Decimal256(..) => {
                    let array = column.as_any().downcast_ref::<Decimal256Array>().unwrap();
                    return column_values::write_decimal(array);
                }
                DataType::Struct(_) => {
                    let dates = column
                        .as_any()
                        .downcast_ref::<arrow_array::StructArray>()
                        .unwrap();
                    return column_values::write_civil(dates, resolved::field_type(native)?.kind);
                }
                DataType::Binary => {
                    let array = column.as_any().downcast_ref::<BinaryArray>().unwrap();
                    if JsonEncoding::from_arrow_field(field)
                        .map_err(diagnostic)?
                        .is_some()
                    {
                        return column_values::write_json(array);
                    }
                    let mut bytes =
                        tidb_query_datatype::codec::data_type::ChunkedVecBytes::with_capacity(
                            array.len(),
                        );
                    for value in array {
                        bytes.push(value.map(<[u8]>::to_vec));
                    }
                    VectorValue::Bytes(bytes).into()
                }
                _ => return Err(diagnostic("unexpected projection result type")),
            };
            Ok(output)
        })
        .collect::<Result<Vec<_>>>()
        .map(Into::into)
}

impl<Src: BatchExecutor> ProjectionExec<Src> {
    fn project(
        &mut self,
        columns: &mut LazyBatchColumnVec,
        rows: &[usize],
        drained: BatchExecIsDrain,
        direct: Option<&crate::tiforth_direct::DirectPage>,
    ) -> Result<LazyBatchColumnVec> {
        // PagingDrain ends this fragment, but the runner needs the
        // original drain kind to return the scanned range for resumption.
        let last = drained.stop();
        let input: Option<Page> = if rows.is_empty() {
            None
        } else {
            // A scan-decoded column (`tiforth_scan`) instead of a native one.
            let scan = |slot: usize, field: &arrow_schema::Field| {
                direct
                    .filter(|page| page.has(slot))
                    .map(|page| page.read(slot, rows, field.data_type(), &self.memory))
            };
            let arrays = if let Some(typed) = &mut self.typed {
                typed.arrays(columns, rows, &self.input, &self.memory, direct)?
            } else if let Some(binary) = &mut self.binary {
                let slot = self.slots[0];
                vec![match scan(slot, self.input.field(0)) {
                    Some(array) => array?,
                    None => binary.read(&mut columns[slot], rows, &self.memory)?,
                }]
            } else if let Some(bytes) = &mut self.dual_binary {
                let [first, second, start] = [self.slots[0], self.slots[1], self.slots[2]];
                vec![
                    match scan(first, self.input.field(0)) {
                        Some(array) => array?,
                        None => bytes[0].read(&mut columns[first], rows, &self.memory)?,
                    },
                    match scan(second, self.input.field(1)) {
                        Some(array) => array?,
                        None => bytes[1].read(&mut columns[second], rows, &self.memory)?,
                    },
                    input_column(
                        &columns[start],
                        direct,
                        start,
                        rows,
                        self.input.field(2),
                        &self.memory,
                        "TiForth LOCATE start",
                    )?,
                ]
            } else {
                self.input
                    .fields()
                    .iter()
                    .zip(&self.slots)
                    .map(|(f, &slot)| {
                        input_column(
                            &columns[slot],
                            direct,
                            slot,
                            rows,
                            f,
                            &self.memory,
                            "TiForth projection",
                        )
                    })
                    .collect::<Result<Vec<_>>>()?
            };
            // Admit stored NULLs on this input page. Projection checks
            // the declared nullability of the outputs it returns.
            let schema = crate::tiforth_bigint::observed_schema(&self.input, &arrays);
            #[cfg(feature = "testexport")]
            if let Some(observer) = &self.observer {
                let mut stats = observer.lock().unwrap();
                if stats.projection_input.is_none() {
                    let bytes = arrays.iter().map(|a| a.get_buffer_memory_size()).sum();
                    stats.projection_input = Some((schema.clone(), rows.len(), bytes));
                }
            }
            Some(Arc::new(
                RecordBatch::try_new_with_options(
                    schema,
                    arrays,
                    &arrow_array::RecordBatchOptions::new().with_row_count(Some(rows.len())),
                )
                .map_err(diagnostic)?,
            ))
        };
        let pushed = self.fragment.push(input, last);
        if let Some(error) = self.typed.as_ref().and_then(|typed| typed.take_error()) {
            return Err(error);
        }
        let mut output = pushed
            .map_err(crate::tiforth_resolved::projection_failure)
            .map_err(diagnostic)?;
        if output.pages.len() > 1 {
            return Err(diagnostic("multiple BP outputs for one projection input"));
        }
        let page = output
            .pages
            .pop()
            .map(|page| materialize(&page, &self.memory))
            .transpose()
            .map_err(diagnostic)?;
        if page.as_ref().map_or(0, |p| p.num_rows()) != rows.len() {
            return Err(diagnostic("BP projection output row count changed"));
        }
        #[cfg(feature = "testexport")]
        if let Some(observer) = &self.observer {
            let mut stats = observer.lock().unwrap();
            if let Some(page) = &page {
                stats.pages.push((page.num_rows(), last));
                if stats.arrow_types.is_empty() {
                    stats.arrow_types = page
                        .columns()
                        .iter()
                        .map(|col| col.data_type().clone())
                        .collect();
                    stats.arrow_nullable = page
                        .schema()
                        .fields()
                        .iter()
                        .map(|f| f.is_nullable())
                        .collect();
                    stats.shared_columns = (0..page.num_columns())
                        .flat_map(|i| {
                            (i + 1..page.num_columns()).filter_map(move |j| {
                                Arc::ptr_eq(page.column(i), page.column(j)).then_some((i, j))
                            })
                        })
                        .collect();
                }
            }
            stats.finishes += usize::from(output.finished);
        }
        match (page, &mut self.arrow) {
            (Some(page), Some(arrow)) => {
                arrow.push(page);
                Ok(LazyBatchColumnVec::empty())
            }
            (Some(page), None) => output_columns(&page, &self.result),
            (None, _) => Ok(LazyBatchColumnVec::empty()),
        }
    }

    /// Project a scan page split into several Arrow pages (`tiforth_scan`)
    /// one Arrow page at a time, in row order: no input page exceeds Arrow's
    /// offsets. The output columns of the parts are appended.
    fn project_parts(
        &mut self,
        columns: &mut LazyBatchColumnVec,
        rows: &[usize],
        drained: BatchExecIsDrain,
        direct: Option<&crate::tiforth_direct::DirectPage>,
    ) -> Result<LazyBatchColumnVec> {
        let ranges = direct
            .map(crate::tiforth_direct::DirectPage::ranges)
            .unwrap_or_default();
        if ranges.len() <= 1 || !rows.is_sorted() {
            return self.project(columns, rows, drained, direct);
        }
        let mut output = LazyBatchColumnVec::empty();
        let parts = ranges.len();
        for (index, (start, len)) in ranges.into_iter().enumerate() {
            let last = index + 1 == parts;
            let selected: Vec<usize> = rows
                .iter()
                .copied()
                .filter(|row| (start..start + len).contains(row))
                .collect();
            if selected.is_empty() && !last {
                continue;
            }
            let status = if last {
                drained
            } else {
                BatchExecIsDrain::Remain
            };
            let mut part = self.project(columns, &selected, status, direct)?;
            if output.columns_len() == 0 {
                output = part;
            } else if part.rows_len() > 0 {
                for (into, from) in output.as_mut_slice().iter_mut().zip(part.as_mut_slice()) {
                    into.mut_decoded().append(from.mut_decoded());
                }
            }
        }
        Ok(output)
    }

    async fn project_next(&mut self, demand: usize) -> BatchExecuteResult {
        let mut child = self.src.next_batch(demand).await;
        let page = self.direct.take(child.physical_columns.rows_len());
        let handed = self.arrow.as_ref().map_or(0, ArrowOutput::rows);
        let result = child.is_drained.and_then(|drained| {
            let page = page?;
            self.project_parts(
                &mut child.physical_columns,
                &child.logical_rows,
                drained,
                page.as_ref(),
            )
            .map(|cols| (cols, drained))
        });
        let (columns, status) = match result {
            Ok((columns, drained)) => (columns, Ok(drained)),
            Err(e) => (LazyBatchColumnVec::empty(), Err(e)),
        };
        if let Some(typed) = &self.typed {
            typed.take_warnings_at(&child.logical_rows, &mut child.warnings);
        }
        // A root's rows are the page it handed over in this call.
        let rows = match &self.arrow {
            Some(arrow) => arrow.rows() - handed,
            None => columns.rows_len(),
        };
        BatchExecuteResult {
            logical_rows: (0..rows).collect(),
            physical_columns: columns,
            is_drained: status,
            warnings: child.warnings,
        }
    }
}

#[async_trait]
impl<Src: BatchExecutor> BatchExecutor for ProjectionExec<Src> {
    type StorageStats = Src::StorageStats;

    fn schema(&self) -> &[FieldType] {
        &self.result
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
        // The parent's bounded request is safe as long as this projection
        // cannot overtake a condition from the next input row.
        let requested = scan_rows.min(crate::runner::BATCH_MAX_SIZE);
        let demand = self
            .typed
            .as_ref()
            .map_or(requested, |plan| plan.child_demand(requested));
        #[cfg(feature = "testexport")]
        if let Some(watch) = &self.observer {
            watch.lock().unwrap().child_demands.push(demand);
        }
        let mut result = self.project_next(demand).await;
        // A paged runner may end its page after this call and resume after
        // the scanned range. Project every row the Selection still holds
        // from that range first, one row at a time as it hands them out.
        while self
            .typed
            .as_ref()
            .is_some_and(resolved::TypedInputs::selection_holds_rows)
            && result.is_drained.as_ref().is_ok_and(|d| !d.stop())
        {
            let mut next = self.project_next(demand).await;
            result.warnings.merge(&mut next.warnings);
            result.is_drained = next.is_drained;
            if let (Err(error), Some(arrow)) = (&mut result.is_drained, &mut self.arrow) {
                // The write-back would have failed on an earlier page before
                // this one was projected.
                let failure = std::mem::replace(error, other_err!("superseded"));
                *error = arrow.precede(failure, &self.result);
                arrow.clear();
            }
            if result.is_drained.is_err() {
                result.physical_columns = LazyBatchColumnVec::empty();
            } else if result.physical_columns.columns_len() == 0 {
                result.physical_columns = next.physical_columns;
            } else if next.physical_columns.rows_len() > 0 {
                for (into, from) in result
                    .physical_columns
                    .as_mut_slice()
                    .iter_mut()
                    .zip(next.physical_columns.as_mut_slice())
                {
                    into.mut_decoded().append(from.mut_decoded());
                }
            }
            let rows = match &self.arrow {
                Some(arrow) => arrow.rows(),
                None => result.physical_columns.rows_len(),
            };
            result.logical_rows = (0..rows).collect();
        }
        result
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
        self.arrow = Some(ArrowOutput::new(WriteBack::Projection));
        true
    }

    fn take_arrow_output(&mut self) -> Option<ArrowOutput> {
        self.arrow.as_mut().and_then(ArrowOutput::take)
    }
}

#[cfg(test)]
pub(crate) use binary::locate_projection;

#[cfg(test)]
mod output_tests {
    use arrow_array::new_null_array;
    use tidb_query_datatype::FieldTypeTp;
    use tiforth_host_binding::Decline;
    use tiforth_types::{LogicalField, PhysicalLayout, SqlType};

    use super::*;
    use crate::{tiforth_field::wire, tiforth_resolved::host_binding};

    fn writes(field: &FieldType, sql_type: SqlType, layout: PhysicalLayout, expected: bool) {
        let declared = host_binding().check_output(&wire(field), layout);
        if expected {
            declared.unwrap();
        } else {
            assert_eq!(declared, Err(Decline::Output(field.get_tp())));
        }
        let arrow = layout
            .arrow_field(LogicalField {
                id: 0,
                name: "result",
                sql_type,
                nullable: true,
            })
            .unwrap();
        let column = new_null_array(arrow.data_type(), 1);
        let page = RecordBatch::try_new(Arc::new(Schema::new(vec![arrow])), vec![column]).unwrap();
        assert_eq!(
            output_columns(&page, std::slice::from_ref(field)).is_ok(),
            expected,
            "{field:?} {sql_type:?} {layout:?}"
        );
    }

    #[test]
    fn projection_output_codes_match_writers() {
        use FieldTypeTp::*;
        // Every code that can enter a fragment, including read-only inputs.
        // Use the actual Arrow declaration and the native column writer.
        for tp in (0..=255).filter_map(FieldTypeTp::from_i32) {
            let mut field = FieldType::from(tp);
            field.set_collate(63);
            field.set_charset("binary".into());
            let writable = match tp {
                Tiny | Short | Int24 | Long | LongLong | Double | NewDecimal | Json | Date
                | VarChar | VarString | String | TinyBlob | MediumBlob | Blob | LongBlob
                | Float | DateTime | Timestamp | Duration => true,
                TiDbVectorFloat32 => false,
                Unspecified | Null | Year | NewDate | Bit | Enum | Set | Geometry => {
                    assert_eq!(
                        host_binding().check_output(&wire(&field), PhysicalLayout::Default),
                        Err(Decline::Carrier(tp as i32))
                    );
                    continue;
                }
            };
            field.set_flen(if tp == TiDbVectorFloat32 { -1 } else { 20 });
            field.set_decimal(if matches!(tp, Float | Double) { -1 } else { 0 });
            let ty = resolved::field_type(&field).unwrap();
            writes(&field, ty, PhysicalLayout::Default, writable);
            if tp == LongLong {
                // Predicates use a TiKV BIGINT field with a Boolean Arrow array.
                let boolean = SqlType::new(tiforth_types::SqlKind::Boolean).unwrap();
                writes(&field, boolean, PhysicalLayout::Default, true);
            }
            if matches!(tp, Tiny | Short | Int24 | Long | LongLong) {
                field.set_flag(tidb_query_datatype::FieldTypeFlag::UNSIGNED.bits());
                writes(
                    &field,
                    resolved::field_type(&field).unwrap(),
                    PhysicalLayout::Default,
                    true,
                );
            }
            if tp == NewDecimal {
                writes(
                    &field,
                    ty,
                    host_binding().column_layout(&wire(&field)),
                    true,
                );
                field.set_flen(65);
                writes(
                    &field,
                    resolved::field_type(&field).unwrap(),
                    PhysicalLayout::Default,
                    true,
                );
            }
        }
    }
}
