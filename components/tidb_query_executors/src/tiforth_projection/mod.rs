// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Bind a Projection pipe and encode its output at a native consumer.
mod binary;
mod column_values;
pub(crate) mod numbered;
pub(crate) mod resolved;
#[cfg(test)]
use std::sync::Arc;

use arrow_array::{
    Array, BinaryArray, BooleanArray, Decimal128Array, Decimal256Array, Float64Array, RecordBatch,
};
use arrow_schema::DataType;
#[cfg(test)]
use arrow_schema::Schema;
pub(crate) use column_values::{
    civil_cell, civil_column, civil_time, coefficient, decimal_digits, fitted_decimal, json_cell,
    read_binary, stored_float, working_decimal, working_decimal_cell,
};
use tidb_query_common::{Result, error::Error};
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeTp,
    codec::{
        batch::{LazyBatchColumn, LazyBatchColumnVec},
        data_type::{ChunkedVec, ChunkedVecBytes, ChunkedVecSized, Real, VectorValue},
        mysql::Duration as NativeDuration,
    },
};
use tiforth_types::{DecimalIntermediateLayout, IntegerStorage, binary_json::JsonEncoding};
use tipb::FieldType;

#[cfg(all(test, feature = "testexport"))]
use crate::interface::BatchExecutor;

pub(crate) fn diagnostic(error: impl std::fmt::Display) -> Error {
    other_err!("TiForth projection: {}", error)
}

/// A fragment of one Projection over the scan, for tests.
#[cfg(all(test, feature = "testexport"))]
pub(crate) struct Plan(crate::tiforth_stream::linear::Builder);

#[cfg(all(test, feature = "testexport"))]
impl Plan {
    pub(crate) fn bind_resolved(
        desc: &tipb::Projection,
        native: &[FieldType],
        quota: Arc<tikv_util::memory::MemoryQuota>,
        config: Arc<tidb_query_datatype::expr::EvalConfig>,
        id: &str,
    ) -> Result<Self> {
        let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
        Self::try_bind_resolved(desc, native, quota, config, &settings, id)?
            .ok_or_else(|| diagnostic("catalog declined the projection"))
    }

    pub(crate) fn try_bind_resolved(
        desc: &tipb::Projection,
        native: &[FieldType],
        quota: Arc<tikv_util::memory::MemoryQuota>,
        config: Arc<tidb_query_datatype::expr::EvalConfig>,
        settings: &tiforth_functions::statement::StatementSettings,
        id: &str,
    ) -> Result<Option<Self>> {
        let mut builder = crate::tiforth_stream::linear::Builder::new(
            native,
            config,
            crate::tiforth_memory::host_memory(quota),
            std::num::NonZeroUsize::MIN,
        );
        let statement = crate::tiforth_resolved::RequestStatement::new(settings.clone());
        let binding = builder.projection(0, id, desc, &statement)?;
        Ok(binding.into_option().map(|()| Self(builder)))
    }

    pub(crate) fn build<Src: BatchExecutor>(
        self,
        src: Src,
    ) -> Result<crate::tiforth_stream::linear::Stream<Src>> {
        let routes = crate::runner::routes::Routes::new(true, None);
        self.0.finish(src, None, &routes)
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

/// A computed double as a column of type `tp` stores it: a FLOAT column holds
/// its 32 bits.
pub(crate) fn stored_real(value: f64, tp: FieldTypeTp) -> f64 {
    if tp == FieldTypeTp::Float {
        f64::from(value as f32)
    } else {
        value
    }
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

/// Check the rows a host receives of `page` against `fields`, which declare
/// its columns: none may hold a NULL under NOT NULL.
pub(crate) fn check_received(
    fields: &[FieldType],
    page: &RecordBatch,
    rows: impl IntoIterator<Item = usize>,
) -> Result<()> {
    if page.num_columns() != fields.len() {
        return Err(diagnostic("unexpected result column count"));
    }
    let not_null = |slot: usize| !crate::tiforth_field::wire(&fields[slot]).declared_nullable();
    tiforth_types::check_not_null_at(not_null, page, rows).map_err(diagnostic)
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
                    let tp = native.as_accessor().tp();
                    let mut native = ChunkedVecSized::with_capacity(column.len());
                    if let Some(array) = column.as_any().downcast_ref::<Float64Array>() {
                        for value in array.iter() {
                            native.push(value.map(|x| real(stored_real(x, tp))).transpose()?);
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
                    if let Some(numbers) = numbered::result(native, field)? {
                        return numbered::write(array, numbers);
                    }
                    let mut bytes = ChunkedVecBytes::with_capacity(array.len());
                    for value in array {
                        bytes.push(value.map(<[u8]>::to_vec));
                    }
                    VectorValue::Bytes(bytes).into()
                }
                DataType::List(_) => {
                    let array = column
                        .as_any()
                        .downcast_ref::<arrow_array::ListArray>()
                        .unwrap();
                    return column_values::write_vector(array);
                }
                // TiKV evaluates the type NULL as a string.
                DataType::Null => {
                    let mut bytes = ChunkedVecBytes::with_capacity(column.len());
                    for _ in 0..column.len() {
                        bytes.push_null();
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

#[cfg(test)]
mod output_tests {
    use arrow_array::new_null_array;
    use tiforth_host_binding::Decline;
    use tiforth_types::{LogicalField, PhysicalLayout, SqlType};

    use super::*;
    use crate::{tiforth_field::wire, tiforth_resolved::host_binding};

    fn writes(field: &FieldType, sql_type: SqlType, layout: PhysicalLayout) {
        host_binding().check_output(&wire(field), layout).unwrap();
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
        output_columns(&page, std::slice::from_ref(field))
            .unwrap_or_else(|error| panic!("{field:?} {sql_type:?} {layout:?}: {error}"));
    }

    #[test]
    fn projection_output_codes_match_writers() {
        use FieldTypeTp::*;
        // Every code that a TiDB column or expression can have.
        // Use the actual Arrow declaration and the native column writer.
        for tp in (0..=255).filter_map(FieldTypeTp::from_i32) {
            let mut field = FieldType::from(tp);
            field.set_collate(63);
            field.set_charset("binary".into());
            if matches!(tp, Unspecified | NewDate | Geometry) {
                assert_eq!(
                    host_binding().check_output(&wire(&field), PhysicalLayout::Default),
                    Err(Decline::Carrier(tp as i32))
                );
                continue;
            }
            field.set_flen(if tp == TiDbVectorFloat32 { -1 } else { 20 });
            field.set_decimal(if matches!(tp, Float | Double) { -1 } else { 0 });
            field.set_elems(vec!["a".to_owned(), "b".to_owned()].into());
            let ty = resolved::field_type(&field).unwrap();
            writes(&field, ty, PhysicalLayout::Default);
            if tp == LongLong {
                // Predicates use a TiKV BIGINT field with a Boolean Arrow array.
                let boolean = SqlType::new(tiforth_types::SqlKind::Boolean).unwrap();
                writes(&field, boolean, PhysicalLayout::Default);
            }
            if matches!(tp, Tiny | Short | Int24 | Long | LongLong) {
                field.set_flag(tidb_query_datatype::FieldTypeFlag::UNSIGNED.bits());
                writes(
                    &field,
                    resolved::field_type(&field).unwrap(),
                    PhysicalLayout::Default,
                );
            }
            if tp == NewDecimal {
                writes(&field, ty, host_binding().column_layout(&wire(&field)));
                field.set_flen(65);
                writes(
                    &field,
                    resolved::field_type(&field).unwrap(),
                    PhysicalLayout::Default,
                );
            }
        }
    }
}
