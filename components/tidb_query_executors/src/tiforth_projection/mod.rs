// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Bind a Projection pipe and encode its output at a native consumer.
mod binary;
mod bind;
mod column_values;
mod dual;
pub(crate) mod resolved;
use std::{num::NonZeroUsize, sync::Arc};

use arrow_array::{
    Array, BinaryArray, BooleanArray, Decimal128Array, Decimal256Array, Float64Array, RecordBatch,
};
use arrow_schema::{DataType, Schema};
pub(crate) use binary::BinaryLocate;
pub(crate) use bind::Plan;
use broken_pipeline::SharedPipeOp;
pub(crate) use column_values::{
    civil_cell, civil_column, civil_time, coefficient, decimal_digits, fitted_decimal, json_cell,
    working_decimal, working_decimal_cell,
};
pub(crate) use dual::{DualLocate, check_dual_locate};
use tidb_query_common::{Result, error::Error};
use tidb_query_datatype::codec::{
    batch::{LazyBatchColumn, LazyBatchColumnVec},
    data_type::{ChunkedVec, ChunkedVecSized, Real, VectorValue},
    mysql::Duration as NativeDuration,
};
use tiforth_operator::{TiForthTypes, projection::Projection as ProjectionOperator};
use tiforth_types::{DecimalIntermediateLayout, IntegerStorage, binary_json::JsonEncoding};
use tipb::FieldType;

#[cfg(test)]
use crate::interface::BatchExecutor;

enum BoundPipe {
    Projection(ProjectionOperator<TiForthTypes>),
    Dual(dual::DualProjection),
}

impl BoundPipe {
    /// A program that enters TiForth's ordered lane (invocation services
    /// with a host statement or a suspendable call) runs on one task.
    fn tasks(&self, tasks: NonZeroUsize) -> NonZeroUsize {
        let ordered = match self {
            Self::Projection(op) => op.requires_ordered_lane(),
            Self::Dual(_) => false,
        };
        if ordered { NonZeroUsize::MIN } else { tasks }
    }

    /// The fields of the pages it emits for an input matching its
    /// declaration, as bound.
    fn output_fields(&self) -> Vec<arrow_schema::FieldRef> {
        match self {
            Self::Projection(op) => op.output_schema().fields().to_vec(),
            Self::Dual(op) => op.output_schema().fields().to_vec(),
        }
    }

    fn share(self) -> SharedPipeOp<TiForthTypes> {
        match self {
            Self::Projection(op) => Arc::new(op),
            Self::Dual(op) => Arc::new(op),
        }
    }
}

/// The route a Projection binder chose. Every refusal has run; nothing is
/// built until the runner knows the stream does not alias the columns.
pub(crate) enum Decision {
    Locate(BinaryLocate),
    Dual(DualLocate),
    Integer(bind::Checked),
    Resolved(resolved::CheckedResolved),
}

impl Decision {
    /// The specialized binders, in the runner's order: LOCATE over one
    /// literal, the LOCATE pair, then the integer plan.
    pub(crate) fn specialized(
        desc: &tipb::Projection,
        input: &[FieldType],
        statement: &tiforth_functions::statement::StatementSettings,
    ) -> Option<Self> {
        if let Some(locate) = BinaryLocate::inspect(desc, input, statement) {
            return Some(Self::Locate(locate));
        }
        if let Some(dual) = check_dual_locate(desc, input, statement) {
            return Some(Self::Dual(dual));
        }
        Plan::check(desc, input, statement).map(Self::Integer)
    }

    /// Build exactly the chosen route. A LOCATE plan takes the descriptor,
    /// as it did when its decision built it. `None`: an integer plan whose
    /// bound trees did not compile, which its decision rules out.
    pub(crate) fn build(
        self,
        desc: &mut tipb::Projection,
        input: &[FieldType],
        quota: &crate::tiforth_memory::OperatorMemory,
        id: &str,
    ) -> Result<Option<Plan>> {
        Ok(match self {
            Self::Locate(locate) => Some(locate.build(std::mem::take(desc), quota.clone())?),
            Self::Dual(dual) => Some(dual.build(quota.clone())),
            Self::Integer(checked) => checked.build(desc, input, quota.clone()),
            Self::Resolved(checked) => Some(checked.build(quota.clone(), id)?),
        })
    }
}

/// Whether an expression reads a slot that the preceding Projection of the
/// same fragment (`upstream`) bound as BOOLEAN.
pub(crate) fn reads_boolean_upstream(
    exprs: &[tipb::Expr],
    upstream: Option<&[arrow_schema::FieldRef]>,
) -> bool {
    fn reads(expr: &tipb::Expr, upstream: &[arrow_schema::FieldRef]) -> bool {
        if expr.get_tp() == tipb::ExprType::ColumnRef {
            return crate::tiforth_bigint::column_offset(expr)
                .and_then(|slot| upstream.get(slot))
                .is_some_and(|field| field.data_type() == &DataType::Boolean);
        }
        expr.get_children()
            .iter()
            .any(|child| reads(child, upstream))
    }
    upstream.is_some_and(|upstream| exprs.iter().any(|expr| reads(expr, upstream)))
}

pub(crate) fn diagnostic(error: impl std::fmt::Display) -> Error {
    other_err!("TiForth projection: {}", error)
}

impl Plan {
    /// The bound output fields: the actual type and nullability of each slot
    /// a later stage of the same fragment reads.
    pub(crate) fn output_fields(&self) -> Vec<arrow_schema::FieldRef> {
        self.pipe.output_fields()
    }

    pub(crate) fn into_pipe(
        self,
        _id: &str,
        tasks: &mut NonZeroUsize,
    ) -> (
        Arc<Schema>,
        Vec<usize>,
        Vec<FieldType>,
        SharedPipeOp<TiForthTypes>,
        Option<resolved::TypedInputs>,
    ) {
        let pipe = self.pipe;
        #[cfg(feature = "testexport")]
        let pipe = match pipe {
            BoundPipe::Dual(mut dual) => {
                dual.observe(crate::tiforth_projection_test::lookup(_id));
                BoundPipe::Dual(dual)
            }
            other => other,
        };
        *tasks = pipe.tasks(*tasks);
        (
            self.input,
            self.slots,
            self.result,
            pipe.share(),
            self.typed,
        )
    }

    #[cfg(test)]
    pub(crate) fn build<Src: BatchExecutor>(
        self,
        src: Src,
        id: &str,
        exprs: &[tipb::Expr],
        quota: Arc<tikv_util::memory::MemoryQuota>,
        config: Arc<tidb_query_datatype::expr::EvalConfig>,
    ) -> Result<crate::tiforth_stream::linear::Stream<Src>> {
        let mut builder = crate::tiforth_stream::linear::Builder::new(
            src.schema(),
            config,
            crate::tiforth_memory::host_memory(quota),
            NonZeroUsize::MIN,
        );
        builder.projection(0, id, self, exprs);
        builder.finish(src, None, &crate::runner::routes::Routes::new(true, None))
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
