// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Typed BIGINT slot validation and native-to-Arrow input for the streaming
//! pipes.
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Int64Array, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use codec::prelude::NumberDecoder;
use tidb_query_common::Result;
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeFlag, FieldTypeTp,
    codec::{
        batch::LazyBatchColumn,
        data_type::{ChunkRef, VectorValue},
        datum_codec::decode_int_datum,
    },
};
use tiforth_arrow_buffers::{BitmapLayout, ScalarLayout};
use tiforth_memory::{HostMemory, SiteId};
use tiforth_types::{SqlKind, SqlType};
use tipb::{Expr, ExprType, FieldType};

const INPUT_VALUES: SiteId = SiteId {
    version: 1,
    site: 0x4b02,
};
const INPUT_VALIDITY: SiteId = SiteId {
    version: 1,
    site: 0x4b03,
};

pub(crate) fn integer_type(field: &FieldType) -> Option<(SqlType, bool)> {
    let ty = field.as_accessor();
    if ty.tp() != FieldTypeTp::LongLong || field.get_array() {
        return None;
    }
    let display_width = match ty.flen() {
        -1 => None,
        n => Some(u32::try_from(n).ok()?),
    };
    let kind = if ty.is_unsigned() {
        SqlKind::Unsigned {
            original_bits: 64,
            display_width,
        }
    } else {
        SqlKind::Signed {
            original_bits: 64,
            display_width,
        }
    };
    let sql = SqlType::new(kind).ok()?;
    Some((sql, !ty.flag().contains(FieldTypeFlag::NOT_NULL)))
}

pub(crate) fn column_slot(expr: &Expr, input: &[FieldType]) -> Option<usize> {
    if expr.get_tp() != ExprType::ColumnRef
        || !expr.get_children().is_empty()
        || expr.get_val().len() != 8
    {
        return None;
    }
    let slot = usize::try_from(expr.get_val().read_i64().ok()?).ok()?;
    (integer_type(input.get(slot)?)? == integer_type(expr.get_field_type())?).then_some(slot)
}

/// The Arrow schema of an input page built from `arrays`, relaxing only the
/// NOT NULL fields that hold a stored NULL.
pub(crate) fn observed_schema(declared: &Arc<Schema>, arrays: &[ArrayRef]) -> Arc<Schema> {
    let relax = |field: &Field, array: &ArrayRef| !field.is_nullable() && array.null_count() != 0;
    if !declared.fields().iter().zip(arrays).any(|(f, a)| relax(f.as_ref(), a)) {
        return declared.clone();
    }
    let fields: Vec<_> = declared
        .fields()
        .iter()
        .zip(arrays)
        .map(|(field, array)| {
            if relax(field.as_ref(), array) {
                Arc::new(field.as_ref().clone().with_nullable(true))
            } else {
                field.clone()
            }
        })
        .collect();
    Arc::new(Schema::new_with_metadata(fields, declared.metadata().clone()))
}

pub(crate) fn input_column(
    column: &LazyBatchColumn,
    rows: &[usize],
    field: &Field,
    memory: &HostMemory,
    label: &str,
) -> Result<ArrayRef> {
    let mut values = ScalarLayout::<i64>::try_new(rows.len(), 0)
        .and_then(|layout| layout.try_allocate(memory, INPUT_VALUES))
        .map_err(|e| other_err!("{}: {}", label, e))?;
    let mut validity = field
        .is_nullable()
        .then(|| {
            BitmapLayout::try_new(rows.len(), 0)
                .and_then(|layout| layout.try_allocate(memory, INPUT_VALIDITY))
        })
        .transpose()
        .map_err(|e| other_err!("{}: {}", label, e))?;
    for ((i, &row), dest) in rows
        .iter()
        .enumerate()
        .zip(values.as_mut_bytes().chunks_exact_mut(8))
    {
        let value = match column {
            LazyBatchColumn::Raw(raw) => decode_int_datum(&raw[row])?,
            LazyBatchColumn::Decoded(VectorValue::Int(values)) => {
                values.get_option_ref(row).copied()
            }
            _ => return Err(other_err!("{}: unexpected BIGINT input encoding", label)),
        };
        if let Some(value) = value {
            dest.copy_from_slice(&value.to_ne_bytes());
            if let Some(bitmap) = &mut validity {
                bitmap.as_mut_bytes()[i / 8] |= 1 << (i % 8);
            }
        } else if validity.is_none() {
            // A stored NULL under a NOT NULL declaration keeps its validity
            // bit. The caller relaxes the field (observed_schema) and the host
            // applies the declaration to the rows it receives
            // (docs/requirements.md#declared-not-null-at-host-receipt).
            let mut bitmap = BitmapLayout::try_new(rows.len(), 0)
                .and_then(|layout| layout.try_allocate(memory, INPUT_VALIDITY))
                .map_err(|e| other_err!("{}: {}", label, e))?;
            for earlier in 0..i {
                bitmap.as_mut_bytes()[earlier / 8] |= 1 << (earlier % 8);
            }
            validity = Some(bitmap);
        }
    }
    let validity = validity.map(|v| arrow_buffer::NullBuffer::new(v.freeze()));
    let values = values.freeze();
    match field.data_type() {
        DataType::Int64 => Ok(Arc::new(Int64Array::new(values, validity))),
        // TiKV stores both signs as the original 64 payload bits. The Arrow
        // UInt64Array keeps that admitted backing and its original owner.
        DataType::UInt64 => Ok(Arc::new(UInt64Array::new(
            values.into_inner().into(),
            validity,
        ))),
        _ => Err(other_err!("{}: unexpected integer input field", label)),
    }
}

pub(crate) fn check_integer_call(
    expr: &Expr,
    id: &str,
) -> Result<Option<tiforth_expression::ResultType>> {
    use crate::tiforth_resolved::{attempt, bind, binding_error, result_options};
    use tiforth_functions::ResultType;
    let Some((sql_type, nullable)) = crate::tiforth_bigint::integer_type(expr.get_field_type())
    else {
        return Ok(None);
    };
    if expr.get_tp() != ExprType::ScalarFunc {
        return Ok(Some(ResultType { sql_type, nullable }));
    }
    let mut args = Vec::with_capacity(expr.get_children().len());
    for child in expr.get_children() {
        let Some(operand) = check_integer_call(child, id)? else {
            return Ok(None);
        };
        args.push(operand);
    }
    attempt(id);
    let options = result_options(expr.get_sig(), sql_type);
    let fun = bind(&format!("{:?}", expr.get_sig()), &args, options)
        .map_err(|error| binding_error(id, error))?;
    Ok(Some(fun.result_type()))
}
