// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Typed BIGINT slot validation and native-to-Arrow input for the streaming
//! pipes.
use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array, UInt64Array};
use arrow_schema::{DataType, Field};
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
        } else if !field.is_nullable() {
            return Err(other_err!("{}: NULL in a non-null BIGINT input", label));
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
