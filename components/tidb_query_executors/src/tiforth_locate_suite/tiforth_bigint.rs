// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Signed BIGINT slot validation and native-to-Arrow input for the streaming
//! pipes.
use std::sync::Arc;

use arrow_array::{ArrayRef, Int64Array};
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
use tiforth_arrow_buffers::{AdmittedBitmap, BitmapLayout, ScalarLayout};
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

pub(crate) fn signed_type(field: &FieldType) -> Option<(SqlType, bool)> {
    let ty = field.as_accessor();
    if ty.tp() != FieldTypeTp::LongLong || ty.is_unsigned() || field.get_array() {
        return None;
    }
    let display_width = match ty.flen() {
        -1 => None,
        n => Some(u32::try_from(n).ok()?),
    };
    let sql = SqlType::new(SqlKind::Signed {
        original_bits: 64,
        display_width,
    })
    .ok()?;
    Some((sql, !ty.flag().contains(FieldTypeFlag::NOT_NULL)))
}

pub(crate) fn column_offset(expr: &Expr) -> Option<usize> {
    if expr.get_tp() != ExprType::ColumnRef
        || !expr.get_children().is_empty()
        || expr.get_val().len() != 8
    {
        return None;
    }
    usize::try_from(expr.get_val().read_i64().ok()?).ok()
}

pub(crate) fn column_slot(expr: &Expr, input: &[FieldType]) -> Option<usize> {
    let slot = column_offset(expr)?;
    (signed_type(input.get(slot)?)? == signed_type(expr.get_field_type())?).then_some(slot)
}

pub(crate) fn input_column(
    column: &LazyBatchColumn,
    rows: &[usize],
    nullable: bool,
    memory: &HostMemory,
    label: &str,
) -> Result<ArrayRef> {
    let mut values = ScalarLayout::<i64>::try_new(rows.len(), 0)
        .and_then(|layout| layout.try_allocate(memory, INPUT_VALUES))
        .map_err(|e| other_err!("{}: {}", label, e))?;
    // An all-valid Arrow page can omit the validity allocation even when
    // its declared SQL field permits NULL. Materialize it on the first NULL.
    let mut validity: Option<AdmittedBitmap> = None;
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
        } else if !nullable {
            return Err(other_err!("{}: NULL in a non-null BIGINT input", label));
        } else if validity.is_none() {
            let layout = BitmapLayout::try_new(rows.len(), 0)
                .and_then(|l| l.try_allocate(memory, INPUT_VALIDITY))
                .map_err(|e| other_err!("{}: {}", label, e))?;
            let bitmap = validity.insert(layout).as_mut_bytes();
            let (prefix, tail) = bitmap.split_at_mut(i / 8);
            prefix.fill(0xff);
            if i % 8 != 0 {
                tail[0] = (1u8 << (i % 8)) - 1;
            }
        }
    }
    Ok(Arc::new(Int64Array::new(
        values.freeze(),
        validity.map(|v| arrow_buffer::NullBuffer::new(v.freeze())),
    )))
}

#[cfg(test)]
mod tests {
    use arrow_array::Array;
    use tikv_util::memory::MemoryQuota;

    use super::*;

    #[test]
    fn nullable_pages_materialize_the_bitmap_at_the_first_null() {
        let rows: Vec<_> = (0..17).collect();
        let quota = Arc::new(MemoryQuota::new(4096));
        let memory = crate::tiforth_memory::host_memory(quota.clone());
        for first in [None, Some(0), Some(1), Some(7), Some(8), Some(16)] {
            let expected: Vec<_> = rows
                .iter()
                .map(|&i| (Some(i) != first).then_some(i as i64))
                .collect();
            let column = LazyBatchColumn::Decoded(VectorValue::Int(expected.clone().into()));
            let page = input_column(&column, &rows, true, &memory, "test").unwrap();
            let array = page.as_any().downcast_ref::<Int64Array>().unwrap();
            assert_eq!(array.iter().collect::<Vec<_>>(), expected);
            assert_eq!(array.nulls().is_some(), first.is_some());
            drop(page);
            assert_eq!(quota.in_use(), 0);
        }
    }
}
