// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! A reader's rows of a scan-decoded column.
//!
//! A stage that reads every row of a one-part page in order takes the
//! decoded array itself. One that reads a subset (after a TiForth Selection)
//! or crosses Arrow pages gathers its rows into metered buffers.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BinaryArray, FixedSizeBinaryArray, Float32Array,
    ListArray, PrimitiveArray, StructArray, UInt8Array, UInt64Array,
    types::{
        Decimal128Type, Decimal256Type, DurationNanosecondType, Float32Type, Float64Type,
    },
};
use arrow_buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_schema::{DataType, TimeUnit};
use tidb_query_common::Result;
use tiforth_memory::{BitmapLayout, HostMemory, ScalarLayout, SiteId};
use tiforth_types::{IntegerStorage, IntegerWord};

use super::memory_error;

/// A gather of a decoded column for a stage reading a subset of the page's
/// rows (after a TiForth Selection).
pub(crate) const GATHER: SiteId = SiteId::host(0x4b0d);
/// The validity of such a gather.
pub(crate) const GATHER_VALIDITY: SiteId = SiteId::host(0x4b0e);

fn diagnostic(error: impl std::fmt::Display) -> tidb_query_common::error::Error {
    other_err!("TiForth scan input: {}", error)
}

/// Rows `rows` (physical rows of the scan page) of a decoded column whose
/// Arrow pages start at the given rows, as `data_type`. An integer column
/// converts to the reader's integer storage (a COUNT key reads its 64-bit
/// word); any other column must already have the reader's type.
pub(crate) fn gather(
    parts: &[(usize, &ArrayRef)],
    rows: &[usize],
    data_type: &DataType,
    memory: &HostMemory,
) -> Result<ArrayRef> {
    let first = parts
        .first()
        .ok_or_else(|| diagnostic("no decoded page"))?
        .1;
    let positions = rows
        .iter()
        .map(|&row| {
            let part = parts
                .partition_point(|(start, _)| *start <= row)
                .checked_sub(1)
                .ok_or_else(|| diagnostic(format!("row {row} outside the page")))?;
            let (start, array) = parts[part];
            let local = row - start;
            if local >= array.len() {
                return Err(diagnostic(format!("row {row} outside the page")));
            }
            Ok((part, local))
        })
        .collect::<Result<Vec<_>>>()?;
    let arrays: Vec<&dyn Array> = parts.iter().map(|&(_, array)| array.as_ref()).collect();

    if let Some(target) = IntegerStorage::from_data_type(data_type) {
        let source = IntegerStorage::from_data_type(first.data_type())
            .ok_or_else(|| diagnostic(format!("{:?} is not an integer", first.data_type())))?;
        return tiforth_types::with_integer_storage!(source, S => {
            tiforth_types::with_integer_storage!(target, T => {
                integers::<S, T>(&arrays, &positions, memory)
            })
        });
    }
    if first.data_type() != data_type {
        return Err(diagnostic(format!(
            "{:?} read as {:?}",
            first.data_type(),
            data_type
        )));
    }
    match data_type {
        DataType::Float32 => primitives::<Float32Type>(&arrays, &positions, memory),
        DataType::Float64 => primitives::<Float64Type>(&arrays, &positions, memory),
        DataType::Duration(TimeUnit::Nanosecond) => {
            primitives::<DurationNanosecondType>(&arrays, &positions, memory)
        }
        DataType::Decimal128(precision, scale) => {
            let array = primitive_array::<Decimal128Type>(&arrays, &positions, memory)?
                .with_precision_and_scale(*precision, *scale)
                .map_err(diagnostic)?;
            Ok(Arc::new(array))
        }
        DataType::Decimal256(precision, scale) => {
            let array = primitive_array::<Decimal256Type>(&arrays, &positions, memory)?
                .with_precision_and_scale(*precision, *scale)
                .map_err(diagnostic)?;
            Ok(Arc::new(array))
        }
        DataType::FixedSizeBinary(width) => fixed_binary(&arrays, &positions, *width, memory),
        DataType::Struct(fields) => {
            let children = arrays
                .iter()
                .map(|array| {
                    let array = downcast::<StructArray>(*array)?;
                    Ok((
                        array.column(0).as_ref(),
                        array.column(1).as_ref(),
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            let packed: Vec<&dyn Array> = children.iter().map(|(packed, _)| *packed).collect();
            let status: Vec<&dyn Array> = children.iter().map(|(_, status)| *status).collect();
            let packed = values::<arrow_array::types::UInt64Type>(&packed, &positions, memory)?;
            let status = values::<arrow_array::types::UInt8Type>(&status, &positions, memory)?;
            Ok(Arc::new(StructArray::new(
                fields.clone(),
                vec![
                    Arc::new(UInt64Array::new(packed, None)) as ArrayRef,
                    Arc::new(UInt8Array::new(status, None)),
                ],
                validity(&arrays, &positions, memory)?,
            )))
        }
        DataType::Binary => binary(&arrays, &positions, memory),
        DataType::List(item) if item.data_type() == &DataType::Float32 => {
            vectors(&arrays, &positions, item, memory)
        }
        other => Err(diagnostic(format!("cannot gather {other:?}"))),
    }
}

fn downcast<T: 'static>(array: &dyn Array) -> Result<&T> {
    array
        .as_any()
        .downcast_ref()
        .ok_or_else(|| diagnostic("unexpected decoded array"))
}

/// The validity of the gathered rows; None without a NULL among them.
fn validity(
    arrays: &[&dyn Array],
    positions: &[(usize, usize)],
    memory: &HostMemory,
) -> Result<Option<NullBuffer>> {
    if !positions
        .iter()
        .any(|&(part, row)| arrays[part].is_null(row))
    {
        return Ok(None);
    }
    let mut map = BitmapLayout::try_new(positions.len(), 0)
        .and_then(|layout| layout.try_allocate(memory, GATHER_VALIDITY))
        .map_err(memory_error)?;
    let bytes = map.as_mut_bytes();
    for (index, &(part, row)) in positions.iter().enumerate() {
        if arrays[part].is_valid(row) {
            bytes[index / 8] |= 1 << (index % 8);
        }
    }
    Ok(Some(NullBuffer::new(map.freeze())))
}

fn integers<S: IntegerWord, T: IntegerWord>(
    arrays: &[&dyn Array],
    positions: &[(usize, usize)],
    memory: &HostMemory,
) -> Result<ArrayRef> {
    let sources = arrays
        .iter()
        .map(|array| downcast::<PrimitiveArray<S>>(*array))
        .collect::<Result<Vec<_>>>()?;
    let mut values = ScalarLayout::<T::Native>::try_new(positions.len(), 0)
        .and_then(|layout| layout.try_allocate(memory, GATHER))
        .map_err(memory_error)?;
    for (dest, &(part, row)) in values.as_mut_slice().iter_mut().zip(positions) {
        // A NULL slot holds a stored zero; its word is never read.
        *dest = T::store(S::word(sources[part].values()[row]));
    }
    Ok(Arc::new(PrimitiveArray::<T>::new(
        values.freeze(),
        validity(arrays, positions, memory)?,
    )))
}

/// The values of the gathered rows; a NULL slot keeps what Arrow holds.
fn values<T: ArrowPrimitiveType>(
    arrays: &[&dyn Array],
    positions: &[(usize, usize)],
    memory: &HostMemory,
) -> Result<ScalarBuffer<T::Native>> {
    let sources = arrays
        .iter()
        .map(|array| downcast::<PrimitiveArray<T>>(*array))
        .collect::<Result<Vec<_>>>()?;
    let mut values = ScalarLayout::<T::Native>::try_new(positions.len(), 0)
        .and_then(|layout| layout.try_allocate(memory, GATHER))
        .map_err(memory_error)?;
    for (dest, &(part, row)) in values.as_mut_slice().iter_mut().zip(positions) {
        *dest = sources[part].values()[row];
    }
    Ok(values.freeze())
}

fn primitive_array<T: ArrowPrimitiveType>(
    arrays: &[&dyn Array],
    positions: &[(usize, usize)],
    memory: &HostMemory,
) -> Result<PrimitiveArray<T>> {
    Ok(PrimitiveArray::<T>::new(
        values::<T>(arrays, positions, memory)?,
        validity(arrays, positions, memory)?,
    ))
}

fn primitives<T: ArrowPrimitiveType>(
    arrays: &[&dyn Array],
    positions: &[(usize, usize)],
    memory: &HostMemory,
) -> Result<ArrayRef> {
    Ok(Arc::new(primitive_array::<T>(arrays, positions, memory)?))
}

fn fixed_binary(
    arrays: &[&dyn Array],
    positions: &[(usize, usize)],
    width: i32,
    memory: &HostMemory,
) -> Result<ArrayRef> {
    let sources = arrays
        .iter()
        .map(|array| downcast::<FixedSizeBinaryArray>(*array))
        .collect::<Result<Vec<_>>>()?;
    let size = usize::try_from(width).map_err(diagnostic)?;
    let mut values = ScalarLayout::<u8>::try_new(positions.len() * size, 0)
        .and_then(|layout| layout.try_allocate(memory, GATHER))
        .map_err(memory_error)?;
    for (dest, &(part, row)) in values
        .as_mut_bytes()
        .chunks_exact_mut(size.max(1))
        .zip(positions)
    {
        if sources[part].is_valid(row) {
            dest.copy_from_slice(sources[part].value(row));
        }
    }
    let array = FixedSizeBinaryArray::try_new(
        width,
        values.freeze().into_inner(),
        validity(arrays, positions, memory)?,
    )
    .map_err(diagnostic)?;
    Ok(Arc::new(array))
}

fn binary(
    arrays: &[&dyn Array],
    positions: &[(usize, usize)],
    memory: &HostMemory,
) -> Result<ArrayRef> {
    let sources = arrays
        .iter()
        .map(|array| downcast::<BinaryArray>(*array))
        .collect::<Result<Vec<_>>>()?;
    let cell = |(part, row): (usize, usize)| -> &[u8] {
        let source: &BinaryArray = sources[part];
        if source.is_valid(row) {
            source.value(row)
        } else {
            &[]
        }
    };
    let total: usize = positions.iter().map(|&position| cell(position).len()).sum();
    let too_large = || diagnostic("gathered rows exceed Arrow Binary offsets");
    if i32::try_from(total).is_err() {
        return Err(too_large());
    }
    let mut offsets = ScalarLayout::<i32>::try_new(positions.len() + 1, 0)
        .and_then(|layout| layout.try_allocate(memory, GATHER))
        .map_err(memory_error)?;
    let mut payload = ScalarLayout::<u8>::try_new(total, 0)
        .and_then(|layout| layout.try_allocate(memory, GATHER))
        .map_err(memory_error)?;
    {
        let ends = offsets.as_mut_slice();
        let out = payload.as_mut_bytes();
        let mut end = 0;
        for (index, &position) in positions.iter().enumerate() {
            let bytes = cell(position);
            out[end..end + bytes.len()].copy_from_slice(bytes);
            end += bytes.len();
            ends[index + 1] = end as i32;
        }
    }
    let array = offsets
        .try_into_binary(
            payload.freeze().into_inner(),
            validity(arrays, positions, memory)?,
        )
        .map_err(diagnostic)?;
    Ok(Arc::new(array))
}

fn vectors(
    arrays: &[&dyn Array],
    positions: &[(usize, usize)],
    item: &arrow_schema::FieldRef,
    memory: &HostMemory,
) -> Result<ArrayRef> {
    let sources = arrays
        .iter()
        .map(|array| {
            let list = downcast::<ListArray>(*array)?;
            let lanes = downcast::<Float32Array>(list.values().as_ref())?;
            Ok((list, lanes))
        })
        .collect::<Result<Vec<_>>>()?;
    let cell = |(part, row): (usize, usize)| -> &[f32] {
        let (list, lanes): (&ListArray, &Float32Array) = sources[part];
        if list.is_null(row) {
            return &[];
        }
        let offsets = list.value_offsets();
        &lanes.values()[offsets[row] as usize..offsets[row + 1] as usize]
    };
    let total: usize = positions.iter().map(|&position| cell(position).len()).sum();
    if i32::try_from(total).is_err() {
        return Err(diagnostic("gathered rows exceed Arrow List offsets"));
    }
    let mut offsets = ScalarLayout::<i32>::try_new(positions.len() + 1, 0)
        .and_then(|layout| layout.try_allocate(memory, GATHER))
        .map_err(memory_error)?;
    let mut values = ScalarLayout::<f32>::try_new(total, 0)
        .and_then(|layout| layout.try_allocate(memory, GATHER))
        .map_err(memory_error)?;
    {
        let ends = offsets.as_mut_slice();
        let out = values.as_mut_slice();
        let mut end = 0;
        for (index, &position) in positions.iter().enumerate() {
            let lanes = cell(position);
            out[end..end + lanes.len()].copy_from_slice(lanes);
            end += lanes.len();
            ends[index + 1] = end as i32;
        }
    }
    let array = ListArray::try_new(
        item.clone(),
        OffsetBuffer::new(offsets.freeze()),
        Arc::new(Float32Array::new(values.freeze(), None)),
        validity(arrays, positions, memory)?,
    )
    .map_err(diagnostic)?;
    Ok(Arc::new(array))
}
