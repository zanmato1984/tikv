// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Shared Arrow carriers for the native Selection and Projection inputs.
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BinaryArray, Decimal128Array, Decimal256Array, FixedSizeBinaryArray,
    Float32Array, Float64Array, ListArray, PrimitiveArray, StructArray,
    types::{Decimal128Type, Decimal256Type, DecimalType},
};
use arrow_buffer::{BooleanBuffer, NullBuffer, OffsetBuffer, ScalarBuffer, i256};
use arrow_schema::{DataType, Field};
use tidb_query_common::Result;
use tidb_query_datatype::{
    codec::{
        batch::LazyBatchColumn,
        data_type::{
            ChunkRef as _, ChunkedVec, ChunkedVecJson, ChunkedVecSized, ChunkedVecVectorFloat32,
            Real, VectorFloat32, VectorValue,
        },
        mysql::{
            Decimal, JsonType, Time, TimeType, VectorFloat32Encoder, VectorFloat32Ref,
            json::JsonRef,
        },
    },
    expr::EvalContext,
};
use tiforth_memory::{BitmapLayout, HostMemory, ScalarLayout, SiteId};
use tiforth_types::{
    CivilColumn, DateTimeValue, DecimalIntermediate, DecimalIntermediateLayout, DecimalReader,
    DecimalWords, DecimalWriter, SqlKind, decimal_fits,
};

use super::diagnostic;

pub(super) const VARIABLE_INPUT: SiteId = SiteId::host(0x4b11);
const DECIMAL_INPUT: SiteId = SiteId::host(0x4b12);
const DECIMAL_VALIDITY: SiteId = SiteId::host(0x4b13);

/// A variable-width value as the bytes of its Binary cell.
pub(crate) trait Cell {
    fn size(&self) -> usize;
    /// Fill the cell, which has `size` bytes.
    fn write(&self, cell: &mut [u8]);
}

impl Cell for &[u8] {
    fn size(&self) -> usize {
        self.len()
    }

    fn write(&self, cell: &mut [u8]) {
        cell.copy_from_slice(self);
    }
}

impl Cell for JsonRef<'_> {
    fn size(&self) -> usize {
        1 + self.value().len()
    }

    fn write(&self, cell: &mut [u8]) {
        cell[0] = self.get_type() as u8;
        cell[1..].copy_from_slice(self.value());
    }
}

/// A Binary column of `rows` cells; `value_at` gives each of them twice. The
/// validity follows the stored NULLs whatever the declaration; see
/// docs/requirements.md#declared-not-null-at-host-receipt.
pub(crate) fn read_binary<C: Cell>(
    rows: usize,
    site: SiteId,
    memory: &HostMemory,
    value_at: impl Fn(usize) -> Result<Option<C>>,
) -> Result<ArrayRef> {
    let mut payload_len = 0i32;
    let mut has_null = false;
    let too_large = || diagnostic("variable-width input exceeds Arrow Binary offsets");
    for row in 0..rows {
        if let Some(cell) = value_at(row)? {
            let bytes = i32::try_from(cell.size()).map_err(|_| too_large())?;
            payload_len = payload_len.checked_add(bytes).ok_or_else(too_large)?;
        } else {
            has_null = true;
        }
    }

    // One admitted backing owns the aligned offsets, payload and validity.
    let offset_count = rows.checked_add(1).ok_or_else(too_large)?;
    let offset_bytes = offset_count
        .checked_mul(size_of::<i32>())
        .ok_or_else(too_large)?;
    let payload_len = payload_len as usize;
    let validity_start = offset_bytes
        .checked_add(payload_len)
        .ok_or_else(too_large)?;
    let validity_len = if has_null { rows.div_ceil(8) } else { 0 };
    let total = validity_start
        .checked_add(validity_len)
        .ok_or_else(too_large)?;
    let mut page = ScalarLayout::<u8>::try_new(total, 0)
        .and_then(|layout| layout.try_allocate(memory, site))
        .map_err(diagnostic)?;
    let (offsets, buffers) = page.as_mut_bytes().split_at_mut(offset_bytes);
    let (payload, validity) = buffers.split_at_mut(payload_len);
    let mut end = 0usize;
    for (row, offset) in offsets.chunks_exact_mut(4).skip(1).enumerate() {
        if let Some(cell) = value_at(row)? {
            let next = end + cell.size();
            cell.write(&mut payload[end..next]);
            end = next;
            if has_null {
                validity[row / 8] |= 1 << (row % 8);
            }
        }
        offset.copy_from_slice(&(end as i32).to_ne_bytes());
    }

    let backing = page.freeze().into_inner();
    let offsets = OffsetBuffer::new(ScalarBuffer::<i32>::new(backing.clone(), 0, offset_count));
    let payload = backing.slice_with_length(offset_bytes, payload_len);
    let nulls = has_null
        .then(|| NullBuffer::new(BooleanBuffer::new(backing.slice(validity_start), 0, rows)));
    Ok(Arc::new(
        BinaryArray::try_new(offsets, payload, nulls).map_err(diagnostic)?,
    ))
}

fn invalid_decimal() -> tidb_query_common::error::Error {
    diagnostic("native DECIMAL does not fit its bound precision and scale")
}

/// Reads the values of a stored DECIMAL column as its coefficients.
pub(crate) struct StoredDecimals {
    reader: Option<DecimalReader>,
    precision: u8,
    scale: u8,
}

impl StoredDecimals {
    pub(crate) fn new(precision: u8, scale: i8) -> Result<Self> {
        let scale = u8::try_from(scale).map_err(|_| invalid_decimal())?;
        Ok(Self {
            reader: DecimalReader::new(precision, scale),
            precision,
            scale,
        })
    }

    #[inline(always)]
    pub(crate) fn narrow(&self, value: &Decimal) -> Result<i128> {
        let (negative, integer, fraction, _, words) = value.tiforth_words();
        let reader = self.reader.as_ref();
        match reader.and_then(|r| r.decimal128(negative, integer, fraction, |at| words[at])) {
            Some(value) => Ok(value),
            None => coefficient(value, self.precision, self.scale)?
                .to_i128()
                .ok_or_else(invalid_decimal),
        }
    }

    #[inline]
    pub(crate) fn wide(&self, value: &Decimal) -> Result<i256> {
        let (negative, integer, fraction, _, words) = value.tiforth_words();
        let reader = self.reader.as_ref();
        match reader.and_then(|r| r.decimal256(negative, integer, fraction, |at| words[at])) {
            Some(value) => Ok(value),
            None => coefficient(value, self.precision, self.scale),
        }
    }
}

/// The coefficient of a value that [`DecimalReader`] leaves to its host: it
/// pads a shorter fraction. Other digits past `scale`, or more digits than
/// `precision`, are an error: no column that TiDB stores holds them.
#[cold]
pub(super) fn coefficient(value: &Decimal, precision: u8, scale: u8) -> Result<i256> {
    let (negative, integer_digits, fraction_digits, _, words) = value.tiforth_words();
    let integer_words = usize::from(integer_digits.div_ceil(9));
    let radix = i256::from(DecimalIntermediate::RADIX as i32);
    let mut result = i256::ZERO;
    for &word in &words[..integer_words] {
        result = result
            .checked_mul(radix)
            .and_then(|n| n.checked_add(i256::from(word as i32)))
            .ok_or_else(invalid_decimal)?;
    }
    let mut written = 0;
    for &word in &words[integer_words..integer_words + usize::from(fraction_digits.div_ceil(9))] {
        let digits = (fraction_digits - written).min(9);
        let used = scale.saturating_sub(written).min(digits);
        let reported = word / 10u32.pow(u32::from(9 - digits));
        let divisor = 10u32.pow(u32::from(digits - used));
        if reported % divisor != 0 {
            return Err(invalid_decimal());
        }
        result = result
            .checked_mul(i256::from(10u32.pow(u32::from(used)) as i32))
            .and_then(|n| n.checked_add(i256::from((reported / divisor) as i32)))
            .ok_or_else(invalid_decimal)?;
        written += digits;
    }
    result = result
        .checked_mul(i256::from(10).wrapping_pow(u32::from(scale.saturating_sub(written))))
        .ok_or_else(invalid_decimal)?;
    if !decimal_fits(result, precision) {
        return Err(invalid_decimal());
    }
    Ok(if negative { -result } else { result })
}

// The validity follows the stored NULLs whatever the declaration; see
// docs/requirements.md#declared-not-null-at-host-receipt.
pub(super) fn read_decimal_intermediate(
    values: &ChunkedVecSized<Decimal>,
    rows: &[usize],
    _nullable: bool,
    memory: &HostMemory,
) -> Result<ArrayRef> {
    use tidb_query_datatype::codec::data_type::ChunkRef;

    let has_null = rows.iter().any(|&row| values.get_option_ref(row).is_none());
    let data_len = rows
        .len()
        .checked_mul(DecimalIntermediate::WIDTH)
        .ok_or_else(invalid_decimal)?;
    let validity_len = if has_null { rows.len().div_ceil(8) } else { 0 };
    let bytes = data_len
        .checked_add(validity_len)
        .ok_or_else(invalid_decimal)?;
    let mut storage = ScalarLayout::<u8>::try_new(bytes, 0)
        .and_then(|layout| layout.try_allocate(memory, DECIMAL_INPUT))
        .map_err(diagnostic)?;
    let (data, validity) = storage.as_mut_bytes().split_at_mut(data_len);
    for (index, (&row, dest)) in rows
        .iter()
        .zip(data.chunks_exact_mut(DecimalIntermediate::WIDTH))
        .enumerate()
    {
        if let Some(value) = values.get_option_ref(row) {
            dest.copy_from_slice(&working_decimal(value)?.encode());
            if has_null {
                validity[index / 8] |= 1 << (index % 8);
            }
        }
    }
    let storage = storage.freeze().into_inner();
    let nulls = has_null
        .then(|| NullBuffer::new(BooleanBuffer::new(storage.slice(data_len), 0, rows.len())));
    let data = storage.slice_with_length(0, data_len);
    Ok(Arc::new(
        FixedSizeBinaryArray::try_new(DecimalIntermediate::WIDTH as i32, data, nulls)
            .map_err(diagnostic)?,
    ))
}

pub(crate) fn working_decimal(value: &Decimal) -> Result<DecimalIntermediate> {
    let (negative, integer, fraction, result, words) = value.tiforth_words();
    DecimalIntermediate::from_words(negative, integer, fraction, result, words).map_err(diagnostic)
}

pub(super) fn write_decimal_intermediate(values: &FixedSizeBinaryArray) -> Result<LazyBatchColumn> {
    let mut output = ChunkedVecSized::with_capacity(values.len());
    for cell in values {
        if let Some(cell) = cell {
            output.push_data(working_decimal_cell(cell)?);
        } else {
            output.push_null();
        }
    }
    Ok(VectorValue::Decimal(output).into())
}

/// The native image of one working DECIMAL result cell (`Words` layout).
/// The write-back above and the response encoder (`tiforth_wire`) share it.
pub(crate) fn working_decimal_cell(cell: &[u8]) -> Result<Decimal> {
    let value =
        DecimalIntermediate::decode(cell, DecimalIntermediateLayout::Words).map_err(diagnostic)?;
    native_decimal(value)
}

pub(super) fn read_decimal(
    values: &ChunkedVecSized<Decimal>,
    rows: &[usize],
    field: &Field,
    memory: &HostMemory,
) -> Result<ArrayRef> {
    match *field.data_type() {
        DataType::Decimal128(precision, scale) => read_decimal_array::<Decimal128Type>(
            values,
            rows,
            field.is_nullable(),
            precision,
            scale,
            memory,
            |stored, value, dest| {
                dest.copy_from_slice(&stored.narrow(value)?.to_ne_bytes());
                Ok(())
            },
        ),
        DataType::Decimal256(precision, scale) => read_decimal_array::<Decimal256Type>(
            values,
            rows,
            field.is_nullable(),
            precision,
            scale,
            memory,
            |stored, value, dest| {
                let (low, high) = stored.wide(value)?.to_parts();
                dest[..16].copy_from_slice(&low.to_ne_bytes());
                dest[16..].copy_from_slice(&high.to_ne_bytes());
                Ok(())
            },
        ),
        _ => Err(invalid_decimal()),
    }
}

fn read_decimal_array<T: DecimalType>(
    values: &ChunkedVecSized<Decimal>,
    rows: &[usize],
    nullable: bool,
    precision: u8,
    scale: i8,
    memory: &HostMemory,
    write: impl Fn(&StoredDecimals, &Decimal, &mut [u8]) -> Result<()>,
) -> Result<ArrayRef> {
    use tidb_query_datatype::codec::data_type::ChunkRef;

    // A stored NULL under a NOT NULL declaration keeps its validity bit. The
    // caller relaxes that field, TiForth binds the page's physical validity,
    // and the host applies the declaration to the rows it receives
    // (docs/requirements.md#declared-not-null-at-host-receipt).
    let nullable = nullable || rows.iter().any(|&row| values.get_option_ref(row).is_none());
    let mut coefficients = ScalarLayout::<T::Native>::try_new(rows.len(), 0)
        .and_then(|layout| layout.try_allocate(memory, DECIMAL_INPUT))
        .map_err(diagnostic)?;
    let mut validity = nullable
        .then(|| {
            BitmapLayout::try_new(rows.len(), 0)
                .and_then(|layout| layout.try_allocate(memory, DECIMAL_VALIDITY))
        })
        .transpose()
        .map_err(diagnostic)?;
    let width = size_of::<T::Native>();
    let stored = StoredDecimals::new(precision, scale)?;
    for (index, (&row, dest)) in rows
        .iter()
        .zip(coefficients.as_mut_bytes().chunks_exact_mut(width))
        .enumerate()
    {
        if let Some(value) = values.get_option_ref(row) {
            write(&stored, value, dest)?;
            if let Some(bits) = &mut validity {
                bits.as_mut_bytes()[index / 8] |= 1 << (index % 8);
            }
        }
    }
    let nulls = validity.map(|bits| NullBuffer::new(bits.freeze()));
    let output = PrimitiveArray::<T>::new(coefficients.freeze(), nulls)
        .with_precision_and_scale(precision, scale)
        .map_err(diagnostic)?;
    Ok(Arc::new(output))
}

pub(super) fn write_decimal128(values: &Decimal128Array) -> Result<LazyBatchColumn> {
    let fitted = FittedDecimals::new(values.data_type())?;
    write_decimals(
        values
            .iter()
            .map(|value| value.map(|value| fitted.narrow(value))),
    )
}

pub(super) fn write_decimal256(values: &Decimal256Array) -> Result<LazyBatchColumn> {
    let fitted = FittedDecimals::new(values.data_type())?;
    write_decimals(
        values
            .iter()
            .map(|value| value.map(|value| fitted.wide(value))),
    )
}

fn write_decimals(
    values: impl ExactSizeIterator<Item = Option<Result<Decimal>>>,
) -> Result<LazyBatchColumn> {
    let mut output = ChunkedVecSized::with_capacity(values.len());
    for value in values {
        match value {
            Some(value) => output.push_data(value?),
            None => output.push_null(),
        }
    }
    Ok(VectorValue::Decimal(output).into())
}

/// Writes the coefficients of a fitted (Decimal128/256) DECIMAL result as
/// native values. The write-back above and the response encoder
/// (`tiforth_wire`) share it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FittedDecimals {
    writer: DecimalWriter,
    precision: u8,
    /// The least magnitude with too many digits, up to 38.
    most: u128,
}

impl FittedDecimals {
    pub(crate) fn new(data_type: &DataType) -> Result<Self> {
        let (precision, scale) = match *data_type {
            DataType::Decimal128(precision, scale) | DataType::Decimal256(precision, scale) => {
                (precision, scale)
            }
            _ => return Err(invalid_decimal()),
        };
        let scale = u8::try_from(scale).map_err(|_| invalid_decimal())?;
        Ok(Self {
            writer: DecimalWriter::new(scale).ok_or_else(invalid_decimal)?,
            precision,
            most: 10u128.pow(u32::from(precision.min(38))),
        })
    }

    #[inline]
    pub(crate) fn narrow(&self, coefficient: i128) -> Result<Decimal> {
        if coefficient.unsigned_abs() >= self.most {
            return Err(invalid_decimal());
        }
        written_decimal(self.writer.decimal128(coefficient))
    }

    #[inline]
    pub(crate) fn wide(&self, coefficient: i256) -> Result<Decimal> {
        if !decimal_fits(coefficient, self.precision) {
            return Err(invalid_decimal());
        }
        let words = self.writer.decimal256(coefficient);
        written_decimal(words.ok_or_else(invalid_decimal)?)
    }
}

#[inline]
fn written_decimal(value: DecimalWords) -> Result<Decimal> {
    let DecimalWords {
        negative,
        integer_digits,
        fraction_digits,
        words,
    } = value;
    Decimal::from_tiforth_words(
        negative,
        integer_digits,
        fraction_digits,
        fraction_digits,
        words,
    )
    .ok_or_else(invalid_decimal)
}

fn native_decimal(value: DecimalIntermediate) -> Result<Decimal> {
    let (negative, integer, fraction, result, words) = value.words().ok_or_else(invalid_decimal)?;
    Decimal::from_tiforth_words(negative, integer, fraction, result, words)
        .ok_or_else(invalid_decimal)
}

pub(super) fn write_civil(values: &StructArray, kind: SqlKind) -> Result<LazyBatchColumn> {
    let dates = civil_column(values, kind)?;
    let mut output = ChunkedVecSized::with_capacity(values.len());
    let mut decoder = super::resolved::input_context(Default::default());
    for row in 0..values.len() {
        let date = civil_cell(&dates, row)?;
        output.push(
            date.map(|value| civil_time(&mut decoder, value, kind))
                .transpose()?,
        );
    }
    Ok(VectorValue::DateTime(output).into())
}

/// Bind a civil result column under its declaration.
pub(crate) fn civil_column(values: &StructArray, kind: SqlKind) -> Result<CivilColumn<'_>> {
    CivilColumn::new(values, kind).map_err(diagnostic)
}

/// One validated civil result cell; None for SQL NULL.
pub(crate) fn civil_cell(dates: &CivilColumn<'_>, row: usize) -> Result<Option<DateTimeValue>> {
    dates.value(row).map_err(diagnostic)
}

/// Read the validated civil value once. This is storage decoding of an
/// existing civil value, including zero and partial dates. Do not reapply the
/// statement's input policy or convert through a timestamp. A TIMESTAMP
/// stays in statement time. The write-back above and the response encoder
/// (`tiforth_wire`) share it; each decodes a column of a page with its own
/// default context.
pub(crate) fn civil_time(
    decoder: &mut EvalContext,
    value: DateTimeValue,
    kind: SqlKind,
) -> Result<Time> {
    let (tp, fsp) = match value.cell_kind(kind) {
        SqlKind::Date => (TimeType::Date, 0),
        SqlKind::DateTime { fsp } => (TimeType::DateTime, fsp),
        SqlKind::Timestamp { fsp } => (TimeType::Timestamp, fsp),
        _ => return Err(diagnostic("unexpected civil column")),
    };
    Ok(Time::from_packed_civil(
        decoder,
        value.packed(),
        tp,
        fsp as i8,
    )?)
}

pub(super) fn write_vector(values: &ListArray) -> Result<LazyBatchColumn> {
    let mut output = ChunkedVecVectorFloat32::with_capacity(values.len());
    for lanes in values {
        output.push(match lanes {
            Some(lanes) => {
                let lanes = lanes
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .ok_or_else(|| diagnostic("unexpected VectorFloat32 lanes"))?;
                Some(VectorFloat32::from_f32(lanes.values().to_vec())?)
            }
            None => None,
        });
    }
    Ok(VectorValue::VectorFloat32(output).into())
}

pub(super) fn write_json(values: &BinaryArray) -> Result<LazyBatchColumn> {
    let mut output = ChunkedVecJson::with_capacity(values.len());
    for cell in values {
        if let Some(cell) = cell {
            // Arrow validity marks SQL NULL. A valid cell with the JSON null
            // tag and payload must survive the native response encoder.
            output.push_ref(json_cell(cell)?);
        } else {
            output.push_null();
        }
    }
    Ok(VectorValue::Json(output).into())
}

/// One BinaryJSON result cell: the TiDB type code, then the value. The
/// write-back above and the response encoder (`tiforth_wire`) share it.
pub(crate) fn json_cell(cell: &[u8]) -> Result<JsonRef<'_>> {
    let (&tag, payload) = cell
        .split_first()
        .ok_or_else(|| diagnostic("empty BinaryJSON cell"))?;
    Ok(JsonRef::new(
        JsonType::try_from(tag).map_err(diagnostic)?,
        payload,
    ))
}

#[cfg(test)]
#[path = "column_values_tests.rs"]
mod tests;

pub(super) fn read_float32(
    source: &ChunkedVecSized<Real>,
    rows: &[usize],
    nullable: bool,
    memory: &HostMemory,
) -> Result<ArrayRef> {
    // A stored NULL under a NOT NULL declaration keeps its validity bit. The
    // caller relaxes that field, TiForth binds the page's physical validity,
    // and the host applies the declaration to the rows it receives
    // (docs/requirements.md#declared-not-null-at-host-receipt).
    let nullable = nullable || rows.iter().any(|&row| source.get_option_ref(row).is_none());
    let mut values = ScalarLayout::<f32>::try_new(rows.len(), 0)
        .and_then(|l| l.try_allocate(memory, VARIABLE_INPUT))
        .map_err(diagnostic)?;
    let mut valid = nullable
        .then(|| {
            BitmapLayout::try_new(rows.len(), 0)
                .and_then(|l| l.try_allocate(memory, VARIABLE_INPUT))
        })
        .transpose()
        .map_err(diagnostic)?;
    for (index, (&row, dest)) in rows
        .iter()
        .zip(values.as_mut_bytes().chunks_exact_mut(4))
        .enumerate()
    {
        if let Some(value) = source.get_option_ref(row) {
            let value = value.into_inner() as f32;
            dest.copy_from_slice(&value.to_ne_bytes());
            if let Some(map) = &mut valid {
                map.as_mut_bytes()[index / 8] |= 1 << (index % 8);
            }
        }
    }
    Ok(Arc::new(Float32Array::new(
        values.freeze(),
        valid.map(|map| NullBuffer::new(map.freeze())),
    )))
}

/// The doubles an expression computed for a FLOAT column, as the column holds
/// them.
pub(crate) fn stored_float(values: &Float64Array, memory: &HostMemory) -> Result<ArrayRef> {
    let mut stored = ScalarLayout::<f32>::try_new(values.len(), 0)
        .and_then(|l| l.try_allocate(memory, VARIABLE_INPUT))
        .map_err(diagnostic)?;
    for (stored, value) in stored.as_mut_slice().iter_mut().zip(values.values()) {
        *stored = *value as f32;
    }
    let nulls = values.nulls().cloned();
    Ok(Arc::new(Float32Array::new(stored.freeze(), nulls)))
}

pub(super) fn read_vector<'a>(
    item: &Arc<Field>,
    rows: &[usize],
    nullable: bool,
    memory: &HostMemory,
    read: impl Fn(usize) -> Option<VectorFloat32Ref<'a>>,
) -> Result<ArrayRef> {
    // A stored NULL under a NOT NULL declaration keeps its validity bit. The
    // caller relaxes that field, TiForth binds the page's physical validity,
    // and the host applies the declaration to the rows it receives
    // (docs/requirements.md#declared-not-null-at-host-receipt).
    let nullable = nullable || rows.iter().any(|&row| read(row).is_none());
    let mut offsets = ScalarLayout::<i32>::try_new(rows.len() + 1, 0)
        .and_then(|l| l.try_allocate(memory, VARIABLE_INPUT))
        .map_err(diagnostic)?;
    let mut valid = nullable
        .then(|| {
            BitmapLayout::try_new(rows.len(), 0)
                .and_then(|l| l.try_allocate(memory, VARIABLE_INPUT))
        })
        .transpose()
        .map_err(diagnostic)?;
    let mut count = 0i32;
    let mut max = 0usize;
    let mut boundaries = offsets.as_mut_bytes().chunks_exact_mut(4);
    boundaries
        .next()
        .expect("initial vector offset")
        .copy_from_slice(&0i32.to_ne_bytes());
    for (index, (&row, offset)) in rows.iter().zip(boundaries).enumerate() {
        if let Some(vector) = read(row) {
            let lanes = vector.len();
            if lanes > usize::from(tiforth_types::MAX_VECTOR_FLOAT32_DIMENSION) {
                return Err(diagnostic("native vector dimension exceeds TiForth domain"));
            }
            count = count
                .checked_add(lanes as i32)
                .ok_or_else(|| diagnostic("vector offsets exceed INT32"))?;
            max = max.max(lanes);
            if let Some(map) = &mut valid {
                map.as_mut_bytes()[index / 8] |= 1 << (index % 8);
            }
        }
        offset.copy_from_slice(&count.to_ne_bytes());
    }
    let mut values = ScalarLayout::<f32>::try_new(count as usize, 0)
        .and_then(|l| l.try_allocate(memory, VARIABLE_INPUT))
        .map_err(diagnostic)?;
    let mut scratch = ScalarLayout::<u32>::try_new(max + 1, 0)
        .and_then(|l| l.try_allocate(memory, VARIABLE_INPUT))
        .map_err(diagnostic)?;
    let mut dest = values.as_mut_bytes().chunks_exact_mut(4);
    for &row in rows {
        if let Some(vector) = read(row) {
            let encoded = &mut scratch.as_mut_bytes()[..vector.encoded_len()];
            let mut cursor = &mut encoded[..];
            cursor.write_vector_float32(vector).map_err(diagnostic)?;
            for lane in encoded[4..].chunks_exact(4) {
                let value = f32::from_le_bytes(lane.try_into().expect("f32 width"));
                dest.next()
                    .expect("sized vector output")
                    .copy_from_slice(&value.to_ne_bytes());
            }
        }
    }
    Ok(Arc::new(
        ListArray::try_new(
            item.clone(),
            OffsetBuffer::new(offsets.freeze()),
            Arc::new(Float32Array::new(values.freeze(), None)),
            valid.map(|map| NullBuffer::new(map.freeze())),
        )
        .map_err(diagnostic)?,
    ))
}
