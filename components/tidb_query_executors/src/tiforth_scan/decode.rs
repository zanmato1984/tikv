// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Phase B: one claimed column of a staged page into its Arrow layout.
//!
//! Each cell goes through the decoder native's consumers use on the datum
//! the native column holds: `decode_*_datum` for a datum, and for a row v2
//! payload the payload reader that datum reaches after `write_v2_as_datum`.
//! The decoded value is then laid out as the stage-side import laid it out
//! (`tiforth_projection::resolved::TypedInputs::arrays`).

use std::sync::Arc;

use arrow_array::{
    ArrayRef, BinaryArray, DurationNanosecondArray, FixedSizeBinaryArray, Float32Array,
    Float64Array, ListArray, PrimitiveArray, StructArray, UInt8Array, UInt64Array,
    types::{Decimal128Type, Decimal256Type},
};
use arrow_buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer, i256};
use arrow_schema::DataType;
use codec::prelude::NumberDecoder;
use tidb_query_common::{Result, error::Error};
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeTp,
    codec::{
        self as datatype_codec,
        data_type::Real,
        datum,
        datum_codec::{
            DatumPayloadDecoder, decode_bytes_datum, decode_date_time_datum,
            decode_decimal_datum, decode_duration_datum, decode_int_datum, decode_json_datum,
            decode_real_datum, decode_vector_float32_datum,
        },
        mysql::{
            Decimal, Duration, JsonDecoder, VectorFloat32Decoder, VectorFloat32Encoder,
        },
        row::v2::{decode_v2_i64, decode_v2_int_word, decode_v2_u64},
    },
    expr::EvalContext,
};
use tiforth_memory::{AdmittedBitmap, BitmapLayout, HostMemory, ScalarLayout, SiteId};
use tiforth_types::{DecimalIntermediate, IntegerWord, MAX_VECTOR_FLOAT32_DIMENSION};
use tipb::FieldType;

use super::{
    CIVIL_STATUS, Decoder, FIXED_VALUES, INT_VALIDITY, INT_VALUES, IntRange, Kind, OFFSETS,
    PAYLOAD, Source, Staged, VALIDITY, memory_error,
};

/// A decoded column, before the page is split into Arrow pages.
pub(super) enum Pending {
    /// Covers at least the published rows; each Arrow page is a slice.
    Fixed(ArrayRef),
    /// Built per Arrow page, whose offsets must fit i32.
    Var(VarColumn),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VarKind {
    Bytes,
    Json,
    Vector,
}

/// A decoded variable-width column: where each cell's bytes are.
pub(super) struct VarColumn {
    kind: VarKind,
    data_type: DataType,
    cells: Vec<VarCell>,
    /// The flag of each row's native datum, for a VARCHAR, VARBINARY or CHAR
    /// column (`unary_warning_input::page_fits`).
    pub(super) classes: Option<Vec<u8>>,
}

enum VarCell {
    Null,
    /// Bytes of the staged buffer, after a JSON type code.
    Staged {
        code: Option<u8>,
        start: usize,
        end: usize,
    },
    /// Bytes decoded from a datum (vector lanes: little-endian f32).
    Owned(Vec<u8>),
}

/// The flag of a native datum that is neither NULL nor exact compact bytes.
pub(crate) const OTHER_CLASS: u8 = 0xff;

fn not_stored(native: &FieldType) -> Error {
    other_err!(
        "TiForth scan: field type {} holds no integer word",
        native.get_tp()
    )
}

/// Decode the first `limit` staged rows of a column. A decode error at row k
/// is returned beside the column, which then holds valid rows before k.
/// `Err` is an admission refusal.
pub(super) fn column(
    decoder: &Decoder,
    native: &FieldType,
    staged: &Staged,
    limit: usize,
    ctx: &mut EvalContext,
    memory: &HostMemory,
) -> Result<(Pending, Option<(usize, Error)>)> {
    match &decoder.kind {
        Kind::Int { storage, range } => tiforth_types::with_integer_storage!(*storage, T => {
            ints::<T>(native, staged, limit, *range, memory)
        }),
        Kind::F32 => {
            let fixed = fixed::<f32>(limit, FIXED_VALUES, VALIDITY, memory, |row| {
                Ok(real(native, staged.source(row))?.map(|value| value.into_inner() as f32))
            })?;
            let array = Float32Array::new(fixed.values, fixed.nulls);
            Ok((Pending::Fixed(Arc::new(array)), fixed.failed))
        }
        Kind::F64 => {
            let fixed = fixed::<f64>(limit, FIXED_VALUES, VALIDITY, memory, |row| {
                Ok(real(native, staged.source(row))?.map(Real::into_inner))
            })?;
            let array = Float64Array::new(fixed.values, fixed.nulls);
            Ok((Pending::Fixed(Arc::new(array)), fixed.failed))
        }
        Kind::Words => words(native, staged, limit, memory),
        Kind::Decimal128 { precision, scale } => {
            let (precision, scale) = (*precision, *scale);
            let fixed = fixed::<i128>(limit, FIXED_VALUES, VALIDITY, memory, |row| {
                let Some(value) = decimal(native, staged.source(row))? else {
                    return Ok(None);
                };
                let coefficient =
                    crate::tiforth_projection::coefficient(&value, precision, scale as u8)?;
                coefficient.to_i128().map(Some).ok_or_else(decimal_error)
            })?;
            let array = PrimitiveArray::<Decimal128Type>::new(fixed.values, fixed.nulls)
                .with_precision_and_scale(precision, scale)
                .map_err(scan_diagnostic)?;
            Ok((Pending::Fixed(Arc::new(array)), fixed.failed))
        }
        Kind::Decimal256 { precision, scale } => {
            let (precision, scale) = (*precision, *scale);
            let fixed = fixed::<i256>(limit, FIXED_VALUES, VALIDITY, memory, |row| {
                let Some(value) = decimal(native, staged.source(row))? else {
                    return Ok(None);
                };
                Ok(Some(crate::tiforth_projection::coefficient(
                    &value,
                    precision,
                    scale as u8,
                )?))
            })?;
            let array = PrimitiveArray::<Decimal256Type>::new(fixed.values, fixed.nulls)
                .with_precision_and_scale(precision, scale)
                .map_err(scan_diagnostic)?;
            Ok((Pending::Fixed(Arc::new(array)), fixed.failed))
        }
        Kind::Civil { fields } => {
            let mut status = ScalarLayout::<u8>::try_new(limit, 0)
                .and_then(|layout| layout.try_allocate(memory, CIVIL_STATUS))
                .map_err(memory_error)?;
            let fixed = fixed::<u64>(limit, FIXED_VALUES, VALIDITY, memory, |row| {
                let time = match staged.source(row) {
                    Source::V2(payload) => {
                        // Native writes UINT_FLAG and the packed word, then
                        // reads it back with the field's type and fsp.
                        let packed = decode_v2_u64(payload)?.to_be_bytes();
                        let mut payload: &[u8] = &packed;
                        Some(payload.read_datum_payload_datetime_int(ctx, native)?)
                    }
                    Source::Datum(datum) => decode_date_time_datum(datum, native, ctx)?,
                    Source::Null => None,
                    Source::Int(_) => return Err(not_stored(native)),
                };
                let Some(time) = time else { return Ok(None) };
                let value = crate::tiforth_projection::resolved::civil_time(time, ctx)?;
                status.as_mut_slice()[row] = value.arrow_status();
                Ok(Some(value.packed()))
            })?;
            let array = StructArray::new(
                fields.clone(),
                vec![
                    Arc::new(UInt64Array::new(fixed.values, None)) as ArrayRef,
                    Arc::new(UInt8Array::new(status.freeze(), None)),
                ],
                fixed.nulls,
            );
            Ok((Pending::Fixed(Arc::new(array)), fixed.failed))
        }
        Kind::Duration => {
            let fsp = native.as_accessor().decimal() as i8;
            let fixed = fixed::<i64>(limit, FIXED_VALUES, VALIDITY, memory, |row| {
                let duration = match staged.source(row) {
                    Source::V2(payload) => {
                        // Native writes DURATION_FLAG and the nanoseconds,
                        // then reads them with the field's fsp.
                        let nanos = decode_v2_i64(payload)?;
                        Some(Duration::from_nanos(nanos, fsp).map_err(|_| {
                            datatype_codec::Error::InvalidDataType(
                                "Failed to decode datum payload as duration".to_owned(),
                            )
                        })?)
                    }
                    Source::Datum(datum) => decode_duration_datum(datum, native)?,
                    Source::Null => None,
                    Source::Int(_) => return Err(not_stored(native)),
                };
                Ok(duration.map(|duration| duration.to_nanos()))
            })?;
            let array = DurationNanosecondArray::new(fixed.values, fixed.nulls);
            Ok((Pending::Fixed(Arc::new(array)), fixed.failed))
        }
        Kind::Bytes { classes } => Ok(variable(
            VarKind::Bytes,
            DataType::Binary,
            *classes,
            native,
            staged,
            limit,
        )),
        Kind::Json => Ok(variable(
            VarKind::Json,
            DataType::Binary,
            false,
            native,
            staged,
            limit,
        )),
        Kind::Vector { item } => Ok(variable(
            VarKind::Vector,
            DataType::List(item.clone()),
            false,
            native,
            staged,
            limit,
        )),
    }
}

fn scan_diagnostic(error: impl std::fmt::Display) -> Error {
    other_err!("TiForth scan: {}", error)
}

fn decimal_error() -> Error {
    crate::tiforth_projection::diagnostic(
        "native DECIMAL does not fit its bound precision and scale",
    )
}

/// The rows of a fixed-width column.
struct Fixed<T: arrow_buffer::ArrowNativeType> {
    values: ScalarBuffer<T>,
    nulls: Option<NullBuffer>,
    failed: Option<(usize, Error)>,
}

/// Marks rows `0..valid` valid in a fresh bitmap.
pub(super) fn set_prefix(bitmap: &mut [u8], valid: usize) {
    let (prefix, tail) = bitmap.split_at_mut(valid / 8);
    prefix.fill(0xff);
    if !valid.is_multiple_of(8) {
        tail[0] = (1u8 << (valid % 8)) - 1;
    }
}

/// Decode `limit` rows into one admitted buffer of `T`. The validity bitmap
/// is admitted at the first NULL. A stored NULL under a NOT NULL declaration
/// keeps its bit; the reader relaxes its field (`observed_schema`).
fn fixed<T: arrow_buffer::ArrowNativeType>(
    limit: usize,
    site: SiteId,
    valid_site: SiteId,
    memory: &HostMemory,
    mut value: impl FnMut(usize) -> Result<Option<T>>,
) -> Result<Fixed<T>> {
    let mut values = ScalarLayout::<T>::try_new(limit, 0)
        .and_then(|layout| layout.try_allocate(memory, site))
        .map_err(memory_error)?;
    let mut validity: Option<AdmittedBitmap> = None;
    let mut failed = None;
    for row in 0..limit {
        match value(row) {
            Ok(Some(value)) => {
                values.as_mut_slice()[row] = value;
                if let Some(map) = &mut validity {
                    map.as_mut_bytes()[row / 8] |= 1 << (row % 8);
                }
            }
            Ok(None) => {
                if validity.is_none() {
                    let map = BitmapLayout::try_new(limit, 0)
                        .and_then(|layout| layout.try_allocate(memory, valid_site))
                        .map_err(memory_error)?;
                    set_prefix(validity.insert(map).as_mut_bytes(), row);
                }
            }
            Err(error) => {
                failed = Some((row, error));
                break;
            }
        }
    }
    Ok(Fixed {
        values: values.freeze(),
        nulls: validity.map(|map| NullBuffer::new(map.freeze())),
        failed,
    })
}

fn ints<T: IntegerWord>(
    native: &FieldType,
    staged: &Staged,
    limit: usize,
    range: Option<IntRange>,
    memory: &HostMemory,
) -> Result<(Pending, Option<(usize, Error)>)> {
    let fixed = fixed::<T::Native>(limit, INT_VALUES, INT_VALIDITY, memory, |row| {
        let word = match staged.source(row) {
            // `write_v2_as_datum` and `decode_int_datum` in one step.
            Source::V2(payload) => match decode_v2_int_word(payload, native) {
                Some(word) => Some(word?),
                None => return Err(not_stored(native)),
            },
            Source::Datum(datum) => decode_int_datum(datum)?,
            Source::Null => None,
            Source::Int(word) => Some(word),
        };
        match (word, range) {
            // Never narrow a word the declaration cannot hold.
            (Some(word), Some(range)) if !range.contains(word) => Err(range.error(word)),
            (word, _) => Ok(word.map(T::store)),
        }
    })?;
    let array = PrimitiveArray::<T>::new(fixed.values, fixed.nulls);
    Ok((Pending::Fixed(Arc::new(array)), fixed.failed))
}

fn real(native: &FieldType, source: Source<'_>) -> Result<Option<Real>> {
    Ok(match source {
        Source::V2(payload) => {
            // Native copies the payload after FLOAT_FLAG.
            let mut payload = payload;
            let mut value = payload.read_datum_payload_f64()?;
            if native.as_accessor().tp() == FieldTypeTp::Float {
                value = f64::from(value as f32);
            }
            // NaN is NULL.
            Real::new(value).ok()
        }
        Source::Datum(datum) => decode_real_datum(datum, native)?,
        Source::Null => None,
        Source::Int(_) => return Err(not_stored(native)),
    })
}

fn decimal(native: &FieldType, source: Source<'_>) -> Result<Option<Decimal>> {
    Ok(match source {
        // Native copies the payload after DECIMAL_FLAG.
        Source::V2(payload) => {
            let mut payload = payload;
            Some(payload.read_datum_payload_decimal()?)
        }
        Source::Datum(datum) => decode_decimal_datum(datum)?,
        Source::Null => None,
        Source::Int(_) => return Err(not_stored(native)),
    })
}

/// DECIMAL as TiKV's working value: 40-byte `DecimalIntermediate` words.
fn words(
    native: &FieldType,
    staged: &Staged,
    limit: usize,
    memory: &HostMemory,
) -> Result<(Pending, Option<(usize, Error)>)> {
    const WIDTH: usize = DecimalIntermediate::WIDTH;
    let mut values = ScalarLayout::<u8>::try_new(limit * WIDTH, 0)
        .and_then(|layout| layout.try_allocate(memory, FIXED_VALUES))
        .map_err(memory_error)?;
    let mut validity: Option<AdmittedBitmap> = None;
    let mut failed = None;
    for row in 0..limit {
        let value = decimal(native, staged.source(row)).and_then(|value| {
            value
                .map(|value| crate::tiforth_projection::working_decimal(&value))
                .transpose()
        });
        match value {
            Ok(Some(value)) => {
                values.as_mut_bytes()[row * WIDTH..(row + 1) * WIDTH]
                    .copy_from_slice(&value.encode());
                if let Some(map) = &mut validity {
                    map.as_mut_bytes()[row / 8] |= 1 << (row % 8);
                }
            }
            Ok(None) => {
                if validity.is_none() {
                    let map = BitmapLayout::try_new(limit, 0)
                        .and_then(|layout| layout.try_allocate(memory, VALIDITY))
                        .map_err(memory_error)?;
                    set_prefix(validity.insert(map).as_mut_bytes(), row);
                }
            }
            Err(error) => {
                failed = Some((row, error));
                break;
            }
        }
    }
    let nulls = validity.map(|map| NullBuffer::new(map.freeze()));
    let array = FixedSizeBinaryArray::try_new(
        WIDTH as i32,
        values.freeze().into_inner(),
        nulls,
    )
    .map_err(scan_diagnostic)?;
    Ok((Pending::Fixed(Arc::new(array)), failed))
}

fn variable(
    kind: VarKind,
    data_type: DataType,
    classes: bool,
    native: &FieldType,
    staged: &Staged,
    limit: usize,
) -> (Pending, Option<(usize, Error)>) {
    let mut cells = Vec::with_capacity(limit);
    let mut classes = classes.then(|| Vec::with_capacity(limit));
    let mut failed = None;
    let mut scratch = Vec::new();
    for row in 0..limit {
        let source = staged.source(row);
        let (start, _) = staged.span(row);
        match cell(kind, native, source, start, &mut scratch) {
            Ok(cell) => {
                if let Some(classes) = &mut classes {
                    classes.push(class(source));
                }
                cells.push(cell);
            }
            Err(error) => {
                failed = Some((row, error));
                break;
            }
        }
    }
    let column = VarColumn {
        kind,
        data_type,
        cells,
        classes,
    };
    (Pending::Var(column), failed)
}

fn check_dimension(lanes: usize) -> Result<()> {
    if lanes > usize::from(MAX_VECTOR_FLOAT32_DIMENSION) {
        return Err(crate::tiforth_projection::diagnostic(
            "native vector dimension exceeds TiForth domain",
        ));
    }
    Ok(())
}

/// Where the bytes of one variable-width cell are. `start` is the cell's
/// offset in the staged bytes.
fn cell(
    kind: VarKind,
    native: &FieldType,
    source: Source<'_>,
    start: usize,
    scratch: &mut Vec<u8>,
) -> Result<VarCell> {
    Ok(match (kind, source) {
        (_, Source::Null) => VarCell::Null,
        (_, Source::Int(_)) => return Err(not_stored(native)),
        // Compact bytes of the payload, read back whole.
        (VarKind::Bytes, Source::V2(payload)) => VarCell::Staged {
            code: None,
            start,
            end: start + payload.len(),
        },
        (VarKind::Bytes, Source::Datum(datum)) => match decode_bytes_datum(datum)? {
            Some(bytes) => VarCell::Owned(bytes),
            None => VarCell::Null,
        },
        // The TiForth cell is the type code and the value the frame holds;
        // bytes after the frame are not part of it.
        (VarKind::Json, Source::V2(payload)) => {
            let mut reader = payload;
            let (code, len) = reader
                .read_json_ref()
                .map(|json| (json.get_type() as u8, json.value().len()))
                .map_err(|_| {
                    datatype_codec::Error::InvalidDataType(
                        "Failed to decode datum payload as json".to_owned(),
                    )
                })?;
            VarCell::Staged {
                code: Some(code),
                start: start + 1,
                end: start + 1 + len,
            }
        }
        (VarKind::Json, Source::Datum(datum)) => match decode_json_datum(datum)? {
            Some(json) => {
                let json = json.as_ref();
                let mut cell = Vec::with_capacity(1 + json.value().len());
                cell.push(json.get_type() as u8);
                cell.extend_from_slice(json.value());
                VarCell::Owned(cell)
            }
            None => VarCell::Null,
        },
        // A u32 lane count, then the lanes.
        (VarKind::Vector, Source::V2(payload)) => {
            let mut reader = payload;
            let lanes = reader
                .read_vector_float32_ref()
                .map(|vector| vector.len())
                .map_err(|_| {
                    datatype_codec::Error::InvalidDataType(
                        "Failed to decode datum payload as vectorFloat32".to_owned(),
                    )
                })?;
            check_dimension(lanes)?;
            let start = if lanes == 0 { start } else { start + 4 };
            VarCell::Staged {
                code: None,
                start,
                end: start + 4 * lanes,
            }
        }
        (VarKind::Vector, Source::Datum(datum)) => match decode_vector_float32_datum(datum)? {
            Some(vector) => {
                let vector = vector.as_ref();
                check_dimension(vector.len())?;
                scratch.clear();
                scratch.write_vector_float32(vector)?;
                VarCell::Owned(scratch.get(4..).unwrap_or_default().to_vec())
            }
            None => VarCell::Null,
        },
    })
}

/// Whether compact bytes frame exactly the rest of the datum.
fn compact(mut body: &[u8]) -> bool {
    body.read_var_i64()
        .ok()
        .and_then(|len| usize::try_from(len).ok())
        == Some(body.len())
}

/// The flag of the datum native's raw column holds: compact bytes for a row
/// v2 payload, NULL, or the stored datum's.
fn class(source: Source<'_>) -> u8 {
    match source {
        Source::V2(_) => datum::COMPACT_BYTES_FLAG,
        Source::Null => datum::NIL_FLAG,
        Source::Datum([datum::NIL_FLAG]) => datum::NIL_FLAG,
        Source::Datum([datum::COMPACT_BYTES_FLAG, body @ ..]) if compact(body) => {
            datum::COMPACT_BYTES_FLAG
        }
        Source::Datum(_) | Source::Int(_) => OTHER_CLASS,
    }
}

impl VarColumn {
    /// The bytes (vector lanes) of one cell.
    fn units(&self, row: usize) -> usize {
        let bytes = match &self.cells[row] {
            VarCell::Null => 0,
            VarCell::Staged { code, start, end } => usize::from(code.is_some()) + (end - start),
            VarCell::Owned(cell) => cell.len(),
        };
        if self.kind == VarKind::Vector {
            bytes / 4
        } else {
            bytes
        }
    }

    /// An empty array of this column.
    pub(super) fn empty(&self) -> ArrayRef {
        arrow_array::new_empty_array(&self.data_type)
    }

    /// The Arrow array of rows `start..start + len`.
    pub(super) fn build(
        &self,
        staged: &Staged,
        start: usize,
        len: usize,
        memory: &HostMemory,
    ) -> Result<ArrayRef> {
        let cells = &self.cells[start..start + len];
        let units: usize = (start..start + len).map(|row| self.units(row)).sum();
        let too_large = || other_err!("TiForth scan: variable-width page exceeds i32 offsets");
        let mut offsets = ScalarLayout::<i32>::try_new(len + 1, 0)
            .and_then(|layout| layout.try_allocate(memory, OFFSETS))
            .map_err(memory_error)?;
        let mut validity = cells
            .iter()
            .any(|cell| matches!(cell, VarCell::Null))
            .then(|| {
                BitmapLayout::try_new(len, 0)
                    .and_then(|layout| layout.try_allocate(memory, VALIDITY))
            })
            .transpose()
            .map_err(memory_error)?;
        // Bytes, or the little-endian lanes, in cell order.
        let mut payload = ScalarLayout::<u8>::try_new(
            if self.kind == VarKind::Vector {
                units * 4
            } else {
                units
            },
            0,
        )
        .and_then(|layout| layout.try_allocate(memory, PAYLOAD))
        .map_err(memory_error)?;
        {
            let out = payload.as_mut_bytes();
            let ends = offsets.as_mut_slice();
            let unit = if self.kind == VarKind::Vector { 4 } else { 1 };
            let mut end = 0;
            for (index, cell) in cells.iter().enumerate() {
                match cell {
                    VarCell::Null => {}
                    VarCell::Staged {
                        code,
                        start,
                        end: stop,
                    } => {
                        if let Some(code) = code {
                            out[end] = *code;
                            end += 1;
                        }
                        let bytes = staged.bytes(*start, *stop);
                        out[end..end + bytes.len()].copy_from_slice(bytes);
                        end += bytes.len();
                    }
                    VarCell::Owned(bytes) => {
                        out[end..end + bytes.len()].copy_from_slice(bytes);
                        end += bytes.len();
                    }
                }
                if !matches!(cell, VarCell::Null) {
                    if let Some(map) = &mut validity {
                        map.as_mut_bytes()[index / 8] |= 1 << (index % 8);
                    }
                }
                ends[index + 1] = i32::try_from(end / unit).map_err(|_| too_large())?;
            }
        }
        let nulls = validity.map(|map| NullBuffer::new(map.freeze()));
        match self.kind {
            VarKind::Bytes | VarKind::Json => {
                let array: BinaryArray = offsets
                    .try_into_binary(payload.freeze().into_inner(), nulls)
                    .map_err(scan_diagnostic)?;
                Ok(Arc::new(array))
            }
            VarKind::Vector => {
                let DataType::List(item) = &self.data_type else {
                    return Err(scan_diagnostic("unexpected vector type"));
                };
                let lanes = lanes(payload.freeze().into_inner(), units, memory)?;
                let array = ListArray::try_new(
                    item.clone(),
                    OffsetBuffer::new(offsets.freeze()),
                    Arc::new(Float32Array::new(lanes, None)),
                    nulls,
                )
                .map_err(scan_diagnostic)?;
                Ok(Arc::new(array))
            }
        }
    }
}

/// Little-endian f32 lanes as Arrow's native f32 values.
fn lanes(bytes: Buffer, count: usize, memory: &HostMemory) -> Result<ScalarBuffer<f32>> {
    if cfg!(target_endian = "little") {
        return Ok(ScalarBuffer::new(bytes, 0, count));
    }
    let mut values = ScalarLayout::<f32>::try_new(count, 0)
        .and_then(|layout| layout.try_allocate(memory, PAYLOAD))
        .map_err(memory_error)?;
    for (value, lane) in values
        .as_mut_slice()
        .iter_mut()
        .zip(bytes.as_slice().chunks_exact(4))
    {
        *value = f32::from_le_bytes(lane.try_into().expect("f32 width"));
    }
    Ok(values.freeze())
}

/// Arrow pages over rows `0..limit` in which no variable-width column holds
/// more than `max` bytes (vector lanes). A single cell above `max` ends the
/// pages before its row, with its error.
pub(super) fn split(
    columns: &[&VarColumn],
    limit: usize,
    max: usize,
) -> (Vec<(usize, usize)>, Option<(usize, Error)>) {
    let mut parts = Vec::with_capacity(1);
    let mut start = 0;
    let mut used = vec![0usize; columns.len()];
    for row in 0..limit {
        if let Some(units) = columns
            .iter()
            .map(|column| column.units(row))
            .find(|&units| units > max)
        {
            if row > start {
                parts.push((start, row - start));
            }
            let error = other_err!(
                "TiForth scan: a cell of {} bytes exceeds the Arrow offsets of a page",
                units
            );
            if parts.is_empty() {
                parts.push((0, 0));
            }
            return (parts, Some((row, error)));
        }
        if columns
            .iter()
            .zip(&used)
            .any(|(column, &used)| used + column.units(row) > max)
        {
            parts.push((start, row - start));
            start = row;
            used.iter_mut().for_each(|used| *used = 0);
        }
        for (column, used) in columns.iter().zip(&mut used) {
            *used += column.units(row);
        }
    }
    parts.push((start, limit - start));
    (parts, None)
}
