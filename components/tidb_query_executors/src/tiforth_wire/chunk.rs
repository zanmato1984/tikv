// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! TypeChunk: one complete column per output offset, covering every page of
//! the runner iteration in order. The layout is native `Column` written by
//! `ChunkColumnEncoder::write_chunk_column`: u32 length, u32 NULL count, the
//! validity bitmap only when a NULL exists (LSB first, 1 = valid, trailing
//! bits zero, the bit order of Arrow validity), then `length + 1` i64
//! offsets for a variable-width column, then the data. A NULL fixed-width
//! slot is zero bytes and a NULL variable-width slot is empty, whatever
//! Arrow holds under it.

use arrow_array::{Array, BinaryArray, PrimitiveArray};
use arrow_buffer::NullBuffer;
use tidb_query_common::Result;
use tidb_query_datatype::codec::{
    chunk::ChunkColumnEncoder,
    mysql::{DecimalEncoder, DurationEncoder, TimeEncoder, VectorFloat32Encoder},
};
use tikv_util::buffer_vec::BufferVec;
use tipb::FieldType;

use super::*;

/// The response is little-endian. The bulk copies need the same order in
/// memory; elsewhere each value is converted.
const LITTLE_ENDIAN: bool = cfg!(target_endian = "little");

impl ResponseEncoder {
    /// Append one chunk column per output offset; an offset may repeat.
    /// `ctx` is the request's: it decodes the stored TIMESTAMP cells of a scan
    /// slot only the response reads, as native's raw chunk encoder does.
    pub(crate) fn encode_chunk(
        &self,
        output: &ArrowOutput,
        schema: &[FieldType],
        ctx: &mut EvalContext,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        self.check_pages(output)
            .and_then(|()| {
                self.offsets
                    .iter()
                    .try_for_each(|&slot| match &self.columns[slot] {
                        Some(column) => column.append_chunk(output, out),
                        None => stored_chunk(output, slot, &schema[slot], ctx, out),
                    })
            })
            .map_err(|error| output.precede(error, schema))
    }
}

/// The chunk column of a scan slot only the response reads, built from its
/// stored datums as native builds it from a raw column
/// (`Column::from_raw_datums`).
fn stored_chunk(
    output: &ArrowOutput,
    slot: usize,
    native: &FieldType,
    ctx: &mut EvalContext,
    out: &mut Vec<u8>,
) -> Result<()> {
    let mut datums = BufferVec::new();
    let mut datum = Vec::new();
    for page in &output.pages {
        let stored = page.stored.as_ref().ok_or_else(|| {
            other_err!("TiForth response: no stored cells for result slot {}", slot)
        })?;
        let cells = stored.slot(slot).ok_or_else(|| {
            other_err!("TiForth response: no stored cells for result slot {}", slot)
        })?;
        for row in RowIter::new(page.batch.num_rows(), page.rows()) {
            datum.clear();
            cells.write_datum(stored.first + row, native, &mut datum)?;
            datums.push(&datum);
        }
    }
    let rows: Vec<usize> = (0..datums.len()).collect();
    let column = Column::from_raw_datums(native, &datums, &rows, ctx)?;
    out.write_chunk_column(&column)?;
    Ok(())
}

impl WireColumn {
    fn append_chunk(&self, output: &ArrowOutput, out: &mut Vec<u8>) -> Result<()> {
        let width = self.chunk_width()?;
        if self.kind == CellKind::Null {
            null_column(output.rows(), out);
            return Ok(());
        }
        let mut pages = output
            .pages
            .iter()
            .map(|page| Ok((self.view(&page.batch)?, page.rows())))
            .collect::<Result<SmallVec<[_; 4]>>>()?;
        let (mut rows, mut nulls) = (0, 0);
        for (view, selected) in &pages {
            match selected {
                None => {
                    rows += view.array.len();
                    nulls += view.array.null_count();
                }
                Some(selected) => {
                    rows += selected.len();
                    nulls += selected
                        .iter()
                        .filter(|&&row| view.is_null(row as usize))
                        .count();
                }
            }
        }
        // Native `Column` counts in usize and writes both counts as u32.
        out.extend_from_slice(&(rows as u32).to_le_bytes());
        out.extend_from_slice(&(nulls as u32).to_le_bytes());
        if nulls > 0 {
            validity(&pages, rows, out);
        }
        match width {
            Some(width) => {
                out.reserve(rows * width);
                for (view, selected) in &mut pages {
                    self.fixed(view, *selected, width, out)?;
                }
            }
            None => {
                // i64 offsets over all pages: the total may pass i32::MAX
                // even though each page's Arrow offsets are i32.
                out.reserve((rows + 1) * size_of::<i64>());
                out.extend_from_slice(&0i64.to_le_bytes());
                let mut end = 0;
                for (view, selected) in &mut pages {
                    let len = view.array.len();
                    push_offsets(
                        out,
                        &mut end,
                        RowIter::new(len, *selected).map(|row| view.var_len(row)),
                    )?;
                }
                out.reserve(end as usize);
                for (view, selected) in &mut pages {
                    view.var_data(*selected, out)?;
                }
            }
        }
        Ok(())
    }

    fn fixed(
        &self,
        view: &mut View<'_>,
        selected: Rows<'_>,
        width: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let nulls = view.array.nulls();
        match (view.values, selected) {
            // The 64-bit words are the response bytes. Copy them, then zero
            // the NULL slots.
            (Values::Int(Ints::Int64(array)), None) if LITTLE_ENDIAN => {
                copy_fixed(out, array.values().inner().as_slice(), 8, nulls);
            }
            (Values::Int(Ints::UInt64(array)), None) if LITTLE_ENDIAN => {
                copy_fixed(out, array.values().inner().as_slice(), 8, nulls);
            }
            (Values::Int(ints), _) => match ints {
                Ints::Int8(array) => words(array, selected, out),
                Ints::Int16(array) => words(array, selected, out),
                Ints::Int32(array) => words(array, selected, out),
                Ints::Int64(array) => words(array, selected, out),
                Ints::UInt8(array) => words(array, selected, out),
                Ints::UInt16(array) => words(array, selected, out),
                Ints::UInt32(array) => words(array, selected, out),
                Ints::UInt64(array) => words(array, selected, out),
            },
            // Under the field's own width a real is its Arrow bytes. The
            // write-back still rejects a NaN in a valid row (`Real::new`).
            (Values::F64(array), None) if width == 8 && LITTLE_ENDIAN => {
                for (row, &value) in array.values().iter().enumerate() {
                    if value.is_nan() && array.is_valid(row) {
                        crate::tiforth_projection::real(value)?;
                    }
                }
                copy_fixed(out, array.values().inner().as_slice(), 8, nulls);
            }
            (Values::F32(array), None) if width == 4 && LITTLE_ENDIAN => {
                for (row, &value) in array.values().iter().enumerate() {
                    if value.is_nan() && array.is_valid(row) {
                        crate::tiforth_projection::real(f64::from(value))?;
                    }
                }
                copy_fixed(out, array.values().inner().as_slice(), 4, nulls);
            }
            _ => {
                for row in RowIter::new(view.array.len(), selected) {
                    match view.value(row)? {
                        Some(value) => write_fixed(value, width, out)?,
                        None => out.resize(out.len() + width, 0),
                    }
                }
            }
        }
        Ok(())
    }
}

impl View<'_> {
    /// The bytes of one variable-width cell; zero for NULL. A JSON cell is
    /// checked here, before any data is written.
    fn var_len(&self, row: usize) -> Result<usize> {
        if self.is_null(row) {
            return Ok(0);
        }
        Ok(match self.values {
            Values::Bytes(array) => array.value(row).len(),
            Values::Json(array) => {
                let cell = array.value(row);
                json_cell(cell)?;
                cell.len()
            }
            Values::EnumSet(array) => array.value(row).len(),
            Values::Bit(array, bytes) => {
                bit_number(array.value(row))?;
                bytes
            }
            Values::Vector(list, lanes) => vector(list, lanes, row)?.encoded_len(),
            _ => {
                return Err(other_err!(
                    "TiForth response: fixed-width value in a variable slot"
                ));
            }
        })
    }

    fn var_data(&self, selected: Rows<'_>, out: &mut Vec<u8>) -> Result<()> {
        match self.values {
            // A valid BinaryJSON cell is the native chunk cell
            // (`JsonEncoder::write_json`: type code, then value).
            Values::Bytes(array) | Values::Json(array) | Values::EnumSet(array) => {
                copy_binary(array, selected, out)
            }
            Values::Bit(array, bytes) => {
                for row in RowIter::new(array.len(), selected) {
                    if array.is_valid(row) {
                        let bits = bit_number(array.value(row))?.to_be_bytes();
                        out.extend_from_slice(&bits[bits.len() - bytes..]);
                    }
                }
            }
            Values::Vector(list, lanes) => {
                for row in RowIter::new(list.len(), selected) {
                    if list.is_valid(row) {
                        out.write_vector_float32(vector(list, lanes, row)?)?;
                    }
                }
            }
            _ => {
                return Err(other_err!(
                    "TiForth response: fixed-width value in a variable slot"
                ));
            }
        }
        Ok(())
    }
}

/// A variable-width column of `rows` NULLs, as native writes the type NULL.
fn null_column(rows: usize, out: &mut Vec<u8>) {
    let nulls = rows as u32;
    out.extend_from_slice(&nulls.to_le_bytes());
    out.extend_from_slice(&nulls.to_le_bytes());
    let validity = rows.div_ceil(8);
    let offsets = (rows + 1) * size_of::<i64>();
    out.resize(out.len() + validity + offsets, 0);
}

/// One fixed-width cell as native `Column::from_vector_value` appends it.
fn write_fixed(value: Value<'_>, width: usize, out: &mut Vec<u8>) -> Result<()> {
    match value {
        Value::Int(word) => out.extend_from_slice(&word.to_le_bytes()),
        // A FLOAT slot holds an f32 (`Column::append_f32`).
        Value::Real(value) if width == 4 => out.extend_from_slice(&(value as f32).to_le_bytes()),
        Value::Real(value) => out.extend_from_slice(&value.to_le_bytes()),
        Value::Decimal(value) => out.write_decimal_to_chunk(&value)?,
        Value::Time(value) => out.write_time(value)?,
        Value::Duration(value) => out.write_duration_to_chunk(value)?,
        Value::Bytes(_) | Value::Json(_) | Value::Number(_) | Value::Vector(_) => {
            return Err(other_err!(
                "TiForth response: variable-width value in a fixed slot"
            ));
        }
    }
    Ok(())
}

/// The 64-bit word of each selected integer, NULL as zero.
fn words<T: IntegerWord>(array: &PrimitiveArray<T>, selected: Rows<'_>, out: &mut Vec<u8>) {
    for row in RowIter::new(array.len(), selected) {
        let word = if array.is_null(row) {
            0
        } else {
            T::word(array.value(row))
        };
        out.extend_from_slice(&word.to_le_bytes());
    }
}

/// Copy a page of fixed-width values, then zero its NULL slots.
fn copy_fixed(out: &mut Vec<u8>, bytes: &[u8], width: usize, nulls: Option<&NullBuffer>) {
    let start = out.len();
    out.extend_from_slice(bytes);
    if let Some(nulls) = nulls.filter(|nulls| nulls.null_count() > 0) {
        for (row, valid) in nulls.iter().enumerate() {
            if !valid {
                out[start + row * width..start + (row + 1) * width].fill(0);
            }
        }
    }
}

/// Append the i64 end offset of each cell. `end` carries the running total
/// across pages.
fn push_offsets(
    out: &mut Vec<u8>,
    end: &mut u64,
    lengths: impl Iterator<Item = Result<usize>>,
) -> Result<()> {
    for len in lengths {
        *end += len? as u64;
        out.extend_from_slice(&(*end as i64).to_le_bytes());
    }
    Ok(())
}

/// Copy the valid cells of a Binary page. Without a selection, each run of
/// valid rows is one copy: a NULL slot may cover bytes, which stay out.
fn copy_binary(array: &BinaryArray, selected: Rows<'_>, out: &mut Vec<u8>) {
    match (selected, array.nulls()) {
        (None, None) => out.extend_from_slice(cells(array, 0, array.len())),
        (None, Some(nulls)) => {
            for (start, end) in nulls.valid_slices() {
                out.extend_from_slice(cells(array, start, end));
            }
        }
        (Some(rows), _) => {
            for &row in rows {
                if array.is_valid(row as usize) {
                    out.extend_from_slice(array.value(row as usize));
                }
            }
        }
    }
}

/// The bytes of rows `start..end` of a Binary page, NULL slots included.
fn cells(array: &BinaryArray, start: usize, end: usize) -> &[u8] {
    let offsets = array.value_offsets();
    &array.value_data()[offsets[start] as usize..offsets[end] as usize]
}

/// Append the validity bitmap of `rows` rows across the pages.
fn validity(pages: &[(View<'_>, Rows<'_>)], rows: usize, out: &mut Vec<u8>) {
    let start = out.len();
    out.resize(start + rows.div_ceil(8), 0);
    let bits = &mut out[start..];
    let mut at = 0;
    for (view, selected) in pages {
        let nulls = view.array.nulls();
        match selected {
            None => {
                let len = view.array.len();
                match nulls {
                    None => set_ones(bits, at, len),
                    Some(nulls) => copy_bits(bits, at, nulls.validity(), nulls.offset(), len),
                }
                at += len;
            }
            Some(selected) => {
                for &row in selected.iter() {
                    if nulls.is_none_or(|nulls| nulls.is_valid(row as usize)) {
                        set_bit(bits, at);
                    }
                    at += 1;
                }
            }
        }
    }
}

fn set_bit(bits: &mut [u8], at: usize) {
    bits[at / 8] |= 1 << (at % 8);
}

fn set_ones(bits: &mut [u8], mut at: usize, mut len: usize) {
    while len > 0 && !at.is_multiple_of(8) {
        set_bit(bits, at);
        at += 1;
        len -= 1;
    }
    let bytes = len / 8;
    bits[at / 8..at / 8 + bytes].fill(u8::MAX);
    at += bytes * 8;
    for bit in at..at + len % 8 {
        set_bit(bits, bit);
    }
}

/// Copy `len` validity bits from bit `offset` of `source` to bit `at`.
fn copy_bits(bits: &mut [u8], at: usize, source: &[u8], offset: usize, len: usize) {
    if at.is_multiple_of(8) && offset.is_multiple_of(8) {
        // Byte aligned: one copy, then clear the bits past the last row.
        let bytes = len.div_ceil(8);
        let target = &mut bits[at / 8..at / 8 + bytes];
        target.copy_from_slice(&source[offset / 8..offset / 8 + bytes]);
        if !len.is_multiple_of(8) {
            target[bytes - 1] &= (1u8 << (len % 8)) - 1;
        }
        return;
    }
    for bit in 0..len {
        let from = offset + bit;
        if source[from / 8] & (1 << (from % 8)) != 0 {
            set_bit(bits, at + bit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_past_i32_keep_their_i64_width() {
        let mut out = Vec::new();
        let mut end = 0;
        let len = i32::MAX as usize;
        push_offsets(&mut out, &mut end, [Ok(len), Ok(0)].into_iter()).unwrap();
        // The second page continues from the first.
        push_offsets(&mut out, &mut end, [Ok(9), Ok(len)].into_iter()).unwrap();
        let offsets: Vec<_> = out
            .chunks_exact(8)
            .map(|word| i64::from_le_bytes(word.try_into().unwrap()))
            .collect();
        let max = i64::from(i32::MAX);
        assert_eq!(offsets, [max, max, max + 9, 2 * max + 9]);
    }

    #[test]
    fn validity_bits_copy_shift_and_mask() {
        // Source bits 0b1011_0110 0b0000_0101 from bit 2, eight bits long.
        let source = [0b1011_0110, 0b0000_0101];
        for at in [0, 3, 8] {
            let mut bits = [0u8; 3];
            copy_bits(&mut bits, at, &source, 2, 8);
            let copied: Vec<_> = (0..8)
                .map(|bit| bits[(at + bit) / 8] & (1 << ((at + bit) % 8)) != 0)
                .collect();
            let expected: Vec<_> = (2..10)
                .map(|bit| source[bit / 8] & (1 << (bit % 8)) != 0)
                .collect();
            assert_eq!(copied, expected, "at {at}");
            let set = bits.iter().map(|byte| byte.count_ones()).sum::<u32>();
            assert_eq!(set, expected.iter().filter(|&&bit| bit).count() as u32);
        }
        // Aligned copies mask the source bits past the last row.
        let mut bits = [0u8; 2];
        copy_bits(&mut bits, 8, &[0xff], 0, 3);
        assert_eq!(bits, [0, 0b111]);
        let mut bits = [0u8; 3];
        set_ones(&mut bits, 5, 13);
        assert_eq!(bits, [0b1110_0000, 0xff, 0b11]);
    }
}
