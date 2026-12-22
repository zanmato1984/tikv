// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Scan columns decoded straight into TiForth's Arrow layout.
//!
//! When every executor that reads a scan column is a TiForth stage, or the
//! response encoder above a chain of TiForth Selections (`tiforth_direct`),
//! the scan hands that column over as Arrow instead of a TiKV column. It
//! works in two phases:
//!
//! - Phase A runs in the scan loop ([`ArrowSink`]). It stages each claimed
//!   cell's storage bytes as they are: a row v2 payload, a v1 value datum, a
//!   common handle or index key datum, the column default, NULL, or an integer
//!   word (the integer handle, a table or partition id, the commit ts). This is
//!   storage read, as native's raw fill, and it raises the errors native's fill
//!   raises: the width of a row v2 integer, date or time payload, a missing NOT
//!   NULL value, a corrupt key.
//! - Phase B runs when the scan publishes the page ([`ScanSink::publish`]). It
//!   converts the staged page to Arrow column by column. This is the one
//!   inbound boundary conversion: it is timed with two clock reads per page and
//!   recorded as the `in` boundary receipt. Every value goes through the
//!   decoder native's consumers use on the same datum (`decode_*_datum`, or the
//!   payload reader the datum written from a v2 payload reaches), with the
//!   scan's `EvalContext`, so values, errors and warnings (time zone, SQL mode)
//!   are native's. The value is then laid out as the stage-side import laid it
//!   out.
//!
//! A slot the response encoder outputs but no TiForth stage reads is staged
//! and not decoded: the encoder writes its stored cells as native writes a
//! raw column ([`Staged::write_datum`]).
//!
//! Errors keep native's order. A phase-A error at row j ends the scan as
//! native's does, with rows before it. Phase B decodes those rows; a decode
//! error at row k publishes rows before k and reports k's error, unless
//! phase A failed, whose error native's consumers would report instead.
//!
//! Differences from native's lazy decode, all needing corrupt data:
//!
//! - Decoding is eager: a corrupt cell fails the page even when a Selection or
//!   LIMIT later drops its row.
//! - A stored integer outside its declared width (TINYINT through INT, and
//!   MEDIUMINT's 24 bits in Int32 storage) fails the decode; native passes the
//!   64-bit word on. Nothing is truncated.
//! - A civil value TiForth's calendar rejects (a year above 9999, an hour above
//!   23) fails the decode; native's DATE and DATETIME decode is unchecked.
//! - A Binary, JSON or vector column holds at most `i32::MAX` bytes (lanes) per
//!   Arrow page: a larger scan page is split into several Arrow pages over the
//!   same rows, and a single cell above it fails.

mod decode;
mod gather;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use arrow_array::ArrayRef;
use arrow_schema::{DataType, Field, FieldRef, Fields, TimeUnit};
pub(crate) use gather::gather;
use tidb_query_common::{Result, error::Error};
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeTp,
    codec::{
        batch::LazyBatchColumnVec,
        datum,
        datum_codec::EvaluableDatumEncoder,
        row::v2::{V1CompatibleEncoder, decode_v2_i64, decode_v2_u64},
    },
    expr::EvalContext,
};
use tiforth_memory::{HostMemory, HostVec, MemoryError, SiteId};
use tiforth_types::{
    DecimalIntermediate, DecimalIntermediateLayout, IntegerStorage, binary_json::JsonEncoding,
};
use tipb::FieldType;

use crate::{
    interface::BatchExecuteResult,
    runner::{BoundaryReceipt, RouteCapture},
    tiforth_direct::{Claims, DirectColumns, DirectPage, Part},
    tiforth_field::TIKV_CARRIERS,
};

/// Integer values decoded from storage (row format or index key).
pub(crate) const INT_VALUES: SiteId = SiteId::host(0x4b0b);
/// Their validity.
pub(crate) const INT_VALIDITY: SiteId = SiteId::host(0x4b0c);
/// Fixed-width non-integer values: Float32, Float64, TIME nanoseconds, civil
/// packed words, DECIMAL words and coefficients.
pub(crate) const FIXED_VALUES: SiteId = SiteId::host(0x4b14);
/// Civil status bytes.
pub(crate) const CIVIL_STATUS: SiteId = SiteId::host(0x4b15);
/// Validity of the non-integer columns.
pub(crate) const VALIDITY: SiteId = SiteId::host(0x4b16);
/// Variable-width offsets (Binary, JSON, vector).
pub(crate) const OFFSETS: SiteId = SiteId::host(0x4b17);
/// Variable-width payload (bytes, JSON) and vector lanes.
pub(crate) const PAYLOAD: SiteId = SiteId::host(0x4b18);
/// Phase-A staging of the stored cells.
pub(crate) const STAGING: SiteId = SiteId::host(0x4b19);

/// The most bytes (vector lanes) one Arrow page of a variable-width column
/// holds: TiForth's Binary and List carriers use i32 offsets.
const PART_LIMIT: usize = i32::MAX as usize;

/// Receives the scan columns a TiForth chain reads as Arrow, cell by cell in
/// the scan loop (phase A), and converts each page at its end (phase B).
///
/// The native column of a claimed slot holds an empty raw entry per row,
/// filled in bulk ([`ArrowSink::fill_placeholders`]); nothing native reads
/// it.
pub trait ArrowSink: Send + 'static {
    /// Whether scan column `slot` is staged here instead of a TiKV column.
    fn claims(&self, slot: usize) -> bool;

    /// A page of at most `capacity` rows starts.
    fn begin_page(&mut self, capacity: usize);

    /// A row v2 non-NULL payload.
    fn push_v2(&mut self, slot: usize, payload: &[u8]) -> Result<()>;

    /// A v1 value datum, or a common handle or index key datum.
    fn push_datum(&mut self, slot: usize, datum: &[u8]) -> Result<()>;

    /// The default value datum of a column missing from the row.
    fn push_default(&mut self, slot: usize, datum: &[u8]) -> Result<()>;

    /// A stored NULL.
    fn push_null(&mut self, slot: usize) -> Result<()>;

    /// An integer word: the integer handle, a table or partition id, or the
    /// commit ts.
    fn push_int(&mut self, slot: usize, word: i64) -> Result<()>;

    /// The datum staged last for `slot`, when its last cell is a datum (an
    /// index key column awaiting its restored value).
    fn last_datum(&self, slot: usize) -> Option<&[u8]>;

    /// Replace the cell staged last for `slot` by a restored value, which
    /// native writes as a row v2 payload.
    fn restore_last(&mut self, slot: usize, payload: &[u8]) -> Result<()>;

    /// Give each claimed column of `columns` one empty raw entry per row,
    /// for the first `rows` rows.
    fn fill_placeholders(&self, columns: &mut LazyBatchColumnVec, rows: usize);

    /// Phase B over the first `rows` rows. Returns the row whose decode failed
    /// first and its error; the page then holds the rows before it.
    fn publish(&mut self, rows: usize, ctx: &mut EvalContext) -> Option<(usize, Error)>;
}

/// The native scan: no column is claimed.
pub struct NoSink;

impl ArrowSink for NoSink {
    #[inline(always)]
    fn claims(&self, _: usize) -> bool {
        false
    }

    #[inline(always)]
    fn begin_page(&mut self, _: usize) {}

    #[inline(always)]
    fn push_v2(&mut self, _: usize, _: &[u8]) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn push_datum(&mut self, _: usize, _: &[u8]) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn push_default(&mut self, _: usize, _: &[u8]) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn push_null(&mut self, _: usize) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn push_int(&mut self, _: usize, _: i64) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn last_datum(&self, _: usize) -> Option<&[u8]> {
        None
    }

    #[inline(always)]
    fn restore_last(&mut self, _: usize, _: &[u8]) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn fill_placeholders(&self, _: &mut LazyBatchColumnVec, _: usize) {}

    #[inline(always)]
    fn publish(&mut self, _: usize, _: &mut EvalContext) -> Option<(usize, Error)> {
        None
    }
}

/// Publish a scan batch to the executor. Native expression input decoding
/// fails the whole batch if a stored cell cannot be decoded. The codec can
/// retain a physical prefix for diagnosis, but none of it is eligible for
/// evaluation. An existing phase-A error still wins.
pub(crate) fn publish_page(
    sink: &mut impl ArrowSink,
    ctx: &mut EvalContext,
    result: &mut BatchExecuteResult,
) {
    let rows = result.physical_columns.rows_len();
    if let Some((kept, error)) = sink.publish(rows, ctx) {
        for column in result.physical_columns.as_mut_slice() {
            column.truncate(kept);
        }
        result.logical_rows.clear();
        if result.is_drained.is_ok() {
            result.is_drained = Err(error);
        }
    }
    if ctx.warnings.warning_cnt > 0 {
        result.warnings.merge(&mut ctx.take_warnings());
    }
}

pub(crate) fn memory_error(error: MemoryError) -> Error {
    other_err!("TiForth scan: {}", error)
}

/// How a claimed slot reaches its readers, bound once per request.
#[derive(Clone)]
pub(crate) struct ScanTarget {
    /// The scan's declaration of the column.
    pub(crate) native: FieldType,
    /// The phase-A check of a row v2 payload.
    check: V2Check,
    /// The Arrow column phase B decodes. None: only the response encoder
    /// reads the slot, as its stored cells.
    pub(crate) decode: Option<Decoder>,
}

/// The Arrow column of a claimed slot, as its readers bind it.
#[derive(Clone)]
pub(crate) struct Decoder {
    pub(crate) field: FieldRef,
    kind: Kind,
}

#[derive(Clone, Debug)]
enum Kind {
    /// An integer at `storage`; `range` is the declared range a narrower
    /// storage must hold.
    Int {
        storage: IntegerStorage,
        range: Option<IntRange>,
    },
    F32,
    F64,
    /// DECIMAL as TiKV's working value (`DecimalIntermediate` words).
    Words,
    Decimal128 {
        precision: u8,
        scale: i8,
    },
    Decimal256 {
        precision: u8,
        scale: i8,
    },
    Civil {
        fields: Fields,
    },
    Duration,
    /// Bytes; `classes` records each row's native datum flag for the
    /// single-row read of a Selection (`unary_warning_input`).
    Bytes {
        classes: bool,
    },
    Json,
    Vector {
        item: FieldRef,
    },
}

/// The range of a declared integer narrower than 64 bits.
#[derive(Clone, Copy, Debug)]
struct IntRange {
    unsigned: bool,
    bits: u32,
}

impl IntRange {
    fn contains(self, word: i64) -> bool {
        if self.unsigned {
            (word as u64) >> self.bits == 0
        } else {
            let half = 1_i64 << (self.bits - 1);
            (-half..half).contains(&word)
        }
    }

    fn error(self, word: i64) -> Error {
        let (sign, word) = if self.unsigned {
            ("unsigned", (word as u64).to_string())
        } else {
            ("signed", word.to_string())
        };
        other_err!(
            "TiForth scan: stored value {} does not fit its declared {}-bit {} integer",
            word,
            self.bits,
            sign
        )
    }
}

/// The scan columns TiForth carries (`TIKV_CARRIERS`); every other code stays
/// a native column.
fn carried(native: &FieldType) -> Option<FieldTypeTp> {
    TIKV_CARRIERS
        .carries(&crate::tiforth_field::wire(native))
        .then(|| native.as_accessor().tp())
}

impl ScanTarget {
    /// The slot decoded into `field`, when this column decodes into its
    /// Arrow type.
    pub(crate) fn decode(native: &FieldType, field: FieldRef) -> Option<Self> {
        let tp = carried(native)?;
        let kind = Kind::bind(tp, native, &field)?;
        Some(Self {
            native: native.clone(),
            check: V2Check::of(tp, native.as_accessor().is_unsigned()),
            decode: Some(Decoder { field, kind }),
        })
    }

    /// A slot only the response encoder reads, as its stored cells.
    pub(crate) fn stored(native: &FieldType) -> Option<Self> {
        let tp = carried(native)?;
        Some(Self {
            native: native.clone(),
            check: V2Check::of(tp, native.as_accessor().is_unsigned()),
            decode: None,
        })
    }
}

impl Kind {
    fn bind(tp: FieldTypeTp, native: &FieldType, field: &Field) -> Option<Self> {
        let data_type = field.data_type();
        Some(match tp {
            FieldTypeTp::Tiny
            | FieldTypeTp::Short
            | FieldTypeTp::Int24
            | FieldTypeTp::Long
            | FieldTypeTp::LongLong => {
                let storage = IntegerStorage::from_data_type(data_type)?;
                let bits = match tp {
                    FieldTypeTp::Tiny => 8,
                    FieldTypeTp::Short => 16,
                    FieldTypeTp::Int24 => 24,
                    FieldTypeTp::Long => 32,
                    _ => 64,
                };
                // A 64-bit storage (BIGINT, or a COUNT key word) holds the
                // whole word.
                let range = (!storage.is_wide()).then_some(IntRange {
                    unsigned: native.as_accessor().is_unsigned(),
                    bits,
                });
                Kind::Int { storage, range }
            }
            FieldTypeTp::Float | FieldTypeTp::Double => match data_type {
                DataType::Float32 => Kind::F32,
                DataType::Float64 => Kind::F64,
                _ => return None,
            },
            FieldTypeTp::NewDecimal => match *data_type {
                DataType::FixedSizeBinary(width)
                    if width as usize == DecimalIntermediate::WIDTH =>
                {
                    let words = DecimalIntermediateLayout::from_arrow_field(field)
                        .ok()?
                        .is_some_and(|(layout, _)| layout == DecimalIntermediateLayout::Words);
                    if !words {
                        return None;
                    }
                    Kind::Words
                }
                DataType::Decimal128(precision, scale) => Kind::Decimal128 { precision, scale },
                DataType::Decimal256(precision, scale) => Kind::Decimal256 { precision, scale },
                _ => return None,
            },
            FieldTypeTp::Date | FieldTypeTp::DateTime | FieldTypeTp::Timestamp => match data_type {
                DataType::Struct(fields) => Kind::Civil {
                    fields: fields.clone(),
                },
                _ => return None,
            },
            FieldTypeTp::Duration => match data_type {
                DataType::Duration(TimeUnit::Nanosecond) => Kind::Duration,
                _ => return None,
            },
            FieldTypeTp::Json => {
                if data_type != &DataType::Binary
                    || JsonEncoding::from_arrow_field(field).ok()?.is_none()
                {
                    return None;
                }
                Kind::Json
            }
            FieldTypeTp::TiDbVectorFloat32 => match data_type {
                DataType::List(item) if item.data_type() == &DataType::Float32 => {
                    Kind::Vector { item: item.clone() }
                }
                _ => return None,
            },
            FieldTypeTp::VarChar
            | FieldTypeTp::VarString
            | FieldTypeTp::String
            | FieldTypeTp::TinyBlob
            | FieldTypeTp::Blob
            | FieldTypeTp::MediumBlob
            | FieldTypeTp::LongBlob => {
                if data_type != &DataType::Binary
                    || JsonEncoding::from_arrow_field(field).ok()?.is_some()
                {
                    return None;
                }
                Kind::Bytes {
                    classes: matches!(
                        tp,
                        FieldTypeTp::VarChar | FieldTypeTp::VarString | FieldTypeTp::String
                    ),
                }
            }
            _ => return None,
        })
    }
}

/// The scan-time check native's `write_v2_as_datum` applies to a row v2
/// payload: an integer, date or time payload must have a valid width.
#[derive(Clone, Copy)]
enum V2Check {
    None,
    Signed,
    Unsigned,
    /// BIGINT reads the first eight bytes of a longer payload.
    BigInt {
        unsigned: bool,
    },
}

impl V2Check {
    fn of(tp: FieldTypeTp, unsigned: bool) -> Self {
        match tp {
            FieldTypeTp::LongLong => Self::BigInt { unsigned },
            FieldTypeTp::Tiny | FieldTypeTp::Short | FieldTypeTp::Int24 | FieldTypeTp::Long => {
                if unsigned {
                    Self::Unsigned
                } else {
                    Self::Signed
                }
            }
            FieldTypeTp::Date | FieldTypeTp::DateTime | FieldTypeTp::Timestamp => Self::Unsigned,
            FieldTypeTp::Duration => Self::Signed,
            _ => Self::None,
        }
    }

    #[inline]
    fn validate(self, payload: &[u8]) -> Result<()> {
        match self {
            Self::None => {}
            Self::Signed => {
                decode_v2_i64(payload)?;
            }
            Self::Unsigned => {
                decode_v2_u64(payload)?;
            }
            Self::BigInt { unsigned } => {
                let payload = payload.get(..8).unwrap_or(payload);
                if unsigned {
                    decode_v2_u64(payload)?;
                } else {
                    decode_v2_i64(payload)?;
                }
            }
        }
        Ok(())
    }
}

const V2: u8 = 0;
const DATUM: u8 = 1;
const DEFAULT: u8 = 2;
const NULL: u8 = 3;
const INT: u8 = 4;

/// One staged cell as the native column would hold it.
#[derive(Clone, Copy)]
pub(crate) enum Source<'a> {
    /// A row v2 payload, which native writes as a datum first.
    V2(&'a [u8]),
    /// A datum: v1 value, default, common handle or index key.
    Datum(&'a [u8]),
    Null,
    /// A decoded integer word.
    Int(i64),
}

/// The stored cells of one claimed column of a page (phase A), admitted at
/// [`STAGING`].
pub(crate) struct Staged {
    tags: HostVec<u8>,
    /// The end of each cell in `bytes`.
    ends: HostVec<u64>,
    bytes: HostVec<u8>,
    /// The column's default value datum, for its `DEFAULT` cells.
    default: Vec<u8>,
    /// The rows of the page, reserved at its first cell.
    rows: usize,
}

impl Staged {
    fn new(memory: &HostMemory) -> Self {
        Self {
            tags: HostVec::new(memory.clone(), STAGING, 0),
            ends: HostVec::new(memory.clone(), STAGING, 0),
            bytes: HostVec::new(memory.clone(), STAGING, 0),
            default: Vec::new(),
            rows: 0,
        }
    }

    fn begin(&mut self, rows: usize) {
        self.tags.truncate(0);
        self.ends.truncate(0);
        self.bytes.truncate(0);
        self.rows = rows;
    }

    /// The cells staged so far.
    pub(crate) fn len(&self) -> usize {
        self.tags.len()
    }

    #[inline]
    fn push(&mut self, tag: u8, data: &[u8]) -> Result<()> {
        if self.tags.is_empty() {
            self.tags.try_reserve(self.rows).map_err(memory_error)?;
            self.ends.try_reserve(self.rows).map_err(memory_error)?;
        }
        self.bytes
            .try_extend_from_slice(data)
            .map_err(memory_error)?;
        self.ends
            .try_push(self.bytes.len() as u64)
            .map_err(memory_error)?;
        self.tags.try_push(tag).map_err(memory_error)
    }

    fn pop(&mut self) {
        if self.tags.pop().is_some() {
            self.ends.pop();
            let end = self.ends.last().map_or(0, |&end| end as usize);
            self.bytes.truncate(end);
        }
    }

    /// The byte range of cell `row` in the staged bytes.
    #[inline]
    fn span(&self, row: usize) -> (usize, usize) {
        let start = if row == 0 {
            0
        } else {
            self.ends[row - 1] as usize
        };
        (start, self.ends[row] as usize)
    }

    fn bytes(&self, start: usize, end: usize) -> &[u8] {
        &self.bytes[start..end]
    }

    /// The staged bytes of the first `rows` cells.
    fn bytes_before(&self, rows: usize) -> u64 {
        match rows {
            0 => 0,
            rows => self.ends[rows - 1],
        }
    }

    #[inline]
    pub(crate) fn source(&self, row: usize) -> Source<'_> {
        let (start, end) = self.span(row);
        let bytes = &self.bytes[start..end];
        match self.tags[row] {
            V2 => Source::V2(bytes),
            DATUM => Source::Datum(bytes),
            DEFAULT => Source::Datum(&self.default),
            INT => Source::Int(i64::from_le_bytes(bytes.try_into().unwrap_or([0; 8]))),
            _ => Source::Null,
        }
    }

    /// Append the datum native's raw column holds for cell `row`, as its
    /// TypeDefault encoder writes it: a row v2 payload through
    /// `write_v2_as_datum`, a datum as stored, NULL as `NIL_FLAG`, and an
    /// integer word as a decoded integer column writes it.
    pub(crate) fn write_datum(
        &self,
        row: usize,
        native: &FieldType,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        match self.source(row) {
            Source::V2(payload) => out.write_v2_as_datum(payload, native)?,
            Source::Datum(datum) => out.extend_from_slice(datum),
            Source::Null => out.extend_from_slice(datum::DATUM_DATA_NULL),
            Source::Int(word) => {
                out.write_evaluable_datum_int(word, native.as_accessor().is_unsigned())?
            }
        }
        Ok(())
    }
}

struct Slot {
    target: ScanTarget,
    staged: Staged,
}

/// The sink of a scan whose columns a TiForth chain reads
/// (`DirectColumns::sink`).
pub(crate) struct ScanSink {
    handle: DirectColumns,
    memory: HostMemory,
    capture: Option<RouteCapture>,
    /// The claimed slots, read from the handle at the first page.
    slots: Option<Vec<Option<Slot>>>,
    part_limit: usize,
}

impl ScanSink {
    pub(crate) fn new(
        handle: DirectColumns,
        memory: HostMemory,
        capture: Option<RouteCapture>,
    ) -> Self {
        Self {
            handle,
            memory,
            capture,
            slots: None,
            part_limit: PART_LIMIT,
        }
    }

    /// Split variable-width columns at `limit` bytes (lanes) instead of
    /// `i32::MAX`.
    #[cfg(test)]
    pub(crate) fn with_part_limit(mut self, limit: usize) -> Self {
        self.part_limit = limit;
        self
    }

    #[inline]
    fn slot(&mut self, slot: usize) -> Result<&mut Slot> {
        self.slots
            .as_mut()
            .and_then(|slots| slots.get_mut(slot))
            .and_then(Option::as_mut)
            .ok_or_else(|| other_err!("TiForth scan: column {} is not claimed", slot))
    }
}

impl ArrowSink for ScanSink {
    #[inline]
    fn claims(&self, slot: usize) -> bool {
        self.slots
            .as_ref()
            .and_then(|slots| slots.get(slot))
            .is_some_and(Option::is_some)
    }

    fn begin_page(&mut self, capacity: usize) {
        if self.slots.is_none() {
            let memory = &self.memory;
            let slots = match self.handle.claims() {
                Some(claims) => claims
                    .targets
                    .iter()
                    .map(|target| {
                        target.as_ref().map(|target| Slot {
                            target: target.clone(),
                            staged: Staged::new(memory),
                        })
                    })
                    .collect(),
                None => Vec::new(),
            };
            self.slots = Some(slots);
        }
        for slot in self.slots.iter_mut().flatten().flatten() {
            slot.staged.begin(capacity);
        }
    }

    #[inline]
    fn push_v2(&mut self, slot: usize, payload: &[u8]) -> Result<()> {
        let slot = self.slot(slot)?;
        slot.target.check.validate(payload)?;
        slot.staged.push(V2, payload)
    }

    #[inline]
    fn push_datum(&mut self, slot: usize, datum: &[u8]) -> Result<()> {
        self.slot(slot)?.staged.push(DATUM, datum)
    }

    #[inline]
    fn push_default(&mut self, slot: usize, datum: &[u8]) -> Result<()> {
        let staged = &mut self.slot(slot)?.staged;
        if staged.default.as_slice() == datum {
            return staged.push(DEFAULT, &[]);
        }
        // A scan's column has one default. A different one, while cells of
        // this page still read the old, keeps its own bytes.
        if staged.tags.contains(&DEFAULT) {
            return staged.push(DATUM, datum);
        }
        staged.default = datum.to_vec();
        staged.push(DEFAULT, &[])
    }

    #[inline]
    fn push_null(&mut self, slot: usize) -> Result<()> {
        self.slot(slot)?.staged.push(NULL, &[])
    }

    #[inline]
    fn push_int(&mut self, slot: usize, word: i64) -> Result<()> {
        self.slot(slot)?.staged.push(INT, &word.to_le_bytes())
    }

    fn last_datum(&self, slot: usize) -> Option<&[u8]> {
        let staged = &self.slots.as_ref()?.get(slot)?.as_ref()?.staged;
        let row = staged.len().checked_sub(1)?;
        match staged.source(row) {
            Source::Datum(datum) if staged.tags[row] == DATUM => Some(datum),
            _ => None,
        }
    }

    fn restore_last(&mut self, slot: usize, payload: &[u8]) -> Result<()> {
        let slot = self.slot(slot)?;
        slot.target.check.validate(payload)?;
        slot.staged.pop();
        slot.staged.push(V2, payload)
    }

    fn fill_placeholders(&self, columns: &mut LazyBatchColumnVec, rows: usize) {
        let Some(slots) = &self.slots else { return };
        for (index, slot) in slots.iter().enumerate() {
            if slot.is_some() {
                columns[index].mut_raw().push_empty_n(rows);
            }
        }
    }

    fn publish(&mut self, rows: usize, ctx: &mut EvalContext) -> Option<(usize, Error)> {
        let claims = self.handle.claims()?.clone();
        let slots = self.slots.as_mut()?;
        let timer = tikv_util::time::Instant::now();
        let converted = convert(slots, &claims, rows, ctx, &self.memory, self.part_limit);
        let ns = timer.saturating_elapsed().as_nanos() as u64;
        if let Some(capture) = &self.capture {
            if converted.page.rows() > 0 {
                capture.record_boundary(BoundaryReceipt {
                    direction: "in",
                    ns,
                    rows: converted.page.rows() as u64,
                    bytes: converted.bytes,
                });
            }
        }
        if converted.failure.is_some() {
            // This scan cannot reuse staging after a terminal decode failure.
            // Release its grants even if the parent keeps the runner open.
            self.slots = None;
        }
        self.handle.publish(converted.page);
        converted.failure
    }
}

struct Converted {
    page: DirectPage,
    failure: Option<(usize, Error)>,
    /// The stored bytes phase B read.
    bytes: u64,
}

/// Keep the failure of the lowest row; a later column's failure at the same
/// row loses to the earlier column's.
fn fail(failure: &mut Option<(usize, Error)>, limit: &mut usize, row: usize, error: Error) {
    if failure.is_none() || row < *limit {
        *limit = (*limit).min(row);
        *failure = Some((row, error));
    }
}

/// Phase B: decode the first `rows` staged rows of every decoded slot, split
/// the page where a variable-width column would overflow its offsets, and
/// hand the stored cells of the slots only the encoder reads to the page.
fn convert(
    slots: &mut [Option<Slot>],
    claims: &Arc<Claims>,
    rows: usize,
    ctx: &mut EvalContext,
    memory: &HostMemory,
    part_limit: usize,
) -> Converted {
    let mut limit = rows;
    let mut failure = None;
    let mut pending: Vec<Option<decode::Pending>> = slots.iter().map(|_| None).collect();
    for (index, slot) in slots.iter().enumerate() {
        let Some(slot) = slot else { continue };
        let Some(decoder) = &slot.target.decode else {
            continue;
        };
        if slot.staged.len() < limit {
            let error = other_err!(
                "TiForth scan: column {} staged {} of {} rows",
                index,
                slot.staged.len(),
                limit
            );
            fail(&mut failure, &mut limit, slot.staged.len(), error);
        }
        match decode::column(
            decoder,
            &slot.target.native,
            &slot.staged,
            limit,
            ctx,
            memory,
        ) {
            Ok((column, error)) => {
                if let Some((row, error)) = error {
                    fail(&mut failure, &mut limit, row, error);
                }
                pending[index] = Some(column);
            }
            Err(error) => {
                // Admission refused: no row of this page is decoded.
                fail(&mut failure, &mut limit, 0, error);
                break;
            }
        }
    }

    let variable: Vec<&decode::VarColumn> = pending
        .iter()
        .filter_map(|column| match column {
            Some(decode::Pending::Var(column)) => Some(column),
            _ => None,
        })
        .collect();
    let (ranges, too_large) = decode::split(&variable, limit, part_limit);
    if let Some((row, error)) = too_large {
        fail(&mut failure, &mut limit, row, error);
    }

    let mut parts = Vec::with_capacity(ranges.len());
    for (start, len) in ranges {
        // After a refusal at row zero, use the empty columns below. Even
        // a zero-length variable array would otherwise request offsets.
        if start >= limit {
            break;
        }
        let len = len.min(limit - start);
        let columns = pending
            .iter()
            .zip(slots.iter())
            .map(|(column, slot)| match (column, slot) {
                (Some(decode::Pending::Fixed(array)), _) => Ok(Some(array.slice(start, len))),
                (Some(decode::Pending::Var(column)), Some(slot)) => {
                    column.build(&slot.staged, start, len, memory).map(Some)
                }
                _ => Ok(None),
            })
            .collect::<Result<Vec<Option<ArrayRef>>>>();
        match columns {
            Ok(columns) => parts.push(Part {
                start,
                len,
                columns,
            }),
            Err(error) => {
                fail(&mut failure, &mut limit, start, error);
                break;
            }
        }
    }
    if parts.is_empty() {
        // An empty page still carries an (empty) column per decoded slot.
        let columns = pending
            .iter()
            .map(|column| match column {
                Some(decode::Pending::Fixed(array)) => Some(array.slice(0, 0)),
                Some(decode::Pending::Var(column)) => Some(column.empty()),
                None => None,
            })
            .collect();
        parts.push(Part {
            start: 0,
            len: 0,
            columns,
        });
    }

    let classes: Arc<[Option<Arc<[u8]>>]> = pending
        .iter()
        .map(|column| match column {
            Some(decode::Pending::Var(column)) => column
                .classes
                .as_ref()
                .map(|classes| Arc::<[u8]>::from(&classes[..limit.min(classes.len())])),
            _ => None,
        })
        .collect();
    let bytes: u64 = slots
        .iter()
        .flatten()
        .filter(|slot| slot.target.decode.is_some())
        .map(|slot| slot.staged.bytes_before(limit.min(slot.staged.len())))
        .sum();
    // The stored cells of a slot only the encoder reads leave with the page;
    // the next page stages into a new buffer.
    let stored: Arc<[Option<Arc<Staged>>]> = slots
        .iter_mut()
        .map(|slot| match slot {
            Some(slot) if slot.target.decode.is_none() => Some(Arc::new(std::mem::replace(
                &mut slot.staged,
                Staged::new(memory),
            ))),
            _ => None,
        })
        .collect();
    Converted {
        page: DirectPage::new(limit, parts, stored, classes, claims.clone()),
        failure,
        bytes,
    }
}
