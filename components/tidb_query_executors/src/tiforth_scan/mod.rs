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
//!   raises: the width of a row v2 payload that holds a number, a missing NOT
//!   NULL value, a corrupt key. An integer, a date, a time, a YEAR, an ENUM, a
//!   SET and a BIT are numbers. The check of such a payload decodes it, and
//!   that value is what is staged: nothing decodes the payload again
//!   ([`Staged`] describes the layouts).
//! - Phase B starts at a bound expression's first use of a slot. [`Demand`]
//!   marks its live physical rows and decodes only those cells. Later
//!   references share the resulting Arrow arrays. The batch records one inbound
//!   receipt summing conversion time and bytes.
//!
//! A projection of distinct column references passes through the same
//! cells. The response encoder writes output-only slots as native raw
//! columns ([`Staged::write_datum`]), converting for chunk output.
//!
//! A phase-A error ends the scan after the preceding rows. A phase-B
//! failure invalidates the whole current native batch, even if Arrow
//! must represent it with several pages. The original scan error takes
//! precedence. Expression errors follow the separate BP prefix protocol.
//!
//! A claimed BIGINT column reads as Go does two kinds of cell that native
//! rejects: a row v2 payload longer than eight bytes keeps its first eight,
//! and a row v1 bytes or float datum goes through Go's old-row encoding
//! (`legacy_bigint`).
//!
//! Limits on malformed storage and Arrow input sizes:
//!
//! - A stored integer outside its declared width (TINYINT through INT, and
//!   MEDIUMINT's 24 bits in Int32 storage) fails the decode; native passes the
//!   64-bit word on. Nothing is truncated.
//! - An ENUM number past the members reads as the empty value 0, and a SET
//!   number with a bit past them fails the decode, as in Go
//!   (`tiforth_projection::numbered`).
//! - A civil value TiForth's calendar rejects (a year above 9999, an hour above
//!   23) fails the decode; native's DATE and DATETIME decode is unchecked.
//! - A Binary, JSON or vector column holds at most `i32::MAX` bytes (lanes) per
//!   Arrow page: a larger scan page is split into several Arrow pages over the
//!   same rows, and a single cell above it fails.

mod decode;
mod gather;
#[cfg(test)]
mod tests;

use std::{
    borrow::Cow,
    sync::{Arc, Mutex},
};

use arrow_array::ArrayRef;
use arrow_schema::{DataType, Field, FieldRef, Fields, TimeUnit};
use codec::{
    number::{MAX_VARINT64_LENGTH, NumberCodec},
    prelude::NumberDecoder,
};
pub(crate) use decode::{read_json, set_prefix};
pub(crate) use gather::gather;
use smallvec::SmallVec;
use tidb_query_common::{Result, error::Error};
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeTp,
    codec::{
        batch::{LazyBatchColumn, LazyBatchColumnVec},
        datum,
        datum_codec::{EvaluableDatumEncoder, decode_bytes_datum},
        row::v2::{V1CompatibleEncoder, decode_v2_i64, decode_v2_u64},
    },
    expr::EvalContext,
};
use tiforth_memory::{HostMemory, HostVec, MemoryError, SiteId};
use tiforth_types::{
    DecimalIntermediate, DecimalIntermediateLayout, IntegerStorage, SqlKind,
    binary_json::JsonEncoding,
};
use tipb::FieldType;

#[cfg(any(test, feature = "testexport"))]
use crate::runner::{BoundaryReceipt, RouteCapture};
use crate::{
    tiforth_direct::{DirectColumns, DirectPage, Part},
    tiforth_field::TIKV_CARRIERS,
    tiforth_projection::{numbered, resolved::field_type},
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
/// the scan loop (phase A) and hands them to the first-use decoder (phase B).
///
/// A claimed slot stores only its row count in the native batch. The scan
/// owns its values and offsets until it hands them to the Arrow reader.
pub trait ArrowSink: Send + 'static {
    /// Whether scan column `slot` is staged here instead of a TiKV column.
    fn claims(&self, slot: usize) -> bool;

    /// A page of at most `capacity` rows starts.
    fn begin_page(&mut self, capacity: usize);

    /// A row v2 non-NULL payload.
    fn push_v2(&mut self, slot: usize, payload: &[u8]) -> Result<()>;

    /// A row v1 value datum.
    fn push_v1(&mut self, slot: usize, datum: &[u8]) -> Result<()>;

    /// A common handle or index key datum.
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

    /// Record the number of complete rows in each externally owned column.
    fn fill_placeholders(&self, columns: &mut LazyBatchColumnVec, rows: usize);

    /// Hand the first `rows` rows of the page to its readers.
    fn publish(&mut self, rows: usize);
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
    fn push_v1(&mut self, _: usize, _: &[u8]) -> Result<()> {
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
    fn publish(&mut self, _: usize) {}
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
        /// The type every reader binds: the scan's own.
        declared: SqlKind,
    },
    Duration,
    Bytes,
    Json,
    /// The cells of an ENUM, a SET or a BIT, made of the stored number.
    Numbered,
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

/// The scan columns TiForth carries (`TIKV_CARRIERS`): every type of a TiDB
/// column. The type NULL has none.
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
            | FieldTypeTp::LongLong
            | FieldTypeTp::Year => {
                let storage = IntegerStorage::from_data_type(data_type)?;
                let bits = match tp {
                    FieldTypeTp::Tiny => 8,
                    FieldTypeTp::Short | FieldTypeTp::Year => 16,
                    FieldTypeTp::Int24 => 24,
                    FieldTypeTp::Long => 32,
                    _ => 64,
                };
                // A 64-bit storage (BIGINT, or the BIGINT a reader declares)
                // holds the whole word.
                let range = (!storage.is_wide()).then_some(IntRange {
                    unsigned: tp == FieldTypeTp::Year || native.as_accessor().is_unsigned(),
                    bits,
                });
                Kind::Int { storage, range }
            }
            FieldTypeTp::Enum | FieldTypeTp::Set | FieldTypeTp::Bit => {
                match IntegerStorage::from_data_type(data_type) {
                    // A reader of the number (`tiforth_field::reads_number`).
                    Some(storage) => Kind::Int {
                        storage,
                        range: None,
                    },
                    None => {
                        numbered::result(native, field).ok()??;
                        Kind::Numbered
                    }
                }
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
                    declared: field_type(native).ok()?.kind,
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
                Kind::Bytes
            }
            _ => return None,
        })
    }
}

/// The scan-time check native's `write_v2_as_datum` applies to a row v2
/// payload: an integer, date, time, YEAR, ENUM, SET or BIT payload must have a
/// valid width. Only a BIGINT differs from native.
#[derive(Clone, Copy)]
enum V2Check {
    None,
    Signed,
    Unsigned,
    /// BIGINT: a longer payload keeps its first eight bytes, as Go rowcodec
    /// `decodeInt`/`decodeUint` read it. Native rejects it.
    BigSigned,
    BigUnsigned,
}

impl V2Check {
    fn of(tp: FieldTypeTp, unsigned: bool) -> Self {
        match tp {
            FieldTypeTp::LongLong => {
                if unsigned {
                    Self::BigUnsigned
                } else {
                    Self::BigSigned
                }
            }
            // Row format v2 stores a YEAR as a signed word and the number of
            // an ENUM, a SET or a BIT as an unsigned one, whatever the flag.
            FieldTypeTp::Year => Self::Signed,
            FieldTypeTp::Enum | FieldTypeTp::Set | FieldTypeTp::Bit => Self::Unsigned,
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

    /// Whether the slot stages each cell as one 64-bit word.
    fn is_word(self) -> bool {
        !matches!(self, Self::None)
    }

    fn is_bigint(self) -> bool {
        matches!(self, Self::BigSigned | Self::BigUnsigned)
    }

    /// Check a row v2 payload and return the 64-bit word it holds (an
    /// unsigned word reinterpreted), the value native's `write_v2_as_datum`
    /// writes. `None` for a slot without a check, which stages the payload.
    #[inline]
    fn word(self, payload: &[u8]) -> Result<Option<i64>> {
        #[cfg(test)]
        if self.is_word() {
            tests::V2_DECODES.with(|n| n.set(n.get() + 1));
        }
        Ok(match self {
            Self::None => None,
            Self::Signed => Some(decode_v2_i64(payload)?),
            Self::Unsigned => Some(decode_v2_u64(payload)? as i64),
            Self::BigSigned => Some(decode_v2_i64(payload.get(..8).unwrap_or(payload))?),
            Self::BigUnsigned => Some(decode_v2_u64(payload.get(..8).unwrap_or(payload))? as i64),
        })
    }
}

/// The row v2 payload Go's old-row encoder makes of a row v1 bytes or float
/// datum. An old row can hold one in a column that is now BIGINT, and Go
/// reads the column through that payload. `None` for every other datum, and
/// for a string no BIGINT payload has the width of: the datum stays as
/// stored and fails its decode. Native reads every stored datum as it is.
fn legacy_bigint(datum: &[u8]) -> Option<Cow<'_, [u8]>> {
    let (&flag, mut stored) = datum.split_first()?;
    let payload = match flag {
        datum::COMPACT_BYTES_FLAG => {
            let len = stored.read_var_i64().ok()?;
            if usize::try_from(len).ok()? != stored.len() {
                return None;
            }
            Cow::Borrowed(stored)
        }
        datum::BYTES_FLAG => Cow::Owned(decode_bytes_datum(datum).ok()??),
        datum::FLOAT_FLAG if stored.len() == 8 => {
            // Go's `codec.EncodeFloat`: its sign comparison also determines
            // the encoding of -0 and NaN.
            let number = NumberCodec::decode_f64(stored);
            let bits = if number >= 0.0 {
                number.to_bits() | (1 << 63)
            } else {
                !number.to_bits()
            };
            Cow::Owned(bits.to_be_bytes().to_vec())
        }
        _ => return None,
    };
    (matches!(payload.len(), 1 | 2 | 4) || payload.len() >= 8).then_some(payload)
}

/// A row v2 payload, as stored (variable layout).
const V2: u8 = 0;
/// A datum: in the variable layout's bytes, or in the word layout's arena.
const DATUM: u8 = 1;
const DEFAULT: u8 = 2;
const NULL: u8 = 3;
const INT: u8 = 4;
/// Word layout: the validated word of a row v2 payload. Bits 4-5 hold the
/// log2 of the payload's width, which the `in` receipt counts.
const WORD: u8 = 5;
/// Word layout: a datum of at most [`INLINE_MAX`] bytes, stored as is in the
/// cell's word. Bits 4-6 hold its length.
const INLINE: u8 = 6;
/// The kind of a cell's tag. The bits above it qualify `WORD` and `INLINE`
/// cells; `Demand::activate` borrows bit 7.
const KIND: u8 = 0x0f;
/// The longest datum a word holds as is.
const INLINE_MAX: usize = 7;
/// Native's estimate of the datum bytes of a raw column's cell
/// (`LazyBatchColumn::raw_with_capacity`).
const CELL_ESTIMATE: usize = MAX_VARINT64_LENGTH + 1;
/// The length bits of an arena reference whose datum is preceded by its
/// 8-byte little-endian length.
const LONG: u64 = 0xffff;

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
    /// The validated 64-bit word of a row v2 integer, date or time payload
    /// (an unsigned word reinterpreted). Kept apart from `Int`, which a
    /// date or time slot rejects.
    Word(i64),
}

/// The stored cells of one claimed column of a page (phase A), admitted at
/// [`STAGING`]. Two layouts:
///
/// - The word layout, for a slot whose row v2 payload phase A checks (the
///   integer types, YEAR, ENUM, SET, BIT, DATE, DATETIME, TIMESTAMP and TIME):
///   each cell is a tag and one 64-bit word. The word holds a row v2 payload's
///   validated value, an integer word, or a datum of at most [`INLINE_MAX`]
///   bytes as is. A longer datum goes to the arena, and the word holds its
///   place there.
/// - The variable layout, for every other slot: a tag, the end of the cell and
///   the stored bytes.
///
/// A page's first cell admits every buffer of the layout for the page's
/// rows, all or nothing: one block of tags and words, or of tags and ends
/// with native's estimate of the bytes ([`CELL_ESTIMATE`] per row).
/// The arena is admitted once, at the first cell of the page that needs it,
/// at the same estimate. A cell never admits, except variable bytes or an
/// arena beyond the estimate, which grow by doubling as native's raw
/// column's data does.
pub(crate) struct Staged {
    cells: Cells,
    /// Variable layout: the stored bytes of the cells. Word layout: the
    /// arena of the datums a word cannot hold.
    bytes: HostVec<u8>,
    /// The column's default value datum, for its `DEFAULT` cells.
    default: Vec<u8>,
    /// The rows of the page, reserved at its first cell.
    rows: usize,
    /// The word layout, not the variable one.
    word: bool,
    memory: HostMemory,
}

/// The fixed-width part of the staged cells: a tag each, and either the
/// cell's word (word layout) or its end in the stored bytes (variable
/// layout), little-endian. Both live as long as the page, so they share one
/// block: `capacity` tags, then as many words. The block is admitted whole,
/// and its words are initialized as cells reach them.
struct Cells {
    block: HostVec<u8>,
    capacity: usize,
    len: usize,
    /// The cells that fit before [`Staged::make_room`]: none before the
    /// first cell of a page, which admits the page's buffers.
    limit: usize,
}

const WORD_SIZE: usize = size_of::<u64>();
/// The words a page initializes at its first cell.
const FIRST_WORDS: usize = 64;

impl Cells {
    fn new(memory: &HostMemory) -> Self {
        Self {
            block: HostVec::new(memory.clone(), STAGING, 0),
            capacity: 0,
            len: 0,
            limit: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.limit = 0;
    }

    /// Let [`push`](Self::push) fill the initialized words, or four times as
    /// many when it has. There is capacity for another cell.
    fn extend_limit(&mut self) -> Result<()> {
        let mut words = (self.block.len() - self.capacity) / WORD_SIZE;
        if words == self.len {
            words = (words * 4).max(FIRST_WORDS).min(self.capacity);
            self.block
                .try_resize(self.capacity + words * WORD_SIZE, 0)
                .map_err(memory_error)?;
        }
        self.limit = words;
        Ok(())
    }

    /// These cells in a new block for exactly `capacity` of them, when the
    /// current one is smaller. It stays in place until [`install`].
    fn larger(&self, capacity: usize, memory: &HostMemory) -> Result<Option<Self>> {
        if capacity <= self.capacity {
            return Ok(None);
        }
        let mut fresh = Self::new(memory);
        let bytes = capacity
            .checked_mul(WORD_SIZE + 1)
            .ok_or_else(|| memory_error(MemoryError::InvalidLayout))?;
        fresh.block.try_reserve_exact(bytes).map_err(memory_error)?;
        fresh.block.try_resize(capacity, 0).map_err(memory_error)?;
        fresh.capacity = capacity;
        fresh.len = self.len;
        fresh.tags_mut().copy_from_slice(self.tags());
        fresh
            .block
            .try_extend_from_slice(&self.block[self.capacity..][..self.len * WORD_SIZE])
            .map_err(memory_error)?;
        Ok(Some(fresh))
    }

    #[inline]
    fn tags(&self) -> &[u8] {
        &self.block[..self.len]
    }

    #[inline]
    fn tags_mut(&mut self) -> &mut [u8] {
        &mut self.block[..self.len]
    }

    #[inline]
    fn word(&self, row: usize) -> [u8; WORD_SIZE] {
        *self.block[self.capacity..][row * WORD_SIZE..]
            .first_chunk()
            .expect("a staged cell")
    }

    /// Append a cell below the limit: two stores, without a call.
    #[inline(always)]
    fn push(&mut self, tag: u8, word: [u8; WORD_SIZE]) {
        debug_assert!(self.len < self.limit);
        let (tags, words) = self.block.split_at_mut(self.capacity);
        words.as_chunks_mut().0[self.len] = word;
        tags[self.len] = tag;
        self.len += 1;
    }

    fn pop(&mut self) -> Option<(u8, [u8; WORD_SIZE])> {
        let row = self.len.checked_sub(1)?;
        let cell = (self.tags()[row], self.word(row));
        self.len = row;
        Some(cell)
    }
}

/// A datum of at most [`INLINE_MAX`] bytes, padded with zeros. Every row of an
/// integer column of a v1 table comes here: no copy of a variable length.
#[inline(always)]
fn inline_word(datum: &[u8]) -> [u8; WORD_SIZE] {
    let len = datum.len();
    debug_assert!(len <= INLINE_MAX);
    // The first and the last bytes, which overlap when there are fewer.
    let ends = |first: u64, last: u64, width: usize| first | (last << (8 * (len - width)));
    let word = if let (Some(first), Some(last)) = (datum.first_chunk(), datum.last_chunk()) {
        let (first, last) = (u32::from_le_bytes(*first), u32::from_le_bytes(*last));
        ends(first.into(), last.into(), 4)
    } else if let (Some(first), Some(last)) = (datum.first_chunk(), datum.last_chunk()) {
        let (first, last) = (u16::from_le_bytes(*first), u16::from_le_bytes(*last));
        ends(first.into(), last.into(), 2)
    } else {
        datum.first().copied().unwrap_or(0).into()
    };
    word.to_le_bytes()
}

/// A backing of exactly `len` values for the empty buffer `vec`, admitted
/// through `memory`, when its own holds fewer: a page reserves what its
/// capacity needs, not a doubling of an earlier page's backing. The
/// current backing stays in place until [`install`].
fn exact<T>(vec: &HostVec<T>, len: usize, memory: &HostMemory) -> Result<Option<HostVec<T>>> {
    debug_assert!(vec.is_empty());
    if vec.capacity() >= len {
        return Ok(None);
    }
    let mut fresh = HostVec::new(memory.clone(), STAGING, 0);
    fresh.try_reserve_exact(len).map_err(memory_error)?;
    Ok(Some(fresh))
}

/// Replace `buffer` by its larger one, if any, releasing the old one.
fn install<T>(buffer: &mut T, larger: Option<T>) {
    if let Some(larger) = larger {
        *buffer = larger;
    }
}

fn estimate(rows: usize) -> Result<usize> {
    rows.checked_mul(CELL_ESTIMATE)
        .ok_or_else(|| memory_error(MemoryError::InvalidLayout))
}

impl Staged {
    fn new(memory: &HostMemory, word: bool) -> Self {
        Self {
            cells: Cells::new(memory),
            bytes: HostVec::new(memory.clone(), STAGING, 0),
            default: Vec::new(),
            rows: 0,
            word,
            memory: memory.clone(),
        }
    }

    /// An empty column of the same layout.
    fn fresh(&self) -> Self {
        Self::new(&self.memory, self.word)
    }

    fn begin(&mut self, rows: usize) {
        self.cells.clear();
        self.bytes.truncate(0);
        self.rows = rows;
    }

    /// The cells staged so far.
    pub(crate) fn len(&self) -> usize {
        self.cells.len
    }

    /// Have room for the next cell. Only a page's first cell and a few later
    /// ones have none: where the initialized words end, and where the page
    /// holds more than it announced.
    #[inline(always)]
    fn begin_cell(&mut self) -> Result<()> {
        if self.cells.len == self.cells.limit {
            self.make_room()?;
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn make_room(&mut self) -> Result<()> {
        if self.cells.len == 0 {
            self.reserve_page()?;
        }
        if self.cells.len == self.cells.capacity {
            let capacity = (self.cells.capacity * 2).max(1);
            let larger = self.cells.larger(capacity, &self.memory)?;
            install(&mut self.cells, larger);
        }
        self.cells.extend_limit()
    }

    /// Admit the page's buffers at its first cell, all or nothing: a refused
    /// buffer drops the others' new backings, and every buffer keeps its
    /// own. Each buffer holds exactly the page's capacity, unless its
    /// backing from an earlier page already holds more.
    fn reserve_page(&mut self) -> Result<()> {
        let cells = self.cells.larger(self.rows, &self.memory)?;
        if !self.word {
            let bytes = exact(&self.bytes, estimate(self.rows)?, &self.memory)?;
            install(&mut self.bytes, bytes);
        }
        install(&mut self.cells, cells);
        Ok(())
    }

    /// A cell of the variable layout.
    #[inline]
    fn push_bytes(&mut self, tag: u8, data: &[u8]) -> Result<()> {
        self.begin_cell()?;
        self.bytes
            .try_extend_from_slice(data)
            .map_err(memory_error)?;
        let end = self.bytes.len() as u64;
        self.cells.push(tag, end.to_le_bytes());
        Ok(())
    }

    /// A cell of the word layout.
    #[inline(always)]
    fn push_word(&mut self, tag: u8, word: [u8; WORD_SIZE]) -> Result<()> {
        self.begin_cell()?;
        self.cells.push(tag, word);
        Ok(())
    }

    /// A row v2 payload, with the word its check returned.
    #[inline]
    fn push_v2(&mut self, word: Option<i64>, payload: &[u8]) -> Result<()> {
        debug_assert_eq!(word.is_some(), self.word);
        match word {
            Some(word) => {
                // A checked payload is 1, 2, 4 or 8 bytes wide.
                let width = (payload.len().trailing_zeros() as u8) << 4;
                self.push_word(WORD | width, word.to_le_bytes())
            }
            None => self.push_bytes(V2, payload),
        }
    }

    #[inline(always)]
    fn push_datum(&mut self, datum: &[u8]) -> Result<()> {
        if self.word && datum.len() <= INLINE_MAX {
            let tag = INLINE | ((datum.len() as u8) << 4);
            return self.push_word(tag, inline_word(datum));
        }
        self.push_long(datum)
    }

    #[inline(never)]
    fn push_long(&mut self, datum: &[u8]) -> Result<()> {
        if self.word {
            self.push_arena(datum)
        } else {
            self.push_bytes(DATUM, datum)
        }
    }

    /// A datum of the word layout longer than a word holds.
    fn push_arena(&mut self, datum: &[u8]) -> Result<()> {
        self.begin_cell()?;
        if self.bytes.is_empty() {
            self.bytes
                .try_reserve_exact(estimate(self.rows)?)
                .map_err(memory_error)?;
        }
        let start = self.bytes.len() as u64;
        let reference = if (datum.len() as u64) < LONG {
            (start << 16) | datum.len() as u64
        } else {
            self.bytes
                .try_extend_from_slice(&(datum.len() as u64).to_le_bytes())
                .map_err(memory_error)?;
            (start << 16) | LONG
        };
        self.bytes
            .try_extend_from_slice(datum)
            .map_err(memory_error)?;
        self.push_word(DATUM, reference.to_le_bytes())
    }

    /// A cell without stored bytes: NULL, or the column's default.
    #[inline]
    fn push_empty(&mut self, tag: u8) -> Result<()> {
        if !self.word {
            return self.push_bytes(tag, &[]);
        }
        self.push_word(tag, [0; 8])
    }

    #[inline]
    fn push_int(&mut self, word: i64) -> Result<()> {
        if !self.word {
            return self.push_bytes(INT, &word.to_le_bytes());
        }
        self.push_word(INT, word.to_le_bytes())
    }

    fn has_default(&self) -> bool {
        self.cells.tags().iter().any(|&tag| tag & KIND == DEFAULT)
    }

    fn pop(&mut self) {
        let Some((tag, word)) = self.cells.pop() else {
            return;
        };
        if !self.word {
            let end = self.len().checked_sub(1).map_or(0, |row| self.end(row));
            self.bytes.truncate(end);
        } else if tag & KIND == DATUM {
            self.bytes
                .truncate((u64::from_le_bytes(word) >> 16) as usize);
        }
    }

    /// The end of cell `row` in the staged bytes (variable layout).
    #[inline]
    fn end(&self, row: usize) -> usize {
        u64::from_le_bytes(self.cells.word(row)) as usize
    }

    /// The byte range of cell `row` in the staged bytes (variable layout).
    #[inline]
    fn span(&self, row: usize) -> (usize, usize) {
        let start = if row == 0 { 0 } else { self.end(row - 1) };
        (start, self.end(row))
    }

    /// The byte range in the arena of the datum a word refers to.
    fn arena_span(&self, word: [u8; 8]) -> (usize, usize) {
        let reference = u64::from_le_bytes(word);
        let start = (reference >> 16) as usize;
        match reference & LONG {
            LONG => {
                let len = self
                    .bytes
                    .get(start..start + 8)
                    .and_then(|len| len.try_into().ok())
                    .map_or(0, u64::from_le_bytes) as usize;
                (start + 8, start + 8 + len)
            }
            len => (start, start + len as usize),
        }
    }

    fn bytes(&self, start: usize, end: usize) -> &[u8] {
        &self.bytes[start..end]
    }

    #[inline]
    pub(crate) fn source(&self, row: usize) -> Source<'_> {
        let tag = self.cells.tags()[row];
        if self.word {
            let word = self.cells.word(row);
            return match tag & KIND {
                WORD => Source::Word(i64::from_le_bytes(word)),
                INT => Source::Int(i64::from_le_bytes(word)),
                INLINE => {
                    let len = usize::from((tag >> 4) & 7);
                    Source::Datum(&self.cells.block[self.cells.capacity + row * WORD_SIZE..][..len])
                }
                DATUM => {
                    let (start, end) = self.arena_span(word);
                    Source::Datum(&self.bytes[start..end])
                }
                DEFAULT => Source::Datum(&self.default),
                _ => Source::Null,
            };
        }
        let (start, end) = self.span(row);
        let bytes = &self.bytes[start..end];
        match tag & KIND {
            V2 => Source::V2(bytes),
            DATUM => Source::Datum(bytes),
            DEFAULT => Source::Datum(&self.default),
            INT => Source::Int(i64::from_le_bytes(bytes.try_into().unwrap_or([0; 8]))),
            _ => Source::Null,
        }
    }

    /// The bytes cell `row` was staged as (variable layout). Its value never
    /// has more.
    fn cell_len(&self, row: usize) -> usize {
        match self.cells.tags().get(row) {
            None => 0,
            Some(tag) if tag & KIND == DEFAULT => self.default.len(),
            Some(_) => {
                let (start, end) = self.span(row);
                end - start
            }
        }
    }

    /// The bytes storage held for cell `row`, as the `in` receipt counts
    /// them: a row v2 payload's width, 8 for an integer word, a datum's
    /// length, and nothing for NULL and the default.
    #[cfg(any(test, feature = "testexport"))]
    fn stored_len(&self, row: usize) -> usize {
        if !self.word {
            let (start, end) = self.span(row);
            return end - start;
        }
        let tag = self.cells.tags()[row];
        match tag & KIND {
            WORD => 1 << ((tag >> 4) & 3),
            INT => 8,
            INLINE => usize::from((tag >> 4) & 7),
            DATUM => {
                let (start, end) = self.arena_span(self.cells.word(row));
                end - start
            }
            _ => 0,
        }
    }

    /// Append the datum native's raw column holds for cell `row`, as its
    /// TypeDefault encoder writes it: a row v2 payload through
    /// `write_v2_as_datum` (from its validated word through
    /// `write_v2_word_as_datum`), a datum as stored, NULL as `NIL_FLAG`, and
    /// an integer word as a decoded integer column writes it.
    pub(crate) fn write_datum(
        &self,
        row: usize,
        native: &FieldType,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        match self.source(row) {
            Source::V2(payload) => out.write_v2_as_datum(payload, native)?,
            Source::Word(word) => out.write_v2_word_as_datum(word, native)?,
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

/// The rows of each Arrow page of a scan page, as (first row, rows).
type Ranges = SmallVec<[(usize, usize); 1]>;

/// Divide a page of `rows` rows where the cells of a variable-width column
/// can exceed `limit`, the offsets of an Arrow page. Every column has the
/// same ranges.
fn divide(slots: &[Option<Slot>], rows: usize, limit: usize) -> Ranges {
    let mut large: SmallVec<[(&Staged, usize); 1]> = slots
        .iter()
        .flatten()
        .filter(|slot| slot.target.decode.is_some() && !slot.staged.word)
        .map(|slot| &slot.staged)
        .filter(|staged| {
            let defaults = staged.default.len().saturating_mul(rows);
            staged.bytes.len().saturating_add(defaults) > limit
        })
        .map(|staged| (staged, 0))
        .collect();
    let mut ranges = Ranges::new();
    let mut start = 0;
    let len = if large.is_empty() { 0 } else { rows };
    for row in 0..len {
        let full = large
            .iter()
            .any(|(staged, used)| used + staged.cell_len(row) > limit);
        if full && row > start {
            ranges.push((start, row - start));
            start = row;
            large.iter_mut().for_each(|(_, used)| *used = 0);
        }
        for (staged, used) in &mut large {
            *used += staged.cell_len(row);
        }
    }
    ranges.push((start, rows - start));
    ranges
}

/// The sink of a scan whose columns a TiForth chain reads
/// (`DirectColumns::sink`).
type StagingPool = Arc<Mutex<Option<Vec<Option<Slot>>>>>;

pub(crate) struct ScanSink {
    spare: StagingPool,
    handle: DirectColumns,
    memory: HostMemory,
    #[cfg(any(test, feature = "testexport"))]
    capture: Option<RouteCapture>,
    /// The claimed slots, read from the handle at the first page.
    slots: Option<Vec<Option<Slot>>>,
    part_limit: usize,
}

impl ScanSink {
    pub(crate) fn new(
        handle: DirectColumns,
        memory: HostMemory,
        #[cfg(any(test, feature = "testexport"))] capture: Option<RouteCapture>,
    ) -> Self {
        Self {
            handle,
            memory,
            #[cfg(any(test, feature = "testexport"))]
            capture,
            slots: None,
            spare: Arc::default(),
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
            .ok_or_else(|| unclaimed(slot))
    }
}

#[cold]
#[inline(never)]
fn unclaimed(slot: usize) -> Error {
    other_err!("TiForth scan: column {} is not claimed", slot)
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
            self.slots = self.spare.lock().unwrap().take();
        }
        if self.slots.is_none() {
            let memory = &self.memory;
            let slots = match self.handle.claims() {
                Some(claims) => claims
                    .targets
                    .iter()
                    .map(|target| {
                        target.as_ref().map(|target| Slot {
                            target: target.clone(),
                            staged: Staged::new(memory, target.check.is_word()),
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
        let word = slot.target.check.word(payload)?;
        slot.staged.push_v2(word, payload)
    }

    #[inline]
    fn push_v1(&mut self, slot: usize, datum: &[u8]) -> Result<()> {
        let slot = self.slot(slot)?;
        if slot.target.check.is_bigint() {
            if let Some(payload) = legacy_bigint(datum) {
                let word = slot.target.check.word(&payload)?;
                return slot.staged.push_v2(word, &payload);
            }
        }
        slot.staged.push_datum(datum)
    }

    #[inline(always)]
    fn push_datum(&mut self, slot: usize, datum: &[u8]) -> Result<()> {
        self.slot(slot)?.staged.push_datum(datum)
    }

    #[inline]
    fn push_default(&mut self, slot: usize, datum: &[u8]) -> Result<()> {
        let staged = &mut self.slot(slot)?.staged;
        if staged.default.as_slice() == datum {
            return staged.push_empty(DEFAULT);
        }
        // A scan's column has one default. A different one, while cells of
        // this page still read the old, keeps its own bytes.
        if staged.has_default() {
            return staged.push_datum(datum);
        }
        staged.default = datum.to_vec();
        staged.push_empty(DEFAULT)
    }

    #[inline]
    fn push_null(&mut self, slot: usize) -> Result<()> {
        self.slot(slot)?.staged.push_empty(NULL)
    }

    #[inline]
    fn push_int(&mut self, slot: usize, word: i64) -> Result<()> {
        self.slot(slot)?.staged.push_int(word)
    }

    fn last_datum(&self, slot: usize) -> Option<&[u8]> {
        let staged = &self.slots.as_ref()?.get(slot)?.as_ref()?.staged;
        let row = staged.len().checked_sub(1)?;
        match staged.source(row) {
            Source::Datum(datum) if matches!(staged.cells.tags()[row] & KIND, DATUM | INLINE) => {
                Some(datum)
            }
            _ => None,
        }
    }

    fn restore_last(&mut self, slot: usize, payload: &[u8]) -> Result<()> {
        let slot = self.slot(slot)?;
        let word = slot.target.check.word(payload)?;
        slot.staged.pop();
        slot.staged.push_v2(word, payload)
    }

    fn fill_placeholders(&self, columns: &mut LazyBatchColumnVec, rows: usize) {
        let Some(slots) = &self.slots else { return };
        for (index, slot) in slots.iter().enumerate() {
            if slot.is_some() {
                debug_assert!(columns[index].is_empty());
                columns[index] = LazyBatchColumn::External(rows);
            }
        }
    }

    fn publish(&mut self, rows: usize) {
        let Some(claims) = self.handle.claims().cloned() else {
            return;
        };
        let Some(mut pending) = self.slots.take() else {
            return;
        };
        let stored: Vec<_> = pending
            .iter_mut()
            .map(|slot| match slot {
                Some(slot) if slot.target.decode.is_none() => {
                    let fresh = slot.staged.fresh();
                    Some(Arc::new(std::mem::replace(&mut slot.staged, fresh)))
                }
                _ => None,
            })
            .collect();
        let ranges = divide(&pending, rows, self.part_limit);
        let input = Demand {
            aliases: None,
            spare: Some(self.spare.clone()),
            slots: pending,
            part_limit: self.part_limit,
            memory: self.memory.clone(),
            #[cfg(any(test, feature = "testexport"))]
            capture: self.capture.clone(),
            rows,
            #[cfg(any(test, feature = "testexport"))]
            receipt: BoundaryReceipt {
                direction: "in",
                rows: rows as u64,
                bytes: 0,
                ns: 0,
            },
            #[cfg(test)]
            decoded: Vec::new(),
        };
        let parts: SmallVec<[Part; 1]> = ranges
            .into_iter()
            .map(|(start, len)| Part {
                start,
                len,
                columns: vec![None; stored.len()],
            })
            .collect();
        let mut page = DirectPage::new(rows, parts, stored.into(), claims);
        page.demand = Some(input);
        self.handle.publish(page);
    }
}

/// A column has a single owner until its first consumer takes it. After
/// that point, its domain can only shrink. Keep the physical indices of
/// inactive cells as holes, just like LazyBatchColumn::ensure_decoded.
pub(crate) struct Demand {
    aliases: Option<Vec<usize>>,
    spare: Option<StagingPool>,
    slots: Vec<Option<Slot>>,
    part_limit: usize,
    memory: HostMemory,
    #[cfg(any(test, feature = "testexport"))]
    capture: Option<RouteCapture>,
    rows: usize,
    #[cfg(any(test, feature = "testexport"))]
    receipt: BoundaryReceipt,
    #[cfg(test)]
    pub(crate) decoded: Vec<(usize, usize)>,
}

impl Drop for Demand {
    fn drop(&mut self) {
        if let Some(pool) = &self.spare {
            *pool.lock().unwrap() = Some(std::mem::take(&mut self.slots));
        }
        #[cfg(any(test, feature = "testexport"))]
        if self.receipt.rows != 0 {
            if let Some(capture) = &self.capture {
                capture.record_boundary(self.receipt);
            }
        }
    }
}

impl Demand {
    pub(crate) fn aliases(&mut self, offsets: &[usize]) {
        self.aliases = Some(
            offsets
                .iter()
                .map(|&slot| self.aliases.as_ref().map_or(slot, |a| a[slot]))
                .collect(),
        );
    }
    /// Decode the `active` rows of a column among the `len` rows from
    /// `start`, an Arrow page of the scan page. The rows before were decoded
    /// or given up; those after keep their cells.
    pub(crate) fn activate(
        &mut self,
        index: usize,
        active: impl Iterator<Item = usize>,
        (start, len): (usize, usize),
        ctx: &mut EvalContext,
    ) -> Result<Option<Decoded>> {
        let index = self.aliases.as_ref().map_or(index, |a| a[index]);
        let Some(slot) = self
            .slots
            .get_mut(index)
            .filter(|slot| slot.as_ref().is_some_and(|s| s.target.decode.is_some()))
        else {
            return Ok(None);
        };
        let slot = slot.as_mut().unwrap();
        let rows = start + len;
        if slot.staged.len() < self.rows {
            return Err(other_err!("TiForth scan: incomplete column {}", index));
        }
        // Reuse the admitted tag buffer for the bitmap. The high bit is
        // free in every staging tag. Visits can repeat or run backwards.
        const LIVE: u8 = 0x80;
        for row in active {
            if !(start..rows).contains(&row) {
                return Err(other_err!("TiForth scan: row outside the page"));
            }
            slot.staged.cells.tags_mut()[row] |= LIVE;
        }
        #[cfg(any(test, feature = "testexport"))]
        let mut bytes = 0;
        for row in 0..rows {
            let tag = &mut slot.staged.cells.tags_mut()[row];
            if *tag & LIVE == 0 {
                *tag = NULL;
            } else {
                *tag &= !LIVE;
                #[cfg(any(test, feature = "testexport"))]
                {
                    bytes += slot.staged.stored_len(row) as u64;
                }
                #[cfg(test)]
                if self.capture.is_some() {
                    self.decoded.push((index, row));
                }
            }
        }
        #[cfg(any(test, feature = "testexport"))]
        let timer = self
            .capture
            .as_ref()
            .map(|_| tikv_util::time::Instant::now());
        let range = [(start, len)];
        let converted = convert(
            slot,
            rows,
            |row| row,
            ctx,
            &self.memory,
            &range,
            self.part_limit,
        );
        #[cfg(any(test, feature = "testexport"))]
        if let Some(timer) = timer {
            self.receipt.ns += timer.saturating_elapsed().as_nanos() as u64;
            self.receipt.bytes += bytes;
        }
        if converted.is_err() {
            self.spare = None;
        }
        converted.map(Some)
    }

    /// Decode just `rows` of a column, as `data_type`: rows of one Arrow page
    /// of the scan page, in ascending order. Unlike [`Self::activate`] it
    /// keeps every cell. `None` when the column is another integer width.
    pub(crate) fn select(
        &mut self,
        index: usize,
        rows: &[usize],
        data_type: &DataType,
        ctx: &mut EvalContext,
    ) -> Result<Option<ArrayRef>> {
        let index = self.aliases.as_ref().map_or(index, |a| a[index]);
        let Some(slot) = self.slots.get(index).and_then(Option::as_ref) else {
            return Ok(None);
        };
        let selectable = |decoder: &Decoder| decoder.field.data_type() == data_type;
        if !slot.target.decode.as_ref().is_some_and(selectable) {
            return Ok(None);
        }
        if slot.staged.len() < self.rows {
            return Err(other_err!("TiForth scan: incomplete column {}", index));
        }
        #[cfg(any(test, feature = "testexport"))]
        let timer = self.capture.as_ref().map(|_| {
            #[cfg(test)]
            self.decoded.extend(rows.iter().map(|&row| (index, row)));
            tikv_util::time::Instant::now()
        });
        let len = rows.len();
        let whole = [(0, len)];
        let at = |row: usize| rows[row];
        let converted = convert(slot, len, at, ctx, &self.memory, &whole, self.part_limit);
        #[cfg(any(test, feature = "testexport"))]
        if let Some(timer) = timer {
            self.receipt.ns += timer.saturating_elapsed().as_nanos() as u64;
            let stored = rows.iter().map(|&row| slot.staged.stored_len(row) as u64);
            self.receipt.bytes += stored.sum::<u64>();
        }
        if converted.is_err() {
            self.spare = None;
        }
        Ok(converted?.pop().map(|(_, array)| array))
    }
}

/// One physical column, by the first row of each part of the page.
pub(crate) type Decoded = SmallVec<[(usize, ArrayRef); 1]>;

/// Row k of the result is the staged row `at(k)`. A failure on any row fails
/// the whole column.
fn convert(
    slot: &Slot,
    rows: usize,
    at: impl Fn(usize) -> usize,
    ctx: &mut EvalContext,
    memory: &HostMemory,
    ranges: &[(usize, usize)],
    part_limit: usize,
) -> Result<Decoded> {
    let pending = decode::column(
        slot.target.decode.as_ref().expect("claimed input"),
        &slot.target.native,
        &slot.staged,
        rows,
        at,
        ctx,
        memory,
    )?;
    let mut parts = SmallVec::new();
    match pending {
        decode::Pending::Fixed(array) => {
            for &(start, len) in ranges {
                parts.push(if len == array.len() {
                    (start, array.clone())
                } else {
                    (start, array.slice(start, len))
                });
            }
        }
        decode::Pending::Var(column) => {
            // Only a cell in a part of its own can exceed the limit.
            if slot.staged.bytes.len().max(slot.staged.default.len()) > part_limit {
                let mut units = (0..rows).map(|row| column.units(row));
                if let Some(units) = units.find(|&units| units > part_limit) {
                    return Err(other_err!(
                        "TiForth scan: a cell of {} bytes exceeds the Arrow offsets of a page",
                        units
                    ));
                }
            }
            for &(start, len) in ranges {
                parts.push(if len == 0 {
                    (start, column.empty())
                } else {
                    (start, column.build(&slot.staged, start, len, memory)?)
                });
            }
        }
    }
    Ok(parts)
}
