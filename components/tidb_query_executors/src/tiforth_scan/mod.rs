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
//! Limits on malformed storage and Arrow input sizes:
//!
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

use std::sync::{Arc, Mutex};

use arrow_array::ArrayRef;
use arrow_schema::{DataType, Field, FieldRef, Fields, TimeUnit};
pub(crate) use gather::gather;
use smallvec::SmallVec;
use tidb_query_common::{Result, error::Error};
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeTp,
    codec::{
        batch::{LazyBatchColumn, LazyBatchColumnVec},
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

#[cfg(any(test, feature = "testexport"))]
use crate::runner::{BoundaryReceipt, RouteCapture};
use crate::{
    interface::BatchExecuteResult,
    tiforth_direct::{DirectColumns, DirectPage, Part},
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

    /// Record the number of complete rows in each externally owned column.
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
}

impl V2Check {
    fn of(tp: FieldTypeTp, unsigned: bool) -> Self {
        match tp {
            FieldTypeTp::LongLong
            | FieldTypeTp::Tiny
            | FieldTypeTp::Short
            | FieldTypeTp::Int24
            | FieldTypeTp::Long => {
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
                debug_assert!(columns[index].is_empty());
                columns[index] = LazyBatchColumn::External(rows);
            }
        }
    }

    fn publish(&mut self, rows: usize, _ctx: &mut EvalContext) -> Option<(usize, Error)> {
        let claims = self.handle.claims()?.clone();
        let mut pending = self.slots.take()?;
        let stored: Vec<_> = pending
            .iter_mut()
            .map(|slot| match slot {
                Some(slot) if slot.target.decode.is_none() => Some(Arc::new(std::mem::replace(
                    &mut slot.staged,
                    Staged::new(&self.memory),
                ))),
                _ => None,
            })
            .collect();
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
        let part = Part {
            start: 0,
            len: rows,
            columns: vec![None; stored.len()],
        };
        let classes = vec![None; stored.len()];
        let mut page = DirectPage::new(rows, vec![part], stored.into(), classes.into(), claims);
        page.demand = Some(input);
        self.handle.publish(page);
        None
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
    pub(crate) fn activate(
        &mut self,
        index: usize,
        active: &[usize],
        ctx: &mut EvalContext,
    ) -> Result<Option<Decoded>> {
        if active.is_empty() {
            return Ok(None);
        }
        let index = self.aliases.as_ref().map_or(index, |a| a[index]);
        let Some(slot) = self
            .slots
            .get_mut(index)
            .filter(|slot| slot.as_ref().is_some_and(|s| s.target.decode.is_some()))
        else {
            return Ok(None);
        };
        let slot = slot.as_mut().unwrap();
        let rows = self.rows;
        if slot.staged.len() < rows {
            return Err(other_err!("TiForth scan: incomplete column {}", index));
        }
        // Reuse the admitted tag buffer for the bitmap. The high bit is
        // free in all five staging tags. Visits can repeat or run backwards.
        const LIVE: u8 = 0x80;
        for &row in active {
            if row >= rows {
                return Err(other_err!("TiForth scan: row outside the page"));
            }
            slot.staged.tags[row] |= LIVE;
        }
        #[cfg(any(test, feature = "testexport"))]
        let mut bytes = 0;
        for row in 0..rows {
            if slot.staged.tags[row] & LIVE == 0 {
                slot.staged.tags[row] = NULL;
            } else {
                slot.staged.tags[row] &= !LIVE;
                #[cfg(any(test, feature = "testexport"))]
                {
                    let (start, end) = slot.staged.span(row);
                    bytes += (end - start) as u64;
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
        let converted = convert(slot, rows, ctx, &self.memory, self.part_limit);
        #[cfg(any(test, feature = "testexport"))]
        if let Some(timer) = timer {
            self.receipt.ns += timer.saturating_elapsed().as_nanos() as u64;
            self.receipt.bytes += bytes;
        }
        match converted {
            Ok((column, None)) => Ok(Some(column)),
            Ok((_, Some((_, error)))) | Err(error) => {
                self.spare = None;
                Err(error)
            }
        }
    }
}

/// One physical column, before intersection with existing page breaks.
/// Keep the common fixed-width and one-page cases inline.
pub(crate) struct Decoded {
    pub(crate) parts: SmallVec<[(usize, ArrayRef); 1]>,
    pub(crate) classes: Option<Arc<[u8]>>,
}

/// The codec exposes a valid prefix for differential tests. A bound
/// expression rejects the batch on any failure, including a late part.
fn convert(
    slot: &Slot,
    rows: usize,
    ctx: &mut EvalContext,
    memory: &HostMemory,
    part_limit: usize,
) -> Result<(Decoded, Option<(usize, Error)>)> {
    let (pending, mut failure) = decode::column(
        slot.target.decode.as_ref().expect("claimed input"),
        &slot.target.native,
        &slot.staged,
        rows,
        ctx,
        memory,
    )?;
    let mut limit = failure.as_ref().map_or(rows, |(row, _)| *row);
    let mut parts = SmallVec::new();
    let mut classes = None;
    match pending {
        decode::Pending::Fixed(array) => {
            let array = if array.len() == limit {
                array
            } else {
                array.slice(0, limit)
            };
            parts.push((0, array));
        }
        decode::Pending::Var(column) => {
            let mut start = 0;
            let mut used = 0;
            for row in 0..limit {
                let units = column.units(row);
                if units > part_limit {
                    limit = row;
                    failure = Some((
                        row,
                        other_err!(
                            "TiForth scan: a cell of {} bytes exceeds the Arrow offsets of a page",
                            units
                        ),
                    ));
                    break;
                }
                if used + units > part_limit {
                    parts.push((
                        start,
                        column.build(&slot.staged, start, row - start, memory)?,
                    ));
                    start = row;
                    used = 0;
                }
                used += units;
            }
            if limit > start {
                parts.push((
                    start,
                    column.build(&slot.staged, start, limit - start, memory)?,
                ));
            } else if parts.is_empty() {
                parts.push((0, column.empty()));
            }
            classes = column.classes.map(|mut c| {
                c.truncate(limit);
                Arc::from(c)
            });
        }
    }
    Ok((Decoded { parts, classes }, failure))
}
