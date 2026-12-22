// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Arrow result pages straight into a coprocessor response.
//!
//! A TiForth DAG root hands the Arrow pages of a runner iteration to the
//! runner (`BatchExecutor::take_arrow_output`) instead of writing them back
//! into TiKV columns. [`ResponseEncoder`] writes TypeChunk columns
//! (`chunk.rs`) or TypeDefault datums (`datum.rs`) from those pages.
//!
//! The target is byte equality with the path it replaces: the root's
//! write-back ([`WriteBack::columns`]) followed by
//! `LazyBatchColumnVec::encode_chunk` or `encode`. Every value goes through
//! the conversion the write-back uses, and the bytes come from the native
//! encoders or are laid out as they lay them out. A failure reports the
//! error the write-back reports first ([`ArrowOutput::precede`]).
//!
//! One rule is new: only the cells the response holds are converted, so a
//! bad value in a column outside `output_offsets` or in a row a LIMIT drops no
//! longer fails the request. As today, nothing here reads a field's NOT NULL
//! flag: a TiForth Projection enforces its declared output nullability
//! itself, and a native field type may be NOT NULL over a NULL value.
//!
//! A TiForth Selection at the root hands the scan's page
//! ([`WriteBack::Scan`], `tiforth_direct`). A slot a Selection reads is
//! decoded Arrow, written as native writes the column its RPN decoded. A slot
//! only the response reads is the scan's stored cells ([`StoredCells`]),
//! written as native writes a raw column: TypeDefault copies each datum,
//! TypeChunk builds the native chunk column from them.

mod chunk;
mod datum;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use arrow_array::{
    Array, BinaryArray, BooleanArray, Decimal128Array, Decimal256Array, DurationNanosecondArray,
    FixedSizeBinaryArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
    Int64Array, ListArray, RecordBatch, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
    types::{
        Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
    },
};
use arrow_buffer::i256;
use arrow_schema::{DataType, Field, TimeUnit};
use broken_pipeline::traits::arrow::Batch;
use smallvec::SmallVec;
use tidb_query_common::{Result, error::Error};
use tidb_query_datatype::{
    FieldTypeAccessor,
    codec::{
        batch::LazyBatchColumnVec,
        chunk::Column,
        data_type::Real,
        mysql::{Decimal, Duration, Time, VectorFloat32Ref, json::JsonRef},
    },
    expr::EvalContext,
};
use tiforth_types::{
    CivilColumn, DecimalIntermediate, DecimalIntermediateLayout, IntegerStorage, IntegerWord,
    SqlKind, binary_json::JsonEncoding,
};
use tipb::FieldType;

use crate::tiforth_projection::{
    civil_cell, civil_column, civil_time, decimal_digits, duration, duration_fsp, fitted_decimal,
    json_cell, resolved,
};

/// Rows of one page in output order. None is every row of the (possibly
/// sliced) page.
pub(crate) type Rows<'a> = Option<&'a [u32]>;

/// One Arrow result page and the rows of it the response holds.
pub(crate) struct ArrowPage {
    pub(crate) batch: Batch,
    pub(crate) rows: Option<arrow_buffer::ScalarBuffer<u32>>,
    /// The stored cells of the scan slots the response copies (a scan page
    /// at the root).
    pub(crate) stored: Option<StoredCells>,
}

/// The stored cells of a scan page, by scan slot: row `first` is row 0 of the
/// page's batch.
#[derive(Clone)]
pub(crate) struct StoredCells {
    pub(crate) first: usize,
    pub(crate) slots: Arc<[Option<Arc<crate::tiforth_scan::Staged>>]>,
}

impl StoredCells {
    fn slot(&self, slot: usize) -> Option<&crate::tiforth_scan::Staged> {
        self.slots.get(slot)?.as_deref()
    }
}

impl ArrowPage {
    fn rows(&self) -> Rows<'_> {
        self.rows.as_deref()
    }

    fn len(&self) -> usize {
        self.rows
            .as_ref()
            .map_or(self.batch.num_rows(), |rows| rows.len())
    }

    /// Keep the first `rows` rows.
    fn limit(&mut self, rows: usize) {
        match &mut self.rows {
            Some(selected) => *selected = selected.slice(0, rows),
            None => self.batch = Arc::new(self.batch.slice(0, rows)),
        }
    }
}

/// The write-back a TiForth root uses for the TiKV columns it returns. It
/// selects the Arrow types the root returns and their diagnostics.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum WriteBack {
    /// `tiforth_projection::output_columns`: Projection, HashAgg and TopN.
    Projection,
    /// The prepared scalar or ordered aggregate (`aggregate_columns`).
    Aggregate,
    /// The grouped COUNT's `[count, key]` columns (`count_columns`).
    Count,
    /// A scan page under TiForth Selections: the scan's columns, which no
    /// write-back converted (`tiforth_direct::DirectPage::output`).
    Scan,
}

impl WriteBack {
    /// Today's write-back of one page into TiKV columns.
    pub(crate) fn columns(
        self,
        page: &RecordBatch,
        schema: &[FieldType],
    ) -> Result<LazyBatchColumnVec> {
        match self {
            Self::Projection => crate::tiforth_projection::output_columns(page, schema),
            Self::Aggregate => crate::tiforth_count::aggregate_columns(page),
            Self::Count => crate::tiforth_count::count_columns(page),
            Self::Scan => Err(other_err!(
                "TiForth response: a scan page has no write-back"
            )),
        }
    }

    fn real(self, value: f64) -> Result<f64> {
        let real = match self {
            Self::Projection | Self::Scan => crate::tiforth_projection::real(value),
            Self::Aggregate | Self::Count => crate::tiforth_count::aggregate_real(value),
        };
        real.map(Real::into_inner)
    }

    fn words(self, cell: &[u8]) -> Result<Decimal> {
        match self {
            Self::Projection | Self::Scan => crate::tiforth_projection::working_decimal_cell(cell),
            Self::Aggregate | Self::Count => crate::tiforth_count::aggregate_decimal(cell),
        }
    }

    fn diagnostic(self, error: impl std::fmt::Display) -> Error {
        match self {
            Self::Projection | Self::Scan => crate::tiforth_projection::diagnostic(error),
            Self::Aggregate | Self::Count => crate::tiforth_count::diagnostic(error),
        }
    }
}

/// The Arrow pages a TiForth DAG root returns for one runner iteration, in
/// output order. The batch that carries them has one logical row per
/// selected row and no TiKV columns.
pub struct ArrowOutput {
    pub(crate) writer: WriteBack,
    /// The page column of each result slot. None is the identity.
    pub(crate) permutation: Option<Arc<[usize]>>,
    pub(crate) pages: SmallVec<[ArrowPage; 1]>,
}

impl ArrowOutput {
    pub(crate) fn new(writer: WriteBack) -> Self {
        Self {
            writer,
            permutation: None,
            pages: SmallVec::new(),
        }
    }

    pub(crate) fn permuted(mut self, permutation: Arc<[usize]>) -> Self {
        self.permutation = Some(permutation);
        self
    }

    /// Hand through the Arrow traversal. A slice and a gather both share
    /// storage with the producing operator.
    pub(crate) fn push_selected(&mut self, batch: tiforth_types::Batch) {
        use tiforth_types::RecordBatchRows;
        let (page, rows) = batch.into_parts();
        match rows {
            RecordBatchRows::All => self.push(page),
            RecordBatchRows::Slice { offset, len } => self.push(Arc::new(page.slice(offset, len))),
            RecordBatchRows::Gather(indices) => self.pages.push(ArrowPage {
                batch: page,
                rows: Some(indices.values().clone()),
                stored: None,
            }),
        }
    }

    /// Append every row of a page.
    pub(crate) fn push(&mut self, batch: Batch) {
        self.pages.push(ArrowPage {
            batch,
            rows: None,
            stored: None,
        });
    }

    pub(crate) fn rows(&self) -> usize {
        self.pages.iter().map(ArrowPage::len).sum()
    }

    pub(crate) fn clear(&mut self) {
        self.pages.clear();
    }

    /// The pages collected so far, leaving the same writer and permutation
    /// for the next batch. None without a page.
    pub(crate) fn take(&mut self) -> Option<Self> {
        if self.pages.is_empty() {
            return None;
        }
        Some(Self {
            writer: self.writer,
            permutation: self.permutation.clone(),
            pages: std::mem::take(&mut self.pages),
        })
    }

    /// Keep the first `rows` rows, as LIMIT keeps a prefix of the logical
    /// rows.
    pub(crate) fn truncate(&mut self, rows: usize) {
        let mut left = rows;
        let mut kept = 0;
        for page in &mut self.pages {
            if left == 0 {
                break;
            }
            let len = page.len();
            if len > left {
                page.limit(left);
            }
            left -= len.min(left);
            kept += 1;
        }
        self.pages.truncate(kept);
    }

    /// Today's write-back converts every column of every page, in page and
    /// slot order, before any byte of the response is encoded, and stops at
    /// its first failure. Report that failure ahead of `error`, which came
    /// later on the same pages. A page with a vector result has no
    /// write-back to compare with. Only error paths call this.
    pub(crate) fn precede(&self, error: Error, schema: &[FieldType]) -> Error {
        if self.writer == WriteBack::Scan {
            return error;
        }
        let vector = |page: &&ArrowPage| {
            let fields = page.batch.schema_ref().fields();
            fields
                .iter()
                .any(|field| matches!(field.data_type(), DataType::List(_)))
        };
        self.pages
            .iter()
            .filter(|page| !vector(page))
            .find_map(|page| self.writer.columns(&page.batch, schema).err())
            .unwrap_or(error)
    }
}

/// The response encoder of one request. It binds on the first Arrow output
/// of the root, because the output offsets and the encode type are known
/// only once the runner exists.
pub(crate) struct ResponseEncoder {
    /// One per result slot, as the write-back converts every slot. None: a
    /// scan slot whose stored cells the response copies.
    columns: Vec<Option<WireColumn>>,
    offsets: Vec<usize>,
}

impl ResponseEncoder {
    pub(crate) fn bind(
        schema: &[FieldType],
        output: &ArrowOutput,
        output_offsets: &[u32],
    ) -> Result<Self> {
        Self::bind_slots(schema, output, output_offsets)
            .map_err(|error| output.precede(error, schema))
    }

    fn bind_slots(
        schema: &[FieldType],
        output: &ArrowOutput,
        output_offsets: &[u32],
    ) -> Result<Self> {
        let page = output
            .pages
            .first()
            .ok_or_else(|| other_err!("TiForth response: no Arrow page to bind"))?;
        let fields = page.batch.schema_ref().fields();
        if output.permutation.is_none() && fields.len() != schema.len() {
            return Err(output
                .writer
                .diagnostic("unexpected projection result count"));
        }
        let columns = schema
            .iter()
            .enumerate()
            .map(|(slot, native)| {
                let column = match &output.permutation {
                    Some(permutation) => *permutation
                        .get(slot)
                        .ok_or_else(|| other_err!("TiForth response: unmapped result slot"))?,
                    None => slot,
                };
                // A scan slot no Selection decoded.
                if column == usize::MAX && output.writer == WriteBack::Scan {
                    return Ok(None);
                }
                let field = fields
                    .get(column)
                    .ok_or_else(|| other_err!("TiForth response: missing page column"))?;
                WireColumn::bind(output.writer, native, field, column).map(Some)
            })
            .collect::<Result<Vec<_>>>()?;
        let offsets = output_offsets
            .iter()
            .map(|&offset| {
                let offset = offset as usize;
                if offset < columns.len() {
                    Ok(offset)
                } else {
                    Err(other_err!("TiForth response: invalid output offset"))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { columns, offsets })
    }

    /// Every page must carry the bound type in each read column, and every
    /// selected row must be inside its page.
    fn check_pages(&self, output: &ArrowOutput) -> Result<()> {
        for page in &output.pages {
            let len = page.batch.num_rows();
            if page
                .rows()
                .is_some_and(|rows| rows.iter().any(|&row| row as usize >= len))
            {
                return Err(other_err!(
                    "TiForth response: selected row outside its page"
                ));
            }
            for &slot in &self.offsets {
                let Some(column) = &self.columns[slot] else {
                    if page.stored.as_ref().and_then(|s| s.slot(slot)).is_none() {
                        return Err(other_err!(
                            "TiForth response: no stored cells for result slot {}",
                            slot
                        ));
                    }
                    continue;
                };
                let array = page
                    .batch
                    .columns()
                    .get(column.column)
                    .ok_or_else(|| other_err!("TiForth response: missing page column"))?;
                if array.data_type() != &column.data_type {
                    return Err(column
                        .writer
                        .diagnostic("unexpected projection result type"));
                }
            }
        }
        Ok(())
    }
}

/// The TiKV form of one result slot, bound once per request.
struct WireColumn {
    kind: CellKind,
    /// The page column, after the root's permutation.
    column: usize,
    data_type: DataType,
    /// The field type's UNSIGNED flag: a TypeDefault integer is a UINT datum.
    unsigned: bool,
    /// The TypeChunk slot width native `Column::new` takes from the field
    /// type; None for a variable-width column.
    width: Option<usize>,
    tp: i32,
    writer: WriteBack,
}

/// The Arrow storage of a result slot and the conversion its write-back
/// applies to each value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CellKind {
    /// An integer at its declared width: the 64-bit word (`T::word`).
    Int(IntegerStorage),
    /// A predicate result: BIGINT 0 or 1.
    Bool,
    F32,
    F64,
    /// A working DECIMAL in the `Words` layout.
    Words,
    Decimal128 {
        precision: u8,
        scale: u8,
    },
    Decimal256 {
        precision: u8,
        scale: u8,
    },
    /// DATE, DATETIME or TIMESTAMP (statement time) under the declaration.
    Civil(SqlKind),
    Duration {
        fsp: u8,
    },
    Bytes,
    Json,
    /// `List<Float32>`, which no write-back reads today.
    Vector,
}

impl WireColumn {
    fn bind(writer: WriteBack, native: &FieldType, field: &Field, column: usize) -> Result<Self> {
        let kind = match writer {
            WriteBack::Projection | WriteBack::Scan => projection_kind(native, field)?,
            WriteBack::Aggregate => match field.data_type() {
                DataType::Int64 => CellKind::Int(IntegerStorage::Int64),
                DataType::Float64 => CellKind::F64,
                DataType::FixedSizeBinary(width) if *width == DecimalIntermediate::WIDTH as i32 => {
                    CellKind::Words
                }
                _ => return Err(writer.diagnostic("unbound aggregate output type")),
            },
            WriteBack::Count => match field.data_type() {
                DataType::Int64 => CellKind::Int(IntegerStorage::Int64),
                _ => return Err(writer.diagnostic("invalid output type")),
            },
        };
        let accessor = native.as_accessor();
        let width = Column::new(accessor.tp(), 0).get_fixed_len();
        Ok(Self {
            kind,
            column,
            data_type: field.data_type().clone(),
            unsigned: accessor.is_unsigned(),
            width: (width > 0).then_some(width),
            tp: native.get_tp(),
            writer,
        })
    }

    /// The TypeChunk slot width. Native `Column` writes a value of another
    /// width over its neighbours, so such a pair cannot be encoded.
    fn chunk_width(&self) -> Result<Option<usize>> {
        let fits = match (self.kind, self.width) {
            (
                CellKind::Int(_) | CellKind::Bool | CellKind::Civil(_) | CellKind::Duration { .. },
                Some(8),
            ) => true,
            (CellKind::F32 | CellKind::F64, Some(4 | 8)) => true,
            (
                CellKind::Words | CellKind::Decimal128 { .. } | CellKind::Decimal256 { .. },
                Some(width),
            ) => width == std::mem::size_of::<Decimal>(),
            (CellKind::Bytes | CellKind::Json | CellKind::Vector, None) => true,
            _ => false,
        };
        if !fits {
            return Err(other_err!(
                "TiForth response: a {:?} result cannot fill a chunk column of field type {}",
                self.kind,
                self.tp
            ));
        }
        Ok(self.width)
    }

    /// This slot over one page.
    fn view<'a>(&'a self, page: &'a RecordBatch) -> Result<View<'a>> {
        let array = page.column(self.column).as_ref();
        let values = match self.kind {
            CellKind::Int(storage) => Values::Int(match storage {
                IntegerStorage::Int8 => Ints::Int8(downcast(array)?),
                IntegerStorage::Int16 => Ints::Int16(downcast(array)?),
                IntegerStorage::Int32 => Ints::Int32(downcast(array)?),
                IntegerStorage::Int64 => Ints::Int64(downcast(array)?),
                IntegerStorage::UInt8 => Ints::UInt8(downcast(array)?),
                IntegerStorage::UInt16 => Ints::UInt16(downcast(array)?),
                IntegerStorage::UInt32 => Ints::UInt32(downcast(array)?),
                IntegerStorage::UInt64 => Ints::UInt64(downcast(array)?),
            }),
            CellKind::Bool => Values::Bool(downcast(array)?),
            CellKind::F32 => Values::F32(downcast(array)?),
            CellKind::F64 => Values::F64(downcast(array)?),
            CellKind::Words => Values::Words(downcast(array)?),
            CellKind::Decimal128 { precision, scale } => {
                Values::Decimal128(downcast(array)?, precision, scale)
            }
            CellKind::Decimal256 { precision, scale } => {
                Values::Decimal256(downcast(array)?, precision, scale)
            }
            CellKind::Civil(kind) => Values::Civil(civil_column(downcast(array)?, kind)?, kind),
            CellKind::Duration { fsp } => Values::Duration(downcast(array)?, fsp),
            CellKind::Bytes => Values::Bytes(downcast(array)?),
            CellKind::Json => Values::Json(downcast(array)?),
            CellKind::Vector => {
                let list: &ListArray = downcast(array)?;
                Values::Vector(list, downcast(list.values().as_ref())?)
            }
        };
        Ok(View {
            column: self,
            array,
            values,
            decoder: None,
        })
    }
}

/// The cell kind of a Projection, HashAgg or TopN result, as
/// `tiforth_projection::output_columns` reads it. The tests keep the two
/// tables equal.
fn projection_kind(native: &FieldType, field: &Field) -> Result<CellKind> {
    use crate::tiforth_projection::diagnostic;

    Ok(match field.data_type() {
        data_type if data_type.is_integer() => CellKind::Int(
            IntegerStorage::from_data_type(data_type)
                .ok_or_else(|| diagnostic("unexpected integer result"))?,
        ),
        DataType::Boolean => CellKind::Bool,
        DataType::Float32 => CellKind::F32,
        DataType::Float64 => CellKind::F64,
        DataType::Duration(TimeUnit::Nanosecond) => CellKind::Duration {
            fsp: duration_fsp(native)?,
        },
        DataType::FixedSizeBinary(_) => {
            if !DecimalIntermediateLayout::from_arrow_field(field)
                .map_err(diagnostic)?
                .is_some_and(|(layout, _)| layout == DecimalIntermediateLayout::Words)
            {
                return Err(diagnostic("unexpected working DECIMAL output"));
            }
            CellKind::Words
        }
        data_type @ DataType::Decimal128(..) => {
            let (precision, scale) = decimal_digits(data_type)?;
            CellKind::Decimal128 { precision, scale }
        }
        data_type @ DataType::Decimal256(..) => {
            let (precision, scale) = decimal_digits(data_type)?;
            CellKind::Decimal256 { precision, scale }
        }
        DataType::Struct(_) => CellKind::Civil(resolved::field_type(native)?.kind),
        DataType::Binary => {
            if JsonEncoding::from_arrow_field(field)
                .map_err(diagnostic)?
                .is_some()
            {
                CellKind::Json
            } else {
                CellKind::Bytes
            }
        }
        DataType::List(item) if item.data_type() == &DataType::Float32 => CellKind::Vector,
        _ => return Err(diagnostic("unexpected projection result type")),
    })
}

fn downcast<'a, T: 'static>(array: &'a dyn Array) -> Result<&'a T> {
    array
        .as_any()
        .downcast_ref()
        .ok_or_else(|| other_err!("TiForth response: unexpected Arrow array"))
}

/// The integer storages, each read as its 64-bit word.
#[derive(Clone, Copy)]
enum Ints<'a> {
    Int8(&'a Int8Array),
    Int16(&'a Int16Array),
    Int32(&'a Int32Array),
    Int64(&'a Int64Array),
    UInt8(&'a UInt8Array),
    UInt16(&'a UInt16Array),
    UInt32(&'a UInt32Array),
    UInt64(&'a UInt64Array),
}

impl Ints<'_> {
    fn word(self, row: usize) -> i64 {
        match self {
            Self::Int8(array) => Int8Type::word(array.value(row)),
            Self::Int16(array) => Int16Type::word(array.value(row)),
            Self::Int32(array) => Int32Type::word(array.value(row)),
            Self::Int64(array) => Int64Type::word(array.value(row)),
            Self::UInt8(array) => UInt8Type::word(array.value(row)),
            Self::UInt16(array) => UInt16Type::word(array.value(row)),
            Self::UInt32(array) => UInt32Type::word(array.value(row)),
            Self::UInt64(array) => UInt64Type::word(array.value(row)),
        }
    }
}

/// The typed arrays of one slot on one page.
#[derive(Clone, Copy)]
enum Values<'a> {
    Int(Ints<'a>),
    Bool(&'a BooleanArray),
    F32(&'a Float32Array),
    F64(&'a Float64Array),
    Words(&'a FixedSizeBinaryArray),
    Decimal128(&'a Decimal128Array, u8, u8),
    Decimal256(&'a Decimal256Array, u8, u8),
    Civil(CivilColumn<'a>, SqlKind),
    Duration(&'a DurationNanosecondArray, u8),
    Bytes(&'a BinaryArray),
    Json(&'a BinaryArray),
    Vector(&'a ListArray, &'a Float32Array),
}

/// One converted cell, as the write-back stores it in a TiKV column.
enum Value<'a> {
    Int(i64),
    Real(f64),
    Decimal(Decimal),
    Time(Time),
    Duration(Duration),
    Bytes(&'a [u8]),
    Json(JsonRef<'a>),
    Vector(VectorFloat32Ref<'a>),
}

/// One slot over one page.
struct View<'a> {
    column: &'a WireColumn,
    array: &'a dyn Array,
    values: Values<'a>,
    /// The write-back decodes the civil cells of a page column with one
    /// default context (`column_values::write_civil`).
    decoder: Option<EvalContext>,
}

impl<'a> View<'a> {
    fn is_null(&self, row: usize) -> bool {
        self.array.is_null(row)
    }

    /// The cell at physical row `row`, converted as the write-back converts
    /// it. None is SQL NULL, whatever the slot holds.
    fn value(&mut self, row: usize) -> Result<Option<Value<'a>>> {
        let writer = self.column.writer;
        if let Values::Civil(dates, kind) = self.values {
            let Some(date) = civil_cell(&dates, row)? else {
                return Ok(None);
            };
            let decoder = self.decoder.get_or_insert_with(EvalContext::default);
            return Ok(Some(Value::Time(civil_time(decoder, date, kind)?)));
        }
        if self.array.is_null(row) {
            return Ok(None);
        }
        Ok(Some(match self.values {
            Values::Int(ints) => Value::Int(ints.word(row)),
            Values::Bool(array) => Value::Int(i64::from(array.value(row))),
            Values::F32(array) => Value::Real(writer.real(f64::from(array.value(row)))?),
            Values::F64(array) => Value::Real(writer.real(array.value(row))?),
            Values::Words(array) => Value::Decimal(writer.words(array.value(row))?),
            Values::Decimal128(array, precision, scale) => Value::Decimal(fitted_decimal(
                i256::from(array.value(row)),
                precision,
                scale,
            )?),
            Values::Decimal256(array, precision, scale) => {
                Value::Decimal(fitted_decimal(array.value(row), precision, scale)?)
            }
            Values::Civil(..) => unreachable!("read above"),
            Values::Duration(array, fsp) => Value::Duration(duration(array.value(row), fsp)?),
            Values::Bytes(array) => Value::Bytes(array.value(row)),
            Values::Json(array) => Value::Json(json_cell(array.value(row))?),
            Values::Vector(list, lanes) => Value::Vector(vector(list, lanes, row)?),
        }))
    }
}

/// The lanes of one vector cell, checked as a native vector value.
fn vector<'a>(
    list: &ListArray,
    lanes: &'a Float32Array,
    row: usize,
) -> Result<VectorFloat32Ref<'a>> {
    let offsets = list.value_offsets();
    let (start, end) = (offsets[row] as usize, offsets[row + 1] as usize);
    let bytes = lanes.values().inner().as_slice();
    let width = std::mem::size_of::<f32>();
    Ok(VectorFloat32Ref::new(&bytes[start * width..end * width])?)
}

/// The physical rows of a page in output order.
enum RowIter<'a> {
    All(std::ops::Range<usize>),
    Selected(std::slice::Iter<'a, u32>),
}

impl<'a> RowIter<'a> {
    fn new(len: usize, rows: Rows<'a>) -> Self {
        match rows {
            Some(rows) => Self::Selected(rows.iter()),
            None => Self::All(0..len),
        }
    }
}

impl Iterator for RowIter<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        match self {
            Self::All(rows) => rows.next(),
            Self::Selected(rows) => rows.next().map(|&row| row as usize),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::All(rows) => rows.size_hint(),
            Self::Selected(rows) => rows.size_hint(),
        }
    }
}
