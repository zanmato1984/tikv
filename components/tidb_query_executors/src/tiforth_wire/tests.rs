// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Differential tests. Each output runs through today's path (the root's
//! write-back of every page, appended into one batch, then the native
//! encoder over the batch's logical rows) and through `ResponseEncoder`, in
//! TypeChunk and TypeDefault. The bytes, or the error text, must be equal.

use std::sync::Arc;

use arrow_array::{
    ArrayRef, ArrowPrimitiveType, BinaryArray, BooleanArray, Decimal128Array, Decimal256Array,
    DurationNanosecondArray, FixedSizeBinaryArray, Float32Array, ListArray, PrimitiveArray,
    RecordBatch, StructArray, UInt8Array, UInt64Array, new_null_array,
    types::{
        Float32Type, Float64Type, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type,
        UInt32Type, UInt64Type,
    },
};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, i256};
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use tidb_query_datatype::{
    FieldTypeFlag, FieldTypeTp,
    builder::FieldTypeBuilder,
    codec::{
        batch::{LazyBatchColumn, LazyBatchColumnVec},
        data_type::{ChunkedVec, ChunkedVecVectorFloat32, VectorValue},
        mysql::{Decimal, VectorFloat32},
    },
    expr::{EvalConfig, EvalContext},
};
use tiforth_types::{
    DateTimeValue, DecimalIntermediate, DecimalIntermediateLayout, LogicalField, PhysicalLayout,
    SqlKind, SqlType, binary_json::JsonEncoding,
};
use tipb::{EncodeType, FieldType};

use super::*;

/// Rows of each test column: enough for pages of 64 and 65 rows.
const ROWS: usize = 70;

type Pages = Vec<(Batch, Option<Vec<u32>>)>;

fn declared(tp: FieldTypeTp, decimal: isize, flag: FieldTypeFlag) -> FieldType {
    let mut field = FieldTypeBuilder::new()
        .tp(tp)
        .flen(20)
        .decimal(decimal)
        .flag(flag)
        .build();
    field.set_collate(63);
    field.set_charset("binary".into());
    field
}

fn plain(tp: FieldTypeTp) -> FieldType {
    declared(tp, 0, FieldTypeFlag::empty())
}

/// The validity patterns of every column: NULL at the first row, every
/// eighth row and the last row; no NULL with and without a validity buffer;
/// every row NULL.
fn patterns() -> [Option<Vec<bool>>; 4] {
    let sparse = (0..ROWS)
        .map(|row| !row.is_multiple_of(8) && row != ROWS - 1)
        .collect();
    [
        Some(sparse),
        Some(vec![true; ROWS]),
        None,
        Some(vec![false; ROWS]),
    ]
}

fn is_null(valid: &Option<Vec<bool>>, row: usize) -> bool {
    valid.as_ref().is_some_and(|valid| !valid[row])
}

fn nulls(valid: &Option<Vec<bool>>) -> Option<NullBuffer> {
    valid.clone().map(NullBuffer::from)
}

/// A primitive column; a NULL slot holds `garbage`.
fn primitive<T: ArrowPrimitiveType>(
    valid: &Option<Vec<bool>>,
    garbage: T::Native,
    value: impl Fn(usize) -> T::Native,
) -> ArrayRef {
    let values: Vec<_> = (0..ROWS)
        .map(|row| {
            if is_null(valid, row) {
                garbage
            } else {
                value(row)
            }
        })
        .collect();
    Arc::new(PrimitiveArray::<T>::new(values.into(), nulls(valid)))
}

/// A Binary column; a NULL slot covers garbage bytes.
fn binary(valid: &Option<Vec<bool>>, cell: impl Fn(usize) -> Vec<u8>) -> ArrayRef {
    let mut offsets = vec![0i32];
    let mut data = Vec::new();
    for row in 0..ROWS {
        if is_null(valid, row) {
            data.extend_from_slice(b"garbage under NULL");
        } else {
            data.extend(cell(row));
        }
        offsets.push(data.len() as i32);
    }
    Arc::new(BinaryArray::new(
        OffsetBuffer::new(offsets.into()),
        Buffer::from(data),
        nulls(valid),
    ))
}

fn page(fields: Vec<Field>, columns: Vec<ArrayRef>) -> Batch {
    Arc::new(RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap())
}

fn arrow_output(writer: WriteBack, pages: Pages) -> ArrowOutput {
    let mut output = ArrowOutput::new(writer);
    output.pages = pages
        .into_iter()
        .map(|(batch, rows)| ArrowPage {
            batch,
            rows: rows.map(Into::into),
            stored: None,
        })
        .collect();
    output
}

/// Today's path over the same pages. `limit` keeps a prefix of the logical
/// rows, as a LIMIT above the root does.
fn today(
    output: &ArrowOutput,
    schema: &[FieldType],
    offsets: &[u32],
    encode: EncodeType,
    ctx: &mut EvalContext,
) -> Result<Vec<u8>> {
    let mut batch: Option<LazyBatchColumnVec> = None;
    let mut logical_rows = Vec::new();
    for page in &output.pages {
        let mut written = output.writer.columns(&page.batch, schema)?;
        let base = batch.as_ref().map_or(0, LazyBatchColumnVec::rows_len);
        match &page.rows {
            Some(rows) => logical_rows.extend(rows.iter().map(|&row| base + row as usize)),
            None => logical_rows.extend(base..base + page.batch.num_rows()),
        }
        batch = Some(match batch.take() {
            None => written,
            Some(mut batch) => {
                crate::tiforth_grouped::append(&mut batch, &mut written);
                batch
            }
        });
    }
    let Some(mut batch) = batch else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    if encode == EncodeType::TypeDefault {
        batch.encode(&logical_rows, offsets, schema, &mut out, ctx)?;
    } else {
        batch.encode_chunk(&logical_rows, offsets, schema, &mut out, ctx)?;
    }
    Ok(out)
}

fn wire(
    output: &ArrowOutput,
    schema: &[FieldType],
    offsets: &[u32],
    encode: EncodeType,
    ctx: &mut EvalContext,
) -> Result<Vec<u8>> {
    let encoder = ResponseEncoder::bind(schema, output, offsets)?;
    let mut out = Vec::new();
    if encode == EncodeType::TypeDefault {
        encoder.encode_default(output, schema, ctx, &mut out)?;
    } else {
        encoder.encode_chunk(output, schema, ctx, &mut out)?;
    }
    Ok(out)
}

/// Both encodings agree with today's path. Returns whether they succeeded.
/// TiKV has no chunk form of a SET: the runner answers in datums.
fn assert_same(
    output: &ArrowOutput,
    schema: &[FieldType],
    offsets: &[u32],
    ctx: &mut EvalContext,
) -> bool {
    let mut ok = true;
    let set = |field: &FieldType| field.get_tp() == FieldTypeTp::Set as i32;
    for encode in [EncodeType::TypeChunk, EncodeType::TypeDefault] {
        if encode == EncodeType::TypeChunk && schema.iter().any(set) {
            continue;
        }
        let expected = today(output, schema, offsets, encode, ctx).map_err(|e| e.to_string());
        let actual = wire(output, schema, offsets, encode, ctx).map_err(|e| e.to_string());
        assert_eq!(
            actual, expected,
            "{encode:?} offsets={offsets:?} {schema:?}"
        );
        ok &= expected.is_ok();
    }
    ok
}

/// One column through every page shape: sliced arrays, selections (none,
/// identity, empty, reversed, repeated, sparse), several pages of 1, 7, 9,
/// 64 and 65 rows in one chunk, and a repeated output offset.
fn shapes(
    writer: WriteBack,
    native: &FieldType,
    field: &Field,
    array: &ArrayRef,
    ctx: &mut EvalContext,
) {
    let one = |array: ArrayRef| page(vec![field.clone()], vec![array]);
    let len = array.len() as u32;
    assert_eq!(len, ROWS as u32);
    let mut cases: Vec<Pages> = vec![vec![(one(array.clone()), None)]];
    for offset in [3, 8, 13] {
        cases.push(vec![(one(array.slice(offset, ROWS - offset)), None)]);
    }
    for rows in [
        (0..len).collect(),
        vec![],
        (0..len).rev().collect(),
        vec![5, 5, 0, 69, 69, 8],
        vec![0, 8, 13, 64, 69],
    ] {
        cases.push(vec![(one(array.clone()), Some(rows))]);
    }
    for lengths in [&[1, 7, 9][..], &[64], &[65], &[1, 64, 5]] {
        let mut start = 0;
        let mut pages = Vec::new();
        for &rows in lengths {
            pages.push((one(array.slice(start, rows)), None));
            start += rows;
        }
        cases.push(pages);
    }
    cases.push(vec![
        (one(array.slice(3, 9)), Some(vec![8, 0, 4, 4])),
        (one(array.slice(13, 57)), None),
        (one(array.slice(0, 2)), Some(vec![])),
    ]);
    let schema = std::slice::from_ref(native);
    for pages in cases {
        let output = arrow_output(writer, pages);
        for offsets in [&[0][..], &[0, 0]] {
            assert!(assert_same(&output, schema, offsets, ctx), "{field:?}");
        }
    }
}

fn shapes_of(
    writer: WriteBack,
    native: &FieldType,
    field: &Field,
    build: impl Fn(&Option<Vec<bool>>) -> ArrayRef,
) {
    let mut ctx = EvalContext::default();
    for valid in patterns() {
        shapes(writer, native, field, &build(&valid), &mut ctx);
    }
}

#[test]
fn integers_match_the_write_back() {
    let unsigned = FieldTypeFlag::UNSIGNED;
    let none = FieldTypeFlag::empty();
    let projection = WriteBack::Projection;
    let int = |storage: IntegerStorage| Field::new("i", storage.data_type(), true);
    for tp in [FieldTypeTp::Tiny, FieldTypeTp::Short, FieldTypeTp::LongLong] {
        let native = declared(tp, 0, none);
        shapes_of(projection, &native, &int(IntegerStorage::Int8), |valid| {
            primitive::<Int8Type>(valid, 0x5a, |row| [i8::MIN, i8::MAX, -1, 0, 1][row % 5])
        });
    }
    let native = plain(FieldTypeTp::Short);
    shapes_of(projection, &native, &int(IntegerStorage::Int16), |valid| {
        primitive::<Int16Type>(valid, 0x5a5a, |row| {
            [i16::MIN, i16::MAX, -1, 0, 300][row % 5]
        })
    });
    for tp in [FieldTypeTp::Int24, FieldTypeTp::Long] {
        let native = plain(tp);
        shapes_of(projection, &native, &int(IntegerStorage::Int32), |valid| {
            primitive::<Int32Type>(valid, 0x5a5a_5a5a, |row| {
                [i32::MIN, i32::MAX, -1, 0, -8_388_608][row % 5]
            })
        });
    }
    // Int64 also holds the words of narrower and UNSIGNED fields.
    for tp in [
        FieldTypeTp::Tiny,
        FieldTypeTp::Short,
        FieldTypeTp::Int24,
        FieldTypeTp::Long,
        FieldTypeTp::LongLong,
    ] {
        for flag in [none, unsigned] {
            let native = declared(tp, 0, flag);
            shapes_of(projection, &native, &int(IntegerStorage::Int64), |valid| {
                primitive::<Int64Type>(valid, 0x5a5a_5a5a_5a5a, |row| {
                    [i64::MIN, i64::MAX, -1, 0, 1 << 40][row % 5]
                })
            });
        }
    }
    let native = declared(FieldTypeTp::Tiny, 0, unsigned);
    shapes_of(projection, &native, &int(IntegerStorage::UInt8), |valid| {
        primitive::<UInt8Type>(valid, 0x5a, |row| [0, u8::MAX, 1, 128][row % 4])
    });
    let native = declared(FieldTypeTp::Short, 0, unsigned);
    shapes_of(projection, &native, &int(IntegerStorage::UInt16), |valid| {
        primitive::<UInt16Type>(valid, 0x5a5a, |row| [0, u16::MAX, 1, 1 << 15][row % 4])
    });
    let native = declared(FieldTypeTp::Long, 0, unsigned);
    shapes_of(projection, &native, &int(IntegerStorage::UInt32), |valid| {
        primitive::<UInt32Type>(valid, 0x5a5a_5a5a, |row| [0, u32::MAX, 1, 1 << 31][row % 4])
    });
    let native = declared(FieldTypeTp::LongLong, 0, unsigned);
    shapes_of(projection, &native, &int(IntegerStorage::UInt64), |valid| {
        primitive::<UInt64Type>(valid, 0x5a5a, |row| [0, u64::MAX, 1, 1 << 63][row % 4])
    });
}

#[test]
fn booleans_match_the_write_back() {
    // Predicates leave as BIGINT 0 or 1.
    let native = plain(FieldTypeTp::LongLong);
    let field = Field::new("b", DataType::Boolean, true);
    shapes_of(WriteBack::Projection, &native, &field, |valid| {
        let values = BooleanBuffer::collect_bool(ROWS, |row| row % 3 != 1);
        Arc::new(BooleanArray::new(values, nulls(valid)))
    });
}

#[test]
fn reals_match_the_write_back() {
    let f32s = [
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.5,
        f32::MAX,
        f32::MIN_POSITIVE,
        -2.25,
    ];
    let f64s = [
        0.0,
        -0.0,
        f64::from_bits(1),
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.1,
        f64::MAX,
        f64::MIN_POSITIVE,
        -2.25,
    ];
    // A Float32 under DOUBLE widens and a Float64 under FLOAT narrows, as
    // `Column::from_vector_value` picks the width from the field type.
    for tp in [FieldTypeTp::Float, FieldTypeTp::Double] {
        let native = declared(tp, -1, FieldTypeFlag::empty());
        let field = Field::new("f", DataType::Float32, true);
        shapes_of(WriteBack::Projection, &native, &field, |valid| {
            primitive::<Float32Type>(valid, f32::NAN, |row| f32s[row % f32s.len()])
        });
        let field = Field::new("f", DataType::Float64, true);
        shapes_of(WriteBack::Projection, &native, &field, |valid| {
            primitive::<Float64Type>(valid, f64::NAN, |row| f64s[row % f64s.len()])
        });
    }
}

#[test]
fn a_valid_nan_fails_as_the_write_back_fails() {
    let mut ctx = EvalContext::default();
    let valid = Some(vec![true; ROWS]);
    let writer = WriteBack::Projection;
    let prefix = "TiForth projection";
    for tp in [FieldTypeTp::Float, FieldTypeTp::Double] {
        let native = declared(tp, -1, FieldTypeFlag::empty());
        let field = Field::new("f", DataType::Float64, true);
        let array =
            primitive::<Float64Type>(&valid, 0.0, |row| if row == 40 { f64::NAN } else { 1.0 });
        let output = arrow_output(writer, vec![(page(vec![field], vec![array]), None)]);
        let schema = std::slice::from_ref(&native);
        assert!(!assert_same(&output, schema, &[0], &mut ctx));
        let error = wire(&output, schema, &[0], EncodeType::TypeChunk, &mut ctx);
        assert!(error.unwrap_err().to_string().contains(prefix));
    }
}

fn image(value: &Decimal) -> [u8; DecimalIntermediate::WIDTH] {
    let (negative, integer, fraction, result, words) = value.tiforth_words();
    DecimalIntermediate::from_words(negative, integer, fraction, result, words)
        .unwrap()
        .encode()
}

fn words_column(valid: &Option<Vec<bool>>, values: &[Decimal]) -> ArrayRef {
    let mut data = Vec::new();
    for row in 0..ROWS {
        if is_null(valid, row) {
            data.extend_from_slice(&[0xa5; DecimalIntermediate::WIDTH]);
        } else {
            data.extend_from_slice(&image(&values[row % values.len()]));
        }
    }
    let width = DecimalIntermediate::WIDTH as i32;
    Arc::new(FixedSizeBinaryArray::try_new(width, Buffer::from(data), nulls(valid)).unwrap())
}

fn working_decimals() -> Vec<Decimal> {
    vec![
        Decimal::zero(),
        "99999999999999999999999999999999999.999999999999999999999999999999"
            .parse()
            .unwrap(),
        "-0.000000000000000000000000000001".parse().unwrap(),
        "-12345.678".parse().unwrap(),
        // A hidden word past the reported scale.
        Decimal::from_tiforth_words(true, 9, 31, 30, [0, 0, 0, 0, 0, 100_000, 0, 0, 0]).unwrap(),
        // A quotient whose result scale is below its fraction digits.
        Decimal::from_tiforth_words(false, 1, 9, 4, [1, 123_456_789, 0, 0, 0, 0, 0, 0, 0]).unwrap(),
    ]
}

#[test]
fn decimals_match_the_write_back() {
    let native = declared(FieldTypeTp::NewDecimal, 30, FieldTypeFlag::empty());
    let values = working_decimals();
    let words = SqlType::new(SqlKind::Decimal {
        precision: 65,
        scale: 30,
    })
    .unwrap();
    let field = DecimalIntermediateLayout::Words
        .arrow_field("d", true, words)
        .unwrap();
    shapes_of(WriteBack::Projection, &native, &field, |valid| {
        words_column(valid, &values)
    });
    // All aggregate slots now carry their layout. A naked fixed-size
    // binary field must not be interpreted as working DECIMAL.
    let bare = Field::new("d", DecimalIntermediateLayout::DATA_TYPE, true);
    assert!(WireColumn::bind(&native, &bare, 0).is_err());

    let max = 10i128.pow(38) - 1;
    let field = Field::new("d", DataType::Decimal128(38, 9), true);
    shapes_of(WriteBack::Projection, &native, &field, |valid| {
        let values: Vec<_> = (0..ROWS)
            .map(|row| {
                if is_null(valid, row) {
                    i128::MAX
                } else {
                    [max, -max, 0, 123_456_789, -1][row % 5]
                }
            })
            .collect();
        let array = Decimal128Array::new(values.into(), nulls(valid));
        Arc::new(array.with_precision_and_scale(38, 9).unwrap())
    });

    let ten = i256::from_i128(10);
    let max = ten.wrapping_pow(65).wrapping_sub(i256::ONE);
    let field = Field::new("d", DataType::Decimal256(65, 30), true);
    shapes_of(WriteBack::Projection, &native, &field, |valid| {
        let values: Vec<_> = (0..ROWS)
            .map(|row| {
                if is_null(valid, row) {
                    i256::MAX
                } else {
                    [
                        max,
                        max.wrapping_neg(),
                        i256::ZERO,
                        i256::ONE,
                        ten.wrapping_pow(30),
                    ][row % 5]
                }
            })
            .collect();
        let array = Decimal256Array::new(values.into(), nulls(valid));
        Arc::new(array.with_precision_and_scale(65, 30).unwrap())
    });
}

fn packed(date: (u64, u64, u64), time: (u64, u64, u64), micros: u64) -> u64 {
    let ((year, month, day), (hour, minute, second)) = (date, time);
    let ymd = ((year * 13 + month) << 5) | day;
    let hms = (hour << 12) | (minute << 6) | second;
    (((ymd << 17) | hms) << 24) | micros
}

/// A civil column of `kind`. A cell is its packed value and, for a tagged
/// cell, its own kind; a legacy cell takes the column's. A NULL slot holds
/// an invalid value.
fn civil(
    kind: SqlKind,
    valid: &Option<Vec<bool>>,
    cells: &[(u64, Option<SqlKind>)],
) -> (Field, ArrayRef) {
    let field = SqlType::new(kind).unwrap().arrow_field("c", true).unwrap();
    let DataType::Struct(children) = field.data_type().clone() else {
        panic!("civil layout");
    };
    let fsp = match kind {
        SqlKind::DateTime { fsp } | SqlKind::Timestamp { fsp } => fsp,
        _ => 0,
    };
    let (packed, status): (Vec<u64>, Vec<u8>) = (0..ROWS)
        .map(|row| match cells[row % cells.len()] {
            _ if is_null(valid, row) => (u64::MAX, 0xff),
            (value, None) => {
                let status = DateTimeValue::from_packed(value, fsp).unwrap();
                (value, status.status_code())
            }
            (value, Some(cell)) => {
                let status = DateTimeValue::from_cell(value, cell).unwrap();
                (value, status.arrow_status())
            }
        })
        .unzip();
    let packed: ArrayRef = Arc::new(UInt64Array::from(packed));
    let status: ArrayRef = Arc::new(UInt8Array::from(status));
    let array: ArrayRef =
        Arc::new(StructArray::try_new(children, vec![packed, status], nulls(valid)).unwrap());
    (field, array)
}

fn civil_field(kind: SqlKind) -> FieldType {
    match kind {
        SqlKind::Date => plain(FieldTypeTp::Date),
        SqlKind::DateTime { fsp } => {
            declared(FieldTypeTp::DateTime, fsp as isize, FieldTypeFlag::empty())
        }
        SqlKind::Timestamp { fsp } => {
            declared(FieldTypeTp::Timestamp, fsp as isize, FieldTypeFlag::empty())
        }
        _ => unreachable!(),
    }
}

/// TIMESTAMP cells, valid in UTC; the DST gap and overlap are New York's.
fn timestamps() -> Vec<(u64, Option<SqlKind>)> {
    vec![
        (0, None),
        (packed((1970, 1, 1), (0, 0, 0), 0), None),
        (packed((2024, 3, 10), (2, 30, 0), 0), None),
        (packed((2024, 11, 3), (1, 30, 0), 0), None),
        (packed((2038, 1, 19), (3, 14, 7), 999_999), None),
        (packed((9999, 12, 31), (23, 59, 59), 0), None),
        (
            packed((2024, 2, 29), (12, 0, 0), 125_000),
            Some(SqlKind::DateTime { fsp: 3 }),
        ),
    ]
}

#[test]
fn civil_values_match_the_write_back() {
    let dates = vec![
        (0, None),
        (packed((2024, 2, 29), (0, 0, 0), 0), None),
        // Non-calendar dates keep status 2.
        (packed((2024, 2, 30), (0, 0, 0), 0), None),
        (packed((2024, 0, 0), (0, 0, 0), 0), None),
        (packed((9999, 12, 31), (0, 0, 0), 0), None),
        (packed((1000, 1, 1), (0, 0, 0), 0), Some(SqlKind::Date)),
    ];
    for valid in patterns() {
        let (field, array) = civil(SqlKind::Date, &valid, &dates);
        let mut ctx = EvalContext::default();
        shapes(
            WriteBack::Projection,
            &civil_field(SqlKind::Date),
            &field,
            &array,
            &mut ctx,
        );
    }
    for fsp in 0..=6 {
        let kind = SqlKind::DateTime { fsp };
        let datetimes = vec![
            (0, None),
            (packed((2024, 2, 30), (12, 0, 0), 0), None),
            (packed((9999, 12, 31), (23, 59, 59), 999_999), None),
            (packed((2024, 3, 10), (2, 30, 0), 500_000), None),
            // Cells of another kind keep their own.
            (
                packed((2024, 11, 3), (1, 30, 0), 120_000),
                Some(SqlKind::Timestamp { fsp: 2 }),
            ),
            (packed((2024, 2, 29), (0, 0, 0), 0), Some(SqlKind::Date)),
            (
                packed((2024, 2, 29), (23, 0, 1), 100_000),
                Some(SqlKind::DateTime { fsp: 1 }),
            ),
        ];
        let kind_timestamps = SqlKind::Timestamp { fsp };
        for valid in patterns() {
            let mut ctx = EvalContext::default();
            let (field, array) = civil(kind, &valid, &datetimes);
            shapes(
                WriteBack::Projection,
                &civil_field(kind),
                &field,
                &array,
                &mut ctx,
            );
            let (field, array) = civil(kind_timestamps, &valid, &timestamps());
            shapes(
                WriteBack::Projection,
                &civil_field(kind_timestamps),
                &field,
                &array,
                &mut ctx,
            );
        }
    }
}

/// The scan stores no tag in a cell of the declared type. It leaves as the
/// same cell with a tag does.
#[test]
fn a_cell_of_the_declared_type_leaves_as_a_tagged_one() {
    let day = |date| packed(date, (0, 0, 0), 0);
    let datetimes = [
        0,
        packed((2024, 2, 29), (12, 34, 56), 0),
        packed((9999, 12, 31), (23, 59, 59), 999_999),
    ];
    let mut columns = vec![(
        SqlKind::Date,
        vec![0, day((2024, 2, 29)), day((2024, 2, 30))],
    )];
    for fsp in 0..=6 {
        columns.push((SqlKind::DateTime { fsp }, datetimes.to_vec()));
        columns.push((SqlKind::Timestamp { fsp }, datetimes.to_vec()));
    }
    let mut ctx = EvalContext::default();
    for (kind, words) in columns {
        let native = civil_field(kind);
        let mut bytes = |own: Option<SqlKind>, encode| {
            let cells: Vec<_> = words.iter().map(|&word| (word, own)).collect();
            let (field, array) = civil(kind, &patterns()[0], &cells);
            let pages = vec![(page(vec![field], vec![array]), None)];
            let output = arrow_output(WriteBack::Projection, pages);
            wire(
                &output,
                std::slice::from_ref(&native),
                &[0],
                encode,
                &mut ctx,
            )
            .unwrap()
        };
        for encode in [EncodeType::TypeChunk, EncodeType::TypeDefault] {
            let plain = bytes(None, encode);
            assert!(!plain.is_empty());
            assert_eq!(plain, bytes(Some(kind), encode), "{kind:?} {encode:?}");
        }
    }
}

#[test]
fn timestamps_leave_in_the_request_zone_like_the_write_back() {
    let zones: [&dyn Fn(&mut EvalConfig); 4] = [
        &|_: &mut EvalConfig| {},
        &|config: &mut EvalConfig| {
            config.set_time_zone_by_offset(8 * 3600).unwrap();
        },
        &|config: &mut EvalConfig| {
            config.set_time_zone_by_name("Asia/Shanghai").unwrap();
        },
        &|config: &mut EvalConfig| {
            config.set_time_zone_by_name("America/New_York").unwrap();
        },
    ];
    let valid = Some(vec![true; ROWS]);
    let mut succeeded = 0;
    for zone in zones {
        let mut config = EvalConfig::default();
        zone(&mut config);
        let mut ctx = EvalContext::new(Arc::new(config));
        for fsp in [0, 6] {
            let kind = SqlKind::Timestamp { fsp };
            let native = civil_field(kind);
            for cell in timestamps() {
                // One cell per page: a DST gap fails the whole TypeDefault
                // batch, in both paths alike.
                let (field, array) = civil(kind, &valid, &[cell]);
                let output = arrow_output(
                    WriteBack::Projection,
                    vec![(page(vec![field], vec![array.slice(0, 1)]), None)],
                );
                succeeded += usize::from(assert_same(
                    &output,
                    std::slice::from_ref(&native),
                    &[0],
                    &mut ctx,
                ));
            }
        }
    }
    assert!(succeeded >= 2 * 3 * (timestamps().len() - 2));
}

#[test]
fn durations_match_the_write_back() {
    for fsp in [0u8, 3, 6] {
        let native = declared(FieldTypeTp::Duration, fsp as isize, FieldTypeFlag::empty());
        let field = Field::new("t", DataType::Duration(TimeUnit::Nanosecond), true);
        let step = 10i64.pow(9 - u32::from(fsp));
        // TiKV's TIME range ends at 838:59:59 exactly (duration.rs MAX_NANOS);
        // any fraction above it is out of range in both paths.
        let max = 3_020_399_000_000_000;
        let values = [
            0,
            1_499,
            1_500,
            -1_500,
            499_999_999,
            500_000_000,
            -500_000_000,
            max,
            -max,
            -1,
        ];
        shapes_of(WriteBack::Projection, &native, &field, |valid| {
            primitive::<arrow_array::types::DurationNanosecondType>(valid, i64::MAX, |row| {
                values[row % values.len()]
            })
        });
        // Half a step past 838:59:59 rounds out of range and fails in both paths.
        let array: ArrayRef = Arc::new(DurationNanosecondArray::from(vec![max + step / 2]));
        let output = arrow_output(
            WriteBack::Projection,
            vec![(page(vec![field], vec![array]), None)],
        );
        let mut ctx = EvalContext::default();
        assert!(!assert_same(
            &output,
            std::slice::from_ref(&native),
            &[0],
            &mut ctx
        ));
    }
}

#[test]
fn bytes_match_the_write_back() {
    let large = vec![0x5a; 1 << 20];
    let cell = |row: usize| match row {
        10 => large.clone(),
        _ => [&b""[..], b"\xff\xfe\x00\x80", b"plain", b" padded  "][row % 4].to_vec(),
    };
    for tp in [
        FieldTypeTp::VarChar,
        FieldTypeTp::String,
        FieldTypeTp::LongBlob,
    ] {
        let field = Field::new("b", DataType::Binary, true);
        shapes_of(WriteBack::Projection, &plain(tp), &field, |valid| {
            binary(valid, cell)
        });
    }
}

#[test]
fn json_matches_the_write_back() {
    let field = SqlType::new(SqlKind::Json(JsonEncoding::TiDbBinaryV1))
        .unwrap()
        .arrow_field("j", true)
        .unwrap();
    // Every type code; a JSON null literal is a valid cell, not SQL NULL.
    let cells: Vec<Vec<u8>> = vec![
        vec![0x04, 0x00],
        vec![
            0x01, 1, 0, 0, 0, 13, 0, 0, 0, 11, 0, 0, 0, 1, 0, 0x04, 1, 0, 0, 0, b'k',
        ],
        vec![0x03, 1, 0, 0, 0, 13, 0, 0, 0, 0x04, 1, 0, 0, 0],
        vec![0x04, 0x01],
        vec![0x09, 0xf9, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
        vec![0x0a, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
        [&[0x0b][..], &1.5f64.to_le_bytes()].concat(),
        vec![0x0c, 3, b'a', b'b', b'c'],
        vec![0x0d, 0xfc, 2, 0xde, 0xad],
        [
            &[0x0e][..],
            &packed((2024, 2, 29), (0, 0, 0), 0).to_le_bytes(),
        ]
        .concat(),
        [
            &[0x0f][..],
            &packed((2024, 2, 29), (1, 2, 3), 4).to_le_bytes(),
        ]
        .concat(),
        [
            &[0x10][..],
            &packed((1970, 1, 1), (0, 0, 1), 0).to_le_bytes(),
        ]
        .concat(),
        [&[0x11][..], &(-1_500_000i64).to_le_bytes()].concat(),
    ];
    let native = plain(FieldTypeTp::Json);
    shapes_of(WriteBack::Projection, &native, &field, |valid| {
        binary(valid, |row| cells[row % cells.len()].clone())
    });
    // An empty cell and an unknown type code fail in both paths.
    let mut ctx = EvalContext::default();
    for cell in [vec![], vec![0x02, 0]] {
        let valid = Some(vec![true; ROWS]);
        let array = binary(&valid, |_| cell.clone());
        let output = arrow_output(
            WriteBack::Projection,
            vec![(page(vec![field.clone()], vec![array]), None)],
        );
        assert!(!assert_same(
            &output,
            std::slice::from_ref(&native),
            &[0],
            &mut ctx
        ));
    }
}

/// Columns that TiKV stores as numbers. A YEAR keeps the sign of its flag, as
/// every integer does, and a BIT has TiDB's UNSIGNED flag.
#[test]
fn numbered_columns_match_the_write_back() {
    let named = |number: u64, names: &str| [&number.to_le_bytes()[..], names.as_bytes()].concat();
    let unsigned = FieldTypeFlag::UNSIGNED;
    let mut e = plain(FieldTypeTp::Enum);
    e.set_elems(vec!["b".to_owned(), String::new(), "a".to_owned()].into());
    let mut s = plain(FieldTypeTp::Set);
    s.set_elems(vec!["x".to_owned(), "yy".to_owned()].into());
    let enums = [(0, ""), (1, "b"), (2, ""), (3, "a")].map(|(n, names)| named(n, names));
    let sets = [(0, ""), (1, "x"), (2, "yy"), (3, "x,yy")].map(|(n, names)| named(n, names));
    let mut cases = vec![(e, enums.to_vec()), (s, sets.to_vec())];
    for width in [1, 8, 9, 64] {
        let mut bit = declared(FieldTypeTp::Bit, 0, unsigned);
        bit.set_flen(width);
        let bytes = (width as usize).div_ceil(8);
        // The last cell is a constant with fewer bytes than the column.
        let cells = [vec![0; bytes], vec![1; bytes], vec![0xff; bytes], vec![1]];
        cases.push((bit, cells.to_vec()));
    }
    for (native, cells) in cases {
        let field = resolved::field_type(&native)
            .unwrap()
            .arrow_field("numbered", true)
            .unwrap();
        shapes_of(WriteBack::Projection, &native, &field, |valid| {
            binary(valid, |row| cells[row % cells.len()].clone())
        });
    }
    let field = Field::new("year", DataType::UInt16, true);
    for flag in [FieldTypeFlag::empty(), unsigned] {
        let native = declared(FieldTypeTp::Year, 0, flag);
        shapes_of(WriteBack::Projection, &native, &field, |valid| {
            primitive::<UInt16Type>(valid, 9, |row| [0, 1901, 2155][row % 3])
        });
    }
    let field = Field::new("null", DataType::Null, true);
    let native = plain(FieldTypeTp::Null);
    shapes_of(WriteBack::Projection, &native, &field, |_| {
        new_null_array(&DataType::Null, ROWS)
    });
}

#[test]
fn vectors_match_the_native_encoder() {
    let cells: [Option<Vec<f32>>; 5] = [
        Some(vec![1.0, 2.0]),
        Some(vec![]),
        Some(vec![-0.0, f32::MIN_POSITIVE, 3.5]),
        None,
        Some(vec![7.25]),
    ];
    let cell = |row: usize| cells[row % cells.len()].clone();
    let mut offsets = vec![0i32];
    let mut lanes = Vec::new();
    for row in 0..ROWS {
        // The lanes under a NULL slot are not finite.
        lanes.extend(cell(row).unwrap_or_else(|| vec![f32::NAN, f32::INFINITY]));
        offsets.push(lanes.len() as i32);
    }
    let field = SqlType::new(SqlKind::VectorFloat32 { dimension: None })
        .unwrap()
        .arrow_field("v", true)
        .unwrap();
    let DataType::List(item) = field.data_type().clone() else {
        panic!("vector layout");
    };
    let valid: Vec<_> = (0..ROWS).map(|row| cell(row).is_some()).collect();
    let array: ArrayRef = Arc::new(
        ListArray::try_new(
            item,
            OffsetBuffer::new(offsets.into()),
            Arc::new(Float32Array::from(lanes)),
            Some(NullBuffer::from(valid)),
        )
        .unwrap(),
    );
    let native = declared(FieldTypeTp::TiDbVectorFloat32, 0, FieldTypeFlag::empty());
    let schema = std::slice::from_ref(&native);
    let one = |array: ArrayRef| page(vec![field.clone()], vec![array]);
    let cases: Vec<(Pages, Vec<usize>)> = vec![
        (vec![(one(array.clone()), None)], (0..ROWS).collect()),
        (
            vec![(one(array.clone()), Some(vec![4, 0, 3, 2, 2]))],
            vec![4, 0, 3, 2, 2],
        ),
        (
            vec![
                (one(array.slice(0, 3)), None),
                (one(array.slice(3, ROWS - 3)), Some(vec![1, 0])),
            ],
            vec![0, 1, 2, 4, 3],
        ),
    ];
    let mut ctx = EvalContext::default();
    for (pages, rows) in cases {
        let output = arrow_output(WriteBack::Projection, pages);
        let values: Vec<Option<VectorFloat32>> = (0..ROWS)
            .map(|row| cell(row).map(|lanes| VectorFloat32::from_f32(lanes).unwrap()))
            .collect();
        let mut batch = LazyBatchColumnVec::from(vec![LazyBatchColumn::from(
            VectorValue::VectorFloat32(ChunkedVecVectorFloat32::from_vec(values)),
        )]);
        let mut expected = Vec::new();
        batch
            .encode_chunk(&rows, &[0], schema, &mut expected, &mut ctx)
            .unwrap();
        let actual = wire(&output, schema, &[0], EncodeType::TypeChunk, &mut ctx).unwrap();
        assert_eq!(actual, expected);
        let mut expected = Vec::new();
        batch
            .encode(&rows, &[0], schema, &mut expected, &mut ctx)
            .unwrap();
        let actual = wire(&output, schema, &[0], EncodeType::TypeDefault, &mut ctx).unwrap();
        assert_eq!(actual, expected);
        assert!(assert_same(&output, schema, &[0], &mut ctx));
    }
}

/// A page of four Projection results of different widths.
fn mixed_page(valid: &Option<Vec<bool>>) -> (Vec<FieldType>, Batch) {
    let words = SqlType::new(SqlKind::Decimal {
        precision: 65,
        scale: 30,
    })
    .unwrap();
    let decimals = working_decimals();
    let (civil_field_arrow, civil_array) = civil(
        SqlKind::DateTime { fsp: 6 },
        valid,
        &[(packed((2024, 2, 29), (12, 0, 0), 7), None), (0, None)],
    );
    let schema = vec![
        plain(FieldTypeTp::Long),
        plain(FieldTypeTp::VarChar),
        declared(FieldTypeTp::NewDecimal, 30, FieldTypeFlag::empty()),
        declared(FieldTypeTp::DateTime, 6, FieldTypeFlag::empty()),
    ];
    let page = page(
        vec![
            Field::new("i", DataType::Int32, true),
            Field::new("b", DataType::Binary, true),
            DecimalIntermediateLayout::Words
                .arrow_field("d", true, words)
                .unwrap(),
            civil_field_arrow,
        ],
        vec![
            primitive::<Int32Type>(valid, -7, |row| row as i32 - 35),
            binary(valid, |row| vec![b'x'; row % 5]),
            words_column(valid, &decimals),
            civil_array,
        ],
    );
    (schema, page)
}

#[test]
fn offsets_reorder_and_repeat_across_columns_and_pages() {
    let mut ctx = EvalContext::default();
    for valid in patterns() {
        let (schema, batch) = mixed_page(&valid);
        let slice = |offset, len| Arc::new(batch.slice(offset, len));
        for pages in [
            vec![(batch.clone(), None)],
            vec![
                (slice(0, 9), Some(vec![8, 1, 1])),
                (slice(9, 61), None),
                (slice(5, 3), Some(vec![2, 0])),
            ],
        ] {
            let output = arrow_output(WriteBack::Projection, pages);
            for offsets in [&[0, 1, 2, 3][..], &[3, 0, 2, 0, 1, 3], &[2], &[]] {
                assert!(assert_same(&output, &schema, offsets, &mut ctx));
            }
        }
    }
}

#[test]
fn not_null_fields_keep_their_nulls_like_the_write_back() {
    // Nothing at the TiKV output reads NOT NULL: a TiForth Projection checks
    // its own declared outputs, and a native NOT NULL field type can carry a
    // NULL (a scalar aggregate's first row over empty input).
    let mut ctx = EvalContext::default();
    let valid = patterns()[0].clone();
    let not_null = FieldTypeFlag::NOT_NULL;
    let columns = [
        (
            WriteBack::Projection,
            declared(FieldTypeTp::LongLong, 0, not_null),
            Field::new("i", DataType::Int64, true),
            primitive::<Int64Type>(&valid, 9, |row| row as i64),
        ),
        (
            WriteBack::Projection,
            declared(FieldTypeTp::VarChar, 0, not_null),
            Field::new("b", DataType::Binary, true),
            binary(&valid, |row| vec![b'y'; row % 3]),
        ),
        (
            WriteBack::Projection,
            declared(FieldTypeTp::Double, -1, not_null),
            Field::new("f", DataType::Float64, true),
            primitive::<Float64Type>(&valid, f64::NAN, |row| row as f64),
        ),
    ];
    for (writer, native, field, array) in columns {
        let schema = std::slice::from_ref(&native);
        let batch = page(vec![field], vec![array]);
        // The NULLs are rows 0, 8, ... and 69.
        for rows in [
            None,
            Some(vec![1, 2, 7, 9, 68]),
            Some(vec![1, 8]),
            Some(vec![69]),
        ] {
            let output = arrow_output(writer, vec![(batch.clone(), rows)]);
            assert!(assert_same(&output, schema, &[0], &mut ctx));
        }
    }
}

#[test]
fn aggregate_pages_match_the_write_back() {
    let mut ctx = EvalContext::default();
    for valid in patterns() {
        let schema = vec![
            declared(FieldTypeTp::LongLong, 0, FieldTypeFlag::UNSIGNED),
            declared(FieldTypeTp::Double, -1, FieldTypeFlag::empty()),
            declared(FieldTypeTp::NewDecimal, 30, FieldTypeFlag::empty()),
        ];
        let batch = page(
            vec![
                Field::new("count", DataType::Int64, true),
                Field::new("sum", DataType::Float64, true),
                DecimalIntermediateLayout::Words
                    .arrow_field(
                        "avg",
                        true,
                        SqlType::new(SqlKind::Decimal {
                            precision: 65,
                            scale: 30,
                        })
                        .unwrap(),
                    )
                    .unwrap(),
            ],
            vec![
                primitive::<Int64Type>(&valid, -9, |row| row as i64 * 3),
                primitive::<Float64Type>(&valid, f64::NAN, |row| row as f64 / 4.0),
                words_column(&valid, &working_decimals()),
            ],
        );
        let output = arrow_output(
            WriteBack::Projection,
            vec![(batch.clone(), None), (batch, Some(vec![3, 1]))],
        );
        assert!(assert_same(&output, &schema, &[0, 1, 2], &mut ctx));
    }
}

#[test]
fn bound_kinds_match_the_projection_write_back() {
    use tidb_query_datatype::FieldTypeTp::*;

    fn check(field: &FieldType, sql_type: SqlType, layout: PhysicalLayout, ctx: &mut EvalContext) {
        let arrow = layout
            .arrow_field(LogicalField {
                id: 0,
                name: "result",
                sql_type,
                nullable: true,
            })
            .unwrap();
        let batch = page(
            vec![arrow.clone()],
            vec![new_null_array(arrow.data_type(), 1)],
        );
        let schema = std::slice::from_ref(field);
        let output = arrow_output(WriteBack::Projection, vec![(batch, None)]);
        assert!(assert_same(&output, schema, &[0], ctx), "{field:?}");
    }

    let mut ctx = EvalContext::default();
    for tp in (0..=255).filter_map(FieldTypeTp::from_i32) {
        if matches!(tp, Unspecified | NewDate | Geometry) {
            continue;
        }
        let mut field = FieldType::from(tp);
        field.set_collate(63);
        field.set_charset("binary".into());
        field.set_flen(if tp == TiDbVectorFloat32 { -1 } else { 20 });
        field.set_decimal(if matches!(tp, Float | Double) { -1 } else { 0 });
        field.set_elems(vec!["a".to_owned(), "b".to_owned()].into());
        let ty = resolved::field_type(&field).unwrap();
        check(&field, ty, PhysicalLayout::Default, &mut ctx);
        if tp == LongLong {
            let boolean = SqlType::new(SqlKind::Boolean).unwrap();
            check(&field, boolean, PhysicalLayout::Default, &mut ctx);
        }
        if matches!(tp, Tiny | Short | Int24 | Long | LongLong) {
            field.set_flag(FieldTypeFlag::UNSIGNED.bits());
            let ty = resolved::field_type(&field).unwrap();
            check(&field, ty, PhysicalLayout::Default, &mut ctx);
        }
        if tp == NewDecimal {
            let layout = crate::tiforth_resolved::host_binding()
                .column_layout(&crate::tiforth_field::wire(&field));
            check(&field, ty, layout, &mut ctx);
            field.set_flen(65);
            let ty = resolved::field_type(&field).unwrap();
            check(&field, ty, PhysicalLayout::Default, &mut ctx);
        }
    }
}

#[test]
#[ignore = "allocates about 3 GiB"]
fn byte_offsets_pass_i32_across_pages() {
    let len = 768 << 20;
    let cell = vec![b'x'; len];
    let array: ArrayRef = Arc::new(BinaryArray::from_vec(vec![cell.as_slice()]));
    drop(cell);
    let batch = page(vec![Field::new("b", DataType::Binary, true)], vec![array]);
    let output = arrow_output(
        WriteBack::Projection,
        vec![(batch.clone(), None), (batch.clone(), None), (batch, None)],
    );
    let native = plain(FieldTypeTp::LongBlob);
    let schema = std::slice::from_ref(&native);
    let encoder = ResponseEncoder::bind(schema, &output, &[0]).unwrap();
    let mut out = Vec::new();
    encoder
        .encode_chunk(&output, schema, &mut EvalContext::default(), &mut out)
        .unwrap();
    // u32 length, u32 NULL count, four i64 offsets, then the bytes.
    let offsets: Vec<_> = out[8..40]
        .chunks_exact(8)
        .map(|word| i64::from_le_bytes(word.try_into().unwrap()))
        .collect();
    let len = len as i64;
    assert_eq!(offsets, [0, len, 2 * len, 3 * len]);
    assert_eq!(out.len() as i64, 40 + 3 * len);
}
