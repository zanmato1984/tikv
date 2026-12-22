// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Differential tests of phase B. For every routed type and every source of
//! a cell (a row v2 payload, a v1 value datum, an index key or common handle
//! datum, a default, NULL, an integer word), the Arrow column the scan
//! decodes equals today's import of the datum native's column holds: the
//! stage-side import of a column reference (`TypedInputs::arrays`) over a
//! raw TiKV column. A decode error is the import's.

use std::str::FromStr;

use arrow_array::{Array, BinaryArray};
use tidb_query_datatype::{
    FieldTypeFlag,
    codec::{
        Datum,
        batch::LazyBatchColumn,
        data_type::{Real, ScalarValue},
        datum_codec::DatumFlagAndPayloadEncoder,
        mysql::{Decimal, Duration, Json, Time, VectorFloat32},
        row::v2::encoder_for_test::{Column, ScalarValueEncoder},
    },
    expr::EvalConfig,
};
use tikv_util::memory::MemoryQuota;
use tipb::{Expr, ExprType};

use super::*;
use crate::tiforth_direct::Claims;

#[derive(Clone, Debug)]
enum Cell {
    V2(Vec<u8>),
    Datum(Vec<u8>),
    Default(Vec<u8>),
    Null,
    Int(i64),
}

fn field(tp: FieldTypeTp, flen: i32, decimal: i32, flags: FieldTypeFlag) -> FieldType {
    let mut field = FieldType::default();
    field.set_tp(tp as i32);
    field.set_flen(flen);
    field.set_decimal(decimal);
    field.set_flag(flags.bits());
    // As TiDB sends a binary string, and as the endpoint tests declare
    // every column.
    field.set_collate(63);
    field
}

fn column_ref(native: &FieldType) -> Expr {
    use codec::prelude::NumberEncoder;
    let mut expr = Expr::default();
    expr.set_tp(ExprType::ColumnRef);
    expr.mut_val().write_i64(0).unwrap();
    expr.set_field_type(native.clone());
    expr
}

fn memory() -> HostMemory {
    crate::tiforth_memory::host_memory(Arc::new(MemoryQuota::new(usize::MAX / 2)))
}

/// A row v2 payload of `value` under `native`.
fn v2(ctx: &mut EvalContext, native: &FieldType, value: impl Into<ScalarValue>) -> Cell {
    let mut payload = Vec::new();
    payload
        .write_value(ctx, &Column::new_with_ft(1, native.clone(), value))
        .unwrap();
    Cell::V2(payload)
}

/// A v1 value datum.
fn value(ctx: &mut EvalContext, stored: Datum) -> Cell {
    Cell::Datum(datum::encode_value(ctx, &[stored]).unwrap())
}

/// An index key or common handle datum.
fn key(ctx: &mut EvalContext, stored: Datum) -> Cell {
    Cell::Datum(datum::encode_key(ctx, &[stored]).unwrap())
}

/// The datum native's raw column holds for a cell.
fn native_datum(native: &FieldType, cell: &Cell) -> Vec<u8> {
    let mut datum = Vec::new();
    match cell {
        Cell::V2(payload) => datum.write_v2_as_datum(payload, native).unwrap(),
        Cell::Datum(stored) | Cell::Default(stored) => datum.extend_from_slice(stored),
        Cell::Null => datum.extend_from_slice(datum::DATUM_DATA_NULL),
        Cell::Int(word) => datum.write_datum_i64(*word).unwrap(),
    }
    datum
}

/// Today's import of the cells and the Arrow field it binds.
fn imported(
    native: &FieldType,
    cells: &[Cell],
    config: &Arc<EvalConfig>,
) -> (std::result::Result<ArrayRef, String>, FieldRef) {
    let settings = crate::tiforth_resolved::statement_settings(config).unwrap();
    let mut bound = crate::tiforth_projection::resolved::BoundInputs::new(
        &[column_ref(native)],
        std::slice::from_ref(native),
        config.clone(),
        &settings,
        "tiforth-scan-decode",
        false,
    )
    .unwrap()
    .expect("a column reference binds");
    let mut raw = LazyBatchColumn::raw_with_capacity(cells.len());
    for cell in cells {
        raw.mut_raw().push(native_datum(native, cell));
    }
    let mut columns = LazyBatchColumnVec::from(vec![raw]);
    let rows: Vec<usize> = (0..cells.len()).collect();
    let field = bound.arrow.fields()[0].clone();
    let array = bound
        .typed
        .columns
        .arrays(&mut columns, &rows, &bound.arrow, &memory(), None)
        .map(|mut arrays| arrays.remove(0))
        .map_err(|e| e.to_string());
    (array, field)
}

/// Stage `cells` (phase A) and publish them (phase B). A phase-A error is
/// `Err`; otherwise the page and the decode failure.
fn scanned(
    target: ScanTarget,
    cells: &[Cell],
    config: &Arc<EvalConfig>,
    part_limit: usize,
    memory: HostMemory,
) -> std::result::Result<(DirectPage, Option<(usize, String)>), String> {
    let handle = DirectColumns::default();
    handle.enable(Claims {
        targets: vec![Some(target)],
        root: false,
    });
    let mut sink = handle.sink(memory, None).with_part_limit(part_limit);
    sink.begin_page(cells.len());
    for cell in cells {
        let pushed = match cell {
            Cell::V2(payload) => sink.push_v2(0, payload),
            Cell::Datum(datum) => sink.push_datum(0, datum),
            Cell::Default(datum) => sink.push_default(0, datum),
            Cell::Null => sink.push_null(0),
            Cell::Int(word) => sink.push_int(0, *word),
        };
        pushed.map_err(|e| e.to_string())?;
    }
    let mut ctx = EvalContext::new(config.clone());
    // Inspect the codec prefix directly. A bound reader rejects this
    // entire input batch if any requested value fails to decode.
    let slot = sink.slots.as_ref().unwrap()[0].as_ref().unwrap();
    if slot.target.decode.is_none() {
        assert!(sink.publish(cells.len(), &mut ctx).is_none());
        return Ok((handle.take(cells.len()).unwrap().unwrap(), None));
    }
    let (column, failure) = convert(slot, cells.len(), &mut ctx, &sink.memory, part_limit)
        .map_err(|e| e.to_string())?;
    let rows = failure.as_ref().map_or(cells.len(), |(row, _)| *row);
    let parts = column
        .parts
        .into_iter()
        .map(|(start, array)| Part {
            start,
            len: array.len(),
            columns: vec![Some(array)],
        })
        .collect();
    let page = DirectPage::new(
        rows,
        parts,
        Arc::from([None]),
        Arc::from([column.classes]),
        handle.claims().unwrap().clone(),
    );
    let failure = failure.map(|(row, error)| (row, error.to_string()));
    Ok((page, failure))
}

fn all(rows: usize) -> Vec<usize> {
    (0..rows).collect()
}

/// The scan's decode equals today's import, value or error.
fn same(name: &str, native: &FieldType, cells: Vec<Cell>, config: &Arc<EvalConfig>) {
    let (today, field) = imported(native, &cells, config);
    let target = ScanTarget::decode(native, field.clone()).expect("the scan decodes the field");
    let (page, failure) = scanned(target, &cells, config, PART_LIMIT, memory())
        .unwrap_or_else(|e| panic!("{name}: phase A failed: {e}"));
    match today {
        Ok(today) => {
            assert!(failure.is_none(), "{name}: {failure:?}");
            assert_eq!(page.ranges(), [(0, cells.len())], "{name}");
            let decoded = page
                .read(0, &all(cells.len()), field.data_type(), &memory())
                .unwrap();
            assert_eq!(decoded.as_ref(), today.as_ref(), "{name}");
            // The page itself, not a copy, is what the reader gets.
            assert!(Arc::ptr_eq(&decoded, page.column(0).unwrap()), "{name}");
        }
        Err(error) => {
            let (_, message) = failure.unwrap_or_else(|| panic!("{name}: expected {error}"));
            assert_eq!(message, error, "{name}");
        }
    }
}

fn config() -> Arc<EvalConfig> {
    Arc::new(EvalConfig::default())
}

#[test]
fn integers_of_every_width_and_source() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let unsigned = FieldTypeFlag::UNSIGNED;
    let none = FieldTypeFlag::empty();
    for (tp, flen, flags, values) in [
        (FieldTypeTp::Tiny, 4, none, vec![-128, -1, 0, 127]),
        (FieldTypeTp::Tiny, 3, unsigned, vec![0, 1, 255]),
        (FieldTypeTp::Short, 6, none, vec![-32768, -1, 32767]),
        (FieldTypeTp::Short, 5, unsigned, vec![0, 65535]),
        (FieldTypeTp::Int24, 9, none, vec![-8_388_608, 0, 8_388_607]),
        (FieldTypeTp::Int24, 8, unsigned, vec![0, 16_777_215]),
        (
            FieldTypeTp::Long,
            11,
            none,
            vec![i32::MIN as i64, -1, i32::MAX as i64],
        ),
        (FieldTypeTp::Long, 10, unsigned, vec![0, u32::MAX as i64]),
        (
            FieldTypeTp::LongLong,
            20,
            none,
            vec![i64::MIN, -1, 0, i64::MAX],
        ),
        (
            FieldTypeTp::LongLong,
            20,
            unsigned,
            vec![0, 1, -1, i64::MIN],
        ),
    ] {
        let native = field(tp, flen, 0, flags);
        let typed = |v: i64| {
            if flags.contains(unsigned) {
                Datum::U64(v as u64)
            } else {
                Datum::I64(v)
            }
        };
        let mut cells = vec![Cell::Null];
        for &v in &values {
            cells.push(v2(&mut ctx, &native, ScalarValue::Int(Some(v))));
            cells.push(value(&mut ctx, typed(v)));
            cells.push(key(&mut ctx, typed(v)));
            cells.push(Cell::Int(v));
        }
        cells.push(Cell::Default(
            datum::encode_value(&mut ctx, &[typed(values[0])]).unwrap(),
        ));
        cells.push(Cell::Default(datum::DATUM_DATA_NULL.to_vec()));
        same(&format!("{tp:?} {flags:?}"), &native, cells, &config);
    }
}

/// A COUNT key reads any integer declaration as its 64-bit word.
#[test]
fn count_keys_decode_the_word() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = field(FieldTypeTp::Tiny, 4, 0, FieldTypeFlag::empty());
    let word = Arc::new(Field::new("key", DataType::Int64, true));
    let cells = vec![
        v2(&mut ctx, &native, ScalarValue::Int(Some(-5))),
        value(&mut ctx, Datum::I64(7)),
        Cell::Null,
    ];
    let target = ScanTarget::decode(&native, word).unwrap();
    let (page, failure) = scanned(target, &cells, &config, PART_LIMIT, memory()).unwrap();
    assert!(failure.is_none());
    let keys = page.column(0).unwrap();
    let keys = keys
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .unwrap();
    assert_eq!(keys.iter().collect::<Vec<_>>(), [Some(-5), Some(7), None]);
}

#[test]
fn reals_keep_signed_zero_subnormals_infinities_and_null_nan() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    for tp in [FieldTypeTp::Float, FieldTypeTp::Double] {
        let flen = if tp == FieldTypeTp::Float { 12 } else { 22 };
        let native = field(tp, flen, -1, FieldTypeFlag::empty());
        let mut cells = vec![Cell::Null];
        for v in [
            0.0,
            -0.0,
            1.5,
            -2.25e10,
            f64::from(f32::MAX),
            f64::from(f32::MIN_POSITIVE) / 2.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            cells.push(v2(&mut ctx, &native, Real::new(v).ok()));
            cells.push(value(&mut ctx, Datum::F64(v)));
            cells.push(key(&mut ctx, Datum::F64(v)));
        }
        // A stored NaN is NULL, as native decodes it.
        let mut nan = Vec::new();
        {
            use codec::prelude::NumberEncoder;
            nan.write_f64(f64::NAN).unwrap();
        }
        cells.push(Cell::V2(nan));
        same(&format!("{tp:?}"), &native, cells, &config);
    }
}

#[test]
fn decimals_as_working_words() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    for (flen, decimal, values) in [
        (10, 2, vec!["0", "1.50", "-12345678.99"]),
        (
            65,
            30,
            vec![
                "0.000000000000000000000000000001",
                "-12345678901234567890123456789012345.123456789012345678901234567890",
                "99999999999999999999999999999999999",
            ],
        ),
        (38, 0, vec!["12345678901234567890123456789012345678", "-1"]),
    ] {
        let native = field(
            FieldTypeTp::NewDecimal,
            flen,
            decimal,
            FieldTypeFlag::empty(),
        );
        let mut cells = vec![Cell::Null];
        for text in values {
            let d = Decimal::from_str(text).unwrap();
            cells.push(v2(&mut ctx, &native, Some(d)));
            cells.push(value(&mut ctx, Datum::Dec(d)));
            cells.push(key(&mut ctx, Datum::Dec(d)));
        }
        same(
            &format!("DECIMAL({flen},{decimal})"),
            &native,
            cells,
            &config,
        );
    }
}

#[test]
fn civil_values_in_session_time() {
    for zone in [0, 8 * 3600, -5 * 3600] {
        let mut config = EvalConfig::default();
        config.set_time_zone_by_offset(zone).unwrap();
        let config = Arc::new(config);
        let mut ctx = EvalContext::new(config.clone());
        for (tp, flen, fsp, texts) in [
            (
                FieldTypeTp::Date,
                10,
                0,
                vec!["2023-02-28", "1000-01-01", "9999-12-31"],
            ),
            (
                FieldTypeTp::DateTime,
                26,
                6,
                vec!["2023-02-28 12:34:56.123456", "9999-12-31 23:59:59.999999"],
            ),
            (
                FieldTypeTp::Timestamp,
                23,
                3,
                vec!["2023-03-12 02:30:00.125", "1970-01-02 00:00:00.000"],
            ),
        ] {
            let native = field(tp, flen, fsp, FieldTypeFlag::empty());
            let mut cells = vec![Cell::Null];
            for text in texts {
                let time = match tp {
                    FieldTypeTp::Date => Time::parse_date(&mut ctx, text).unwrap(),
                    FieldTypeTp::DateTime => {
                        Time::parse_datetime(&mut ctx, text, fsp as i8, true).unwrap()
                    }
                    _ => Time::parse_timestamp(&mut ctx, text, fsp as i8, true).unwrap(),
                };
                cells.push(v2(&mut ctx, &native, Some(time)));
                cells.push(value(&mut ctx, Datum::Time(time)));
                cells.push(key(&mut ctx, Datum::Time(time)));
            }
            // The zero date, through native's `Time::new` under the default
            // SQL mode.
            cells.push(Cell::V2(vec![0]));
            same(&format!("{tp:?} zone {zone}"), &native, cells, &config);
        }
    }
}

#[test]
fn durations_round_to_their_precision() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = field(FieldTypeTp::Duration, 12, 2, FieldTypeFlag::empty());
    let mut cells = vec![Cell::Null];
    // TIME's range ends at 838:59:59 with no fraction.
    for text in ["838:59:58.99", "-838:59:58.99", "-00:00:01.5", "12:34:56"] {
        let duration = Duration::parse(&mut ctx, text, 2).unwrap();
        cells.push(v2(&mut ctx, &native, Some(duration)));
        cells.push(value(&mut ctx, Datum::Dur(duration)));
        cells.push(key(&mut ctx, Datum::Dur(duration)));
    }
    // Stored nanoseconds finer than the declaration round as native's
    // decoded path rounds them.
    cells.push(Cell::V2(1_234_567_891_i64.to_le_bytes().to_vec()));
    same("TIME(2)", &native, cells, &config);
}

#[test]
fn bytes_from_payloads_datums_and_keys() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    for (tp, flen) in [
        (FieldTypeTp::VarChar, 20),
        (FieldTypeTp::String, 10),
        (FieldTypeTp::Blob, 65535),
        (FieldTypeTp::LongBlob, -1),
    ] {
        let native = field(tp, flen, 0, FieldTypeFlag::empty());
        let mut cells = vec![Cell::Null];
        for bytes in [
            b"".to_vec(),
            b"abc".to_vec(),
            vec![0xff, 0x00, 0x80],
            vec![b'x'; 1000],
        ] {
            cells.push(v2(&mut ctx, &native, Some(bytes.clone())));
            cells.push(value(&mut ctx, Datum::Bytes(bytes.clone())));
            cells.push(key(&mut ctx, Datum::Bytes(bytes)));
        }
        cells.push(Cell::Default(
            datum::encode_value(&mut ctx, &[Datum::Bytes(b"d".to_vec())]).unwrap(),
        ));
        same(&format!("{tp:?}"), &native, cells, &config);
    }
}

#[test]
fn json_of_every_type_code() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = field(FieldTypeTp::Json, -1, -1, FieldTypeFlag::BINARY);
    let mut cells = vec![Cell::Null];
    for text in [
        "null",
        "true",
        "false",
        "-1",
        "18446744073709551615",
        "1.5",
        r#""text""#,
        "[1, \"a\", null, [true]]",
        r#"{"k": {"x": [1.5, false]}, "a": null}"#,
    ] {
        let json = Json::from_str(text).unwrap();
        cells.push(v2(&mut ctx, &native, Some(json.clone())));
        cells.push(value(&mut ctx, Datum::Json(json)));
    }
    same("JSON", &native, cells, &config);
}

#[test]
fn vectors_from_payloads_and_datums() {
    use tidb_query_datatype::codec::mysql::VectorFloat32Encoder;
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = field(
        FieldTypeTp::TiDbVectorFloat32,
        -1,
        0,
        FieldTypeFlag::empty(),
    );
    let mut cells = vec![Cell::Null];
    for lanes in [vec![], vec![1.0, -2.5], vec![0.25; 300]] {
        let vector = VectorFloat32::from_f32(lanes).unwrap();
        let mut payload = Vec::new();
        payload.write_vector_float32(vector.as_ref()).unwrap();
        cells.push(Cell::V2(payload));
        cells.push(value(&mut ctx, Datum::VectorFloat32(vector)));
    }
    same("VECTOR", &native, cells, &config);
}

/// A decode error keeps the rows before it; the import fails with the same
/// error on the same row.
#[test]
fn decode_error_keeps_rows_before_it() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = field(FieldTypeTp::Short, 6, 0, FieldTypeFlag::empty());
    let cells = vec![
        v2(&mut ctx, &native, ScalarValue::Int(Some(1))),
        value(&mut ctx, Datum::I64(2)),
        // A bytes datum in an integer column.
        value(&mut ctx, Datum::Bytes(b"x".to_vec())),
        value(&mut ctx, Datum::I64(4)),
    ];
    same("corrupt datum", &native, cells.clone(), &config);
    let (today, field) = imported(&native, &cells, &config);
    assert!(today.unwrap_err().contains("Unsupported datum flag"));
    let target = ScanTarget::decode(&native, field.clone()).unwrap();
    let (page, failure) = scanned(target, &cells, &config, PART_LIMIT, memory()).unwrap();
    assert_eq!(failure.unwrap().0, 2);
    assert_eq!(page.rows(), 2);
    let (prefix, _) = imported(&native, &cells[..2], &config);
    let decoded = page.read(0, &all(2), field.data_type(), &memory()).unwrap();
    assert_eq!(decoded.as_ref(), prefix.unwrap().as_ref());
}

#[test]
fn borrowed_json_consumes_the_native_frame_and_reports_the_same_error() {
    use tidb_query_datatype::codec::mysql::{JsonDecoder, JsonEncoder, JsonType};

    let mut cases = vec![
        vec![],
        vec![0xff],
        vec![JsonType::I64 as u8, 1],
        vec![JsonType::Literal as u8],
        vec![JsonType::String as u8, 3, b'a'],
        vec![JsonType::String as u8, 0x80],
        vec![JsonType::Opaque as u8, 1, 0x80],
        vec![JsonType::Opaque as u8, 1, 2, b'a'],
        vec![JsonType::Opaque as u8, 1, 1, b'a', 0xee],
    ];
    for kind in [JsonType::Array, JsonType::Object] {
        // A complete header declaring one more byte than is available.
        cases.push(vec![kind as u8, 0, 0, 0, 0, 9, 0, 0, 0]);
    }
    for text in [r#"{"a": [1, true]}"#, "[null]", r#""abc""#, "5", "false"] {
        let mut raw = vec![];
        raw.write_json(text.parse::<Json>().unwrap().as_ref())
            .unwrap();
        raw.push(0xee);
        cases.push(raw);
    }
    for bytes in cases {
        let mut native = bytes.as_slice();
        let mut borrowed = native;
        let expected = native
            .read_json()
            .map(|j| {
                let j = j.as_ref();
                (j.get_type(), j.value().to_vec())
            })
            .map_err(|e| format!("{e:?}"));
        let actual = borrowed
            .read_json_ref()
            .map(|j| {
                assert_eq!(j.value().as_ptr(), bytes[1..].as_ptr());
                (j.get_type(), j.value().to_vec())
            })
            .map_err(|e| format!("{e:?}"));
        assert_eq!(actual, expected, "{bytes:?}");
        assert_eq!(borrowed, native, "{bytes:?}");
    }
}

/// A row v2 payload of an invalid width fails in phase A with the error of
/// native's `write_v2_as_datum`.
#[test]
fn invalid_payload_width_fails_in_phase_a() {
    let config = config();
    let mut long = 0x0102_0304_0506_0708_i64.to_le_bytes().to_vec();
    long.push(0xff);
    for (native, payload) in [
        (
            field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty()),
            long.clone(),
        ),
        (
            field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::UNSIGNED),
            long,
        ),
        (
            field(FieldTypeTp::Tiny, 4, 0, FieldTypeFlag::empty()),
            vec![1, 2, 3],
        ),
        (
            field(FieldTypeTp::Long, 10, 0, FieldTypeFlag::UNSIGNED),
            vec![1, 2, 3],
        ),
        (
            field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty()),
            vec![1; 7],
        ),
        (
            field(FieldTypeTp::DateTime, 19, 0, FieldTypeFlag::empty()),
            vec![1; 5],
        ),
        (
            field(FieldTypeTp::Duration, 10, 0, FieldTypeFlag::empty()),
            vec![1; 3],
        ),
    ] {
        let mut datum = Vec::new();
        let native_error = datum
            .write_v2_as_datum(&payload, &native)
            .map_err(|e| tidb_query_common::error::Error::from(e).to_string())
            .unwrap_err();
        let field = imported(&native, &[], &config).1;
        let target = ScanTarget::decode(&native, field).unwrap();
        let error = scanned(target, &[Cell::V2(payload)], &config, PART_LIMIT, memory())
            .err()
            .expect("phase A fails");
        assert_eq!(error, native_error, "{:?}", native.get_tp());
    }
}

/// A stored integer outside its declared width fails the decode; today's
/// import keeps its low bits (a documented difference: it needs corrupt
/// data).
#[test]
fn out_of_range_integer_fails_where_the_import_truncates() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    for (native, word) in [
        (field(FieldTypeTp::Tiny, 4, 0, FieldTypeFlag::empty()), 300),
        (field(FieldTypeTp::Tiny, 3, 0, FieldTypeFlag::UNSIGNED), -1),
        (
            field(FieldTypeTp::Int24, 9, 0, FieldTypeFlag::empty()),
            1 << 23,
        ),
        (
            field(FieldTypeTp::Long, 10, 0, FieldTypeFlag::UNSIGNED),
            1 << 32,
        ),
    ] {
        let cells = vec![
            value(&mut ctx, Datum::I64(1)),
            value(&mut ctx, Datum::I64(word)),
        ];
        let (today, field) = imported(&native, &cells, &config);
        assert!(today.is_ok(), "{word}");
        let target = ScanTarget::decode(&native, field).unwrap();
        let (page, failure) = scanned(target, &cells, &config, PART_LIMIT, memory()).unwrap();
        let (row, error) = failure.expect("out of range");
        assert_eq!(row, 1);
        assert!(error.contains("does not fit its declared"), "{error}");
        assert_eq!(page.rows(), 1);
    }
}

/// A civil value TiForth's calendar rejects fails the decode (native's DATE
/// and DATETIME decode is unchecked).
#[test]
fn invalid_calendar_fails_the_decode() {
    let config = config();
    let native = field(FieldTypeTp::DateTime, 19, 0, FieldTypeFlag::empty());
    // Hour 31 of 2000-01-01.
    let packed: u64 = ((((2000 * 13 + 1) << 5 | 1) << 17) | (31 << 12)) << 24;
    let cells = vec![Cell::V2(packed.to_le_bytes().to_vec())];
    let field = imported(&native, &[], &config).1;
    let target = ScanTarget::decode(&native, field).unwrap();
    let (page, failure) = scanned(target, &cells, &config, PART_LIMIT, memory()).unwrap();
    assert_eq!(failure.unwrap().0, 0);
    assert_eq!(page.rows(), 0);
}

/// A page whose variable-width bytes exceed the page limit splits into
/// several Arrow pages over the same rows; a reader gathers across them.
#[test]
fn large_strings_split_the_page() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = field(FieldTypeTp::Blob, 65535, 0, FieldTypeFlag::empty());
    let cells: Vec<Cell> = (0..7)
        .map(|i| match i {
            3 => Cell::Null,
            i => v2(&mut ctx, &native, Some(vec![b'a' + i as u8; 4])),
        })
        .collect();
    let (today, field) = imported(&native, &cells, &config);
    let target = ScanTarget::decode(&native, field.clone()).unwrap();
    let (page, failure) = scanned(target, &cells, &config, 10, memory()).unwrap();
    assert!(failure.is_none());
    assert_eq!(page.ranges(), [(0, 2), (2, 3), (5, 2)]);
    let decoded = page.read(0, &all(7), field.data_type(), &memory()).unwrap();
    assert_eq!(decoded.as_ref(), today.unwrap().as_ref());
    // A subset that crosses the pages.
    let rows = [1, 2, 5, 6];
    let subset = page.read(0, &rows, field.data_type(), &memory()).unwrap();
    let subset = subset.as_any().downcast_ref::<BinaryArray>().unwrap();
    assert_eq!(
        subset.iter().collect::<Vec<_>>(),
        [
            Some(&b"bbbb"[..]),
            Some(&b"cccc"[..]),
            Some(&b"ffff"[..]),
            Some(&b"gggg"[..]),
        ]
    );
    // A single cell above the limit fails at its row.
    let mut cells = cells;
    cells[4] = Cell::V2(vec![b'z'; 11]);
    let target = ScanTarget::decode(&native, field).unwrap();
    let (page, failure) = scanned(target, &cells, &config, 10, memory()).unwrap();
    assert_eq!(failure.unwrap().0, 4);
    assert_eq!(page.rows(), 4);
}

/// The real limit: Arrow Binary's i32 offsets.
#[test]
#[ignore = "allocates about 7 GiB"]
fn byte_pages_split_at_i32_offsets() {
    let config = config();
    let native = field(FieldTypeTp::LongBlob, -1, 0, FieldTypeFlag::empty());
    let cell = Cell::V2(vec![b'x'; 768 << 20]);
    let cells = vec![cell.clone(), cell.clone(), cell];
    let field = imported(&native, &[], &config).1;
    let target = ScanTarget::decode(&native, field).unwrap();
    let (page, failure) = scanned(target, &cells, &config, PART_LIMIT, memory()).unwrap();
    assert!(failure.is_none());
    assert_eq!(page.ranges(), [(0, 2), (2, 1)]);
}

/// A refused admission fails the page with the allocator's refusal, which
/// the runner reports as 8001; every grant comes back.
#[test]
fn quota_denial_fails_the_page() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = field(FieldTypeTp::VarChar, 20, 0, FieldTypeFlag::empty());
    let cells: Vec<Cell> = (0..64)
        .map(|i| v2(&mut ctx, &native, Some(format!("row {i}").into_bytes())))
        .collect();
    let field = imported(&native, &[], &config).1;
    // Staging alone needs more than the largest: 64 one-byte tags and 64
    // eight-byte ends, each in its own aligned block.
    for capacity in [0, 64, 512, 1024] {
        let quota = Arc::new(MemoryQuota::new(capacity));
        let memory = crate::tiforth_memory::host_memory(quota.clone());
        let target = ScanTarget::decode(&native, field.clone()).unwrap();
        let error = match scanned(target, &cells, &config, PART_LIMIT, memory) {
            Err(phase_a) => phase_a,
            Ok((_, failure)) => failure.expect("denied").1,
        };
        assert!(error.contains("Denied"), "{capacity}: {error}");
        assert_eq!(quota.in_use(), 0, "{capacity}");
    }
}

/// A slot only the encoder reads keeps its stored cells, which write the
/// datum native's raw column holds.
#[test]
fn stored_cells_write_native_datums() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = field(FieldTypeTp::NewDecimal, 10, 2, FieldTypeFlag::empty());
    let d = Decimal::from_str("1.50").unwrap();
    let cells = vec![
        v2(&mut ctx, &native, Some(d)),
        value(&mut ctx, Datum::Dec(d)),
        key(&mut ctx, Datum::Dec(d)),
        Cell::Null,
        Cell::Default(datum::encode_value(&mut ctx, &[Datum::Dec(d)]).unwrap()),
    ];
    let target = ScanTarget::stored(&native).unwrap();
    let (page, failure) = scanned(target, &cells, &config, PART_LIMIT, memory()).unwrap();
    assert!(failure.is_none());
    assert!(!page.has(0));
    let (stored, base) = page.stored(0).unwrap();
    for (row, cell) in cells.iter().enumerate() {
        let mut datum = Vec::new();
        stored.write_datum(base + row, &native, &mut datum).unwrap();
        assert_eq!(datum, native_datum(&native, cell), "row {row}");
    }
    // An integer word writes as a decoded integer column does.
    let handle = field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::UNSIGNED);
    let target = ScanTarget::stored(&handle).unwrap();
    let (page, _) = scanned(target, &[Cell::Int(-1)], &config, PART_LIMIT, memory()).unwrap();
    let (stored, base) = page.stored(0).unwrap();
    let mut datum = Vec::new();
    stored.write_datum(base, &handle, &mut datum).unwrap();
    let mut expected = Vec::new();
    expected.write_evaluable_datum_int(-1, true).unwrap();
    assert_eq!(datum, expected);
}

/// The single-row read of a typed Selection compares each row's native
/// datum flag: compact bytes for a payload or an exact compact datum, NULL,
/// or another flag.
#[test]
fn string_classes_follow_native_datums() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = field(FieldTypeTp::VarChar, 20, 0, FieldTypeFlag::empty());
    let cells = vec![
        v2(&mut ctx, &native, Some(b"a".to_vec())),
        value(&mut ctx, Datum::Bytes(b"b".to_vec())),
        key(&mut ctx, Datum::Bytes(b"c".to_vec())),
        Cell::Null,
        Cell::Default(datum::DATUM_DATA_NULL.to_vec()),
    ];
    let field = imported(&native, &[], &config).1;
    let target = ScanTarget::decode(&native, field).unwrap();
    let (page, _) = scanned(target, &cells, &config, PART_LIMIT, memory()).unwrap();
    let classes: Vec<_> = (0..cells.len()).map(|row| page.class(0, row)).collect();
    assert_eq!(
        classes,
        [
            Some(datum::COMPACT_BYTES_FLAG),
            Some(datum::COMPACT_BYTES_FLAG),
            Some(decode::OTHER_CLASS),
            Some(datum::NIL_FLAG),
            Some(datum::NIL_FLAG),
        ]
    );
    assert_eq!(page.value_len(0, 1), Some(1));
    assert_eq!(page.row(1).class(0, 0), Some(datum::COMPACT_BYTES_FLAG));
}

/// An index key column awaiting its restored value: the staged key datum is
/// replaced by the restored payload, which decodes as a row v2 payload.
#[test]
fn restore_replaces_the_staged_key_datum() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = field(FieldTypeTp::VarChar, 20, 0, FieldTypeFlag::empty());
    let field = imported(&native, &[], &config).1;
    let handle = DirectColumns::default();
    handle.enable(Claims {
        targets: vec![ScanTarget::decode(&native, field.clone())],
        root: false,
    });
    let mut sink = handle.sink(memory(), None);
    sink.begin_page(2);
    let Cell::Datum(sort_key) = key(&mut ctx, Datum::Bytes(b"A".to_vec())) else {
        unreachable!()
    };
    sink.push_datum(0, &sort_key).unwrap();
    assert_eq!(sink.last_datum(0), Some(&sort_key[..]));
    sink.restore_last(0, b"a  ").unwrap();
    assert_eq!(sink.last_datum(0), None);
    sink.push_null(0).unwrap();
    assert!(sink.publish(2, &mut ctx).is_none());
    let mut page = handle.take(2).unwrap().unwrap();
    page.activate(0, &[0, 1], &mut ctx).unwrap();
    assert_eq!(page.demand.as_ref().unwrap().decoded.capacity(), 0);
    let bytes = page.column(0).unwrap();
    let bytes = bytes.as_any().downcast_ref::<BinaryArray>().unwrap();
    assert_eq!(bytes.iter().collect::<Vec<_>>(), [Some(&b"a  "[..]), None]);
}

/// Each published page with rows records one `in` receipt: the conversion
/// time and the stored bytes it read.
#[test]
fn publish_records_the_in_receipt() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty());
    let field = imported(&native, &[], &config).1;
    let handle = DirectColumns::default();
    handle.enable(Claims {
        targets: vec![ScanTarget::decode(&native, field)],
        root: false,
    });
    let capture = RouteCapture::new("scan".into(), "receipt".into());
    let mut sink = handle.sink(memory(), Some(capture.clone()));
    let cells = [
        v2(&mut ctx, &native, ScalarValue::Int(Some(1))),
        v2(&mut ctx, &native, ScalarValue::Int(Some(1 << 40))),
    ];
    let mut staged = 0;
    for round in 0..2 {
        sink.begin_page(cells.len());
        for cell in &cells {
            let Cell::V2(payload) = cell else {
                unreachable!()
            };
            staged += payload.len();
            sink.push_v2(0, payload).unwrap();
        }
        assert!(sink.publish(cells.len(), &mut ctx).is_none(), "{round}");
        let mut page = handle.take(cells.len()).unwrap().unwrap();
        page.activate(0, &[1, 0, 1], &mut ctx).unwrap();
        page.activate(0, &[0], &mut ctx).unwrap();
        assert_eq!(page.demand.as_ref().unwrap().decoded, [(0, 0), (0, 1)]);
    }
    // An empty page records nothing.
    sink.begin_page(1);
    assert!(sink.publish(0, &mut ctx).is_none());
    let receipts = capture.take_boundary();
    assert_eq!(receipts.len(), 2);
    for receipt in &receipts {
        assert_eq!(receipt.direction, "in");
        assert_eq!(receipt.rows, 2);
        assert!(receipt.ns > 0);
    }
    assert_eq!(receipts.iter().map(|r| r.bytes).sum::<u64>(), staged as u64);
}

/// A claimed column stays unreadable through first use, including a gather.
/// The other column is still a regular native column with the same row count.
#[test]
fn first_use_reads_only_the_claimed_page_and_never_the_native_slot() {
    let config = config();
    let native = field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty());
    let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
    let mut bound = crate::tiforth_projection::resolved::BoundInputs::new(
        &[column_ref(&native)],
        std::slice::from_ref(&native),
        config.clone(),
        &settings,
        "external-scan",
        false,
    )
    .unwrap()
    .unwrap();
    let handle = DirectColumns::default();
    handle.enable(Claims {
        targets: vec![
            ScanTarget::decode(&native, bound.arrow.fields()[0].clone()),
            None,
        ],
        root: false,
    });
    let mem = memory();
    let mut sink = handle.sink(mem.clone(), None);
    let mut ctx = EvalContext::new(config.clone());
    let mut columns = LazyBatchColumnVec::from(vec![
        LazyBatchColumn::raw_with_capacity(0),
        LazyBatchColumn::raw_with_capacity(2),
    ]);
    sink.begin_page(2);
    for v in [7, 9] {
        sink.push_int(0, v).unwrap();
        columns[1]
            .mut_raw()
            .push(native_datum(&native, &Cell::Int(v)));
    }
    sink.fill_placeholders(&mut columns, 2);
    columns.assert_columns_equal_length();
    assert!(matches!(columns[0], LazyBatchColumn::External(2)));
    assert_eq!(&columns[1].raw()[1], native_datum(&native, &Cell::Int(9)));
    assert!(sink.publish(columns.rows_len(), &mut ctx).is_none());
    let mut page = handle.take(2).unwrap().unwrap();
    let got = bound
        .typed
        .columns
        .bound_arrays(
            &mut columns,
            &[1, 0, 1],
            &bound.arrow,
            &mem,
            Some(&mut page),
        )
        .unwrap();
    let (expected, _) = imported(
        &native,
        &[Cell::Int(9), Cell::Int(7), Cell::Int(9)],
        &config,
    );
    assert_eq!(got[0].as_ref(), expected.unwrap().as_ref());
    assert!(matches!(columns[0], LazyBatchColumn::External(2)));
    assert!(
        bound
            .typed
            .columns
            .bound_arrays(&mut columns, &[1, 0, 1], &bound.arrow, &mem, None)
            .is_err()
    );

    // A failed native row must truncate a claimed prefix as well.
    columns[1].truncate(1);
    columns.truncate_into_equal_length();
    assert!(matches!(columns[0], LazyBatchColumn::External(1)));
    assert_eq!(columns.rows_len(), 1);
    columns[0].clear();
    assert!(columns[0].is_empty());
}

#[test]
fn external_slots_reject_native_decoding_and_both_response_encodings() {
    let mut column = LazyBatchColumn::External(2);
    let mut ctx = EvalContext::default();
    let native = field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty());
    let mut bytes = Vec::new();
    assert!(!column.is_raw() && !column.is_decoded());
    for error in [
        column
            .ensure_all_decoded_for_test(&mut ctx, &native)
            .unwrap_err(),
        column.encode(1, &native, &mut ctx, &mut bytes).unwrap_err(),
        column
            .encode_chunk(&mut ctx, &[1, 0], &native, &mut bytes)
            .unwrap_err(),
    ] {
        assert!(error.to_string().contains("externally owned scan column"));
    }
    assert!(bytes.is_empty());
}
