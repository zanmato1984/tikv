// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Differential tests of phase B. For every routed type and every source of
//! a cell (a row v2 payload, a v1 value datum, an index key or common handle
//! datum, a default, NULL, an integer word), the Arrow column the scan
//! decodes equals today's import of the datum native's column holds: the
//! stage-side import of a column reference (`TypedInputs::arrays`) over a
//! raw TiKV column. A decode error is the import's.

use std::{
    str::FromStr,
    sync::atomic::{AtomicUsize, Ordering},
};

use ::tiforth_memory::{HostAllocator, HostBlock, RetainedLayout};
use arrow_array::{Array, BinaryArray, Int64Array};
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

thread_local! {
    /// The row v2 words this thread's checks decoded (`V2Check::word`).
    pub(super) static V2_DECODES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn decodes() -> usize {
    V2_DECODES.with(|n| n.get())
}

#[derive(Clone, Debug)]
enum Cell {
    V2(Vec<u8>),
    Datum(Vec<u8>),
    /// A row v1 value as the table scan stages it, which can rewrite a
    /// legacy BIGINT. Every other datum stays as `Datum` stages it.
    V1(Vec<u8>),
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
        Cell::Datum(stored) | Cell::V1(stored) | Cell::Default(stored) => {
            datum.extend_from_slice(stored)
        }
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
    let field = bound.inputs.arrow[0].clone();
    let array = bound
        .arrays(&mut columns, &rows, &memory(), None)
        .map(|mut arrays| arrays.remove(0))
        .map_err(|e| e.to_string());
    (array, field)
}

/// Decode slot 0 of a staged page of `rows` rows.
fn converted(
    sink: &ScanSink,
    rows: usize,
    ctx: &mut EvalContext,
    part_limit: usize,
) -> Result<Decoded> {
    let slots = sink.slots.as_ref().unwrap();
    let ranges = divide(slots, rows, part_limit);
    let slot = slots[0].as_ref().unwrap();
    convert(
        slot,
        rows,
        |row| row,
        ctx,
        &sink.memory,
        &ranges,
        part_limit,
    )
}

/// Stage `cells` (phase A) and decode them (phase B). The outer `Err` is a
/// phase-A error, the inner one a decode error.
fn scanned(
    target: ScanTarget,
    cells: &[Cell],
    config: &Arc<EvalConfig>,
    part_limit: usize,
    memory: HostMemory,
) -> std::result::Result<std::result::Result<DirectPage, String>, String> {
    let handle = DirectColumns::default();
    handle.enable(Claims {
        targets: vec![Some(target)],
        root: false,
    });
    let mut sink = handle.sink(memory, None).with_part_limit(part_limit);
    stage(&mut sink, cells.len(), cells).map_err(|(_, error)| error)?;
    let mut ctx = EvalContext::new(config.clone());
    let slot = sink.slots.as_ref().unwrap()[0].as_ref().unwrap();
    if slot.target.decode.is_none() {
        sink.publish(cells.len());
        return Ok(Ok(handle.take(cells.len()).unwrap().unwrap()));
    }
    let column = match converted(&sink, cells.len(), &mut ctx, part_limit) {
        Ok(column) => column,
        Err(error) => return Ok(Err(error.to_string())),
    };
    let parts: Vec<_> = column
        .into_iter()
        .map(|(start, array)| Part {
            start,
            len: array.len(),
            columns: vec![Some(array)],
        })
        .collect();
    Ok(Ok(DirectPage::new(
        cells.len(),
        parts,
        Arc::from([None]),
        handle.claims().unwrap().clone(),
    )))
}

/// Stage one cell into slot 0.
fn push(sink: &mut ScanSink, cell: &Cell) -> Result<()> {
    match cell {
        Cell::V2(payload) => sink.push_v2(0, payload),
        Cell::Datum(datum) => sink.push_datum(0, datum),
        Cell::V1(datum) => sink.push_v1(0, datum),
        Cell::Default(datum) => sink.push_default(0, datum),
        Cell::Null => sink.push_null(0),
        Cell::Int(word) => sink.push_int(0, *word),
    }
}

/// Stage `cells` as a page of `capacity` rows. A failure is the push that
/// failed and its error.
fn stage(
    sink: &mut ScanSink,
    capacity: usize,
    cells: &[Cell],
) -> std::result::Result<(), (usize, String)> {
    sink.begin_page(capacity);
    for (index, cell) in cells.iter().enumerate() {
        push(sink, cell).map_err(|e| (index, e.to_string()))?;
    }
    Ok(())
}

fn all(rows: usize) -> Vec<usize> {
    (0..rows).collect()
}

/// Decoding a subset of the rows alone equals decoding the page for those rows
/// and gathering them, value or error, and leaves the page's cells as they
/// were.
fn same_selected(name: &str, target: &ScanTarget, cells: &[Cell], config: &Arc<EvalConfig>) {
    let decoder = target.decode.as_ref().unwrap();
    let data_type = decoder.field.data_type();
    let n = cells.len();
    let page = || {
        let ctx = EvalContext::new(config.clone());
        let (handle, mut sink) = sink_of(target.clone(), memory());
        stage(&mut sink, n, cells).unwrap();
        sink.publish(n);
        (handle.take(n).unwrap().unwrap(), ctx)
    };
    let odd: Vec<usize> = (1..n).step_by(2).collect();
    let even: Vec<usize> = (0..n).step_by(2).collect();
    let (mut selected, mut ctx) = page();
    for rows in [&odd, &even].into_iter().filter(|rows| !rows.is_empty()) {
        if rows.len() == n {
            continue;
        }
        let (mut gathered, mut gather_ctx) = page();
        let expected = gathered
            .activate(0, rows, &mut gather_ctx)
            .and_then(|()| gathered.read(0, rows, data_type, &memory()))
            .map_err(|e| e.to_string());
        let actual = selected
            .select(0, rows, data_type, &mut ctx)
            .map_err(|e| e.to_string());
        let actual = actual.map(|array| array.expect("a selected read"));
        match (&actual, &expected) {
            (Ok(actual), Ok(expected)) => {
                assert_eq!(actual.as_ref(), expected.as_ref(), "{name} {rows:?}")
            }
            _ => assert_eq!(actual.err(), expected.err(), "{name} {rows:?}"),
        }
        assert!(!selected.has(0), "{name}");
    }
}

/// The scan's decode equals today's import, value or error.
fn same(name: &str, native: &FieldType, cells: Vec<Cell>, config: &Arc<EvalConfig>) {
    let (today, field) = imported(native, &cells, config);
    let target = ScanTarget::decode(native, field.clone()).expect("the scan decodes the field");
    same_selected(name, &target, &cells, config);
    let page = scanned(target, &cells, config, PART_LIMIT, memory())
        .unwrap_or_else(|e| panic!("{name}: phase A failed: {e}"));
    match today {
        Ok(today) => {
            let page = page.unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(page.ranges(), [(0, cells.len())], "{name}");
            let decoded = page
                .read(0, &all(cells.len()), field.data_type(), &memory())
                .unwrap();
            assert_eq!(decoded.as_ref(), today.as_ref(), "{name}");
            // The page itself, not a copy, is what the reader gets.
            assert!(Arc::ptr_eq(&decoded, page.column(0).unwrap()), "{name}");
        }
        Err(error) => assert_eq!(page.err(), Some(error), "{name}"),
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

/// A reader that declares BIGINT takes any stored integer as its 64-bit
/// word.
#[test]
fn a_bigint_reader_takes_the_word() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = field(FieldTypeTp::Tiny, 4, 0, FieldTypeFlag::empty());
    let word = Arc::new(Field::new("word", DataType::Int64, true));
    let cells = vec![
        v2(&mut ctx, &native, ScalarValue::Int(Some(-5))),
        value(&mut ctx, Datum::I64(7)),
        Cell::Null,
    ];
    let target = ScanTarget::decode(&native, word).unwrap();
    let page = scanned(target, &cells, &config, PART_LIMIT, memory())
        .unwrap()
        .unwrap();
    let words = page.column(0).unwrap();
    let words = words
        .as_any()
        .downcast_ref::<arrow_array::Int64Array>()
        .unwrap();
    assert_eq!(words.iter().collect::<Vec<_>>(), [Some(-5), Some(7), None]);
}

/// A row v2 payload of an unsigned number, in the fewest bytes.
fn number_payload(number: u64) -> Cell {
    let bytes = number.to_le_bytes();
    let len = match number {
        0..=0xff => 1,
        0x100..=0xffff => 2,
        0x1_0000..=0xffff_ffff => 4,
        _ => 8,
    };
    Cell::V2(bytes[..len].to_vec())
}

/// An ENUM or a SET column of three members.
fn named(tp: FieldTypeTp, flags: FieldTypeFlag) -> FieldType {
    let mut native = field(tp, -1, -1, flags);
    native.set_elems(["b", "", "a"].map(str::to_owned).to_vec().into());
    native
}

/// ENUM, SET and BIT are stored as a number, and so is YEAR. A reader that Go
/// marks reads the number of an ENUM or a SET itself.
#[test]
fn numbered_columns_of_every_source() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let none = FieldTypeFlag::empty();
    let as_number = FieldTypeFlag::ENUM_SET_AS_INT;
    let mut full_set = field(FieldTypeTp::Set, -1, -1, none);
    let members: Vec<_> = (0..64).map(|member| member.to_string()).collect();
    full_set.set_elems(members.into());
    let bit = |width| field(FieldTypeTp::Bit, width, 0, FieldTypeFlag::UNSIGNED);
    for (native, numbers) in [
        // 0 is the invalid value. An ENUM number past the members reads as 0.
        (named(FieldTypeTp::Enum, none), vec![0, 1, 2, 3, 4, 70_000]),
        (named(FieldTypeTp::Enum, as_number), vec![0, 1, 2, 3, 4]),
        (named(FieldTypeTp::Set, none), vec![0, 1, 2, 5, 7]),
        (named(FieldTypeTp::Set, as_number), vec![0, 1, 2, 5, 7]),
        (full_set, vec![0, 1 << 63, u64::MAX]),
        (bit(1), vec![0, 1]),
        (bit(10), vec![0, 1, 0x3ff]),
        (bit(64), vec![0, 1 << 63, u64::MAX]),
        (
            field(FieldTypeTp::Year, 4, 0, none),
            vec![0, 1901, 1970, 2155],
        ),
    ] {
        let year = native.as_accessor().tp() == FieldTypeTp::Year;
        let typed = |number: u64| {
            if year {
                Datum::I64(number as i64)
            } else {
                Datum::U64(number)
            }
        };
        let mut cells = vec![Cell::Null];
        for &number in &numbers {
            cells.push(if year {
                v2(&mut ctx, &native, ScalarValue::Int(Some(number as i64)))
            } else {
                number_payload(number)
            });
            cells.push(value(&mut ctx, typed(number)));
            cells.push(key(&mut ctx, typed(number)));
        }
        cells.push(Cell::Default(
            datum::encode_value(&mut ctx, &[typed(numbers[1])]).unwrap(),
        ));
        cells.push(Cell::Default(datum::DATUM_DATA_NULL.to_vec()));
        same(&format!("{native:?}"), &native, cells, &config);
    }
}

/// Go cannot decode a SET number with a bit past the members.
#[test]
fn a_set_number_past_the_members_fails_the_column() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    for flags in [FieldTypeFlag::empty(), FieldTypeFlag::ENUM_SET_AS_INT] {
        let native = named(FieldTypeTp::Set, flags);
        for past in [number_payload(8), value(&mut ctx, Datum::U64(9))] {
            let cells = vec![number_payload(7), past];
            let (today, field) = imported(&native, &cells, &config);
            let error = today.unwrap_err();
            assert!(error.contains("for Set"), "{error}");
            let target = ScanTarget::decode(&native, field).unwrap();
            let page = scanned(target, &cells, &config, PART_LIMIT, memory()).unwrap();
            assert_eq!(page.err(), Some(error));
        }
    }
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

/// A decode error fails the column with the error of the import.
#[test]
fn a_corrupt_datum_fails_the_column() {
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
    let (today, _) = imported(&native, &cells, &config);
    assert!(today.unwrap_err().contains("Unsupported datum flag"));
    same("corrupt datum", &native, cells, &config);
}

/// The claimed scan takes the JSON value native's `read_json` takes and
/// leaves the same rest. It also rejects the broken frames native's reader
/// panics on.
#[test]
fn json_frames_match_the_native_reader() {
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
        let expected = native.read_json().ok().map(|j| {
            let j = j.as_ref();
            (j.get_type(), j.value().to_vec())
        });
        let actual = read_json(&mut borrowed).map(|j| {
            assert_eq!(j.value().as_ptr(), bytes[1..].as_ptr());
            (j.get_type(), j.value().to_vec())
        });
        assert_eq!(actual, expected, "{bytes:?}");
        if actual.is_some() {
            assert_eq!(borrowed, native, "{bytes:?}");
        }
    }
    // A string length of u64::MAX overflows once its prefix is added.
    let mut oversized = vec![JsonType::String as u8];
    oversized.extend_from_slice(&[0xff; 9]);
    oversized.push(0x01);
    for frame in [
        vec![JsonType::Object as u8, 0, 0],
        vec![JsonType::Array as u8],
        vec![JsonType::Opaque as u8],
        oversized,
    ] {
        assert!(read_json(&mut frame.as_slice()).is_none(), "{frame:?}");
    }
}

/// A row v2 payload of an invalid width fails in phase A with the error of
/// native's `write_v2_as_datum`.
#[test]
fn invalid_payload_width_fails_in_phase_a() {
    let config = config();
    for (native, payload) in [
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
        (
            field(FieldTypeTp::Year, 4, 0, FieldTypeFlag::empty()),
            vec![1; 3],
        ),
        (
            field(FieldTypeTp::Bit, 24, 0, FieldTypeFlag::UNSIGNED),
            vec![1; 3],
        ),
        (named(FieldTypeTp::Enum, FieldTypeFlag::empty()), vec![]),
        (named(FieldTypeTp::Set, FieldTypeFlag::empty()), vec![1; 5]),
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

/// The scan decodes `cells` to what native decodes `stored` to.
fn reads_as(native: &FieldType, cells: &[Cell], stored: &[Cell]) {
    let config = config();
    let (expected, field) = imported(native, stored, &config);
    let target = ScanTarget::decode(native, field.clone()).unwrap();
    let page = scanned(target, cells, &config, PART_LIMIT, memory())
        .unwrap()
        .unwrap();
    let decoded = page
        .read(0, &all(cells.len()), field.data_type(), &memory())
        .unwrap();
    assert_eq!(decoded.as_ref(), expected.unwrap().as_ref(), "{cells:?}");
}

/// A BIGINT payload longer than eight bytes keeps its first eight, as Go
/// rowcodec `decodeInt`/`decodeUint` read it. Native rejects it.
#[test]
fn bigint_keeps_the_first_eight_bytes_of_a_longer_payload() {
    let mut ctx = EvalContext::new(config());
    let mut long = (-2_i64).to_le_bytes().to_vec();
    long.extend_from_slice(b"control suffix");
    for (flags, word) in [
        (FieldTypeFlag::empty(), Datum::I64(-2)),
        (FieldTypeFlag::UNSIGNED, Datum::U64(u64::MAX - 1)),
    ] {
        let native = field(FieldTypeTp::LongLong, 20, 0, flags);
        for payload in [&long[..], &long[..9]] {
            let mut native_datum = Vec::<u8>::new();
            assert!(native_datum.write_v2_as_datum(payload, &native).is_err());
            let word = value(&mut ctx, word.clone());
            reads_as(&native, &[Cell::V2(payload.to_vec())], &[word]);
        }
    }
}

/// An old v1 row can hold a bytes or float datum in a column that is now
/// BIGINT. Go reads it through the row v2 BIGINT word its old-row encoder
/// makes: the first eight bytes of the string, little endian, or the bytes of
/// `EncodeFloat`. The expected values are Go's: the TiDB 455ad14a wire
/// capture of these cells in TiForth tests/host-parity/host-tests/go_sql/
/// wire-row-reference.json.gz (bare scans of controls/ordered_filtered_bytes
/// and controls/ordered_competing_cells, asserted in
/// go_sql/test_wire_reference.py). Native rejects every such datum.
#[test]
fn bigint_reads_a_legacy_datum_as_go() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty());
    for (stored, word) in [
        (
            Datum::Bytes(b"not an integer".to_vec()),
            7575175936672558958,
        ),
        (Datum::F64(1.5), 63679),
        (
            Datum::Bytes(b"earlier row, later column".to_vec()),
            2338042660024115557,
        ),
    ] {
        let word = value(&mut ctx, Datum::I64(word));
        for datum in [
            datum::encode_value(&mut ctx, std::slice::from_ref(&stored)).unwrap(),
            datum::encode_key(&mut ctx, std::slice::from_ref(&stored)).unwrap(),
        ] {
            let cell = Cell::V1(datum);
            let (error, _) = imported(&native, std::slice::from_ref(&cell), &config);
            assert!(error.unwrap_err().contains("Unsupported datum flag"));
            reads_as(&native, &[cell], std::slice::from_ref(&word));
        }
    }
    // A string of a width no BIGINT payload has fails as in native.
    for width in [0, 3, 5, 6, 7] {
        let stored = Datum::Bytes(vec![0x61; width]);
        let datum = datum::encode_value(&mut ctx, &[stored]).unwrap();
        same("BIGINT", &native, vec![Cell::V1(datum)], &config);
    }
    // Every other datum stays as stored.
    let cells = [Datum::Null, Datum::I64(i64::MIN), Datum::I64(i64::MAX)]
        .into_iter()
        .map(|stored| Cell::V1(datum::encode_value(&mut ctx, &[stored]).unwrap()))
        .collect();
    same("BIGINT", &native, cells, &config);
    let native = field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::UNSIGNED);
    let max = datum::encode_value(&mut ctx, &[Datum::U64(u64::MAX)]).unwrap();
    same("BIGINT UNSIGNED", &native, vec![Cell::V1(max)], &config);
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
        let error = scanned(target, &cells, &config, PART_LIMIT, memory())
            .unwrap()
            .err()
            .expect("out of range");
        assert!(error.contains("does not fit its declared"), "{error}");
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
    let page = scanned(target, &cells, &config, PART_LIMIT, memory()).unwrap();
    assert!(page.is_err());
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
    let page = scanned(target, &cells, &config, 10, memory())
        .unwrap()
        .unwrap();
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
    // A single cell above the limit fails the column.
    let mut cells = cells;
    cells[4] = Cell::V2(vec![b'z'; 11]);
    let target = ScanTarget::decode(&native, field).unwrap();
    let error = scanned(target, &cells, &config, 10, memory())
        .unwrap()
        .err()
        .expect("an oversized cell");
    assert!(error.contains("a cell of 11 bytes"), "{error}");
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
    let page = scanned(target, &cells, &config, PART_LIMIT, memory())
        .unwrap()
        .unwrap();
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
    // Staging alone needs more than the largest: the page's 64 one-byte
    // tags, 64 eight-byte ends and 64 times 11 bytes, reserved together.
    for capacity in [0, 64, 512, 1024] {
        let quota = Arc::new(MemoryQuota::new(capacity));
        let memory = crate::tiforth_memory::host_memory(quota.clone());
        let target = ScanTarget::decode(&native, field.clone()).unwrap();
        let error = match scanned(target, &cells, &config, PART_LIMIT, memory) {
            Err(phase_a) => phase_a,
            Ok(page) => page.err().expect("denied"),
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
    let page = scanned(target, &cells, &config, PART_LIMIT, memory())
        .unwrap()
        .unwrap();
    assert!(!page.has(0));
    let stored = page.stored(0).unwrap();
    for (row, cell) in cells.iter().enumerate() {
        let mut datum = Vec::new();
        stored.write_datum(row, &native, &mut datum).unwrap();
        assert_eq!(datum, native_datum(&native, cell), "row {row}");
    }
    // An integer word writes as a decoded integer column does.
    let handle = field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::UNSIGNED);
    let target = ScanTarget::stored(&handle).unwrap();
    let page = scanned(target, &[Cell::Int(-1)], &config, PART_LIMIT, memory())
        .unwrap()
        .unwrap();
    let stored = page.stored(0).unwrap();
    let mut datum = Vec::new();
    stored.write_datum(0, &handle, &mut datum).unwrap();
    let mut expected = Vec::new();
    expected.write_evaluable_datum_int(-1, true).unwrap();
    assert_eq!(datum, expected);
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
    sink.publish(2);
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
    for _ in 0..2 {
        sink.begin_page(cells.len());
        for cell in &cells {
            let Cell::V2(payload) = cell else {
                unreachable!()
            };
            staged += payload.len();
            sink.push_v2(0, payload).unwrap();
        }
        sink.publish(cells.len());
        let mut page = handle.take(cells.len()).unwrap().unwrap();
        page.activate(0, &[1, 0, 1], &mut ctx).unwrap();
        page.activate(0, &[0], &mut ctx).unwrap();
        assert_eq!(page.demand.as_ref().unwrap().decoded, [(0, 0), (0, 1)]);
    }
    // An empty page records nothing.
    sink.begin_page(1);
    sink.publish(0);
    let receipts = capture.take_boundary();
    assert_eq!(receipts.len(), 2);
    for receipt in &receipts {
        assert_eq!(receipt.direction, "in");
        assert_eq!(receipt.rows, 2);
        assert!(receipt.ns > 0);
    }
    assert_eq!(receipts.iter().map(|r| r.bytes).sum::<u64>(), staged as u64);
}

/// A read of some rows of a page decodes those rows alone into one block: no
/// NULL marks for the others, no copy of the page, and no cell given up. Rows
/// that repeat, run backwards or are the whole page take the other way.
#[test]
fn a_selected_read_decodes_only_its_rows() {
    const N: usize = 128;
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = bigint();
    let target = decoded(&native, &config);
    let data_type = target.decode.as_ref().unwrap().field.data_type().clone();
    let mut cells: Vec<Cell> = (0..N as i64)
        .map(|i| v2(&mut ctx, &native, ScalarValue::Int(Some(i << 33))))
        .collect();
    // Only a read that takes row 3 fails on it.
    cells[3] = value(&mut ctx, Datum::Bytes(b"x".to_vec()));
    let handle = DirectColumns::default();
    handle.enable(Claims {
        targets: vec![Some(target)],
        root: false,
    });
    let (host, memory) = CountingHost::new(usize::MAX / 2);
    let capture = RouteCapture::new("scan".into(), "selected".into());
    let mut sink = handle.sink(memory, Some(capture.clone()));
    stage(&mut sink, N, &cells).unwrap();
    sink.publish(N);
    let mut page = handle.take(N).unwrap().unwrap();
    let even: Vec<usize> = (0..N).step_by(2).collect();
    host.grants.lock().unwrap().clear();
    let array = page
        .select(0, &even, &data_type, &mut ctx)
        .unwrap()
        .unwrap();
    let grants = std::mem::take(&mut *host.grants.lock().unwrap());
    assert_eq!(grants, [(INT_VALUES, 8 * N / 2)]);
    let array = array.as_any().downcast_ref::<Int64Array>().unwrap();
    let expected: Vec<i64> = even.iter().map(|&row| (row as i64) << 33).collect();
    assert_eq!(array.values().as_ref(), expected.as_slice());
    let taken: Vec<_> = even.iter().map(|&row| (0, row)).collect();
    assert_eq!(page.demand.as_ref().unwrap().decoded, taken);

    for rows in [&all(N)[..], &[4, 4], &[6, 4], &[4, N], &[]] {
        assert!(
            page.select(0, rows, &data_type, &mut ctx)
                .unwrap()
                .is_none(),
            "{rows:?}"
        );
    }
    let int32 = DataType::Int32;
    assert!(page.select(0, &even, &int32, &mut ctx).unwrap().is_none());
    // The rows not taken are still there.
    page.activate(0, &[5, 7], &mut ctx).unwrap();
    let rest = page.read(0, &[5, 7], &data_type, &self::memory()).unwrap();
    let rest = rest.as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(rest.values().as_ref(), [5 << 33, 7 << 33]);
    // A decoded column is read, not decoded again.
    assert!(
        page.select(0, &even, &data_type, &mut ctx)
            .unwrap()
            .is_none()
    );
    drop(page);
    let stored: usize = [&even[..], &[5, 7]]
        .concat()
        .iter()
        .map(|&row| match &cells[row] {
            Cell::V2(payload) => payload.len(),
            _ => unreachable!(),
        })
        .sum();
    let receipts = capture.take_boundary();
    assert_eq!(receipts.len(), 1);
    assert_eq!(receipts[0].bytes, stored as u64);
}

/// A selected read takes string cells too, from any one Arrow page of a
/// divided page, and leaves the page's other cells to a later read.
#[test]
fn a_selected_read_takes_strings_of_a_divided_page() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    for tp in [FieldTypeTp::VarChar, FieldTypeTp::String, FieldTypeTp::Blob] {
        let native = field(tp, 20, 0, FieldTypeFlag::empty());
        let bytes = |i: usize| (i != 3).then(|| vec![b'a' + i as u8; 4]);
        let cells: Vec<Cell> = (0..7)
            .map(|i| match bytes(i) {
                Some(bytes) => v2(&mut ctx, &native, Some(bytes)),
                None => Cell::Null,
            })
            .collect();
        let arrow = imported(&native, &[], &config).1;
        let data_type = arrow.data_type().clone();
        let target = ScanTarget::decode(&native, arrow).unwrap();
        let (handle, sink) = sink_of(target, memory());
        let mut sink = sink.with_part_limit(10);
        stage(&mut sink, 7, &cells).unwrap();
        sink.publish(7);
        let mut page = handle.take(7).unwrap().unwrap();
        assert_eq!(page.ranges(), [(0, 2), (2, 3), (5, 2)], "{tp:?}");
        let check = |array: ArrayRef, rows: &[usize]| {
            let expected: BinaryArray = rows.iter().map(|&row| bytes(row)).collect();
            assert_eq!(array.as_ref(), &expected as &dyn Array, "{tp:?} {rows:?}");
        };
        for rows in [&[2, 4][..], &[3], &[6]] {
            let array = page.select(0, rows, &data_type, &mut ctx).unwrap();
            check(array.expect("a selected read"), rows);
        }
        // Rows of two Arrow pages, or all rows of one.
        for rows in [&[1, 2][..], &[0, 1]] {
            let array = page.select(0, rows, &data_type, &mut ctx).unwrap();
            assert!(array.is_none(), "{tp:?} {rows:?}");
        }
        // The first and the last Arrow page, without the one between them.
        page.activate(0, &[0], &mut ctx).unwrap();
        page.activate(0, &[5, 6], &mut ctx).unwrap();
        let rows = [0, 5, 6];
        check(page.read(0, &rows, &data_type, &memory()).unwrap(), &rows);
    }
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
            ScanTarget::decode(&native, bound.inputs.arrow[0].clone()),
            None,
        ],
        root: false,
    });
    let mem = memory();
    let mut sink = handle.sink(mem.clone(), None);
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
    sink.publish(columns.rows_len());
    let mut page = handle.take(2).unwrap().unwrap();
    let got = bound
        .arrays(&mut columns, &[1, 0, 1], &mem, Some(&mut page))
        .unwrap();
    let (expected, _) = imported(
        &native,
        &[Cell::Int(9), Cell::Int(7), Cell::Int(9)],
        &config,
    );
    assert_eq!(got[0].as_ref(), expected.unwrap().as_ref());
    assert!(matches!(columns[0], LazyBatchColumn::External(2)));
    bound
        .arrays(&mut columns, &[1, 0, 1], &mem, None)
        .unwrap_err();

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

// F3: staging admits each column once per page and decodes each row v2 word
// once.

/// A host over a request quota that records the site and size of each grant
/// and the quota's peak charge. Outside a poll every charge reaches the
/// quota exactly, so `in_use` is the live charge.
struct CountingHost {
    inner: Arc<dyn HostAllocator>,
    quota: Arc<MemoryQuota>,
    grants: Mutex<Vec<(SiteId, usize)>>,
    peak: AtomicUsize,
}

impl HostAllocator for CountingHost {
    fn allocate(
        self: Arc<Self>,
        layout: RetainedLayout,
        site: SiteId,
    ) -> std::result::Result<HostBlock, MemoryError> {
        let block = self.inner.clone().allocate(layout, site)?;
        self.grants
            .lock()
            .unwrap()
            .push((site, layout.layout().size()));
        self.peak.fetch_max(self.quota.in_use(), Ordering::SeqCst);
        Ok(block)
    }
}

impl CountingHost {
    fn new(capacity: usize) -> (Arc<Self>, HostMemory) {
        let quota = Arc::new(MemoryQuota::new(capacity));
        let host = Arc::new(Self {
            inner: crate::tiforth_memory::host_allocator(quota.clone()),
            quota,
            grants: Mutex::default(),
            peak: AtomicUsize::new(0),
        });
        (host.clone(), HostMemory::new(host))
    }

    /// The size of each STAGING grant so far, in order.
    fn staging(&self) -> Vec<usize> {
        self.grants
            .lock()
            .unwrap()
            .iter()
            .filter(|(site, _)| *site == STAGING)
            .map(|&(_, size)| size)
            .collect()
    }

    fn in_use(&self) -> usize {
        self.quota.in_use()
    }

    fn peak(&self) -> usize {
        self.peak.load(Ordering::SeqCst)
    }
}

/// A sink whose only slot is `target`.
fn sink_of(target: ScanTarget, memory: HostMemory) -> (DirectColumns, ScanSink) {
    let handle = DirectColumns::default();
    handle.enable(Claims {
        targets: vec![Some(target)],
        root: false,
    });
    let sink = handle.sink(memory, None);
    (handle, sink)
}

fn staged_of(sink: &ScanSink) -> &Staged {
    &sink.slots.as_ref().unwrap()[0].as_ref().unwrap().staged
}

/// Publish the page and drop it: its slots go back to the sink.
fn recycle(handle: &DirectColumns, sink: &mut ScanSink, rows: usize) {
    sink.publish(rows);
    drop(handle.take(rows).unwrap().unwrap());
}

/// `rows` cells of a word column from every source but a datum: row v2
/// payloads of each width, NULL, the default and integer words.
fn word_cells(ctx: &mut EvalContext, rows: usize) -> Vec<Cell> {
    let default = datum::encode_value(ctx, &[Datum::I64(-7)]).unwrap();
    (0..rows)
        .map(|i| match i % 7 {
            0 => Cell::Null,
            1 => Cell::Default(default.clone()),
            2 => Cell::Int(i as i64 * 1_000_003),
            k => Cell::V2(
                (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes()[..1 << (k - 3)]
                    .to_vec(),
            ),
        })
        .collect()
}

/// `rows` v1 value datums a word holds (4 bytes or less).
fn small_datums(ctx: &mut EvalContext, rows: usize) -> Vec<Cell> {
    let cells: Vec<Cell> = (0..rows)
        .map(|i| value(ctx, Datum::I64(i as i64 * 37 - 9000)))
        .collect();
    assert!(
        cells
            .iter()
            .all(|cell| matches!(cell, Cell::Datum(d) if d.len() <= INLINE_MAX))
    );
    cells
}

/// Where `Vec::with_capacity(capacity)` fed the cells' stored bytes in
/// order reallocates: the cell and the new capacity.
fn vec_growths(cells: &[Cell], capacity: usize) -> Vec<(usize, usize)> {
    let mut bytes = Vec::<u8>::with_capacity(capacity);
    let mut growths = vec![];
    for (index, cell) in cells.iter().enumerate() {
        let (Cell::V2(data) | Cell::Datum(data)) = cell else {
            continue;
        };
        let before = bytes.capacity();
        bytes.extend_from_slice(data);
        if bytes.capacity() != before {
            growths.push((index, bytes.capacity()));
        }
    }
    growths
}

fn bigint() -> FieldType {
    field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty())
}

fn decoded(native: &FieldType, config: &Arc<EvalConfig>) -> ScanTarget {
    ScanTarget::decode(native, imported(native, &[], config).1).unwrap()
}

/// TS-1: a page admits each claimed column's buffers once, at its first
/// cell: one block of tags and words for a word column, one of tags and ends
/// and native's estimate of the bytes for a variable one. A later page of no
/// more rows admits nothing; a larger one admits its buffers once more. A word
/// column's arena is admitted once, at the first datum a word cannot hold;
/// variable bytes grow only where a `Vec` of native's estimate would.
#[test]
fn a_page_admits_each_column_once() {
    const C: usize = 1024;
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let unsigned = field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::UNSIGNED);
    for native in [bigint(), unsigned] {
        let (host, memory) = CountingHost::new(usize::MAX / 2);
        let (handle, mut sink) = sink_of(decoded(&native, &config), memory);
        let cells = word_cells(&mut ctx, C);
        stage(&mut sink, C, &cells).unwrap();
        assert_eq!(host.staging(), [9 * C]);
        recycle(&handle, &mut sink, C);
        stage(&mut sink, C, &cells).unwrap();
        assert_eq!(host.staging(), [9 * C]);
        recycle(&handle, &mut sink, C);
        let cells = word_cells(&mut ctx, 2 * C);
        stage(&mut sink, 2 * C, &cells).unwrap();
        assert_eq!(host.staging(), [9 * C, 18 * C]);
        assert_eq!(staged_of(&sink).bytes.capacity(), 0);
    }

    // v1 datums a word holds: one admission, and no arena.
    let (host, memory) = CountingHost::new(usize::MAX / 2);
    let (_handle, mut sink) = sink_of(decoded(&bigint(), &config), memory);
    stage(&mut sink, C, &small_datums(&mut ctx, C)).unwrap();
    assert_eq!(host.staging(), [9 * C]);
    assert_eq!(staged_of(&sink).bytes.capacity(), 0);

    // A 9-byte datum (an INT-flag key, a v1 DATETIME) adds the arena once,
    // however many the page holds.
    let datetime = field(FieldTypeTp::DateTime, 26, 6, FieldTypeFlag::empty());
    let time = Time::parse_datetime(&mut ctx, "2023-02-28 12:34:56.123456", 6, true).unwrap();
    for (native, long) in [
        (bigint(), key(&mut ctx, Datum::I64(-3))),
        (datetime, value(&mut ctx, Datum::Time(time))),
    ] {
        assert!(matches!(&long, Cell::Datum(d) if d.len() == 9));
        for every in [false, true] {
            let (host, memory) = CountingHost::new(usize::MAX / 2);
            let (_handle, mut sink) = sink_of(decoded(&native, &config), memory);
            let mut cells = word_cells(&mut ctx, C);
            for (row, cell) in cells.iter_mut().enumerate() {
                if every || row == 100 {
                    *cell = long.clone();
                }
            }
            stage(&mut sink, C, &cells).unwrap();
            assert_eq!(host.staging(), [9 * C, 11 * C], "{every}");
        }
    }

    // A variable column: tags, ends and 11 bytes a row; growth only where
    // native's data `Vec` of that estimate grows.
    let varchar = field(FieldTypeTp::VarChar, 64, 0, FieldTypeFlag::empty());
    for len in [11, 40] {
        let (host, memory) = CountingHost::new(usize::MAX / 2);
        let (_handle, mut sink) = sink_of(decoded(&varchar, &config), memory);
        let cells: Vec<Cell> = (0..C)
            .map(|i| Cell::V2(vec![b'a' + (i % 26) as u8; len]))
            .collect();
        stage(&mut sink, C, &cells).unwrap();
        let mut expected = vec![9 * C, 11 * C];
        expected.extend(
            vec_growths(&cells, 11 * C)
                .into_iter()
                .map(|(_, size)| size),
        );
        assert_eq!(host.staging(), expected, "{len}");
        assert_eq!(expected.len() > 2, len > 11);
    }
}

/// TS-2: a row v2 word is decoded once, at its phase-A check. The decoded
/// column and the encoder read the staged word.
///
/// The counter guards phase A only. A word slot no longer stores the
/// payload, so phase B has nothing it could decode again (a `Source::V2` of
/// a word type is the internal `unstaged` error), and this test's ablation
/// (`A6-double-decode`, a second check in `push_v2`) is a token one: it
/// shows the counter counts, not that a second decode is otherwise possible.
#[test]
fn each_row_v2_word_is_decoded_once() {
    const N: usize = 64;
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let none = FieldTypeFlag::empty();
    let mut cases = vec![];
    let native = bigint();
    let cells = (0..N as i64)
        .map(|i| {
            v2(
                &mut ctx,
                &native,
                ScalarValue::Int(Some(i * 1_000_000_007 - 5)),
            )
        })
        .collect::<Vec<_>>();
    cases.push((native, cells));
    let native = field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::UNSIGNED);
    let cells = (0..N as i64)
        .map(|i| v2(&mut ctx, &native, ScalarValue::Int(Some(-(i << 40)))))
        .collect::<Vec<_>>();
    cases.push((native, cells));
    let native = field(FieldTypeTp::Tiny, 4, 0, none);
    let cells = (0..N as i64)
        .map(|i| v2(&mut ctx, &native, ScalarValue::Int(Some(i % 256 - 128))))
        .collect::<Vec<_>>();
    cases.push((native, cells));
    let native = field(FieldTypeTp::DateTime, 26, 6, none);
    let cells = (0..N)
        .map(|i| {
            let text = format!("2023-02-{:02} 12:{:02}:56.123456", 1 + i % 28, i % 60);
            let time = Time::parse_datetime(&mut ctx, &text, 6, true).unwrap();
            v2(&mut ctx, &native, Some(time))
        })
        .collect::<Vec<_>>();
    cases.push((native, cells));
    let native = field(FieldTypeTp::Duration, 12, 2, none);
    let cells = (0..N as i64)
        .map(|i| {
            let duration = Duration::from_millis(i * 1_000_010 - 5_000_000, 2).unwrap();
            v2(&mut ctx, &native, Some(duration))
        })
        .collect::<Vec<_>>();
    cases.push((native, cells));
    let cells = (0..N as u64).map(|i| number_payload(i % 4)).collect();
    cases.push((named(FieldTypeTp::Enum, none), cells));
    let cells = (0..N as u64).map(|i| number_payload(i % 8)).collect();
    cases.push((named(FieldTypeTp::Set, none), cells));
    let native = field(FieldTypeTp::Bit, 24, 0, FieldTypeFlag::UNSIGNED);
    let cells = (0..N as u64).map(|i| number_payload(i * 1000)).collect();
    cases.push((native, cells));
    for (native, cells) in cases {
        let name = format!("{:?}", native.get_tp());
        // A decoded slot: stage, then decode every row.
        V2_DECODES.with(|n| n.set(0));
        let (handle, mut sink) = sink_of(decoded(&native, &config), memory());
        stage(&mut sink, N, &cells).unwrap();
        for row in 0..N {
            assert!(
                matches!(staged_of(&sink).source(row), Source::Word(_)),
                "{name}"
            );
        }
        sink.publish(N);
        let mut page = handle.take(N).unwrap().unwrap();
        page.activate(0, &all(N), &mut ctx).unwrap();
        assert_eq!(decodes(), N, "{name}");
        let (today, _) = imported(&native, &cells, &config);
        assert_eq!(
            page.column(0).unwrap().as_ref(),
            today.unwrap().as_ref(),
            "{name}"
        );
        // A slot only the encoder reads writes native's datums from them.
        V2_DECODES.with(|n| n.set(0));
        let (handle, mut sink) = sink_of(ScanTarget::stored(&native).unwrap(), memory());
        stage(&mut sink, N, &cells).unwrap();
        sink.publish(N);
        let page = handle.take(N).unwrap().unwrap();
        let stored = page.stored(0).unwrap();
        for (row, cell) in cells.iter().enumerate() {
            let mut datum = Vec::new();
            stored.write_datum(row, &native, &mut datum).unwrap();
            assert_eq!(datum, native_datum(&native, cell), "{name} row {row}");
        }
        assert_eq!(decodes(), N, "{name}");
    }
}

/// A short datum fills the low bytes of its word, and nothing else.
#[test]
fn a_short_datum_is_its_word() {
    let bytes = [0xf1, 0xe2, 0xd3, 0xc4, 0xb5, 0xa6, 0x97];
    for len in 0..=INLINE_MAX {
        let mut word = [0; WORD_SIZE];
        word[..len].copy_from_slice(&bytes[..len]);
        assert_eq!(inline_word(&bytes[..len]), word, "{len}");
    }
}

/// TS-3: a word page charges exactly its tags and words, 9 bytes a row, from
/// its first cell to its last, with no transient: for row v2 words,
/// integer words, NULLs and defaults, and for v1 datums a word holds.
#[test]
fn a_word_page_charges_nine_bytes_per_row() {
    const C: usize = 1024;
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    for cells in [word_cells(&mut ctx, C), small_datums(&mut ctx, C)] {
        let (host, memory) = CountingHost::new(usize::MAX / 2);
        let (_handle, mut sink) = sink_of(decoded(&bigint(), &config), memory);
        sink.begin_page(C);
        for (row, cell) in cells.iter().enumerate() {
            push(&mut sink, cell).unwrap();
            assert_eq!(host.in_use(), 9 * C, "row {row}");
        }
        assert_eq!(host.peak(), 9 * C);
    }
}

/// The outcome of a page staged and decoded under a quota.
#[derive(Debug, PartialEq)]
enum Staging {
    Done,
    /// A phase-B refusal.
    Decode(String),
    /// A phase-A refusal: the push, its error, and what the quota still
    /// held at that moment.
    Stage {
        push: usize,
        error: String,
        held: usize,
    },
}

/// Stage `cells` as one page and decode it under a quota of `capacity`.
/// Every grant comes back.
fn under_quota(
    target: &ScanTarget,
    cells: &[Cell],
    config: &Arc<EvalConfig>,
    capacity: usize,
) -> Staging {
    let quota = Arc::new(MemoryQuota::new(capacity));
    let outcome = {
        let memory = crate::tiforth_memory::host_memory(quota.clone());
        let (_handle, mut sink) = sink_of(target.clone(), memory);
        match stage(&mut sink, cells.len(), cells) {
            Err((push, error)) => Staging::Stage {
                push,
                error,
                held: quota.in_use(),
            },
            Ok(()) => {
                let mut ctx = EvalContext::new(config.clone());
                match converted(&sink, cells.len(), &mut ctx, PART_LIMIT) {
                    Ok(_) => Staging::Done,
                    Err(error) => Staging::Decode(error.to_string()),
                }
            }
        }
    };
    assert_eq!(quota.in_use(), 0, "{capacity}");
    outcome
}

/// The quota a page needs to stage and decode.
fn need(target: &ScanTarget, cells: &[Cell], config: &Arc<EvalConfig>) -> usize {
    let (host, memory) = CountingHost::new(usize::MAX / 2);
    {
        let (_handle, mut sink) = sink_of(target.clone(), memory);
        stage(&mut sink, cells.len(), cells).unwrap();
        let mut ctx = EvalContext::new(config.clone());
        converted(&sink, cells.len(), &mut ctx, PART_LIMIT).unwrap();
    }
    host.peak()
}

/// TS-4: a staging refusal happens where the page reserves, all or nothing:
/// at a word page's first cell, at its first arena datum, at a variable
/// page's first cell when its cells are at most native's 11-byte estimate,
/// and otherwise exactly where a `Vec` of that estimate would grow. Every
/// refusal fails with the allocator's error, and every grant comes back.
#[test]
fn staging_refusals_land_where_the_page_reserves() {
    const C: usize = 64;
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let check = |outcome: &Staging, capacity: usize| match outcome {
        Staging::Stage { error, .. } | Staging::Decode(error) => {
            assert!(error.contains("Denied"), "{capacity}: {error}")
        }
        Staging::Done => {}
    };

    // A word page of every source a word holds.
    let target = decoded(&bigint(), &config);
    let mut cells = word_cells(&mut ctx, C);
    for row in (5..C).step_by(9) {
        cells[row] = value(&mut ctx, Datum::I64(row as i64 - 30));
    }
    let full = need(&target, &cells, &config);
    for capacity in 0..=full {
        let outcome = under_quota(&target, &cells, &config, capacity);
        check(&outcome, capacity);
        match outcome {
            Staging::Stage { push, held, .. } => {
                assert!(capacity < 9 * C, "{capacity}");
                assert_eq!((push, held), (0, 0), "{capacity}");
            }
            _ => assert!(capacity >= 9 * C, "{capacity}"),
        }
    }
    assert_eq!(under_quota(&target, &cells, &config, full), Staging::Done);

    // The same page with a 9-byte key datum at row 5: its arena is
    // reserved there.
    cells[5] = key(&mut ctx, Datum::I64(-3));
    let full = need(&target, &cells, &config);
    for capacity in 0..=full {
        let outcome = under_quota(&target, &cells, &config, capacity);
        check(&outcome, capacity);
        match outcome {
            Staging::Stage { push, held, .. } if capacity < 9 * C => {
                assert_eq!((push, held), (0, 0), "{capacity}")
            }
            Staging::Stage { push, held, .. } => {
                assert!(capacity < 20 * C, "{capacity}");
                assert_eq!((push, held), (5, 9 * C), "{capacity}");
            }
            _ => assert!(capacity >= 20 * C, "{capacity}"),
        }
    }

    // A variable page whose cells are at most 11 bytes: refused at its
    // first cell only.
    let varchar = field(FieldTypeTp::VarChar, 20, 0, FieldTypeFlag::empty());
    let target = decoded(&varchar, &config);
    let cells: Vec<Cell> = (0..C)
        .map(|i| match i % 5 {
            0 => Cell::Null,
            1 => value(&mut ctx, Datum::Bytes(format!("d{i}").into_bytes())),
            _ => v2(&mut ctx, &varchar, Some(format!("row {i}").into_bytes())),
        })
        .collect();
    assert!(cells.iter().all(|cell| match cell {
        Cell::V2(data) | Cell::Datum(data) => data.len() <= 11,
        _ => true,
    }));
    let full = need(&target, &cells, &config);
    for capacity in 0..=full {
        let outcome = under_quota(&target, &cells, &config, capacity);
        check(&outcome, capacity);
        match outcome {
            Staging::Stage { push, held, .. } => {
                assert!(capacity < 20 * C, "{capacity}");
                assert_eq!((push, held), (0, 0), "{capacity}");
            }
            _ => assert!(capacity >= 20 * C, "{capacity}"),
        }
    }

    // Cells beyond the estimate: the bytes grow, and a refusal lands
    // exactly where `Vec::with_capacity(11 * C)` fed the same bytes grows.
    let cells: Vec<Cell> = (0..C)
        .map(|i| Cell::V2(vec![b'a' + (i % 26) as u8; 40]))
        .collect();
    let growths: Vec<usize> = vec_growths(&cells, 11 * C)
        .into_iter()
        .map(|(row, _)| row)
        .collect();
    assert!(!growths.is_empty());
    match under_quota(&target, &cells, &config, 20 * C) {
        Staging::Stage { push, error, held } => {
            assert!(error.contains("Denied"), "{error}");
            assert_eq!((push, held), (growths[0], 20 * C));
        }
        outcome => panic!("{outcome:?}"),
    }
    let full = need(&target, &cells, &config);
    for capacity in 20 * C..=full {
        let outcome = under_quota(&target, &cells, &config, capacity);
        check(&outcome, capacity);
        if let Staging::Stage { push, .. } = outcome {
            assert!(growths.contains(&push), "{capacity}: {push}");
        }
    }
}

/// TS-5: the `in` receipt still counts the bytes storage held for each live
/// cell of a word column: a row v2 payload's width, 8 for an integer word,
/// a datum's length, and nothing for NULL and the default.
#[test]
fn receipts_count_the_stored_bytes_of_word_cells() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let datetime = field(FieldTypeTp::DateTime, 26, 6, FieldTypeFlag::empty());
    let duration = field(FieldTypeTp::Duration, 12, 2, FieldTypeFlag::empty());
    let time = Time::parse_datetime(&mut ctx, "2023-02-28 12:34:56.123456", 6, true).unwrap();
    let nanos = Duration::parse(&mut ctx, "12:34:56.78", 2).unwrap();
    let mut words: Vec<Cell> = [1, 2, 4, 8]
        .into_iter()
        .map(|width| Cell::V2(0x0102_0304_0506_0708_u64.to_le_bytes()[..width].to_vec()))
        .collect();
    words.extend([
        Cell::Int(7),
        Cell::Null,
        Cell::Default(datum::encode_value(&mut ctx, &[Datum::I64(-7)]).unwrap()),
        value(&mut ctx, Datum::I64(300)),
        key(&mut ctx, Datum::I64(-300)),
    ]);
    let cases = [
        (bigint(), words),
        (
            datetime.clone(),
            vec![
                v2(&mut ctx, &datetime, Some(time)),
                value(&mut ctx, Datum::Time(time)),
                key(&mut ctx, Datum::Time(time)),
                Cell::Null,
            ],
        ),
        (
            duration.clone(),
            vec![
                v2(&mut ctx, &duration, Some(nanos)),
                value(&mut ctx, Datum::Dur(nanos)),
                key(&mut ctx, Datum::Dur(nanos)),
                Cell::Null,
            ],
        ),
    ];
    for (native, cells) in cases {
        let rows = cells.len();
        let handle = DirectColumns::default();
        handle.enable(Claims {
            targets: vec![Some(decoded(&native, &config))],
            root: false,
        });
        let capture = RouteCapture::new("scan".into(), "word receipt".into());
        let mut sink = handle.sink(memory(), Some(capture.clone()));
        stage(&mut sink, rows, &cells).unwrap();
        sink.publish(rows);
        let mut page = handle.take(rows).unwrap().unwrap();
        page.activate(0, &all(rows), &mut ctx).unwrap();
        drop(page);
        let stored: usize = cells
            .iter()
            .map(|cell| match cell {
                Cell::V2(data) | Cell::Datum(data) | Cell::V1(data) => data.len(),
                Cell::Int(_) => 8,
                Cell::Null | Cell::Default(_) => 0,
            })
            .sum();
        let receipts = capture.take_boundary();
        assert_eq!(receipts.len(), 1, "{:?}", native.get_tp());
        assert_eq!(receipts[0].bytes, stored as u64, "{:?}", native.get_tp());
    }
}

/// A page of a date or time column mixes every source: row v2 words, v1
/// and key datums (in the arena), the default, a conflicting default and
/// NULL. The decode equals today's import.
#[test]
fn word_pages_mix_every_source() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let none = FieldTypeFlag::empty();
    let date = |ctx: &mut EvalContext, text| Datum::Time(Time::parse_date(ctx, text).unwrap());
    let datetime = |ctx: &mut EvalContext, text, fsp| {
        Datum::Time(Time::parse_datetime(ctx, text, fsp, true).unwrap())
    };
    let timestamp = |ctx: &mut EvalContext, text, fsp| {
        Datum::Time(Time::parse_timestamp(ctx, text, fsp, true).unwrap())
    };
    let cases = [
        (
            field(FieldTypeTp::Date, 10, 0, none),
            date(&mut ctx, "2023-02-28"),
            date(&mut ctx, "1999-12-31"),
        ),
        (
            field(FieldTypeTp::DateTime, 26, 6, none),
            datetime(&mut ctx, "2023-02-28 12:34:56.123456", 6),
            datetime(&mut ctx, "1999-12-31 23:59:59.999999", 6),
        ),
        (
            field(FieldTypeTp::Timestamp, 23, 3, none),
            timestamp(&mut ctx, "2023-03-12 02:30:00.125", 3),
            timestamp(&mut ctx, "1970-01-02 00:00:00.000", 3),
        ),
        (
            field(FieldTypeTp::Duration, 12, 2, none),
            Datum::Dur(Duration::parse(&mut ctx, "-12:34:56.78", 2).unwrap()),
            Datum::Dur(Duration::parse(&mut ctx, "838:59:58.99", 2).unwrap()),
        ),
    ];
    for (native, a, b) in cases {
        let scalar = |datum: &Datum| match datum {
            Datum::Time(time) => ScalarValue::DateTime(Some(*time)),
            Datum::Dur(duration) => ScalarValue::Duration(Some(*duration)),
            _ => unreachable!(),
        };
        let default_a = datum::encode_value(&mut ctx, std::slice::from_ref(&a)).unwrap();
        let default_b = datum::encode_value(&mut ctx, std::slice::from_ref(&b)).unwrap();
        let cells = vec![
            Cell::Null,
            v2(&mut ctx, &native, scalar(&a)),
            value(&mut ctx, a.clone()),
            key(&mut ctx, a.clone()),
            Cell::Default(default_a.clone()),
            // A different default while the page holds the first.
            Cell::Default(default_b),
            v2(&mut ctx, &native, scalar(&b)),
            Cell::Default(default_a),
            value(&mut ctx, b.clone()),
            Cell::Default(datum::DATUM_DATA_NULL.to_vec()),
        ];
        same(&format!("{:?}", native.get_tp()), &native, cells, &config);
    }
}

/// An index key datum of a word slot awaiting its restored value: the
/// datum, in the arena or in its word, is replaced by the restored payload's
/// word, and the arena is reused from the replaced datum's start.
#[test]
fn restore_replaces_a_datum_of_a_word_slot() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = bigint();
    let (handle, mut sink) = sink_of(decoded(&native, &config), memory());
    let Cell::Datum(long) = key(&mut ctx, Datum::I64(-9)) else {
        unreachable!()
    };
    let Cell::Datum(short) = value(&mut ctx, Datum::I64(11)) else {
        unreachable!()
    };
    assert_eq!((long.len(), short.len() <= INLINE_MAX), (9, true));
    sink.begin_page(4);
    sink.push_datum(0, &long).unwrap();
    assert_eq!(sink.last_datum(0), Some(&long[..]));
    // An invalid restored payload fails as native's write and keeps the
    // cell.
    let native_error = Vec::<u8>::new()
        .write_v2_as_datum(&[1, 2, 3], &native)
        .map_err(|e| Error::from(e).to_string())
        .unwrap_err();
    let error = sink.restore_last(0, &[1, 2, 3]).unwrap_err().to_string();
    assert_eq!(error, native_error);
    assert_eq!(sink.last_datum(0), Some(&long[..]));
    sink.restore_last(0, &[5]).unwrap();
    assert_eq!(sink.last_datum(0), None);
    assert!(staged_of(&sink).bytes.is_empty());
    sink.push_datum(0, &short).unwrap();
    assert_eq!(sink.last_datum(0), Some(&short[..]));
    sink.restore_last(0, &(-2_i16).to_le_bytes()).unwrap();
    sink.push_datum(0, &long).unwrap();
    sink.push_null(0).unwrap();
    assert_eq!(staged_of(&sink).bytes.len(), 9);
    sink.publish(4);
    let mut page = handle.take(4).unwrap().unwrap();
    page.activate(0, &all(4), &mut ctx).unwrap();
    let ints = page.column(0).unwrap();
    let ints = ints.as_any().downcast_ref::<Int64Array>().unwrap();
    assert_eq!(
        ints.iter().collect::<Vec<_>>(),
        [Some(5), Some(-2), Some(-9), None]
    );
}

/// Datums of 6 and 7 bytes are held in their word, of 8 and 9 bytes in the
/// arena. On both sides of that boundary the values, the errors and the
/// encoder's datums are today's.
#[test]
fn datums_across_the_word_boundary() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    for unsigned in [false, true] {
        let flags = if unsigned {
            FieldTypeFlag::UNSIGNED
        } else {
            FieldTypeFlag::empty()
        };
        let native = field(FieldTypeTp::LongLong, 20, 0, flags);
        let typed = |v: i64| {
            if unsigned {
                Datum::U64(v as u64)
            } else {
                Datum::I64(-v)
            }
        };
        // The first power of two whose v1 datum has each length.
        let datums: Vec<Vec<u8>> = (6..=9)
            .map(|len| {
                (0..63)
                    .map(|shift| datum::encode_value(&mut ctx, &[typed(1 << shift)]).unwrap())
                    .find(|datum| datum.len() == len)
                    .unwrap()
            })
            .collect();
        let mut cells: Vec<Cell> = datums.iter().cloned().map(Cell::Datum).collect();
        cells.extend([
            Cell::Default(datums[0].clone()),
            // Different defaults while the page holds the first: datums.
            Cell::Default(datums[3].clone()),
            Cell::Default(datums[1].clone()),
            key(&mut ctx, typed(1 << 62)),
        ]);
        let name = format!("unsigned {unsigned}");
        let (_handle, mut sink) = sink_of(decoded(&native, &config), memory());
        stage(&mut sink, cells.len(), &cells).unwrap();
        let staged = staged_of(&sink);
        let kinds: Vec<u8> = (0..cells.len())
            .map(|row| staged.cells.tags()[row] & KIND)
            .collect();
        assert_eq!(
            kinds,
            [INLINE, INLINE, DATUM, DATUM, DEFAULT, DATUM, INLINE, DATUM],
            "{name}"
        );
        assert_eq!(staged.bytes.len(), 8 + 9 + 9 + 9, "{name}");
        same(&name, &native, cells.clone(), &config);

        let (handle, mut sink) = sink_of(ScanTarget::stored(&native).unwrap(), memory());
        stage(&mut sink, cells.len(), &cells).unwrap();
        sink.publish(cells.len());
        let page = handle.take(cells.len()).unwrap().unwrap();
        let stored = page.stored(0).unwrap();
        for (row, cell) in cells.iter().enumerate() {
            let mut datum = Vec::new();
            stored.write_datum(row, &native, &mut datum).unwrap();
            assert_eq!(datum, native_datum(&native, cell), "{name} row {row}");
        }

        // A corrupt datum of each length after a good one: a bytes datum,
        // and an unterminated varint.
        for len in 6..=9 {
            for corrupt in [
                datum::encode_value(&mut ctx, &[Datum::Bytes(vec![b'x'; len - 2])]).unwrap(),
                [vec![datum::VAR_INT_FLAG], vec![0x80; len - 1]].concat(),
            ] {
                assert_eq!(corrupt.len(), len);
                let cells = vec![Cell::Datum(datums[0].clone()), Cell::Datum(corrupt)];
                let (today, _) = imported(&native, &cells, &config);
                assert!(today.is_err(), "{name} {len}");
                same(&format!("{name} corrupt {len}"), &native, cells, &config);
            }
        }
    }
}

/// A page reserves exactly its capacity: a slot whose backing from an
/// earlier page is smaller admits buffers of the new capacity, not a
/// doubling of the old (64 then 68 rows admit 68 rows' buffers, not 128). A
/// smaller page admits nothing and keeps the larger backing.
#[test]
fn a_larger_page_reserves_exactly_its_capacity() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let varchar = field(FieldTypeTp::VarChar, 64, 0, FieldTypeFlag::empty());
    let long = key(&mut ctx, Datum::I64(-3));
    // Tags with words and the arena of a word page; tags with ends and the
    // bytes of a variable page: 9 and 11 bytes a row each.
    let admitted = |pages: &[usize]| -> Vec<usize> {
        pages
            .iter()
            .flat_map(|&rows| [9 * rows, 11 * rows])
            .collect()
    };
    for (native, word) in [(bigint(), true), (varchar, false)] {
        let (host, memory) = CountingHost::new(usize::MAX / 2);
        let (handle, mut sink) = sink_of(decoded(&native, &config), memory);
        for (rows, pages, capacity) in [
            (64, vec![64], 64),
            (68, vec![64, 68], 68),
            (32, vec![64, 68], 68),
            (68, vec![64, 68], 68),
        ] {
            let cells: Vec<Cell> = if word {
                let mut cells = word_cells(&mut ctx, rows);
                cells[1] = long.clone();
                cells
            } else {
                (0..rows)
                    .map(|i| Cell::V2(vec![b'a' + (i % 26) as u8; 5]))
                    .collect()
            };
            stage(&mut sink, rows, &cells).unwrap();
            assert_eq!(host.staging(), admitted(&pages), "{word} {rows}");
            assert_eq!(staged_of(&sink).cells.capacity, capacity, "{word} {rows}");
            recycle(&handle, &mut sink, rows);
        }
    }
}

/// A datum of 0xffff bytes or more is referenced through an 8-byte length
/// before it in the arena. Only a corrupt cell is that long in a word
/// column: it reads back whole, fails with native's error, and the encoder
/// writes it verbatim.
#[test]
fn a_datum_past_the_short_reference() {
    let config = config();
    let mut ctx = EvalContext::new(config.clone());
    let native = bigint();
    let small = value(&mut ctx, Datum::I64(5));
    for len in [0xffff, 70_000] {
        // COMPACT_BYTES, a 3-byte varint length, and the bytes.
        let long = datum::encode_value(&mut ctx, &[Datum::Bytes(vec![b'x'; len - 4])]).unwrap();
        assert_eq!(long.len(), len);
        let cells = vec![small.clone(), Cell::Datum(long.clone()), small.clone()];
        let name = format!("datum of {len} bytes");

        let (_handle, mut sink) = sink_of(decoded(&native, &config), memory());
        stage(&mut sink, cells.len(), &cells).unwrap();
        let staged = staged_of(&sink);
        let kinds: Vec<u8> = (0..cells.len())
            .map(|row| staged.cells.tags()[row] & KIND)
            .collect();
        assert_eq!(kinds, [INLINE, DATUM, INLINE], "{name}");
        assert_eq!(
            u64::from_le_bytes(staged.cells.word(1)) & LONG,
            LONG,
            "{name}"
        );
        assert_eq!(staged.bytes.len(), 8 + len, "{name}");
        assert!(matches!(staged.source(1), Source::Datum(d) if d == long.as_slice()));
        assert_eq!(staged.stored_len(1), len, "{name}");

        assert!(imported(&native, &cells, &config).0.is_err(), "{name}");
        same(&name, &native, cells.clone(), &config);

        let (handle, mut sink) = sink_of(ScanTarget::stored(&native).unwrap(), memory());
        stage(&mut sink, cells.len(), &cells).unwrap();
        sink.publish(cells.len());
        let page = handle.take(cells.len()).unwrap().unwrap();
        let stored = page.stored(0).unwrap();
        for (row, cell) in cells.iter().enumerate() {
            let mut datum = Vec::new();
            stored.write_datum(row, &native, &mut datum).unwrap();
            assert_eq!(datum, native_datum(&native, cell), "{name} row {row}");
        }
    }
}
