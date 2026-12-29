// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The scan hands every routed type to TiForth as Arrow (`tiforth_scan`).
//! Each case runs one request over the same table (or index) of every
//! routed type, natively and through TiForth, and compares the responses
//! byte for byte and page for page: rows, encodings, resume ranges, warnings
//! and errors.
use std::{str::FromStr, time::Duration};

use ::tiforth_memory::SiteId;
use api_version::ApiV1;
use futures::executor::block_on;
#[allow(unused_imports)]
use serde_json::Value;
use tidb_query_common::{
    error::ErrorInner,
    storage::{IntervalRange, StubAccessor, test_fixture::FixtureStorage},
};
use tidb_query_datatype::{
    FieldTypeFlag, FieldTypeTp,
    codec::{
        Datum,
        data_type::{Real, ScalarValue},
        datum,
        datum_codec::DatumFlagAndPayloadEncoder,
        mysql::{Decimal, Duration as MysqlDuration, Json, Time, VectorFloat32},
        row::v2::encoder_for_test::{Column, RowEncoder},
        table,
    },
};
use tipb::{ColumnInfo, Executor, Expr, ExprType, IndexScan, ScalarFuncSig};

use super::*;
use crate::tiforth_count_test::observe_first_page;

mod decimal;
mod fragment;
mod numbered;

#[path = "integer_fixture.rs"]
#[allow(dead_code)]
mod integer_fixture;
use integer_fixture::{call, column, literal, project, selection};

const TABLE: i64 = 91;
const INDEX: i64 = 7;
const ROWS: i64 = 300;
const DIRECT: SiteId = SiteId::host(0x4b0b);
const FIXED: SiteId = SiteId::host(0x4b14);
const PAYLOAD: SiteId = SiteId::host(0x4b18);
const STAGING: SiteId = SiteId::host(0x4b19);
const DATUM_VALUES: SiteId = SiteId::host(0x4b02);
const VARIABLE_INPUT: SiteId = SiteId::host(0x4b11);
const DECIMAL_INPUT: SiteId = SiteId::host(0x4b12);

fn field(tp: FieldTypeTp, flen: i32, decimal: i32, flags: FieldTypeFlag) -> FieldType {
    let mut field = FieldType::default();
    field.set_tp(tp as i32);
    field.set_flen(flen);
    field.set_decimal(decimal);
    field.set_flag(flags.bits());
    field.set_collate(63);
    field
}

const HANDLE: usize = 0;
const VECTOR: usize = 17;
const DEFAULTED: usize = 18;

/// Every type that has a chunk form: the BIGINT handle, the integer widths,
/// FLOAT, DOUBLE, two DECIMALs, the civil types, TIME, a string, a blob, JSON,
/// a vector, an INT whose value is missing from some rows (its default fills
/// in), YEAR, ENUM and BIT. `numbered.rs` has the SET.
fn fields() -> Vec<FieldType> {
    let none = FieldTypeFlag::empty();
    let mut e = field(FieldTypeTp::Enum, 1, 0, none);
    e.set_elems(["b", "", "a"].map(str::to_owned).to_vec().into());
    let unsigned = FieldTypeFlag::UNSIGNED;
    // MySQL PRI_KEY_FLAG (2) with NOT NULL.
    let pk = FieldTypeFlag::from_bits_truncate(2) | FieldTypeFlag::NOT_NULL;
    vec![
        field(FieldTypeTp::LongLong, 20, 0, pk),
        field(FieldTypeTp::Tiny, 4, 0, none),
        field(FieldTypeTp::Short, 5, 0, unsigned),
        field(FieldTypeTp::Int24, 9, 0, none),
        field(FieldTypeTp::Long, 10, 0, unsigned),
        field(FieldTypeTp::LongLong, 20, 0, none),
        field(FieldTypeTp::Float, 12, -1, none),
        field(FieldTypeTp::Double, 22, -1, none),
        field(FieldTypeTp::NewDecimal, 10, 2, none),
        field(FieldTypeTp::NewDecimal, 40, 10, none),
        field(FieldTypeTp::Date, 10, 0, none),
        field(FieldTypeTp::DateTime, 26, 6, none),
        field(FieldTypeTp::Timestamp, 23, 3, none),
        field(FieldTypeTp::Duration, 13, 2, none),
        field(FieldTypeTp::VarChar, 20, 0, none),
        field(FieldTypeTp::Blob, 65535, 0, none),
        field(FieldTypeTp::Json, -1, -1, FieldTypeFlag::BINARY),
        field(FieldTypeTp::TiDbVectorFloat32, -1, 0, none),
        field(FieldTypeTp::Long, 11, 0, none),
        field(FieldTypeTp::Year, 4, 0, none),
        e,
        field(FieldTypeTp::Bit, 20, 0, unsigned),
    ]
}

const DEFAULT: i64 = -7;

fn handle(i: i64) -> i64 {
    i * 1000 - 150_000
}

/// Row `i`'s value of `slot`; a NULL now and then.
fn value(i: i64, slot: usize) -> Datum {
    if slot != HANDLE && i % (7 + slot as i64) == 0 {
        return Datum::Null;
    }
    let mut ctx = EvalContext::default();
    let decimal = |text: String| Datum::Dec(Decimal::from_str(&text).unwrap());
    match slot {
        HANDLE => Datum::I64(handle(i)),
        1 => Datum::I64((i * 7) % 256 - 128),
        2 => Datum::U64(((i * 257) % 65_536) as u64),
        3 => Datum::I64((i * 70_001) % (1 << 24) - (1 << 23)),
        4 => Datum::U64(((i * 16_777_259) % (1 << 32)) as u64),
        5 => Datum::I64(match i % 3 {
            0 => i - 150,
            1 => (i - 150) * 3_000_000_007,
            _ => -(i << 40),
        }),
        6 => Datum::F64(f64::from(i as f32 * 1.25 - 100.0)),
        7 => Datum::F64(i as f64 * -3.5e10 + 0.125),
        8 => decimal(format!("{}.{:02}", i - 150, i % 100)),
        9 => decimal(format!("{}.{:010}", i * 1_000_000_007, i)),
        10 => Datum::Time(
            Time::parse_date(
                &mut ctx,
                &format!("20{:02}-{:02}-{:02}", i % 100, 1 + i % 12, 1 + i % 28),
            )
            .unwrap(),
        ),
        11 => Datum::Time(
            Time::parse_datetime(
                &mut ctx,
                &format!(
                    "2023-{:02}-{:02} {:02}:{:02}:{:02}.{:06}",
                    1 + i % 12,
                    1 + i % 28,
                    i % 24,
                    i % 60,
                    (i * 7) % 60,
                    (i * 1234) % 1_000_000
                ),
                6,
                true,
            )
            .unwrap(),
        ),
        12 => Datum::Time(
            Time::parse_timestamp(
                &mut ctx,
                &format!(
                    "2021-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
                    1 + i % 12,
                    1 + i % 28,
                    i % 24,
                    (i * 3) % 60,
                    i % 60,
                    i % 1000
                ),
                3,
                true,
            )
            .unwrap(),
        ),
        13 => Datum::Dur(MysqlDuration::from_millis((i - 150) * 3_600_123, 2).unwrap()),
        14 if i % 11 == 0 => Datum::Bytes(vec![0xff, i as u8]),
        14 => Datum::Bytes(format!("s{i}").into_bytes()),
        15 => Datum::Bytes(vec![i as u8; (i % 50) as usize]),
        16 => Datum::Json(match i % 4 {
            // The JSON null literal, not SQL NULL.
            0 => Json::none().unwrap(),
            1 => Json::from_i64(i).unwrap(),
            2 => Json::from_str(&format!(r#"{{"k": [{i}, "v", 1.5]}}"#)).unwrap(),
            _ => Json::from_string(format!("j{i}")).unwrap(),
        }),
        // The row v2 test encoder has no vector: v1 rows only.
        VECTOR if i % 3 == 0 => {
            Datum::VectorFloat32(VectorFloat32::from_f32(vec![i as f32, -0.5]).unwrap())
        }
        VECTOR => Datum::Null,
        19 => Datum::I64(if i % 4 == 0 { 0 } else { 1901 + i % 255 }),
        20 => Datum::U64((i % 4) as u64),
        21 => Datum::U64(((i * 7001) % (1 << 20)) as u64),
        _ => Datum::I64(if i % 2 == 0 { i } else { -i * 100_000 }),
    }
}

fn scalar(value: Datum) -> ScalarValue {
    match value {
        Datum::I64(v) => ScalarValue::Int(Some(v)),
        Datum::U64(v) => ScalarValue::Int(Some(v as i64)),
        Datum::F64(v) => ScalarValue::Real(Real::new(v).ok()),
        Datum::Dec(v) => ScalarValue::Decimal(Some(v)),
        Datum::Time(v) => ScalarValue::DateTime(Some(v)),
        Datum::Dur(v) => ScalarValue::Duration(Some(v)),
        Datum::Bytes(v) => ScalarValue::Bytes(Some(v)),
        Datum::Json(v) => ScalarValue::Json(Some(v)),
        _ => ScalarValue::Int(None),
    }
}

fn column_info(i: usize, field: &FieldType) -> ColumnInfo {
    let mut c = ColumnInfo::default();
    c.set_column_id(i as i64 + 1);
    c.set_tp(field.get_tp());
    c.set_flag(field.get_flag() as i32);
    c.set_column_len(field.get_flen());
    c.set_decimal(field.get_decimal());
    c.set_collation(field.get_collate());
    c.set_elems(field.get_elems().to_vec().into());
    c
}

fn scan(fields: &[FieldType]) -> Executor {
    let mut descriptor = tipb::TableScan::default();
    descriptor.set_table_id(TABLE);
    for (i, f) in fields.iter().enumerate() {
        let mut c = column_info(i, f);
        if i == HANDLE {
            c.set_pk_handle(true);
        }
        if i == DEFAULTED {
            let mut default = vec![];
            default.write_datum_i64(DEFAULT).unwrap();
            c.set_default_val(default);
        }
        descriptor.mut_columns().push(c);
    }
    let mut executor = Executor::default();
    executor.set_tp(ExecType::TypeTableScan);
    executor.set_tbl_scan(descriptor);
    executor
}

/// Every third row in the v1 format, the others in v2; the defaulted
/// column is missing from every fifth row.
fn table_entries(fields: &[FieldType]) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut ctx = EvalContext::default();
    (0..ROWS)
        .map(|i| {
            let present: Vec<usize> = (1..fields.len())
                .filter(|&slot| slot != DEFAULTED || i % 5 != 0)
                .collect();
            let row = if i % 3 == 0 {
                let ids: Vec<i64> = present.iter().map(|&slot| slot as i64 + 1).collect();
                let values = present.iter().map(|&slot| value(i, slot)).collect();
                table::encode_row(&mut ctx, values, &ids).unwrap()
            } else {
                let columns = present
                    .iter()
                    .map(|&slot| {
                        let value = scalar(value(i, slot));
                        Column::new_with_ft(slot as i64 + 1, fields[slot].clone(), value)
                    })
                    .collect();
                let mut row = vec![];
                row.write_row(&mut ctx, columns).unwrap();
                row
            };
            (table::encode_row_key(TABLE, handle(i)), row)
        })
        .collect()
}

fn table_range() -> KeyRange {
    let mut range = KeyRange::default();
    range.set_start(table::encode_row_key(TABLE, i64::MIN));
    let mut end = table::encode_row_key(TABLE, i64::MAX);
    end.push(0);
    range.set_end(end);
    range
}

/// The request runs in +08:00, so TIMESTAMP values leave storage's UTC.
fn dag(executors: Vec<Executor>, output: Vec<u32>, encode: EncodeType) -> DagRequest {
    let mut request = DagRequest::default();
    request.set_executors(executors.into());
    request.set_output_offsets(output);
    request.set_encode_type(encode);
    request.set_time_zone_offset(8 * 3600);
    request.set_collect_execution_summaries(true);
    request
}

/// `NOT(sig(slot))`: keep the rows where the column is not NULL.
fn not_null(sig: ScalarFuncSig, slot: usize, fields: &[FieldType]) -> Expr {
    let unary = |sig, child| {
        let mut expr = Expr::default();
        expr.set_tp(ExprType::ScalarFunc);
        expr.set_sig(sig);
        expr.set_field_type(field(FieldTypeTp::LongLong, 1, 0, FieldTypeFlag::BINARY));
        expr.mut_children().push(child);
        expr
    };
    unary(ScalarFuncSig::UnaryNotInt, unary(sig, column(slot, fields)))
}

#[derive(Debug, PartialEq)]
struct Page {
    resume: Option<IntervalRange>,
    chunks: Vec<Vec<u8>>,
    warnings: Vec<(i32, String)>,
    scanned: Vec<i64>,
    summaries: Vec<(u64, u64)>,
    error: Option<String>,
}

/// Every page of `request` over `entries`, resuming after each page's
/// scanned range until the scan is drained or nothing of the range is left
/// (Go `handleCopPagingResult`).
fn pages(
    request: &DagRequest,
    entries: &[(Vec<u8>, Vec<u8>)],
    range: KeyRange,
    paging: Option<u64>,
    quota: Option<Arc<MemoryQuota>>,
    capture: Option<RouteCapture>,
) -> Vec<Page> {
    run_pages(
        request,
        entries,
        range,
        Budget {
            rows: paging,
            ..Budget::default()
        },
        TiforthOptions {
            quota: quota.map(Into::into),
            capture,
        },
    )
}

#[derive(Clone, Copy, Debug, Default)]
struct Budget {
    rows: Option<u64>,
    keys: Option<u64>,
    bytes: Option<u64>,
}

fn run_pages(
    request: &DagRequest,
    entries: &[(Vec<u8>, Vec<u8>)],
    range: KeyRange,
    budget: Budget,
    options: TiforthOptions,
) -> Vec<Page> {
    let scan = &request.get_executors()[0];
    let desc = match scan.get_tp() {
        ExecType::TypeIndexScan => scan.get_idx_scan().get_desc(),
        _ => scan.get_tbl_scan().get_desc(),
    };
    let store = FixtureStorage::from(entries.to_vec());
    let mut range = range;
    let mut pages = Vec::new();
    let failed = |error: tidb_query_common::error::Error| {
        let error = match *error.0 {
            ErrorInner::Evaluate(e) => format!("{}: {}", e.code(), e),
            other => format!("{other}"),
        };
        Page {
            resume: None,
            chunks: vec![],
            warnings: vec![],
            scanned: vec![],
            summaries: vec![],
            error: Some(error),
        }
    };
    loop {
        let runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
            request.clone(),
            vec![range.clone()],
            store.clone(),
            StubAccessor::none(),
            Deadline::from_now(Duration::from_secs(300)),
            1024,
            false,
            budget.rows,
            budget.keys,
            budget.bytes,
            Arc::new(QuotaLimiter::default()),
            TiforthOptions {
                quota: options.quota.clone(),
                capture: options.capture.clone(),
            },
        );
        let outcome = runner.and_then(|mut runner| block_on(runner.handle_request()));
        if let Some(quota) = &options.quota {
            assert_eq!(quota.pool().in_use(), 0);
        }
        let (response, resume) = match outcome {
            Ok(outcome) => outcome,
            Err(error) => {
                pages.push(failed(error));
                return pages;
            }
        };
        pages.push(Page {
            resume: resume.clone(),
            chunks: response
                .get_chunks()
                .iter()
                .map(|chunk| chunk.get_rows_data().to_vec())
                .collect(),
            warnings: response
                .get_warnings()
                .iter()
                .map(|w| (w.get_code(), w.get_msg().to_owned()))
                .collect(),
            scanned: response.get_output_counts().to_vec(),
            summaries: response
                .get_execution_summaries()
                .iter()
                .map(|s| (s.get_num_iterations(), s.get_num_produced_rows()))
                .collect(),
            error: response
                .has_error()
                .then(|| format!("{:?}", response.get_error())),
        });
        let Some(scanned) = resume else {
            return pages;
        };
        assert!(budget.rows.or(budget.keys).or(budget.bytes).is_some());
        assert!(pages.len() <= entries.len());
        if desc {
            assert!(scanned.lower_inclusive.as_slice() < range.get_end());
            range.set_end(scanned.lower_inclusive);
        } else {
            assert!(scanned.upper_exclusive.as_slice() > range.get_start());
            range.set_start(scanned.upper_exclusive);
        }
        if range.get_start() >= range.get_end() {
            return pages;
        }
    }
}

struct Outcome {
    pages: Vec<Page>,
    receipts: Vec<BoundaryReceipt>,
    grants: crate::tiforth_count_test::Observation,
}

/// The same request natively and through TiForth: identical pages.
fn both(
    request: &DagRequest,
    entries: &[(Vec<u8>, Vec<u8>)],
    range: KeyRange,
    paging: Option<u64>,
) -> Outcome {
    let native = pages(request, entries, range.clone(), paging, None, None);
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let grants = observe_first_page(&quota);
    let capture = RouteCapture::new("scan".into(), "every type".into());
    let tiforth = pages(
        request,
        entries,
        range,
        paging,
        Some(quota),
        Some(capture.clone()),
    );
    assert_eq!(tiforth, native);
    Outcome {
        pages: tiforth,
        receipts: capture.take_boundary(),
        grants,
    }
}

/// Each input page is counted once. A pure alias hands its storage
/// through to the encoder without any conversion on the way in.
fn assert_receipts(outcome: &Outcome, scanned: u64, decoded: bool) {
    let inbound: Vec<_> = outcome
        .receipts
        .iter()
        .filter(|r| r.direction == "in")
        .collect();
    assert!(!inbound.is_empty(), "{:?}", outcome.receipts);
    for r in &inbound {
        assert!(r.rows > 0);
        if decoded {
            assert!(r.ns > 0 && r.bytes > 0, "{r:?}");
        } else {
            assert_eq!((r.ns, r.bytes), (0, 0));
        }
    }
    assert_eq!(
        inbound.iter().map(|r| r.rows).sum::<u64>(),
        scanned,
        "{:?}",
        outcome.receipts
    );
    let outbound: Vec<_> = outcome
        .receipts
        .iter()
        .filter(|r| r.direction == "out")
        .collect();
    assert!(!outbound.is_empty(), "{:?}", outcome.receipts);
    assert!(outbound.iter().all(|r| r.ns > 0 && r.bytes > 0));
}

/// The scan decoded the columns; nothing took today's import of a TiKV
/// column.
fn assert_scan_decoded(outcome: &Outcome) {
    let grants = &outcome.grants;
    assert!(grants.grants(STAGING) > 0);
    assert!(grants.grants(DIRECT) + grants.grants(FIXED) + grants.grants(PAYLOAD) > 0);
    assert_eq!(grants.grants(DATUM_VALUES), 0);
    assert_eq!(grants.grants(VARIABLE_INPUT), 0);
    assert_eq!(grants.grants(DECIMAL_INPUT), 0);
}

fn rows(pages: &[Page]) -> usize {
    pages
        .iter()
        .flat_map(|page| &page.chunks)
        .map(|chunk| chunk.len())
        .sum()
}

/// The IS NULL signature of each column a Selection can read.
const READS: [(ScalarFuncSig, usize); 17] = [
    (ScalarFuncSig::IntIsNull, 1),
    (ScalarFuncSig::IntIsNull, 2),
    (ScalarFuncSig::IntIsNull, 3),
    (ScalarFuncSig::IntIsNull, 4),
    (ScalarFuncSig::IntIsNull, 5),
    (ScalarFuncSig::RealIsNull, 6),
    (ScalarFuncSig::RealIsNull, 7),
    (ScalarFuncSig::DecimalIsNull, 8),
    (ScalarFuncSig::DecimalIsNull, 9),
    (ScalarFuncSig::TimeIsNull, 10),
    (ScalarFuncSig::TimeIsNull, 11),
    (ScalarFuncSig::TimeIsNull, 12),
    (ScalarFuncSig::DurationIsNull, 13),
    (ScalarFuncSig::StringIsNull, 14),
    (ScalarFuncSig::StringIsNull, 15),
    (ScalarFuncSig::IntIsNull, 19),
    (ScalarFuncSig::IntIsNull, 21),
];

/// A Selection at the root reads one column of each type: that column is
/// decoded and written as native writes the column its RPN decoded; every
/// other column, JSON and vectors included, is copied from storage as
/// native copies a raw column. TypeDefault and TypeChunk.
#[test]
fn selection_roots_hand_every_type_to_the_encoder() {
    let fields = fields();
    let entries = table_entries(&fields);
    let output: Vec<u32> = (0..fields.len() as u32).collect();
    for (sig, slot) in READS {
        for encode in [EncodeType::TypeDefault, EncodeType::TypeChunk] {
            let id = format!("selection root {sig:?}({slot}) {encode:?}");
            let mut filter = selection(vec![not_null(sig, slot, &fields)]);
            filter.set_executor_id(id.clone());
            let request = dag(vec![scan(&fields), filter], output.clone(), encode);
            let watch = crate::tiforth_projection_test::observe(&id);
            let outcome = both(&request, &entries, table_range(), None);
            assert!(rows(&outcome.pages) > 0, "{id}");
            let trace = watch.trace.lock().unwrap();
            assert_eq!(trace.opens.len(), 1, "{id}: {:?}", trace.opens);
            assert_receipts(&outcome, ROWS as u64, true);
            assert_scan_decoded(&outcome);
        }
    }
}

/// A TiForth LIMIT above the Selection keeps a prefix of the scan's page.
#[test]
fn limit_over_a_selection_root_keeps_the_page_prefix() {
    let fields = fields();
    let entries = table_entries(&fields);
    let output: Vec<u32> = (0..fields.len() as u32).rev().collect();
    for limit in [0, 1, 33, 1000] {
        let mut stop = Executor::default();
        stop.set_tp(ExecType::TypeLimit);
        stop.mut_limit().set_limit(limit);
        let request = dag(
            vec![
                scan(&fields),
                selection(vec![call(
                    ScalarFuncSig::GtInt,
                    column(1, &fields),
                    literal(-100),
                )]),
                stop,
            ],
            output.clone(),
            EncodeType::TypeChunk,
        );
        both(&request, &entries, table_range(), None);
    }
}

/// A Projection reads every column it can output from the scan's pages.
/// The repeated reference forces both evaluators to decode the inputs.
/// A list of distinct references would just forward the stored cells.
#[test]
fn projection_reads_every_type_from_scan_pages() {
    let fields = fields();
    let entries = table_entries(&fields);
    let mut slots: Vec<usize> = (0..fields.len()).filter(|&slot| slot != VECTOR).collect();
    slots.push(1);
    let expressions: Vec<Expr> = slots.iter().map(|&slot| column(slot, &fields)).collect();
    for encode in [EncodeType::TypeDefault, EncodeType::TypeChunk] {
        let request = dag(
            vec![scan(&fields), project(expressions.clone())],
            (0..slots.len() as u32).collect(),
            encode,
        );
        let outcome = both(&request, &entries, table_range(), None);
        assert!(rows(&outcome.pages) > 0);
        assert_receipts(&outcome, ROWS as u64, true);
        assert_scan_decoded(&outcome);
    }
}

/// Paged requests return the same pages and resume ranges as native: one
/// Arrow page per scan batch, one chunk per runner iteration.
#[test]
fn paged_requests_keep_native_pages_and_resume_ranges() {
    let fields = fields();
    let entries = table_entries(&fields);
    let slots: Vec<usize> = (0..fields.len()).filter(|&slot| slot != VECTOR).collect();
    let output: Vec<u32> = (0..fields.len() as u32).collect();
    let mut requests = vec![
        dag(
            vec![
                scan(&fields),
                selection(vec![not_null(ScalarFuncSig::IntIsNull, 1, &fields)]),
            ],
            output.clone(),
            EncodeType::TypeChunk,
        ),
        dag(
            vec![
                scan(&fields),
                selection(vec![not_null(ScalarFuncSig::StringIsNull, 14, &fields)]),
            ],
            output,
            EncodeType::TypeDefault,
        ),
    ];
    for duplicate in [false, true] {
        let mut expressions: Vec<_> = slots.iter().map(|&slot| column(slot, &fields)).collect();
        if duplicate {
            expressions.push(column(1, &fields));
        }
        requests.push(dag(
            vec![scan(&fields), project(expressions)],
            (0..slots.len() as u32).collect(),
            EncodeType::TypeChunk,
        ));
    }
    for (request, decoded) in requests.iter().zip([true, true, false, true]) {
        for size in [1, 31, 32, 33, 1000] {
            let outcome = both(request, &entries, table_range(), Some(size));
            if size < ROWS as u64 {
                assert!(outcome.pages.len() > 1, "{size}");
            }
            assert!(outcome.pages.iter().all(|page| page.error.is_none()));
            assert_receipts(&outcome, ROWS as u64, decoded);
        }
    }
}

/// The index columns of each type and the int handle, read from the key.
fn index_fields() -> Vec<FieldType> {
    let none = FieldTypeFlag::empty();
    vec![
        field(FieldTypeTp::Tiny, 4, 0, none),
        field(FieldTypeTp::Double, 22, -1, none),
        field(FieldTypeTp::NewDecimal, 10, 2, none),
        field(FieldTypeTp::DateTime, 26, 6, none),
        field(FieldTypeTp::Duration, 13, 2, none),
        field(FieldTypeTp::VarChar, 20, 0, none),
        field(FieldTypeTp::LongLong, 20, 0, none),
    ]
}

/// The table's slots the index columns hold.
const INDEXED: [usize; 6] = [1, 7, 8, 11, 13, 14];

fn index_scan(fields: &[FieldType]) -> Executor {
    let mut descriptor = IndexScan::default();
    descriptor.set_table_id(TABLE);
    descriptor.set_index_id(INDEX);
    for (i, f) in fields.iter().enumerate() {
        let mut c = column_info(i, f);
        if i + 1 == fields.len() {
            c.set_pk_handle(true);
        }
        descriptor.mut_columns().push(c);
    }
    let mut executor = Executor::default();
    executor.set_tp(ExecType::TypeIndexScan);
    executor.set_idx_scan(descriptor);
    executor
}

/// A non-unique index: the column datums and the handle in the key.
fn index_entries() -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut ctx = EvalContext::default();
    let mut entries: Vec<_> = (0..ROWS)
        .map(|i| {
            let mut values: Vec<Datum> = INDEXED.iter().map(|&slot| value(i, slot)).collect();
            values.push(Datum::I64(handle(i)));
            let key = datum::encode_key(&mut ctx, &values).unwrap();
            (table::encode_index_seek_key(TABLE, INDEX, &key), vec![b'0'])
        })
        .collect();
    entries.sort();
    entries
}

fn index_range() -> KeyRange {
    let mut ctx = EvalContext::default();
    let mut bound = |edge: Datum| {
        let key = datum::encode_key(&mut ctx, &[edge]).unwrap();
        table::encode_index_seek_key(TABLE, INDEX, &key)
    };
    // From NULL: `Datum::Min` encodes above it, and would skip the rows
    // whose first index column is NULL.
    let mut range = KeyRange::default();
    range.set_start(bound(Datum::Null));
    range.set_end(bound(Datum::Max));
    range
}

/// Index scans hand their key datums of each type and the handle to a
/// TiForth Selection at the root, and to a Projection; paged and not.
#[test]
fn index_scans_hand_every_type_to_tiforth() {
    let fields = index_fields();
    let entries = index_entries();
    let output: Vec<u32> = (0..fields.len() as u32).collect();
    let reads = [
        (ScalarFuncSig::IntIsNull, 0),
        (ScalarFuncSig::RealIsNull, 1),
        (ScalarFuncSig::DecimalIsNull, 2),
        (ScalarFuncSig::TimeIsNull, 3),
        (ScalarFuncSig::DurationIsNull, 4),
        (ScalarFuncSig::StringIsNull, 5),
    ];
    for (sig, slot) in reads {
        for encode in [EncodeType::TypeDefault, EncodeType::TypeChunk] {
            let request = dag(
                vec![
                    index_scan(&fields),
                    selection(vec![not_null(sig, slot, &fields)]),
                ],
                output.clone(),
                encode,
            );
            let outcome = both(&request, &entries, index_range(), None);
            assert!(rows(&outcome.pages) > 0, "{sig:?}");
            assert_receipts(&outcome, ROWS as u64, true);
            assert_scan_decoded(&outcome);
        }
    }
    let mut expressions: Vec<_> = (0..fields.len())
        .map(|slot| column(slot, &fields))
        .collect();
    for duplicate in [false, true] {
        if duplicate {
            expressions.push(column(0, &fields));
        }
        for paging in [None, Some(33)] {
            let request = dag(
                vec![index_scan(&fields), project(expressions.clone())],
                output.clone(),
                EncodeType::TypeChunk,
            );
            let outcome = both(&request, &entries, index_range(), paging);
            assert_receipts(&outcome, ROWS as u64, duplicate);
            if duplicate {
                assert_scan_decoded(&outcome);
            } else {
                let grants = &outcome.grants;
                assert!(grants.grants(STAGING) > 0);
                for site in [
                    DIRECT,
                    FIXED,
                    PAYLOAD,
                    DATUM_VALUES,
                    VARIABLE_INPUT,
                    DECIMAL_INPUT,
                ] {
                    assert_eq!(grants.grants(site), 0);
                }
            }
        }
    }
}

/// Errors keep native's precedence: the scan's own error (a row v2 payload
/// of an invalid width) ends the page, and a decode error in an earlier
/// row loses to it, as native's consumer never decodes that row; a decode
/// error alone is the datum path's (which native reports from its RPN
/// evaluation, so only the datum error is compared). The SMALLINT column
/// is projected twice, so native evaluates (decodes) it rather than passing
/// distinct column references through undecoded.
#[test]
fn scan_errors_precede_decode_errors() {
    let fields = vec![
        field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::NOT_NULL),
        field(FieldTypeTp::Tiny, 4, 0, FieldTypeFlag::empty()),
        field(FieldTypeTp::Short, 6, 0, FieldTypeFlag::empty()),
    ];
    let mut info = scan(&fields);
    info.mut_tbl_scan().mut_columns()[0].set_pk_handle(true);
    let request = dag(
        vec![
            info,
            project(vec![
                column(1, &fields),
                column(2, &fields),
                column(2, &fields),
            ]),
        ],
        vec![0, 1, 2],
        EncodeType::TypeDefault,
    );
    let mut ctx = EvalContext::default();
    let good = |ctx: &mut EvalContext, handle: i64| {
        let row = table::encode_row(ctx, vec![Datum::I64(1), Datum::I64(2)], &[2, 3]).unwrap();
        (table::encode_row_key(TABLE, handle), row)
    };
    // A bytes datum in the SMALLINT column: a decode error.
    let corrupt = |ctx: &mut EvalContext, handle: i64| {
        let row = table::encode_row(
            ctx,
            vec![Datum::I64(1), Datum::Bytes(b"x".to_vec())],
            &[2, 3],
        )
        .unwrap();
        (table::encode_row_key(TABLE, handle), row)
    };
    // A three-byte TINYINT payload: the scan's error.
    let width = |handle: i64| {
        let row = vec![
            0x80, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x03, 0x00, 0x01, 0x02, 0x03,
        ];
        (table::encode_row_key(TABLE, handle), row)
    };
    let cases = [
        vec![good(&mut ctx, 1), corrupt(&mut ctx, 2), width(3)],
        vec![good(&mut ctx, 1), width(2), corrupt(&mut ctx, 3)],
        vec![good(&mut ctx, 1), corrupt(&mut ctx, 2), good(&mut ctx, 3)],
    ];
    let expected = [
        ("Failed to decode row v2 data as i64", true),
        ("Failed to decode row v2 data as i64", true),
        ("Unsupported datum flag 2 for Int vector", false),
    ];
    for (entries, (expected, identical)) in cases.iter().zip(expected) {
        let quota = Arc::new(MemoryQuota::new(64 << 20));
        let native = pages(&request, entries, table_range(), None, None, None);
        let tiforth = pages(&request, entries, table_range(), None, Some(quota), None);
        for pages in [&native, &tiforth] {
            let [page] = pages.as_slice() else {
                panic!("{pages:?}")
            };
            assert!(page.chunks.is_empty(), "{pages:?}");
            let error = page.error.as_deref().unwrap();
            assert!(error.contains(expected), "{error}");
        }
        if identical {
            assert_eq!(tiforth, native);
        }
    }
}

/// A refused admission at the scan fails the request with TiDB's
/// ErrMemExceedThreshold (8001), and every grant comes back.
#[test]
fn scan_quota_denial_reports_8001() {
    let fields = fields();
    let entries = table_entries(&fields);
    let request = dag(
        vec![
            scan(&fields),
            selection(vec![not_null(ScalarFuncSig::IntIsNull, 1, &fields)]),
        ],
        (0..fields.len() as u32).collect(),
        EncodeType::TypeChunk,
    );
    for capacity in [0, 1 << 10, 16 << 10] {
        let quota = Arc::new(MemoryQuota::new(capacity));
        let grants = observe_first_page(&quota);
        let pages = pages(
            &request,
            &entries,
            table_range(),
            None,
            Some(quota.clone()),
            None,
        );
        let error = pages.last().unwrap().error.clone().unwrap();
        assert!(error.starts_with("8001: "), "{capacity}: {error}");
        assert!(grants.denial().is_some());
        assert_eq!(quota.in_use(), 0);
    }
}

/// TiForth binds a fragment only in a zone it holds exactly: a named zone and
/// an offset-only zone route the TIMESTAMP reader through TiForth. Any other
/// zone fails the request with the switch on; there is no per-request native
/// fallback (owner rule cef55d48). What Go 455ad14a does with the two refused
/// zones below (#253):
/// - An offset outside i32: Go adds all of it, native only its low 32 bits. A
///   session's offset is between -12:59 and +14:00, so only a handmade DAG
///   carries one.
/// - `US/Pacific-New`, dropped by tzdata 2020b: Go's own zone data has no such
///   name, so `SET time_zone` fails. A TiDB host whose system zone data still
///   has it accepts the session and sends the name. Native then answers and the
///   request fails with the switch on: a known difference.
#[test]
fn timestamp_routes_bind_only_in_a_zone_tiforth_holds() {
    let fields = fields();
    let entries = table_entries(&fields);
    let output: Vec<u32> = (0..fields.len() as u32).collect();
    // Main's runner fails these requests with the decline its statement
    // settings return, as EvaluateError::Other (code 10000).
    for (name, offset, refusal) in [
        ("America/New_York", -14_400, None),
        ("", 20_700, None),
        ("", (1_i64 << 32) + 3600, Some("time zone offset")),
        ("US/Pacific-New", -25_200, Some("time zone name")),
    ] {
        let id = format!("zone {name:?} {offset}");
        let mut filter = selection(vec![not_null(ScalarFuncSig::TimeIsNull, 12, &fields)]);
        filter.set_executor_id(id.clone());
        let mut request = dag(
            vec![scan(&fields), filter],
            output.clone(),
            EncodeType::TypeChunk,
        );
        request.set_time_zone_name(name.into());
        request.set_time_zone_offset(offset);
        let watch = crate::tiforth_projection_test::observe(&id);
        let native = pages(&request, &entries, table_range(), None, None, None);
        assert!(rows(&native) > 0, "{id}");
        let capture = RouteCapture::new("zone:1".into(), id.clone());
        let quota = Some(Arc::new(MemoryQuota::new(64 << 20)));
        let tiforth = pages(
            &request,
            &entries,
            table_range(),
            None,
            quota,
            Some(capture.clone()),
        );
        if let Some(what) = refusal {
            let [failed] = tiforth.as_slice() else {
                panic!("{id}: {tiforth:?}")
            };
            assert!(failed.chunks.is_empty(), "{id}");
            assert_eq!(
                failed.error.as_deref(),
                Some(format!("10000: statement value {what} is not representable").as_str()),
                "{id}"
            );
            continue;
        }
        assert_eq!(tiforth, native, "{id}");
        let routes = capture.take();
        assert_eq!(routes[1]["operator"], "TypeSelection", "{id}");
        let trace = watch.trace.lock().unwrap();
        assert_eq!(routes[1]["engine"], "tiforth", "{id}");
        assert_eq!(trace.catalog_decline, None, "{id}");
        drop(trace);

        // LIMIT forwards the same page and must honor its fragment's binding.
        let mut stop = Executor::default();
        stop.set_tp(ExecType::TypeLimit);
        stop.set_executor_id(format!("{id}/limit"));
        stop.mut_limit().set_limit(33);
        request.mut_executors().push(stop);
        let capture = RouteCapture::new("zone-limit:1".into(), id.clone());
        let quota = Some(Arc::new(MemoryQuota::new(64 << 20)));
        let native = pages(&request, &entries, table_range(), None, None, None);
        let tiforth = pages(
            &request,
            &entries,
            table_range(),
            None,
            quota,
            Some(capture.clone()),
        );
        assert_eq!(tiforth, native, "{id}");
        let routes = capture.take();
        assert_eq!(routes[2]["operator"], "TypeLimit", "{id}");
        for route in &routes[1..=2] {
            assert_eq!(route["engine"], "tiforth", "{id}");
        }
    }
}

/// The same name and offset refused above cannot affect a pure integer DAG.
#[test]
fn integer_selection_does_not_bind_an_unused_zone() {
    let fields = &fields()[..2];
    let entries = table_entries(fields);
    let mut request = dag(
        vec![
            scan(fields),
            selection(vec![not_null(ScalarFuncSig::IntIsNull, 1, fields)]),
        ],
        vec![0, 1],
        EncodeType::TypeChunk,
    );
    for (name, offset) in [("US/Pacific-New", -25_200), ("", (1_i64 << 32) + 3600)] {
        request.set_time_zone_name(name.into());
        request.set_time_zone_offset(offset);
        let capture = RouteCapture::new("integer:1".into(), "unused zone".into());
        let quota = Some(Arc::new(MemoryQuota::new(64 << 20)));
        let native = pages(&request, &entries, table_range(), None, None, None);
        assert!(rows(&native) > 0);
        let tiforth = pages(
            &request,
            &entries,
            table_range(),
            None,
            quota,
            Some(capture.clone()),
        );
        assert_eq!(tiforth, native);
        let routes = capture.take();
        assert_eq!(routes[1]["operator"], "TypeSelection");
        assert_eq!(routes[1]["engine"], "tiforth");
    }
}

/// F3's page of `C` rows: the runner's first scan batch.
const C: usize = 32;

/// A handle, a BIGINT, a DATETIME and a short VARCHAR. Odd rows are v1, so
/// each page holds 9-byte DATETIME datums (its arena) and small BIGINT
/// datums (held in their words); no VARCHAR cell exceeds 11 bytes.
fn staging_fields() -> Vec<FieldType> {
    let none = FieldTypeFlag::empty();
    let pk = FieldTypeFlag::from_bits_truncate(2) | FieldTypeFlag::NOT_NULL;
    vec![
        field(FieldTypeTp::LongLong, 20, 0, pk),
        field(FieldTypeTp::LongLong, 20, 0, none),
        field(FieldTypeTp::DateTime, 26, 6, none),
        field(FieldTypeTp::VarChar, 20, 0, none),
    ]
}

fn staging_value(i: i64, slot: usize) -> Datum {
    match slot {
        HANDLE => Datum::I64(handle(i)),
        1 => Datum::I64(i * 37 - 500),
        2 => Datum::Time(
            Time::parse_datetime(
                &mut EvalContext::default(),
                &format!("2023-03-{:02} 10:{:02}:00.5", 1 + i % 28, i % 60),
                6,
                true,
            )
            .unwrap(),
        ),
        _ => Datum::Bytes(format!("s{i}").into_bytes()),
    }
}

/// `rows` rows of `fields`, odd rows v1 and even rows v2. Row `corrupt`
/// holds a three-byte payload in its column 1, a TINYINT.
fn staging_entries(
    fields: &[FieldType],
    rows: i64,
    corrupt: Option<i64>,
    value: impl Fn(i64, usize) -> Datum,
) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut ctx = EvalContext::default();
    (0..rows)
        .map(|i| {
            let slots: Vec<usize> = (1..fields.len()).collect();
            let row = if Some(i) == corrupt {
                vec![
                    0x80, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x03, 0x00, 0x01, 0x02, 0x03,
                ]
            } else if i % 2 == 1 {
                let ids: Vec<i64> = slots.iter().map(|&slot| slot as i64 + 1).collect();
                let values = slots.iter().map(|&slot| value(i, slot)).collect();
                table::encode_row(&mut ctx, values, &ids).unwrap()
            } else {
                let columns = slots
                    .iter()
                    .map(|&slot| {
                        let value = scalar(value(i, slot));
                        Column::new_with_ft(slot as i64 + 1, fields[slot].clone(), value)
                    })
                    .collect();
                let mut row = vec![];
                row.write_row(&mut ctx, columns).unwrap();
                row
            };
            (table::encode_row_key(TABLE, handle(i)), row)
        })
        .collect()
}

/// A Selection at the root over every slot: slot 1 is decoded, the others
/// are only encoded.
fn staging_request(fields: &[FieldType]) -> DagRequest {
    dag(
        vec![
            scan(fields),
            selection(vec![not_null(ScalarFuncSig::IntIsNull, 1, fields)]),
        ],
        (0..fields.len() as u32).collect(),
        EncodeType::TypeChunk,
    )
}

/// TR-1: each claimed column of a page takes its admissions once: tags and
/// words for a word column (the handle, the BIGINT, the DATETIME, whose v1
/// datums add the arena), tags, ends and bytes for the VARCHAR. A page with
/// no rows admits nothing; each page whose capacity grows admits again.
#[test]
fn scan_pages_admit_each_column_once() {
    let fields = staging_fields();
    let request = staging_request(&fields);
    let per_page = 3 + 1 + 2;
    // 32 rows fill the first batch; the next, empty, page admits nothing.
    let entries = staging_entries(&fields, C as i64, None, staging_value);
    let outcome = both(&request, &entries, table_range(), None);
    assert_eq!(outcome.grants.grants(STAGING), per_page);
    // 64 rows: pages of 32 and 64 rows' capacity.
    let entries = staging_entries(&fields, 2 * C as i64, None, staging_value);
    let outcome = both(&request, &entries, table_range(), None);
    assert_eq!(outcome.grants.grants(STAGING), 2 * per_page);
}

/// TR-2: a refused staging admission is one of a page's reservations: its
/// tags with its words or ends at 9 bytes a row, or its arena or bytes at 11,
/// never a growth step. The request fails with 8001 and every grant comes back.
#[test]
fn scan_quota_refusals_are_page_reservations() {
    let fields = staging_fields();
    let request = staging_request(&fields);
    let entries = staging_entries(&fields, C as i64, None, staging_value);
    let mut sizes = std::collections::BTreeSet::new();
    for capacity in (0..=16 << 10).step_by(4) {
        let quota = Arc::new(MemoryQuota::new(capacity));
        let grants = observe_first_page(&quota);
        let pages = pages(
            &request,
            &entries,
            table_range(),
            None,
            Some(quota.clone()),
            None,
        );
        assert_eq!(quota.in_use(), 0, "{capacity}");
        let Some(error) = pages.last().unwrap().error.clone() else {
            continue;
        };
        assert!(error.starts_with("8001: "), "{capacity}: {error}");
        let denial = grants.denial().expect("a refusal");
        if denial.site == STAGING {
            let size = denial.layout.layout().size();
            assert!([9 * C, 11 * C].contains(&size), "{capacity}: {size}");
            sizes.insert(size);
        }
    }
    assert_eq!(sizes.into_iter().collect::<Vec<_>>(), [9 * C, 11 * C]);
}

/// TR-3 (F3's precedence, both ways): row 5's TINYINT payload has an
/// invalid width, an error of phase A. Before it, each claimed column takes
/// its page reservation, and a quota that refuses one reports 8001 instead.
/// F3 reserves each column at its first cell (9C for a word column, and 11C
/// more at its first datum of 8 bytes or more); its parent (dc3b642) reserved
/// tags and ends there and grew each column's bytes cell by cell. So which
/// error a quota reports changes in both directions, and each direction is
/// pinned at one quota below. The quota sweep checks that every outcome is
/// one of the two, that every STAGING refusal is a page reservation, and
/// where F3's outcome switches.
#[test]
fn page_reservation_refusal_precedes_a_later_scan_error() {
    const WIDTH: &str = "Failed to decode row v2 data as i64";
    let pk = FieldTypeFlag::from_bits_truncate(2) | FieldTypeFlag::NOT_NULL;
    let handle_field = field(FieldTypeTp::LongLong, 20, 0, pk);
    let tiny = field(FieldTypeTp::Tiny, 4, 0, FieldTypeFlag::empty());
    let datetime = field(FieldTypeTp::DateTime, 26, 6, FieldTypeFlag::empty());
    let value = |i: i64, slot: usize| match slot {
        HANDLE => Datum::I64(handle(i)),
        1 => Datum::I64(i % 100),
        _ => staging_value(i, 2),
    };
    // Each row pushes its value columns, then the handle; row 5 fails at
    // its TINYINT. Rows 0-4 alternate v2 (TINYINT payload 1 B, DATETIME
    // payload 8 B) and v1 (VAR_INT datum 2 B, VAR_UINT DATETIME datum 10 B);
    // the handle is an 8-byte integer word.
    //
    // Before row 5 the request also holds, after the staging, the decoded
    // TINYINT (INT_VALUES, 64 B) and the selection's two boolean blocks
    // (2 x 64 B): AFTER_STAGING = 192 B. The parent's switch points below were
    // measured by running these fixtures on the parent tree (dc3b642).
    //
    // 1. Handle and TINYINT. F3 stages 2 x 9C = 576 B, all at row 0, so it reports
    //    the width error from 576 + 192 = 768 B. The parent grew each column's
    //    bytes cell by cell and reports it only from 844 B. At 800 F3 reports the
    //    width error, where the parent was refused (8001).
    // 2. Handle, TINYINT and DATETIME. F3 stages 3 x 9C = 864 B at row 0 and the
    //    DATETIME's arena, 11C = 352 B, at its first v1 datum (row 1), so it
    //    reports the width error from 1 216 + 192 = 1 408 B. The parent reports it
    //    from 1 204 B. At 1 208 F3 refuses the arena (8001 at STAGING, 11C) before
    //    row 5, where the parent reached row 5 and reported the width error.
    const AFTER_STAGING: usize = 3 * 64;
    for (fields, f3_needs, pinned, refused) in [
        (
            vec![handle_field.clone(), tiny.clone()],
            2 * 9 * C + AFTER_STAGING,
            800,
            None,
        ),
        (
            vec![handle_field, tiny, datetime],
            3 * 9 * C + 11 * C + AFTER_STAGING,
            1208,
            Some(11 * C),
        ),
    ] {
        let request = staging_request(&fields);
        let entries = staging_entries(&fields, C as i64, Some(5), value);
        let native = pages(&request, &entries, table_range(), None, None, None);
        let quota = Some(Arc::new(MemoryQuota::new(64 << 20)));
        let tiforth = pages(&request, &entries, table_range(), None, quota, None);
        assert_eq!(tiforth, native);
        let error = native.last().unwrap().error.clone().unwrap();
        assert!(error.contains(WIDTH), "{error}");
        // The scan's error, or the refusal's site and size.
        let outcome = |capacity: usize| {
            let quota = Arc::new(MemoryQuota::new(capacity));
            let grants = observe_first_page(&quota);
            let pages = pages(
                &request,
                &entries,
                table_range(),
                None,
                Some(quota.clone()),
                None,
            );
            assert_eq!(quota.in_use(), 0, "{capacity}");
            let error = pages.last().unwrap().error.clone().expect("row 5 fails");
            if error.contains(WIDTH) {
                return None;
            }
            assert!(error.starts_with("8001: "), "{capacity}: {error}");
            let denial = grants.denial().expect("a refusal");
            Some((denial.site, denial.layout.layout().size()))
        };
        let mut first_scanned = None;
        for capacity in (0..=4 << 10).step_by(8) {
            match outcome(capacity) {
                None => {
                    first_scanned.get_or_insert(capacity);
                }
                Some((site, size)) => {
                    // A quota that admits the page keeps admitting it.
                    assert_eq!(first_scanned, None, "{capacity}");
                    if site == STAGING {
                        assert!([9 * C, 11 * C].contains(&size), "{capacity}: {size}");
                    }
                }
            }
        }
        assert_eq!(first_scanned, Some(f3_needs));
        match refused {
            None => assert_eq!(outcome(pinned), None),
            Some(size) => assert_eq!(outcome(pinned), Some((STAGING, size))),
        }
    }
}
