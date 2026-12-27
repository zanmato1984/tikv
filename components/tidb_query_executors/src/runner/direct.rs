// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The scan decodes the columns of an all-TiForth chain straight from the
//! row format (`tiforth_direct`, `tiforth_scan`). Each case runs the same
//! request natively and through TiForth over the same mixed v1 and v2 rows.
use std::time::Duration;

use ::tiforth_memory::SiteId;
use api_version::ApiV1;
use futures::executor::block_on;
#[allow(unused_imports)]
use serde_json::Value;
use tidb_query_common::storage::{StubAccessor, test_fixture::FixtureStorage};
use tidb_query_datatype::{
    FieldTypeFlag, FieldTypeTp,
    codec::{
        Datum,
        data_type::{Decimal, ScalarValue},
        datum,
        datum_codec::DatumFlagAndPayloadEncoder,
        row::v2::encoder_for_test::{Column, RowEncoder},
        table,
    },
};
use tipb::{ColumnInfo, Executor, Expr, ExprType, ScalarFuncSig};

use super::*;
use crate::tiforth_count_test::{Observation, observe_first_page};

#[path = "integer_fixture.rs"]
#[allow(dead_code)]
mod integer_fixture;
use integer_fixture::{call, column, field, literal, project, selection};

const TABLE: i64 = 77;
const ROWS: i64 = 300;
const DIRECT: SiteId = SiteId::host(0x4b0b);
const GATHER: SiteId = SiteId::host(0x4b0d);
const DATUM_VALUES: SiteId = SiteId::host(0x4b02);
const NARROWED: SiteId = SiteId::host(0x4b0a);
const STAGING: SiteId = SiteId::host(0x4b19);

/// The scan columns: the INT handle, five integer widths (signed and
/// unsigned), BIGINT UNSIGNED, VARCHAR and DECIMAL on the datum path, and an
/// INT whose value is missing from some rows (its default fills in).
fn fields() -> Vec<FieldType> {
    // MySQL PRI_KEY_FLAG (2) with NOT NULL.
    let pk = 2 | FieldTypeFlag::NOT_NULL.bits();
    let unsigned = FieldTypeFlag::UNSIGNED.bits();
    let mut decimal = field(FieldTypeTp::NewDecimal, 10, 0);
    decimal.set_decimal(0);
    let mut varchar = field(FieldTypeTp::VarChar, 20, 0);
    varchar.set_collate(63);
    vec![
        field(FieldTypeTp::Long, 11, pk),
        field(FieldTypeTp::Tiny, 4, 0),
        field(FieldTypeTp::Short, 5, unsigned),
        field(FieldTypeTp::Int24, 9, 0),
        field(FieldTypeTp::Long, 10, unsigned),
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, unsigned),
        varchar,
        decimal,
        field(FieldTypeTp::Long, 11, 0),
    ]
}

const DEFAULT: i64 = -12345;

fn scan(fields: &[FieldType]) -> Executor {
    let mut descriptor = tipb::TableScan::default();
    descriptor.set_table_id(TABLE);
    for (i, f) in fields.iter().enumerate() {
        let mut c = ColumnInfo::default();
        c.set_column_id((i + 1) as i64);
        c.set_tp(f.get_tp());
        c.set_flag(f.get_flag() as i32);
        c.set_column_len(f.get_flen());
        c.set_decimal(f.get_decimal());
        c.set_collation(f.get_collate());
        if i == 0 {
            c.set_pk_handle(true);
        }
        if i == 9 {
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

/// Row `i`: a value of every width class, a NULL now and then, the last
/// column missing from every fifth row.
fn row(i: i64) -> Vec<Option<i64>> {
    // Present unless `i` is a multiple of `n`.
    let keep = |n: i64| i % n != 0;
    vec![
        Some(i * 1000 - 150_000),
        keep(7).then_some((i % 256) - 128),
        keep(11).then_some((i * 257) % 65_536),
        keep(13).then_some((i * 70_001) % 8_388_608 - 4_194_304),
        keep(17).then_some((i * 16_777_259) % 4_294_967_296),
        keep(19).then_some(match i % 4 {
            0 => i - 150,
            1 => (i - 150) * 40_000,
            2 => (i - 150) * 30_000_000,
            _ => (i - 150) * 3_000_000_000_000,
        }),
        keep(23).then_some(if i % 2 == 0 {
            i
        } else {
            (u64::MAX - i as u64) as i64
        }),
        keep(29).then_some(i),
        keep(31).then_some(i * 3 - 400),
        (i % 5 != 0).then_some(if i % 2 == 0 { i } else { -i * 100_000 }),
    ]
}

fn storage(fields: &[FieldType]) -> (FixtureStorage, KeyRange) {
    let mut ctx = EvalContext::default();
    let entries = (0..ROWS)
        .map(|i| {
            let values = row(i);
            let handle = values[0].unwrap();
            // Every third row keeps the old (v1) row format.
            let present = (1..fields.len()).filter(|&c| c != 9 || values[9].is_some());
            let value = if i % 3 == 0 {
                let ids: Vec<i64> = present.clone().map(|c| (c + 1) as i64).collect();
                let datums = present
                    .map(|c| match (values[c], c) {
                        (None, _) => Datum::Null,
                        (Some(v), 7) => Datum::Bytes(format!("s{v}").into_bytes()),
                        (Some(v), 8) => Datum::Dec(Decimal::from(v)),
                        (Some(v), _)
                            if fields[c].get_flag() & FieldTypeFlag::UNSIGNED.bits() != 0 =>
                        {
                            Datum::U64(v as u64)
                        }
                        (Some(v), _) => Datum::I64(v),
                    })
                    .collect();
                table::encode_row(&mut ctx, datums, &ids).unwrap()
            } else {
                let columns = present
                    .map(|c| {
                        let id = (c + 1) as i64;
                        let unsigned = fields[c].get_flag() & FieldTypeFlag::UNSIGNED.bits() != 0;
                        match (values[c], c) {
                            (v, 7) => Column::new(
                                id,
                                ScalarValue::Bytes(v.map(|v| format!("s{v}").into_bytes())),
                            ),
                            (v, 8) => Column::new(id, ScalarValue::Decimal(v.map(Decimal::from))),
                            (v, _) if unsigned => {
                                Column::new(id, ScalarValue::Int(v)).with_unsigned()
                            }
                            (v, _) => Column::new(id, ScalarValue::Int(v)),
                        }
                    })
                    .collect();
                let mut value = vec![];
                value.write_row(&mut ctx, columns).unwrap();
                value
            };
            (table::encode_row_key(TABLE, handle), value)
        })
        .collect::<Vec<_>>();
    let mut range = KeyRange::default();
    range.set_start(table::encode_row_key(TABLE, i64::MIN));
    let mut end = table::encode_row_key(TABLE, i64::MAX);
    end.push(0);
    range.set_end(end);
    (FixtureStorage::from(entries), range)
}

fn dag(executors: Vec<Executor>, output: Vec<u32>) -> DagRequest {
    let mut request = DagRequest::default();
    request.set_executors(executors.into());
    request.set_output_offsets(output);
    request.set_encode_type(EncodeType::TypeDefault);
    request
}

#[test]
fn routes_use_summary_slots_and_count_only_successful_opens() {
    let fields = fields();
    let mut filter = selection(vec![call(
        ScalarFuncSig::GtInt,
        column(1, &fields),
        literal(0),
    )]);
    let mut output = project(all_columns(&fields));
    // IDs are optional, and some requests reuse the same ID across stages.
    filter.set_executor_id("duplicate".into());
    output.set_executor_id("duplicate".into());
    let mut limit = Executor::default();
    limit.set_tp(ExecType::TypeLimit);
    limit.mut_limit().set_limit(2);
    let request = dag(vec![scan(&fields), filter, output, limit], vec![0]);
    for enabled in [false, true] {
        let capture = RouteCapture::new("routing:1".into(), "left".into());
        let build = |req| {
            let (store, range) = storage(&fields);
            BatchExecutorsRunner::from_request::<_, ApiV1>(
                req,
                vec![range],
                store,
                StubAccessor::none(),
                Deadline::from_now(Duration::from_secs(300)),
                1024,
                false,
                None,
                None,
                None,
                Arc::new(QuotaLimiter::default()),
                TiforthOptions {
                    quota: enabled.then(|| Arc::new(MemoryQuota::new(64 << 20)).into()),
                    capture: Some(capture.clone()),
                },
            )
        };
        for _ in 0..2 {
            let mut runner = build(request.clone()).unwrap();
            let (response, _) = block_on(runner.handle_request()).unwrap();
            assert!(!response.has_error());
        }
        let records = capture.take();
        assert_eq!(records.len(), 8);
        assert_eq!(records[..4], records[4..]);
        for (index, operator) in [
            "TypeTableScan",
            "TypeSelection",
            "TypeProjection",
            "TypeLimit",
        ]
        .iter()
        .enumerate()
        {
            let row = &records[index];
            assert_eq!(row["host"], "tikv");
            assert_eq!(row["stmt"], "routing:1");
            assert_eq!(row["plan_id"], format!("left/{index}"));
            let children: Vec<_> = index
                .checked_sub(1)
                .map(|child| format!("left/{child}"))
                .into_iter()
                .collect();
            assert_eq!(row["children"], serde_json::json!(children));
            assert_eq!(row["operator"], *operator);
            if enabled && (1..=2).contains(&index) {
                assert_eq!(row["folded_into"], "left/3");
            } else {
                assert!(row.get("folded_into").is_none());
            }
            assert_eq!(row["switch"], if enabled { "on" } else { "off" });
            if index == 0 || enabled {
                assert_eq!(row["engine"], if index == 0 { "host" } else { "tiforth" });
                assert!(row.get("reason").is_none());
            } else {
                assert_eq!(row["engine"], "native");
                assert_eq!(row["reason"], "switch_off");
            }
        }
        let mut invalid = request.clone();
        invalid.mut_executors()[2].mut_projection().mut_exprs()[0].set_val(Vec::new());
        assert!(build(invalid).is_err());
        // The malformed projection prevents the entire streaming pipeline
        // from opening. In the native arm Selection opens independently.
        let opened = if enabled { 1 } else { 2 };
        assert_eq!(capture.take(), &records[..opened]);
    }
}

#[test]
fn proto2_defaults_bind_null_and_reject_unspecified_like_native() {
    let fields = fields();
    let project_one = |expr: Expr, enabled: bool| {
        let capture = RouteCapture::new("unknown:1".into(), "dag".into());
        let (store, range) = storage(&fields);
        let request = dag(vec![scan(&fields), project(vec![expr])], vec![0]);
        let wire = request.write_to_bytes().unwrap();
        let request = protobuf::parse_from_bytes(&wire).unwrap();
        let result = BatchExecutorsRunner::from_request::<_, ApiV1>(
            request,
            vec![range],
            store,
            StubAccessor::none(),
            Deadline::from_now(Duration::from_secs(300)),
            1024,
            false,
            None,
            None,
            None,
            Arc::new(QuotaLimiter::default()),
            TiforthOptions {
                quota: enabled.then(|| Arc::new(MemoryQuota::new(64 << 20)).into()),
                capture: Some(capture.clone()),
            },
        )
        .and_then(|mut runner| block_on(runner.handle_request()).map(|(response, _)| response))
        .map_err(|error| error.to_string());
        (result, capture.take())
    };

    // Without a recognized tp, native TiKV handles this operand as NULL.
    let mut unknown = Expr::default();
    unknown.set_field_type(field(FieldTypeTp::LongLong, 20, 0));
    unknown.mut_unknown_fields().add_varint(1, (-7_i64) as u64);
    let expr = call(ScalarFuncSig::PlusInt, column(1, &fields), unknown);
    let (native, off) = project_one(expr.clone(), false);
    let (candidate, on) = project_one(expr, true);
    let (native, candidate) = (native.unwrap(), candidate.unwrap());
    assert!(!native.has_error() && !candidate.has_error());
    assert!(!native.get_chunks().is_empty());
    assert_eq!(candidate.get_chunks(), native.get_chunks());
    assert_eq!(candidate.get_warning_count(), native.get_warning_count());
    assert_eq!(candidate.get_warnings(), native.get_warnings());
    assert_eq!(off.len(), 2);
    assert_eq!(off[1]["reason"], "switch_off");
    assert!(off[1].get("cause").is_none());
    assert_eq!(on.len(), 2);
    assert_eq!(on[1]["engine"], "tiforth", "{on:?}");
    assert!(on.iter().all(|row| row["engine"] != "native"));
    assert!(on[1].get("cause").is_none());

    // An unrecognized scalar decodes to Unspecified, which fails in the
    // native constructor. There must be no Projection open to count.
    let mut scalar = call(ScalarFuncSig::PlusInt, column(1, &fields), literal(1));
    scalar.clear_sig();
    scalar.mut_unknown_fields().add_varint(4, (-9_i64) as u64);
    let (native, off) = project_one(scalar.clone(), false);
    let (candidate, on) = project_one(scalar, true);
    assert_eq!(candidate.unwrap_err(), native.unwrap_err());
    for rows in [off, on] {
        assert!(rows.iter().all(|row| row["operator"] != "TypeProjection"));
    }
}

/// The decoded result rows and, through TiForth, the allocation observation.
fn run(request: DagRequest, width: usize, tiforth: bool) -> (Vec<Vec<Datum>>, Option<Observation>) {
    run_with(request, width, tiforth, None)
}

/// As `run`, with the request's paging size. A paging size above `ROWS`
/// returns every row in the first page.
fn run_with(
    request: DagRequest,
    width: usize,
    tiforth: bool,
    paging: Option<u64>,
) -> (Vec<Vec<Datum>>, Option<Observation>) {
    let quota = Arc::new(MemoryQuota::new(usize::MAX / 2));
    let watch = tiforth.then(|| observe_first_page(&quota));
    let options = if tiforth {
        TiforthOptions {
            quota: Some(quota.clone().into()),
            ..TiforthOptions::default()
        }
    } else {
        TiforthOptions::default()
    };
    let (store, range) = storage(&fields());
    let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
        request,
        vec![range],
        store,
        StubAccessor::none(),
        Deadline::from_now(Duration::from_secs(300)),
        1024,
        false,
        paging,
        None,
        None,
        Arc::new(QuotaLimiter::default()),
        options,
    )
    .unwrap();
    let (response, remaining) = block_on(runner.handle_request()).unwrap();
    if paging.is_none() {
        assert!(remaining.is_none());
    }
    assert!(!response.has_error(), "{:?}", response.get_error());
    drop(runner);
    // The observation keeps a COUNT result page; release it before checking
    // that every host allocation came back.
    if let Some(watch) = &watch {
        drop(watch.take());
    }
    assert_eq!(quota.in_use(), 0);
    let mut rows = vec![];
    for chunk in response.get_chunks() {
        let mut data = chunk.get_rows_data();
        let decoded = datum::decode(&mut data).unwrap();
        assert_eq!(decoded.len() % width, 0);
        rows.extend(decoded.chunks_exact(width).map(<[Datum]>::to_vec));
    }
    (rows, watch)
}

fn both(request: DagRequest, width: usize, sort: bool) -> (Vec<Vec<Datum>>, Observation) {
    let (mut native, _) = run(request.clone(), width, false);
    let (mut tiforth, watch) = run(request, width, true);
    if sort {
        let key = |r: &Vec<Datum>| format!("{r:?}");
        native.sort_by_key(key);
        tiforth.sort_by_key(key);
    }
    assert_eq!(tiforth, native);
    (tiforth, watch.unwrap())
}

fn all_columns(fields: &[FieldType]) -> Vec<Expr> {
    (0..fields.len()).map(|slot| column(slot, fields)).collect()
}

// Include a duplicate so both engines evaluate the references. A pure
// permutation forwards raw cells and cannot exercise Arrow decoding.
fn evaluated_columns(fields: &[FieldType]) -> Vec<Expr> {
    let mut exprs = all_columns(fields);
    exprs.push(column(0, fields));
    exprs
}

/// Projection directly over the scan: every integer column comes from the
/// row format, beside VARCHAR, DECIMAL and the handle on their own paths.
#[test]
fn projection_reads_integers_from_row_format() {
    let fields = fields();
    let width = fields.len();
    let request = dag(
        vec![scan(&fields), project(evaluated_columns(&fields))],
        (0..width as u32).collect(),
    );
    let (rows, watch) = both(request, width, false);
    assert_eq!(rows.len(), ROWS as usize);
    // The integer columns in their declared storage, the handle included.
    assert!(watch.grants(DIRECT) > 0);
    // No integer went through a 64-bit datum.
    assert_eq!(watch.grants(DATUM_VALUES), 0);
    assert_eq!(watch.grants(NARROWED), 0);
    // Every page is read in full: no survivor gather.
    assert_eq!(watch.grants(GATHER), 0);
}

/// A TiForth Selection below the Projection shares the columns it decoded:
/// each one is decoded once per scan page, also the one both of them read.
#[test]
fn selection_and_projection_share_decoded_columns() {
    let fields = fields();
    let width = fields.len();
    let mut request = dag(
        vec![
            scan(&fields),
            selection(vec![call(
                ScalarFuncSig::GtInt,
                column(1, &fields),
                literal(0),
            )]),
            project(evaluated_columns(&fields)),
        ],
        (0..width as u32).collect(),
    );
    let filter_id = "direct shared filter";
    let output_id = "direct shared output";
    request.mut_executors()[1].set_executor_id(filter_id.into());
    request.mut_executors()[2].set_executor_id(output_id.into());
    let filter = crate::tiforth_projection_test::observe(filter_id);
    let output = crate::tiforth_projection_test::observe(output_id);
    let (rows, watch) = both(request, width, false);
    assert!(!rows.is_empty() && rows.len() < ROWS as usize);
    let mut plain = dag(
        vec![scan(&fields), project(evaluated_columns(&fields))],
        (0..width as u32).collect(),
    );
    plain.mut_executors()[1].set_executor_id("direct plain output".into());
    let (_, plain) = both(plain, width, false);
    let filter = filter.trace.lock().unwrap();
    let output = output.trace.lock().unwrap();
    // The filter decodes its column of every page; the Projection the others
    // of a page with survivors.
    let pages = filter.input_layouts.len();
    let survivors = filter.source_pages.iter().map(|(.., survivors)| survivors);
    let kept = survivors.filter(|rows| !rows.is_empty()).count();
    assert!(0 < kept && kept < pages);
    let columns = plain.grants(DIRECT) / pages;
    assert!(columns > 1);
    assert_eq!(watch.grants(DIRECT), pages + kept * (columns - 1));
    let (input, ..) = output.projection_input.as_ref().unwrap();
    assert_eq!(input.fields().len(), width - 1);
    assert_eq!(watch.grants(DATUM_VALUES), 0);
}

/// `a < b` over a BIGINT and an INT column: the catalog Selection compares
/// operands of one type, so the resolved (typed) Selection binds it. Unlike
/// an arithmetic operand it cannot warn, so under a Projection it is not read
/// one row at a time to keep warnings in native order.
fn mixed_width_filter(fields: &[FieldType]) -> Expr {
    call(ScalarFuncSig::LtInt, column(5, fields), column(9, fields))
}

fn route(trace: &crate::tiforth_projection_test::Trace) -> String {
    format!(
        "opens {:?} native {} bind_attempts {} catalog_decline {:?} source_pages {:?} child_demands {:?}",
        trace.opens,
        trace.native,
        trace.bind_attempts,
        trace.catalog_decline,
        trace.source_pages.iter().map(|p| p.0).collect::<Vec<_>>(),
        trace.child_demands,
    )
}

fn plus_one(operand: Expr, flags: u32) -> Expr {
    let mut plus = call(ScalarFuncSig::PlusInt, operand, literal(1));
    plus.set_field_type(field(
        FieldTypeTp::LongLong,
        20,
        FieldTypeFlag::BINARY.bits() | flags,
    ));
    plus
}

/// `SELECT id + 1 FROM t WHERE <filter>` with the Selection observed as `id`.
fn computed_parent(fields: &[FieldType], id: &str, filter: Expr) -> DagRequest {
    let mut filter = selection(vec![filter]);
    filter.set_executor_id(id.into());
    let id_plus_one = plus_one(column(0, fields), FieldTypeFlag::NOT_NULL.bits());
    dag(
        vec![scan(fields), filter, project(vec![id_plus_one])],
        vec![0],
    )
}

/// The runner's batches for `ROWS` rows: 32 growing by doubling (native
/// BatchExecutorsRunner), as native Selection passes them to the scan.
const RUNNER_BATCHES: [usize; 4] = [32, 64, 128, 256];

/// Without paging the runner grows its batch from 32 to 1024 rows and the
/// resolved Selection asks the scan for it. Under a TiForth Projection the
/// scan hands the integer columns over as a direct page, which the Selection
/// reads for batches above 64 rows, over the mixed v1 and v2 rows of this
/// module.
#[test]
fn resolved_selection_under_projection_reads_the_runner_batches() {
    let fields = fields();
    let id = "resolved Selection under a Projection";
    let watch = crate::tiforth_projection_test::observe(id);
    let (rows, observation) = both(
        computed_parent(&fields, id, mixed_width_filter(&fields)),
        1,
        false,
    );
    assert!(
        !rows.is_empty() && rows.len() < ROWS as usize,
        "{id}: {}",
        rows.len()
    );
    assert!(observation.grants(DIRECT) > 0, "{id}: direct page");
    let trace = watch.trace.lock().unwrap();
    assert_eq!(
        trace.child_demands,
        RUNNER_BATCHES,
        "{id}: {}",
        route(&trace)
    );
}

/// Both paged shapes delegate Selection, and the scan decodes their columns
/// as for an unpaged request: at the root the Selection hands the scan's
/// page to the response encoder, under a Projection the Projection reads it.
#[test]
fn paged_resolved_selection_reads_the_runner_batches_from_scan_pages() {
    let fields = fields();
    let width = fields.len();
    let paging = Some(1024);
    let id = "paged resolved Selection";
    let mut root = selection(vec![mixed_width_filter(&fields)]);
    root.set_executor_id(id.into());
    let request = dag(vec![scan(&fields), root], (0..width as u32).collect());
    let watch = crate::tiforth_projection_test::observe(id);
    let (native, _) = run_with(request.clone(), width, false, paging);
    let (rows, observation) = run_with(request, width, true, paging);
    assert_eq!(rows, native, "{id}");
    assert!(
        !rows.is_empty() && rows.len() < ROWS as usize,
        "{id}: {}",
        rows.len()
    );
    assert!(observation.unwrap().grants(DIRECT) > 0, "{id}: scan page");
    {
        let trace = watch.trace.lock().unwrap();
        assert_eq!(
            trace.child_demands,
            RUNNER_BATCHES,
            "{id}: {}",
            route(&trace)
        );
    }
    drop(watch);
    let parent = format!("{id} under a Projection");
    let mut request = computed_parent(&fields, &parent, mixed_width_filter(&fields));
    let output_id = format!("{parent}/project");
    request.mut_executors()[2].set_executor_id(output_id.clone());
    let output = crate::tiforth_projection_test::observe(&output_id);
    let watch = crate::tiforth_projection_test::observe(&parent);
    let (native, _) = run_with(request.clone(), 1, false, paging);
    let (rows, observation) = run_with(request, 1, true, paging);
    assert_eq!(rows, native, "{parent}");
    assert!(!rows.is_empty(), "{parent}");
    assert!(
        observation.unwrap().grants(DIRECT) > 0,
        "{parent}: scan page"
    );
    let trace = watch.trace.lock().unwrap();
    assert_eq!(
        trace.child_demands,
        RUNNER_BATCHES,
        "{parent}: {}",
        route(&trace)
    );
    assert!(!trace.source_pages.is_empty());
    let projection = output.trace.lock().unwrap();
    assert_eq!(projection.opens.len(), 1);
    assert_eq!(projection.finishes, 1);
}

fn grouped_count_request() -> DagRequest {
    let fields = fields();
    let key = column(1, &fields);
    let mut count = Expr::default();
    count.set_tp(ExprType::Count);
    count.set_children(vec![literal(1)].into());
    count.set_field_type(field(
        FieldTypeTp::LongLong,
        20,
        FieldTypeFlag::UNSIGNED.bits(),
    ));
    let mut agg = Executor::default();
    agg.set_tp(ExecType::TypeAggregation);
    agg.mut_aggregation().mut_group_by().push(key);
    agg.mut_aggregation().mut_agg_func().push(count);
    dag(vec![scan(&fields), agg], vec![1, 0])
}

#[test]
fn tiforth_time_zone_does_not_gate_integer_keys() {
    // A large offset wraps in the native decoder. No integer key reads
    // the result, so it must not affect the route.
    let wrapped = (1_i64 << 32) + 3600;
    for (name, offset) in [
        ("", 0),
        ("", 20_700),
        ("America/New_York", wrapped),
        ("", wrapped),
        ("system", 0),
    ] {
        let mut request = grouped_count_request();
        request.set_time_zone_name(name.to_owned());
        request.set_time_zone_offset(offset);
        let (rows, watch) = both(request, 2, true);
        assert!(rows.len() > 1);
        assert!(watch.grants(DIRECT) > 0, "{name} {offset}");
    }
}

#[test]
fn tiforth_time_zone_errors_at_the_native_request_boundary() {
    for (name, offset) in [("Not/AZone", 0), ("", 86_400)] {
        let mut request = grouped_count_request();
        request.set_time_zone_name(name.to_owned());
        request.set_time_zone_offset(offset);
        let error = |enabled: bool| {
            let (store, range) = storage(&fields());
            BatchExecutorsRunner::from_request::<_, ApiV1>(
                request.clone(),
                vec![range],
                store,
                StubAccessor::none(),
                Deadline::from_now(Duration::from_secs(300)),
                1024,
                false,
                None,
                None,
                None,
                Arc::new(QuotaLimiter::default()),
                enabled.then(|| Arc::new(MemoryQuota::new(usize::MAX / 2))),
            )
            .err()
            .expect("invalid zone")
            .to_string()
        };
        let native = error(false);
        assert!(
            native.contains(if name.is_empty() { "86400" } else { name }),
            "{native}"
        );
        assert_eq!(error(true), native);
    }
}

/// Exercise System in a separate process so other tests keep their own TZ.
#[test]
fn tiforth_time_zone_system_node() {
    const CHILD: &str = "TIFORTH_TEST_SYSTEM_NODE";
    if std::env::var_os(CHILD).is_some() {
        let mut request = grouped_count_request();
        request.set_time_zone_name("System".to_owned());
        request.set_time_zone_offset(20_700);
        let (rows, watch) = both(request, 2, true);
        assert!(rows.len() > 1);
        assert!(watch.grants(DIRECT) > 0);
        return;
    }
    for zone in [
        "America/New_York",
        "Not/AZone",
        "",
        "/usr/share/zoneinfo/America/New_York",
    ] {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("tiforth_time_zone_system_node")
            .env(CHILD, zone)
            .env("TZ", zone)
            .output()
            .unwrap();
        assert!(result.status.success(), "{zone}: {result:?}");
    }
}

/// A grouped COUNT reads its key straight from the row: a TINYINT key with v2
/// payloads of one byte.
#[test]
fn grouped_count_key_from_row_format() {
    let request = grouped_count_request();
    let (rows, watch) = both(request, 2, true);
    assert!(rows.len() > 1);
    assert!(watch.grants(DIRECT) > 0);
}

/// A Selection at the root hands the scan's page to the response encoder:
/// the column it reads is decoded, every other output column is staged and
/// copied from storage, and no integer takes the datum path.
#[test]
fn selection_root_hands_the_scan_page_to_the_encoder() {
    let fields = fields();
    let width = fields.len();
    let request = dag(
        vec![
            scan(&fields),
            selection(vec![call(
                ScalarFuncSig::GtInt,
                column(1, &fields),
                literal(0),
            )]),
        ],
        (0..width as u32).collect(),
    );
    let (rows, watch) = both(request, width, false);
    assert!(!rows.is_empty());
    assert!(watch.grants(DIRECT) > 0);
    assert!(watch.grants(STAGING) > 0);
    assert_eq!(watch.grants(DATUM_VALUES), 0);
}

/// A LIMIT with ties reads its keys only in the pages where it may end. In the
/// others the scan decodes them only for a response that has them.
#[test]
fn a_limit_with_ties_decodes_its_keys_where_it_ends() {
    let fields = fields();
    let request = |count: u64, output: &[u32]| {
        let mut limit = Executor::default();
        limit.set_tp(ExecType::TypeLimit);
        limit.mut_limit().set_limit(count);
        let keys = limit.mut_limit().mut_truncate_key_expr();
        keys.push(column(1, &fields));
        dag(vec![scan(&fields), limit], output.to_vec())
    };
    let all = ROWS as u64 + 1;
    let (every, watch) = both(request(all, &[5, 1]), 2, false);
    assert_eq!(every.len(), ROWS as usize);
    assert!(watch.grants(DIRECT) > 2);
    let (rows, watch) = both(request(all, &[5]), 1, false);
    assert_eq!((rows.len(), watch.grants(DIRECT)), (ROWS as usize, 0));
    let (rows, watch) = both(request(200, &[5]), 1, false);
    assert_eq!(rows.len(), 200);
    let last = watch.grants(DIRECT);
    // The native LIMIT decodes only the last key of the page it ends with and
    // returns NULL for the others: compare with the rows of the whole scan.
    let (rows, watch) = run(request(200, &[5, 1]), 2, true);
    assert_eq!(rows, every[..200]);
    assert!(0 < last && last < watch.unwrap().grants(DIRECT));
}

/// The single switch enables both nodes. A separate, explicitly constructed
/// native reader above the Selection must still receive datum columns: a
/// Selection the runner does not ask for Arrow pages claims nothing.
#[test]
fn native_reader_keeps_datum_columns() {
    let fields = fields();
    let width = fields.len();
    let mut request = dag(
        vec![
            scan(&fields),
            selection(vec![call(
                ScalarFuncSig::GtInt,
                column(1, &fields),
                literal(0),
            )]),
            project(all_columns(&fields)),
        ],
        (0..width as u32).collect(),
    );
    let (native, direct) = both(request.clone(), width, false);
    assert!(!native.is_empty());
    assert!(direct.grants(DIRECT) > 0);

    // Exercise the mixed reader contract without a second routing switch.
    let mut parent = request.mut_executors().pop().unwrap().take_projection();
    let quota = Arc::new(MemoryQuota::new(usize::MAX / 2));
    let watch = observe_first_page(&quota);
    let (store, range) = storage(&fields);
    let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
        request.clone(),
        vec![range],
        store,
        StubAccessor::none(),
        Deadline::from_now(Duration::from_secs(300)),
        1024,
        false,
        None,
        None,
        None,
        Arc::new(QuotaLimiter::default()),
        TiforthOptions {
            quota: Some(quota.clone().into()),
            ..TiforthOptions::default()
        },
    )
    .unwrap();
    // The runner's tree routes the Selection's pages to its encoder. Build
    // the Selection again without that request, under the native reader.
    let (store, range) = storage(&fields);
    let selection = build_executors::<_, ApiV1>(
        request.take_executors().into(),
        &[],
        store,
        StubAccessor::none(),
        vec![range],
        runner.config.clone(),
        false,
        TiforthOptions {
            quota: Some(quota.clone().into()),
            ..TiforthOptions::default()
        },
    )
    .unwrap();
    runner.out_most_executor = Box::new(
        BatchProjectionExecutor::new(runner.config.clone(), selection, parent.take_exprs().into())
            .unwrap(),
    );
    let (response, _) = block_on(runner.handle_request()).unwrap();
    assert!(!response.has_error());
    drop(runner);
    let mut rows = vec![];
    for chunk in response.get_chunks() {
        let mut data = chunk.get_rows_data();
        rows.extend(
            datum::decode(&mut data)
                .unwrap()
                .chunks_exact(width)
                .map(<[Datum]>::to_vec),
        );
    }
    assert_eq!(rows, native);
    assert_eq!(watch.grants(DIRECT), 0);
    assert!(watch.grants(DATUM_VALUES) > 0);
    assert_eq!(quota.in_use(), 0);
}

/// A row v2 integer payload of an invalid width fails the scan with the
/// error the datum path reports.
#[test]
fn invalid_payload_width_fails_as_native() {
    let fields = fields();
    let width = fields.len();
    let request = dag(
        vec![scan(&fields), project(all_columns(&fields))],
        (0..width as u32).collect(),
    );
    // One v2 row: the TINYINT column (id 2) holds a three-byte payload.
    let row = vec![
        0x80, 0x00, // version, small row
        0x01, 0x00, // one non-NULL column
        0x00, 0x00, // no NULL column
        0x02, // its id
        0x03, 0x00, // end offset of its value
        0x01, 0x02, 0x03,
    ];
    let error = |tiforth: bool| {
        outcome(
            &request,
            vec![(table::encode_row_key(TABLE, 1), row.clone())],
            tiforth,
        )
        .expect_err("the invalid payload must fail")
    };
    let native = error(false);
    assert!(
        native.contains("Failed to decode row v2 data as i64"),
        "{native}"
    );
    assert_eq!(error(true), native);
}

/// Runs `request` over `entries` with the TiForth endpoint switch
/// enabled, giving the result rows or the error message.
fn outcome(
    request: &DagRequest,
    entries: Vec<(Vec<u8>, Vec<u8>)>,
    tiforth: bool,
) -> std::result::Result<Vec<Datum>, String> {
    outcome_with(request, entries, tiforth, None)
}

fn outcome_with(
    request: &DagRequest,
    entries: Vec<(Vec<u8>, Vec<u8>)>,
    tiforth: bool,
    paging: Option<u64>,
) -> std::result::Result<Vec<Datum>, String> {
    let quota = Arc::new(MemoryQuota::new(usize::MAX / 2));
    let options = TiforthOptions {
        quota: tiforth.then(|| quota.clone().into()),
        ..TiforthOptions::default()
    };
    let mut range = KeyRange::default();
    range.set_start(table::encode_row_key(TABLE, i64::MIN));
    range.set_end(table::encode_row_key(TABLE, i64::MAX));
    let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
        request.clone(),
        vec![range],
        FixtureStorage::from(entries),
        StubAccessor::none(),
        Deadline::from_now(Duration::from_secs(300)),
        1024,
        false,
        paging,
        None,
        None,
        Arc::new(QuotaLimiter::default()),
        options,
    )
    .unwrap();
    let result = match block_on(runner.handle_request()) {
        Ok((response, _)) if response.has_error() => Err(format!("{:?}", response.get_error())),
        Ok((response, _)) => {
            let mut rows = vec![];
            for chunk in response.get_chunks() {
                let mut data = chunk.get_rows_data();
                rows.extend(datum::decode(&mut data).unwrap());
            }
            Ok(rows)
        }
        Err(e) => Err(format!("{e:?}")),
    };
    drop(runner);
    assert_eq!(quota.in_use(), 0);
    result
}

/// Native LazyBatchColumn::ensure_decoded touches only the physical
/// rows selected at the first use. Repeating the reference forces
/// expression evaluation even for a projection of bare columns.
#[test]
fn corrupt_v1_datum_is_decoded_only_on_surviving_rows() {
    let fields = fields();
    let request = dag(
        vec![
            scan(&fields),
            selection(vec![call(
                ScalarFuncSig::GtInt,
                column(1, &fields),
                literal(0),
            )]),
            project(vec![column(2, &fields)]),
        ],
        vec![0],
    );
    let mut ctx = EvalContext::default();
    // v1 rows of the TINYINT (id 2) and SMALLINT UNSIGNED (id 3) columns.
    let mut v1 = |handle: i64, datums: Vec<Datum>| {
        let value = table::encode_row(&mut ctx, datums, &[2, 3]).unwrap();
        (table::encode_row_key(TABLE, handle), value)
    };
    let entries = vec![
        v1(1, vec![Datum::I64(5), Datum::U64(7)]),
        // Filtered out (TINYINT -1), its SMALLINT holds a bytes datum.
        v1(2, vec![Datum::I64(-1), Datum::Bytes(b"x".to_vec())]),
    ];
    assert_eq!(
        outcome(&request, entries.clone(), false),
        Ok(vec![Datum::U64(7)])
    );
    assert_eq!(outcome(&request, entries, true), Ok(vec![Datum::U64(7)]));
    let mut request = request;
    request.mut_executors()[2] = project(vec![column(2, &fields), column(2, &fields)]);
    for keep in [false, true] {
        let entries = vec![
            v1(1, vec![Datum::I64(5), Datum::U64(7)]),
            v1(
                2,
                vec![
                    Datum::I64(if keep { 1 } else { -1 }),
                    Datum::Bytes(b"x".to_vec()),
                ],
            ),
        ];
        let native = outcome(&request, entries.clone(), false);
        assert_eq!(outcome(&request, entries, true), native);
        if keep {
            let error = native.unwrap_err();
            assert!(
                error.contains("Unsupported datum flag 2 for Int vector"),
                "{error}"
            );
        } else {
            assert_eq!(native, Ok(vec![Datum::U64(7)]));
        }
    }
}

/// The catalog Selection under the host replay's
/// selection/where_computed_parent: `SELECT id + 1 FROM t
/// WHERE a < b` over two nullable BIGINT columns and the handle, every row
/// in the v2 format. The runner's batches grow past 64 rows and the scan
/// hands `a`, `b` and `id` over as a direct page with empty native entries,
/// paged or not; the Selection must not decode those entries for a batch
/// above 64 rows (it once failed the batch and returned no rows). Both
/// Selection and its optional Projection parent still run on TiForth.
#[test]
fn bigint_comparison_under_a_projection_reads_batches_above_64_rows() {
    let pk = 2 | FieldTypeFlag::NOT_NULL.bits();
    let fields = vec![
        field(FieldTypeTp::LongLong, 20, pk),
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
    ];
    let mut ctx = EvalContext::default();
    let entries: Vec<_> = (0..300i64)
        .map(|i| {
            let a = (i % 7 != 3).then_some((i * 7) % 11 - 5);
            let b = (i % 5 != 2).then_some((i * 3) % 13 - 6);
            let mut value = vec![];
            value
                .write_row(
                    &mut ctx,
                    vec![
                        Column::new(2, ScalarValue::Int(a)),
                        Column::new(3, ScalarValue::Int(b)),
                    ],
                )
                .unwrap();
            (table::encode_row_key(TABLE, i + 1), value)
        })
        .collect();
    for (paging, parent) in [
        (None, true),
        (None, false),
        (Some(1024), true),
        (Some(1024), false),
    ] {
        let id = format!("bigint a < b: paging {paging:?}, projection parent {parent}");
        let mut filter = selection(vec![call(
            ScalarFuncSig::LtInt,
            column(1, &fields),
            column(2, &fields),
        )]);
        filter.set_executor_id(id.clone());
        let request = if parent {
            let id_plus_one = plus_one(column(0, &fields), FieldTypeFlag::NOT_NULL.bits());
            dag(
                vec![scan(&fields), filter, project(vec![id_plus_one])],
                vec![0],
            )
        } else {
            dag(vec![scan(&fields), filter], vec![0, 1, 2])
        };
        let watch = crate::tiforth_projection_test::observe(&id);
        let native = outcome_with(&request, entries.clone(), false, paging);
        let rows = native.as_ref().map_or(0, Vec::len);
        assert!(rows > 64, "{id}: {native:?}");
        assert_eq!(
            outcome_with(&request, entries.clone(), true, paging),
            native,
            "{id}"
        );
        // The disabled and enabled runs share the same Selection probe.
        let trace = watch.trace.lock().unwrap();
        assert_eq!(trace.native, 1);
        assert_eq!(trace.opens.len(), 1);
        assert!(!trace.source_pages.is_empty(), "{id}: {}", route(&trace));
        assert_eq!(
            trace.child_demands,
            RUNNER_BATCHES,
            "{id}: {}",
            route(&trace)
        );
    }
}

/// Run `request` page by page (paging size `paging`, or one unpaged request)
/// until it fails: the encoded rows of every page that completed, and the
/// failing page's error. A failing page returns no response, so it delivers
/// no rows.
fn pages_until_error(
    request: &DagRequest,
    tiforth: bool,
    paging: Option<u64>,
) -> (Vec<Vec<Vec<u8>>>, String) {
    let fields = fields();
    let quota = Arc::new(MemoryQuota::new(usize::MAX / 2));
    let (_, mut range) = storage(&fields);
    let mut pages = vec![];
    loop {
        let (store, _) = storage(&fields);
        let mut runner = BatchExecutorsRunner::from_request::<_, ApiV1>(
            request.clone(),
            vec![range.clone()],
            store,
            StubAccessor::none(),
            Deadline::from_now(Duration::from_secs(300)),
            1024,
            false,
            paging,
            None,
            None,
            Arc::new(QuotaLimiter::default()),
            TiforthOptions {
                quota: tiforth.then(|| quota.clone().into()),
                ..TiforthOptions::default()
            },
        )
        .unwrap();
        match block_on(runner.handle_request()) {
            Ok((response, resume)) => {
                assert!(!response.has_error(), "{:?}", response.get_error());
                pages.push(
                    response
                        .get_chunks()
                        .iter()
                        .map(|chunk| chunk.get_rows_data().to_vec())
                        .collect(),
                );
                let scanned = resume.expect("the statement fails before the last page");
                range.set_start(scanned.upper_exclusive);
            }
            Err(error) => return (pages, error.to_string()),
        }
    }
}

/// Rows before an evaluation error at a pushed-down host (TiForth #237,
/// `docs/requirements.md`: the coprocessor response and paging decide what
/// the client receives). `handle + c` overflows BIGINT first on row 200
/// (handle 50000), so an unpaged request returns an error and no rows, with
/// TiForth off and on. Paged by 64 rows, the pages before the failing one
/// hold whole pages of rows from row 0, complete and byte-identical in both
/// arms, and the page holding row 200 is an error with no rows in both
/// arms. Only a single response is all or
/// nothing; a paged statement keeps its earlier pages (#refine:#237
/// msg=7659f67d).
#[test]
fn an_error_response_carries_no_rows_and_earlier_pages_stay_complete() {
    let fields = fields();
    let failing: i64 = 200;
    let handle = failing * 1000 - 150_000;
    let sum = call(
        ScalarFuncSig::PlusInt,
        column(0, &fields),
        literal(i64::MAX - handle + 1),
    );
    let request = dag(
        vec![scan(&fields), project(vec![column(0, &fields), sum])],
        vec![0, 1],
    );
    for paging in [None, Some(64)] {
        let (native, native_error) = pages_until_error(&request, false, paging);
        let (tiforth, tiforth_error) = pages_until_error(&request, true, paging);
        for error in [&native_error, &tiforth_error] {
            assert!(
                error.contains("BIGINT value is out of range"),
                "{paging:?}: {error}"
            );
        }
        assert_eq!(tiforth, native, "{paging:?}");
        let data = native.concat().concat();
        let decoded = datum::decode(&mut data.as_slice()).unwrap();
        assert_eq!(decoded.len() % 2, 0, "{paging:?}");
        let delivered = decoded.len() / 2;
        if paging.is_some() {
            assert!(
                delivered > 0 && delivered <= failing as usize && delivered % 64 == 0,
                "{paging:?}: {delivered} rows before the failing page"
            );
        } else {
            assert_eq!(delivered, 0, "{paging:?}");
        }
    }
}
