// CONCAT (#refine:#76) through the real unary coprocessor endpoint, with the
// TiForth switch off and on. Kept on this branch for reuse by #refine:#83;
// its "no max_allowed_packet declines" expectation predates the ruling that
// a missing value means no limit, so update it before use. TiDB never sends `max_allowed_packet` to
// TiKV (Go 455ad14a ConstructDAGReq), so a request without it is the real
// traffic and one with it (1024) is constructed to prove the routed path.
//
// Subjects, over VARCHAR utf8mb4_bin `a`, `b` and VARBINARY `vb`, with the
// field types Go 455ad14a plans (tidb/testdata/concat-go.json):
//   text           Projection CONCAT(a, b)
//   binary         Projection CONCAT(vb, a)          (binary result)
//   null_constant  Projection CONCAT(a, NULL)        (typed NULL constant)
//   is_null        Projection CONCAT(a, b) IS NULL   (one tree, StringIsNull)
//   is_null_filter Selection  CONCAT(a, b) IS NULL
// Row 4 concatenates to exactly 1024 bytes and row 5 to 1025.
//
// The limit model `go_concat` is first checked against every captured Go
// 455ad14a case at 1024 (concat-packet-go.json); the expectations below
// come from it.
//
// Expected, per request:
// - off: native, no binding; native CONCAT has no length limit.
// - on, no max_allowed_packet: the binding declines with
//   Decline::Statement("max_allowed_packet"), the native plan runs, rows equal
//   off.
// - on, max_allowed_packet 1024: one TiForth open, nothing native. Rows follow
//   Go builtinConcatSig at 1024: an overflowing row is NULL with one 1301
//   warning (TruncateAsWarning), or the request fails with 1301 (strict).
//   Rows that do not overflow equal off; the overflowing row differs from
//   native, which is TiKV's own gap to Go (#refine:#82).
#[test]
fn tiforth_concat_through_endpoint() {
    use codec::prelude::NumberEncoder;
    use tidb_query_datatype::{
        FieldTypeFlag, FieldTypeTp,
        codec::{
            datum::Datum,
            datum_codec::EvaluableDatumEncoder,
            table::{encode_row, encode_row_key},
        },
        expr::EvalContext,
    };
    use tidb_query_executors::tiforth_projection_test::{native_selections, observe};
    use tikv_util::config::ReadableSize;
    use tipb::{
        ColumnInfo, EncodeType, ExecType, ExprType, FieldType, ScalarFuncSig, SelectResponse,
    };

    use crate::storage::txn::tests::{must_commit, must_prewrite_put};

    const UTF8MB4_BIN: i32 = -46;
    const BINARY: i32 = -63;
    const TRUNCATE_AS_WARNING: u64 = 2;
    const LIMIT: u64 = 1024;
    const DECLINE: &str = "statement value max_allowed_packet is not representable";

    fn column(id: i64, kind: FieldTypeTp, width: i32, collation: i32, flag: u32) -> ColumnInfo {
        let mut c = ColumnInfo::default();
        c.set_column_id(id);
        c.set_tp(kind as i32);
        c.set_column_len(width);
        c.set_decimal(0);
        c.set_collation(collation);
        c.set_flag(flag as i32);
        c
    }

    fn field(tp: FieldTypeTp, flag: u32, flen: i32, decimal: i32, binary: bool) -> FieldType {
        let mut f = FieldType::default();
        f.set_tp(tp as i32);
        f.set_flag(flag);
        f.set_flen(flen);
        f.set_decimal(decimal);
        if binary {
            f.set_collate(BINARY);
            f.set_charset("binary".into());
        } else {
            f.set_collate(UTF8MB4_BIN);
            f.set_charset("utf8mb4".into());
        }
        f
    }

    fn slot(index: i64, field: &FieldType) -> Expr {
        let mut value = Vec::new();
        value.write_i64(index).unwrap();
        let mut node = Expr::default();
        node.set_tp(ExprType::ColumnRef);
        node.set_val(value);
        node.set_field_type(field.clone());
        node
    }

    fn call(sig: ScalarFuncSig, ty: FieldType, children: Vec<Expr>) -> Expr {
        let mut node = Expr::default();
        node.set_tp(ExprType::ScalarFunc);
        node.set_sig(sig);
        node.set_field_type(ty);
        node.set_children(children.into());
        node
    }

    // Go CONCAT: a NULL operand ends the call without a report; otherwise
    // the call overflows once the accumulated length passes the limit.
    fn go_concat(args: &[Option<&[u8]>], limit: Option<usize>) -> (Option<Vec<u8>>, bool) {
        let mut out = Vec::new();
        for arg in args {
            let Some(arg) = arg else {
                return (None, false);
            };
            if limit.is_some_and(|limit| out.len() + arg.len() > limit) {
                return (None, true);
            }
            out.extend_from_slice(arg);
        }
        (Some(out), false)
    }

    // `go_concat` is pinned to Go 455ad14a: every case of the captured
    // builtinConcatSig at max_allowed_packet 1024 (tiforth
    // tests/host-parity/host-tests/go_sql/concat-packet-go.json, copied next
    // to this file) gives the same value and the same report.
    {
        let report: serde_json::Value =
            serde_json::from_str(include_str!("concat-packet-go.json")).unwrap();
        assert_eq!(report["go_tidb"], "455ad14a07c916a0bff17a1eaa880d9fc6a71427");
        assert_eq!(report["eval_context"]["max_allowed_packet"], LIMIT);
        let cases = report["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 45);
        for case in cases {
            let label = format!("{}/{}", case["id"].as_str().unwrap(), case["flags"].as_str().unwrap());
            let args: Vec<Option<Vec<u8>>> = case["operands"]
                .as_array()
                .unwrap()
                .iter()
                .map(|operand| {
                    (!operand["null"].as_bool().unwrap_or(false)).then(|| {
                        operand["unit"]
                            .as_str()
                            .unwrap()
                            .repeat(operand["repeat"].as_u64().unwrap() as usize)
                            .into_bytes()
                    })
                })
                .collect();
            let refs: Vec<_> = args.iter().map(|arg| arg.as_deref()).collect();
            let (value, over) = go_concat(&refs, Some(LIMIT as usize));
            let reported = !case["error"].is_null() || !case["warnings"].as_array().unwrap().is_empty();
            assert_eq!(over, reported, "{label}: report");
            if !case["error"].is_null() {
                assert_eq!(case["flags"], "strict", "{label}");
                assert_eq!(case["error"]["code"], 1301, "{label}");
                continue;
            }
            if case["outer"] == "isnull" {
                assert_eq!(case["int"].as_i64(), Some(i64::from(value.is_none())), "{label}");
            } else {
                let go = case["hex"].as_str().map(|hex| hex::decode(hex).unwrap());
                assert_eq!(value, go, "{label}: value");
            }
        }
    }

    let mut handle = column(1, FieldTypeTp::LongLong, 20, BINARY, FieldTypeFlag::NOT_NULL.bits());
    handle.set_pk_handle(true);
    let columns = vec![
        handle,
        column(2, FieldTypeTp::VarChar, 600, UTF8MB4_BIN, 0),
        column(3, FieldTypeTp::VarChar, 600, UTF8MB4_BIN, 0),
        column(4, FieldTypeTp::VarChar, 16, BINARY, FieldTypeFlag::BINARY.bits()),
    ];
    let handle_field = native_selections::field_type_from_column_info(&columns[0]);
    // Go 455ad14a: VARCHAR(600) utf8mb4_bin, VARBINARY(16).
    let text_field = field(FieldTypeTp::VarChar, 0, 600, 0, false);
    let binary_field = field(FieldTypeTp::VarChar, FieldTypeFlag::BINARY.bits(), 16, 0, true);
    let a = || slot(1, &text_field);
    let b = || slot(2, &text_field);
    let vb = || slot(3, &binary_field);
    let null_constant = || {
        let mut node = Expr::default();
        node.set_tp(ExprType::Null);
        node.set_field_type(text_field.clone());
        node
    };
    // concatFunctionClass: VAR_STRING, flen the operands' sum, decimal -1;
    // binary when any operand is binary.
    let concat = |children: Vec<Expr>, flen: i32, binary: bool| {
        let flag = if binary { FieldTypeFlag::BINARY.bits() } else { 0 };
        call(
            ScalarFuncSig::Concat,
            field(FieldTypeTp::VarString, flag, flen, -1, binary),
            children,
        )
    };
    // isNullFunctionClass: LONGLONG, flen 1, NOT_NULL | BINARY | IS_BOOLEAN.
    let is_null = |child: Expr| {
        call(
            ScalarFuncSig::StringIsNull,
            field(
                FieldTypeTp::LongLong,
                (FieldTypeFlag::NOT_NULL | FieldTypeFlag::BINARY | FieldTypeFlag::IS_BOOLEAN)
                    .bits(),
                1,
                0,
                true,
            ),
            vec![child],
        )
    };

    let long = |unit: u8, n: usize| vec![unit; n];
    // (a, b, vb) per row; handles 1..=6.
    let rows: Vec<[Option<Vec<u8>>; 3]> = vec![
        [Some(b"ab".to_vec()), Some(b"cd".to_vec()), Some(vec![0x00, 0xff])],
        [None, Some(b"x".to_vec()), None],
        [Some(Vec::new()), Some("é".as_bytes().to_vec()), Some(Vec::new())],
        // Exactly the limit.
        [Some(long(b'a', 512)), Some(long(b'b', 512)), Some(b"a".to_vec())],
        // One byte over.
        [Some(long(b'a', 512)), Some(long(b'b', 513)), Some(vec![0x61])],
        [Some(b"x".to_vec()), None, Some(vec![0x61])],
    ];

    const TABLE: i64 = 1376;
    let mut engine = TestEngineBuilder::new().build().unwrap();
    for (index, values) in rows.iter().enumerate() {
        let key = encode_row_key(TABLE, index as i64 + 1);
        let datums = values
            .iter()
            .map(|value| value.clone().map_or(Datum::Null, Datum::Bytes))
            .collect();
        let record = encode_row(&mut EvalContext::default(), datums, &[2, 3, 4]).unwrap();
        must_prewrite_put(&mut engine, &key, &record, &key, 10);
        must_commit(&mut engine, &key, 10, 20);
    }
    let read_pool = ReadPool::from(build_read_pool_for_test(
        &CoprReadPoolConfig::default_for_test(),
        engine,
    ));

    // (label, stage, expression, operands of each row's CONCAT)
    type Operands = fn(&[Option<Vec<u8>>; 3]) -> Vec<Option<Vec<u8>>>;
    let cases: Vec<(&str, &str, Expr, Operands, bool)> = vec![
        ("text", "projection", concat(vec![a(), b()], 1200, false),
            |r| vec![r[0].clone(), r[1].clone()], false),
        ("binary", "projection", concat(vec![vb(), a()], 616, true),
            |r| vec![r[2].clone(), r[0].clone()], false),
        ("null_constant", "projection", concat(vec![a(), null_constant()], 1200, false),
            |r| vec![r[0].clone(), None], false),
        ("is_null", "projection", is_null(concat(vec![a(), b()], 1200, false)),
            |r| vec![r[0].clone(), r[1].clone()], true),
        ("is_null_filter", "selection", is_null(concat(vec![a(), b()], 1200, false)),
            |r| vec![r[0].clone(), r[1].clone()], true),
    ];

    let mut failures = Vec::new();
    for (label, stage, expression, operands, outer_is_null) in &cases {
        for (packet, flags) in [
            (None, TRUNCATE_AS_WARNING),
            (None, 0),
            (Some(LIMIT), TRUNCATE_AS_WARNING),
            (Some(LIMIT), 0),
        ] {
            let mode = format!(
                "{}/{}",
                packet.map_or("no_packet".to_string(), |p| format!("packet_{p}")),
                if flags == 0 { "strict" } else { "truncate_as_warning" }
            );
            let id = format!("concat-{label}-{stage}");
            let mut dag = DagRequest::default();
            dag.set_flags(flags);
            dag.set_max_warning_count(64);
            if let Some(packet) = packet {
                dag.set_max_allowed_packet(packet);
            }
            let mut scan = Executor::default();
            scan.set_tp(ExecType::TypeTableScan);
            scan.mut_tbl_scan().set_table_id(TABLE);
            scan.mut_tbl_scan().set_columns(columns.clone().into());
            dag.mut_executors().push(scan);
            if *stage == "projection" {
                let mut project = Executor::default();
                project.set_tp(ExecType::TypeProjection);
                project.set_executor_id(id.clone());
                project
                    .mut_projection()
                    .set_exprs(vec![slot(0, &handle_field), expression.clone()].into());
                dag.mut_executors().push(project);
                dag.set_output_offsets(vec![0, 1]);
            } else {
                let mut select = Executor::default();
                select.set_tp(ExecType::TypeSelection);
                select.set_executor_id(id.clone());
                select
                    .mut_selection()
                    .set_conditions(vec![expression.clone()].into());
                dag.mut_executors().push(select);
                dag.set_output_offsets(vec![0]);
            }
            dag.set_encode_type(EncodeType::TypeDefault);
            dag.set_collect_execution_summaries(true);
            let mut request = coppb::Request::default();
            request
                .mut_context()
                .set_isolation_level(IsolationLevel::Si);
            request.set_tp(REQ_TYPE_DAG);
            request.set_start_ts(100);
            request.set_data(dag.write_to_bytes().unwrap());
            let mut range = coppb::KeyRange::default();
            range.set_start(encode_row_key(TABLE, 1));
            range.set_end(encode_row_key(TABLE, 7));
            request.mut_ranges().push(range);

            // Expected rows and the overflowing handles, with and without the
            // limit applied.
            let expect = |limit: Option<usize>| {
                let mut data = Vec::new();
                let mut overflowed = Vec::new();
                for (row, values) in rows.iter().enumerate() {
                    let args = operands(values);
                    let refs: Vec<_> = args.iter().map(|arg| arg.as_deref()).collect();
                    let (value, over) = go_concat(&refs, limit);
                    if over {
                        overflowed.push(row + 1);
                    }
                    // The response's row datums: INT_FLAG integers and
                    // compact bytes (EvaluableDatumEncoder), not key encoding.
                    if *stage == "selection" && value.is_some() {
                        continue;
                    }
                    data.write_evaluable_datum_int(row as i64 + 1, false).unwrap();
                    match (*stage, *outer_is_null) {
                        ("selection", _) => {}
                        (_, true) => data
                            .write_evaluable_datum_int(i64::from(value.is_none()), false)
                            .unwrap(),
                        _ => match value {
                            Some(bytes) => data.write_evaluable_datum_bytes(&bytes).unwrap(),
                            None => data.write_evaluable_datum_null().unwrap(),
                        },
                    }
                }
                (data, overflowed)
            };
            let (native_rows, _) = expect(None);
            let (limited_rows, overflowed) = expect(Some(LIMIT as usize));

            for enabled in [false, true] {
                let _encoder = observe(&id);
                let stages = if *stage == "projection" {
                    native_selections::observe_with_projection(dag.get_executors())
                } else {
                    native_selections::observe(dag.get_executors())
                };
                let endpoint = Endpoint::<RocksEngine>::new(
                    &Config {
                        end_point_enable_tiforth_projection: enabled && *stage == "projection",
                        end_point_enable_tiforth_selection: enabled && *stage == "selection",
                        end_point_tiforth_task_count: tiforth_test_task_count(),
                        end_point_memory_quota: ReadableSize(64 << 20),
                        ..Config::default()
                    },
                    read_pool.handle(),
                    ConcurrencyManager::new_for_test(1.into()),
                    ResourceTagFactory::new_for_test(),
                    Arc::new(QuotaLimiter::default()),
                    None,
                );
                let outer =
                    block_on(endpoint.parse_and_handle_unary_request(request.clone(), None));
                let response: SelectResponse =
                    protobuf::parse_from_bytes(outer.get_data()).unwrap_or_default();
                let actual = response
                    .get_chunks()
                    .iter()
                    .flat_map(|chunk| chunk.get_rows_data().iter().copied())
                    .collect::<Vec<_>>();
                let warnings: Vec<_> = response
                    .get_warnings()
                    .iter()
                    .map(|w| (w.get_code(), w.get_msg().to_string()))
                    .collect();
                let [(1, observed)] = stages.stages.as_slice() else {
                    panic!("{id}: expected one observed stage at ordinal one");
                };
                let trace = observed.trace.lock().unwrap();
                let route = if trace.opens.is_empty() {
                    "native"
                } else {
                    "tiforth"
                };
                let error = (
                    response.get_error().get_code(),
                    response.get_error().get_msg().to_string(),
                    outer.get_other_error().to_string(),
                );
                eprintln!(
                    "CONCAT_TIKV case={label} stage={stage} mode={mode} tiforth_switch={enabled} route={route} native={} opens={} bind_attempts={} decline={:?} rows_native={} rows_limited={} warnings={warnings:?} error={error:?}",
                    trace.native,
                    trace.opens.len(),
                    trace.bind_attempts,
                    trace.catalog_decline,
                    actual == native_rows,
                    actual == limited_rows,
                );
                let mut fail = |what: String| failures.push(format!("{id} {mode} on={enabled}: {what}"));
                if outer.has_region_error() {
                    fail(format!("region error {outer:?}"));
                }
                if endpoint.memory_quota_for_test().in_use() != 0 {
                    fail("memory quota not released".into());
                }
                let routed = enabled && packet.is_some();
                if !routed {
                    // Native: off, or on and declined for the missing value.
                    if route != "native" || trace.native == 0 && enabled {
                        fail(format!("route {route}, native {}", trace.native));
                    }
                    if !enabled && trace.bind_attempts != 0 {
                        fail(format!("off bound {} calls", trace.bind_attempts));
                    }
                    if enabled && trace.catalog_decline.as_deref() != Some(DECLINE) {
                        fail(format!("decline {:?}", trace.catalog_decline));
                    }
                    if actual != native_rows || !warnings.is_empty() || error != (0, String::new(), String::new()) {
                        fail(format!("native rows {actual:02x?} warnings {warnings:?} error {error:?}"));
                    }
                    continue;
                }
                if route != "tiforth" || trace.native != 0 || trace.opens.len() != 1 {
                    fail(format!("route {route}, native {}, opens {}", trace.native, trace.opens.len()));
                }
                let message =
                    "Result of concat() was larger than max_allowed_packet (1024) - truncated";
                if flags == 0 && !overflowed.is_empty() {
                    // Strict: the request fails with 1301.
                    if error.0 != 1301 || error.1 != message {
                        fail(format!("strict error {error:?}"));
                    }
                } else {
                    let expected: Vec<_> =
                        overflowed.iter().map(|_| (1301, message.to_string())).collect();
                    if actual != limited_rows || warnings != expected || error.0 != 0 {
                        fail(format!("rows {actual:02x?} warnings {warnings:?} error {error:?}"));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
