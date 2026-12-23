// JSON_UNQUOTE through the real unary coprocessor endpoint with the TiForth
// switch off and on (#refine:#76, #refine:#88). TiKV cannot render the
// failures TiForth's JSON_UNQUOTE produces: the 3140 report for an invalid
// quoted document and InvalidJsonUnicode for a lone surrogate escape. Before
// this decline both failed the request with a TiForth kernel error instead of
// native TiKV's JSON error. The binding now declines JsonUnquoteSig, so with
// the switch on the plan is native and every response equals the switch off,
// valid and invalid inputs, strict and truncating. Each input is its own
// one-row request over VARCHAR(600) utf8mb4_bin `a`, with the field types Go
// 455ad14a plans (jsonUnquoteFunctionClass: VAR_STRING, the operand's flen,
// BINARY flag).
#[test]
fn tiforth_json_unquote_declines_to_native() {
    use codec::prelude::NumberEncoder;
    use tidb_query_datatype::{
        FieldTypeFlag, FieldTypeTp,
        codec::{
            datum::Datum,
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
    fn field(tp: FieldTypeTp, flag: u32, flen: i32, decimal: i32) -> FieldType {
        let mut f = FieldType::default();
        f.set_tp(tp as i32);
        f.set_flag(flag);
        f.set_flen(flen);
        f.set_decimal(decimal);
        f.set_collate(UTF8MB4_BIN);
        f.set_charset("utf8mb4".into());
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

    let mut handle = column(
        1,
        FieldTypeTp::LongLong,
        20,
        BINARY,
        FieldTypeFlag::NOT_NULL.bits(),
    );
    handle.set_pk_handle(true);
    let columns = vec![handle, column(2, FieldTypeTp::VarChar, 600, UTF8MB4_BIN, 0)];
    let handle_field = native_selections::field_type_from_column_info(&columns[0]);
    let text_field = field(FieldTypeTp::VarChar, 0, 600, 0);
    let mut unquote = Expr::default();
    unquote.set_tp(ExprType::ScalarFunc);
    unquote.set_sig(ScalarFuncSig::JsonUnquoteSig);
    unquote.set_field_type(field(
        FieldTypeTp::VarString,
        FieldTypeFlag::BINARY.bits(),
        600,
        -1,
    ));
    unquote.set_children(vec![slot(1, &text_field)].into());

    // (label, a)
    let inputs: Vec<(&str, &[u8])> = vec![
        ("valid", b"\"abc\""),
        ("unquoted", b"abc"),
        ("bad_hex_escape", b"\"\\uzzzz\""),
        ("lone_surrogate", b"\"\\ud800\""),
        ("trailing", b"\"a\"b\""),
    ];
    const TABLE: i64 = 1377;
    let mut engine = TestEngineBuilder::new().build().unwrap();
    for (index, (_, value)) in inputs.iter().enumerate() {
        let key = encode_row_key(TABLE, index as i64 + 1);
        let record = encode_row(
            &mut EvalContext::default(),
            vec![Datum::Bytes(value.to_vec())],
            &[2],
        )
        .unwrap();
        must_prewrite_put(&mut engine, &key, &record, &key, 10);
        must_commit(&mut engine, &key, 10, 20);
    }
    let read_pool = ReadPool::from(build_read_pool_for_test(
        &CoprReadPoolConfig::default_for_test(),
        engine,
    ));
    let mut failures = Vec::new();
    for (index, (label, _)) in inputs.iter().enumerate() {
        for flags in [0u64, 2] {
            let mut responses = Vec::new();
            let id = format!("json-unquote-{label}");
            let mut dag = DagRequest::default();
            dag.set_flags(flags);
            dag.set_max_warning_count(64);
            let mut scan = Executor::default();
            scan.set_tp(ExecType::TypeTableScan);
            scan.mut_tbl_scan().set_table_id(TABLE);
            scan.mut_tbl_scan().set_columns(columns.clone().into());
            dag.mut_executors().push(scan);
            let mut project = Executor::default();
            project.set_tp(ExecType::TypeProjection);
            project.set_executor_id(id.clone());
            project
                .mut_projection()
                .set_exprs(vec![slot(0, &handle_field), unquote.clone()].into());
            dag.mut_executors().push(project);
            dag.set_output_offsets(vec![0, 1]);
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
            range.set_start(encode_row_key(TABLE, index as i64 + 1));
            range.set_end(encode_row_key(TABLE, index as i64 + 2));
            request.mut_ranges().push(range);
            for enabled in [false, true] {
                let _encoder = observe(&id);
                let stages = native_selections::observe_with_projection(dag.get_executors());
                let endpoint = Endpoint::<RocksEngine>::new(
                    &Config {
                        end_point_enable_tiforth: enabled,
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
                let rows: Vec<u8> = response
                    .get_chunks()
                    .iter()
                    .flat_map(|chunk| chunk.get_rows_data().iter().copied())
                    .collect();
                let warnings: Vec<_> = response
                    .get_warnings()
                    .iter()
                    .map(|w| (w.get_code(), w.get_msg().to_string()))
                    .collect();
                let [(1, observed)] = stages.stages.as_slice() else {
                    panic!("{id}: expected one observed stage at ordinal one");
                };
                let trace = observed.trace.lock().unwrap();
                eprintln!(
                    "JSONU_TIKV input={label} flags={flags} tiforth_switch={enabled} route={} native={} opens={} bind_attempts={} decline={:?} rows={} warnings={warnings:?} error=({}, {:?}) other={:?} region_error={}",
                    if trace.opens.is_empty() {
                        "native"
                    } else {
                        "tiforth"
                    },
                    trace.native,
                    trace.opens.len(),
                    trace.bind_attempts,
                    trace.catalog_decline,
                    hex::encode(&rows),
                    response.get_error().get_code(),
                    response.get_error().get_msg(),
                    outer.get_other_error(),
                    outer.has_region_error(),
                );
                if outer.has_region_error() || !trace.opens.is_empty() || trace.native != 1 {
                    failures.push(format!("{id} flags {flags} on={enabled}: route"));
                }
                let expected_decline = enabled
                    .then(|| "TiKV cannot render the failures of JsonUnquoteSig".to_string());
                if trace.catalog_decline != expected_decline {
                    failures.push(format!(
                        "{id} flags {flags} on={enabled}: decline {:?}",
                        trace.catalog_decline
                    ));
                }
                responses.push((
                    rows,
                    warnings,
                    response.get_error().get_code(),
                    response.get_error().get_msg().to_string(),
                    outer.get_other_error().to_string(),
                ));
            }
            if responses[0] != responses[1] {
                failures.push(format!(
                    "{label} flags {flags}: off {:?} on {:?}",
                    responses[0], responses[1]
                ));
            }
            // Valid inputs return their row; invalid ones fail natively.
            let valid = matches!(*label, "valid" | "unquoted");
            if valid == responses[0].0.is_empty() || valid != (responses[0].2 == 0) {
                failures.push(format!("{label} flags {flags}: {:?}", responses[0]));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
