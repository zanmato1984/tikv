// IS NULL (TiForth F1) through the real unary coprocessor endpoint. Each
// signature (Int, Real, Decimal, String, Time as DATE/DATETIME/TIMESTAMP,
// Duration, and DecimalIsNull over MultiplyDecimal) runs once as a Projection
// output and once as the Selection predicate, with the TiForth switch off and
// on. The host-parity portable runner cannot store DECIMAL or TIME inputs
// (tiforth tests/host-parity/host-tests/tikv/is_null.py), so DecimalIsNull and
// DurationIsNull are checked here. Rows must equal the computed IS NULL result
// in both arms. Off: native route, no binding. On: one TiForth open, no
// native call, and the F1 bind-attempt count (2; 3 for `a * b`).
#[test]
fn tiforth_is_null_through_endpoint() {
    use std::str::FromStr;

    use codec::prelude::NumberEncoder;
    use tidb_query_datatype::{
        FieldTypeFlag, FieldTypeTp,
        codec::{
            datum::{Datum, encode_key},
            mysql::{Decimal, Duration, Time, TimeType},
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

    fn column(id: i64, kind: FieldTypeTp, width: i32, decimal: i32, collation: i32) -> ColumnInfo {
        let mut c = ColumnInfo::default();
        c.set_column_id(id);
        c.set_tp(kind as i32);
        c.set_column_len(width);
        c.set_decimal(decimal);
        c.set_collation(collation);
        c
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

    // Go 455ad14a isNullFunctionClass: LONGLONG, flen 1, BINARY | IS_BOOLEAN,
    // always NOT NULL (functionSetForReturnTypeAlwaysNotNull), binary collation.
    fn is_null(signature: ScalarFuncSig, input: Expr) -> Expr {
        let mut node = Expr::default();
        node.set_tp(ExprType::ScalarFunc);
        node.set_sig(signature);
        let field = node.mut_field_type();
        field.set_tp(FieldTypeTp::LongLong as i32);
        field.set_flen(1);
        field.set_decimal(0);
        field.set_flag(
            (FieldTypeFlag::BINARY | FieldTypeFlag::IS_BOOLEAN | FieldTypeFlag::NOT_NULL).bits(),
        );
        field.set_collate(63);
        node.mut_children().push(input);
        node
    }

    fn multiply_decimal(left: Expr, right: Expr) -> Expr {
        let mut node = Expr::default();
        node.set_tp(ExprType::ScalarFunc);
        node.set_sig(ScalarFuncSig::MultiplyDecimal);
        let field = node.mut_field_type();
        field.set_tp(FieldTypeTp::NewDecimal as i32);
        field.set_flen(21);
        field.set_decimal(4);
        field.set_flag(FieldTypeFlag::BINARY.bits());
        field.set_collate(63);
        node.mut_children().push(left);
        node.mut_children().push(right);
        node
    }

    let mut handle = column(1, FieldTypeTp::LongLong, 20, 0, 63);
    handle.set_pk_handle(true);
    handle.set_flag(FieldTypeFlag::NOT_NULL.bits() as i32);
    let columns = vec![
        handle,
        column(2, FieldTypeTp::LongLong, 20, 0, 63),
        column(3, FieldTypeTp::Double, 22, -1, 63),
        column(4, FieldTypeTp::NewDecimal, 10, 2, 63),
        column(5, FieldTypeTp::VarString, 64, 0, 46),
        column(6, FieldTypeTp::Date, 10, 0, 63),
        column(7, FieldTypeTp::DateTime, 19, 0, 63),
        column(8, FieldTypeTp::Timestamp, 19, 0, 63),
        column(9, FieldTypeTp::Duration, 10, 0, 63),
        column(10, FieldTypeTp::NewDecimal, 10, 2, 63),
    ];
    let fields: Vec<_> = columns
        .iter()
        .map(native_selections::field_type_from_column_info)
        .collect();

    let mut context = EvalContext::default();
    let packed_date = ((2026u64 * 13 + 1) * 32 + 31) << 41;
    let packed_time = packed_date | ((23 << 12 | 30 << 6) << 24);
    let date = Time::from_packed_u64(&mut context, packed_date, TimeType::Date, 0).unwrap();
    let datetime = Time::from_packed_u64(&mut context, packed_time, TimeType::DateTime, 0).unwrap();
    let timestamp =
        Time::from_packed_u64(&mut context, packed_time, TimeType::Timestamp, 0).unwrap();
    let duration = Duration::parse(&mut context, "-31:30:45", 0).unwrap();
    let dec = |text: &str| Datum::Dec(Decimal::from_str(text).unwrap());
    use Datum::Null;
    // Every column has NULL and non-NULL rows; row 3 holds an empty string
    // (not NULL in Go evalIsNull) and a NULL right operand for a*b.
    let rows: Vec<Vec<Datum>> = vec![
        vec![
            Datum::I64(7),
            Datum::F64(1.5),
            dec("12.34"),
            Datum::Bytes(b"abc".to_vec()),
            Datum::Time(date),
            Datum::Time(datetime),
            Datum::Time(timestamp),
            Datum::Dur(duration),
            dec("2.00"),
        ],
        vec![Null, Null, Null, Null, Null, Null, Null, Null, Null],
        vec![
            Datum::I64(0),
            Datum::F64(-0.0),
            dec("0.00"),
            Datum::Bytes(Vec::new()),
            Datum::Time(date),
            Null,
            Datum::Time(timestamp),
            Null,
            Null,
        ],
        vec![
            Null,
            Datum::F64(2.5),
            Null,
            Null,
            Null,
            Datum::Time(datetime),
            Null,
            Datum::Dur(duration),
            dec("3.00"),
        ],
    ];
    // nulls[row][column - 2] for columns 2..=10.
    let nulls: Vec<Vec<bool>> = rows
        .iter()
        .map(|row| row.iter().map(|d| matches!(d, Null)).collect())
        .collect();

    const TABLE: i64 = 1371;
    let mut engine = TestEngineBuilder::new().build().unwrap();
    for (index, values) in rows.into_iter().enumerate() {
        let key = encode_row_key(TABLE, index as i64 + 1);
        let record = encode_row(
            &mut EvalContext::default(),
            values,
            &[2, 3, 4, 5, 6, 7, 8, 9, 10],
        )
        .unwrap();
        must_prewrite_put(&mut engine, &key, &record, &key, 10);
        must_commit(&mut engine, &key, 10, 20);
    }
    let read_pool = ReadPool::from(build_read_pool_for_test(
        &CoprReadPoolConfig::default_for_test(),
        engine,
    ));

    // (label, signature, input columns; the a*b case reads columns 4 and 10)
    let cases: Vec<(&str, ScalarFuncSig, Vec<usize>)> = vec![
        ("int", ScalarFuncSig::IntIsNull, vec![2]),
        ("real", ScalarFuncSig::RealIsNull, vec![3]),
        ("decimal", ScalarFuncSig::DecimalIsNull, vec![4]),
        ("string", ScalarFuncSig::StringIsNull, vec![5]),
        ("time_date", ScalarFuncSig::TimeIsNull, vec![6]),
        ("time_datetime", ScalarFuncSig::TimeIsNull, vec![7]),
        ("time_timestamp", ScalarFuncSig::TimeIsNull, vec![8]),
        ("duration", ScalarFuncSig::DurationIsNull, vec![9]),
        ("decimal_product", ScalarFuncSig::DecimalIsNull, vec![4, 10]),
    ];
    let mut failures = Vec::new();
    for (label, signature, inputs) in &cases {
        let input = if inputs.len() == 1 {
            slot(inputs[0] as i64 - 1, &fields[inputs[0] - 1])
        } else {
            multiply_decimal(
                slot(inputs[0] as i64 - 1, &fields[inputs[0] - 1]),
                slot(inputs[1] as i64 - 1, &fields[inputs[1] - 1]),
            )
        };
        let row_is_null = |row: usize| inputs.iter().any(|&column| nulls[row][column - 2]);
        for stage in ["projection", "selection"] {
            let mut dag = DagRequest::default();
            let mut scan = Executor::default();
            scan.set_tp(ExecType::TypeTableScan);
            scan.mut_tbl_scan().set_table_id(TABLE);
            scan.mut_tbl_scan().set_columns(columns.clone().into());
            dag.mut_executors().push(scan);
            let id = format!("is-null-{label}-{stage}");
            let expected: Vec<u8>;
            if stage == "projection" {
                let mut project = Executor::default();
                project.set_tp(ExecType::TypeProjection);
                project.set_executor_id(id.clone());
                project.mut_projection().set_exprs(
                    vec![slot(0, &fields[0]), is_null(*signature, input.clone())].into(),
                );
                dag.mut_executors().push(project);
                dag.set_output_offsets(vec![0, 1]);
                expected = (0..4)
                    .flat_map(|row| {
                        encode_key(
                            &mut EvalContext::default(),
                            &[
                                Datum::I64(row as i64 + 1),
                                Datum::I64(row_is_null(row) as i64),
                            ],
                        )
                        .unwrap()
                    })
                    .collect();
            } else {
                let mut select = Executor::default();
                select.set_tp(ExecType::TypeSelection);
                select.set_executor_id(id.clone());
                select
                    .mut_selection()
                    .set_conditions(vec![is_null(*signature, input.clone())].into());
                dag.mut_executors().push(select);
                dag.set_output_offsets(vec![0]);
                expected = (0..4)
                    .filter(|&row| row_is_null(row))
                    .flat_map(|row| {
                        encode_key(&mut EvalContext::default(), &[Datum::I64(row as i64 + 1)])
                            .unwrap()
                    })
                    .collect();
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
            range.set_end(encode_row_key(TABLE, 5));
            request.mut_ranges().push(range);

            let mut native = None;
            for enabled in [false, true] {
                let _encoder = observe(&id);
                let stages = if stage == "projection" {
                    native_selections::observe_with_projection(dag.get_executors())
                } else {
                    native_selections::observe(dag.get_executors())
                };
                let endpoint = Endpoint::<RocksEngine>::new(
                    &Config {
                        end_point_enable_tiforth_projection: enabled && stage == "projection",
                        end_point_enable_tiforth_selection: enabled && stage == "selection",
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
                let [(1, observed)] = stages.stages.as_slice() else {
                    panic!("{id}: expected one observed stage at ordinal one");
                };
                let trace = observed.trace.lock().unwrap();
                let route = if trace.opens.is_empty() {
                    "native"
                } else {
                    "tiforth"
                };
                let ok = !outer.has_region_error()
                    && outer.get_other_error().is_empty()
                    && !response.has_error()
                    && response.get_warning_count() == 0
                    && actual == expected
                    && endpoint.settled_memory_quota_in_use_for_test() == 0;
                eprintln!(
                    "ISNULL_TIKV case={label} stage={stage} tiforth_switch={enabled} route={route} native={} opens={} bind_attempts={} rows_ok={} error={:?}{:?} warnings={}",
                    trace.native,
                    trace.opens.len(),
                    trace.bind_attempts,
                    actual == expected,
                    outer.get_other_error(),
                    response.get_error().get_msg(),
                    response.get_warning_count(),
                );
                if !ok {
                    failures.push(format!(
                        "{id} enabled={enabled}: {outer:?} rows={actual:02x?}"
                    ));
                }
                let routed = if enabled && *label == "decimal_product" {
                    route == "native"
                        && trace.native == 1
                        && trace.opens.is_empty()
                        && trace.bind_attempts == 2
                        && trace.catalog_decline.as_deref()
                            == Some("DECIMAL multiplication with a Working result stays native")
                } else if enabled {
                    route == "tiforth"
                        && trace.native == 0
                        && trace.opens.len() == 1
                        && trace.bind_attempts == 2
                } else {
                    route == "native" && trace.opens.is_empty() && trace.bind_attempts == 0
                };
                if !routed {
                    failures.push(format!(
                        "{id} enabled={enabled}: route={route} native={} opens={} bind_attempts={}",
                        trace.native,
                        trace.opens.len(),
                        trace.bind_attempts
                    ));
                }
                if enabled {
                    if native.as_ref() != Some(&actual) {
                        failures.push(format!("{id}: on rows differ from off rows"));
                    }
                } else {
                    native = Some(actual);
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
