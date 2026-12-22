// TiForth Selection with batch semantics (#refine:#76): the typed Selection
// evaluates each predicate over the page's surviving rows before the next
// predicate (`SelectionPipe::with_predicate_major_batch`), as native
// BatchSelectionExecutor does. Each request runs through the real unary
// endpoint with the TiForth Selection switch off and on, over 100 rows so the
// scan delivers more than one page.
//
// Subjects, over BIGINT `x` and VARCHAR(16) utf8mb4_bin `s`, `t` with the
// field types Go 455ad14a plans:
//   short_circuit  x <= 5 AND x + (2^63 - 6) > 0: the addition overflows only
//                  on rows the first predicate rejects
//   two_warnings   s > 0 AND t > 0 over CastStringAsReal: each non-numeric
//                  string reports 1292
//   overflow       x + (2^63 - 6) > 0: overflows (1690) on a surviving row
//   late_overflow  y + (2^63 - 6) > 0 over BIGINT `y`: every third row fails,
//                  the others pass, and y overflows (1690) from row 40 on
//   limit_before_late_overflow
//                  late_overflow under LIMIT 10: the first scan page (32
//                  rows, natively and with TiForth) satisfies the LIMIT with
//                  scattered survivors, so neither side reads row 40. This
//                  pins that compacting a page's survivors
//                  (`with_compacted_survivors`) evaluates no row beyond the
//                  native batch boundary.
//
// Expected, per request and both flag sets (strict and TRUNCATE_AS_WARNING):
// off routes native; on opens TiForth once with no native Selection, and
// returns the same rows, the same warnings for the same values in the same
// order, and the same error code as off. Two texts differ from native TiKV
// before this change and are pinned separately: TiForth renders Go 455ad14a's
// 1292 text ("Truncated incorrect DOUBLE value: 'abc'"; native TiKV says
// "evaluation failed: Truncated incorrect INTEGER value: 'abc'"; both name
// the same value), and both 1690 texts name the operation, native TiKV with
// the row's values and TiForth with the column as Go 455ad14a does when it
// evaluates the pushed expression (PBToExpr columns print as Column#0).
// Native TiKV's warning_count also counts more than the warnings it returns:
// selection_executor.rs merges self.context.warnings every batch, and
// EvalWarnings::merge drains the list but adds the never-reset warning_cnt
// again. TiDB reads only the list (pkg/distsql/select_result.go), so on
// counts exactly what it returns and the test pins that, not native's count.
#[test]
fn tiforth_selection_batch_semantics_through_endpoint() {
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
    const TRUNCATE_AS_WARNING: u64 = 2;
    const TABLE: i64 = 1477;
    const ROWS: i64 = 100;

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

    fn field(tp: FieldTypeTp, flag: u32, flen: i32, decimal: i32, collation: i32) -> FieldType {
        let mut f = FieldType::default();
        f.set_tp(tp as i32);
        f.set_flag(flag);
        f.set_flen(flen);
        f.set_decimal(decimal);
        f.set_collate(collation);
        f.set_charset(
            if collation == BINARY {
                "binary"
            } else {
                "utf8mb4"
            }
            .into(),
        );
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

    // types.DefaultTypeForValue: an integer literal is BIGINT, flen its
    // digits, binary; a float literal is DOUBLE with an unspecified decimal.
    fn int(value: i64) -> Expr {
        let mut node = Expr::default();
        node.set_tp(ExprType::Int64);
        node.mut_val().write_i64(value).unwrap();
        node.set_field_type(field(
            FieldTypeTp::LongLong,
            FieldTypeFlag::BINARY.bits() | FieldTypeFlag::NOT_NULL.bits(),
            value.to_string().len() as i32,
            0,
            BINARY,
        ));
        node
    }

    fn real(value: f64) -> Expr {
        let mut node = Expr::default();
        node.set_tp(ExprType::Float64);
        node.mut_val().write_f64(value).unwrap();
        node.set_field_type(field(
            FieldTypeTp::Double,
            FieldTypeFlag::BINARY.bits() | FieldTypeFlag::NOT_NULL.bits(),
            3,
            -1,
            BINARY,
        ));
        node
    }

    // compareFunctionClass: LONGLONG flen 1, BINARY | IS_BOOLEAN, binary
    // evaluation collation for numeric operands.
    let boolean = || {
        field(
            FieldTypeTp::LongLong,
            (FieldTypeFlag::BINARY | FieldTypeFlag::IS_BOOLEAN).bits(),
            1,
            0,
            BINARY,
        )
    };
    let mut handle = column(
        1,
        FieldTypeTp::LongLong,
        20,
        BINARY,
        FieldTypeFlag::NOT_NULL.bits(),
    );
    handle.set_pk_handle(true);
    let columns = vec![
        handle,
        column(2, FieldTypeTp::LongLong, 20, BINARY, 0),
        column(3, FieldTypeTp::VarChar, 16, UTF8MB4_BIN, 0),
        column(4, FieldTypeTp::VarChar, 16, UTF8MB4_BIN, 0),
        column(5, FieldTypeTp::LongLong, 20, BINARY, 0),
    ];
    let handle_field = native_selections::field_type_from_column_info(&columns[0]);
    let x_field = native_selections::field_type_from_column_info(&columns[1]);
    let text_field = field(FieldTypeTp::VarChar, 0, 16, 0, UTF8MB4_BIN);
    let x = || slot(1, &x_field);
    let y = || slot(4, &x_field);
    // arithmeticPlusFunctionClass over BIGINT: LONGLONG flen 20, binary.
    let plus = |left: Expr, right: Expr| {
        call(
            ScalarFuncSig::PlusInt,
            field(
                FieldTypeTp::LongLong,
                FieldTypeFlag::BINARY.bits(),
                20,
                0,
                BINARY,
            ),
            vec![left, right],
        )
    };
    let compare =
        |sig: ScalarFuncSig, left: Expr, right: Expr| call(sig, boolean(), vec![left, right]);
    // `s > 0` compares as DOUBLE: CastStringAsReal (DOUBLE, flen 22,
    // unspecified decimal, binary) against the folded literal.
    let as_real = |index: i64| {
        call(
            ScalarFuncSig::CastStringAsReal,
            field(
                FieldTypeTp::Double,
                FieldTypeFlag::BINARY.bits(),
                22,
                -1,
                BINARY,
            ),
            vec![slot(index, &text_field)],
        )
    };
    let near_max = i64::MAX - 5;

    // x cycles -3..=8 (NULL every 13th row); s is non-numeric every third
    // row (first at row 3) and t every fifth row from row 2. Row 2 passes
    // s > 0 with a non-numeric t, so in strict mode evaluating row by row
    // fails on t's 'zz' while native, condition by condition, fails on s's
    // 'abc' first.
    let x_of = |row: i64| (row % 13 != 0).then(|| row % 12 - 3);
    let s_of = |row: i64| {
        if row % 3 == 0 {
            "abc".to_string()
        } else {
            format!("{}.5", row % 7 - 2)
        }
    };
    let t_of = |row: i64| {
        if row % 5 == 2 {
            "zz".to_string()
        } else {
            format!("{}", row % 4)
        }
    };
    let y_of = |row: i64| {
        if row >= 40 {
            6
        } else if row % 3 == 0 {
            -near_max
        } else {
            1
        }
    };
    let mut engine = TestEngineBuilder::new().build().unwrap();
    for row in 1..=ROWS {
        let key = encode_row_key(TABLE, row);
        let datums = vec![
            x_of(row).map_or(Datum::Null, Datum::I64),
            Datum::Bytes(s_of(row).into_bytes()),
            Datum::Bytes(t_of(row).into_bytes()),
            Datum::I64(y_of(row)),
        ];
        let record = encode_row(&mut EvalContext::default(), datums, &[2, 3, 4, 5]).unwrap();
        must_prewrite_put(&mut engine, &key, &record, &key, 10);
        must_commit(&mut engine, &key, 10, 20);
    }
    let read_pool = ReadPool::from(build_read_pool_for_test(
        &CoprReadPoolConfig::default_for_test(),
        engine,
    ));

    let late_overflow = || {
        vec![compare(
            ScalarFuncSig::GtInt,
            plus(y(), int(near_max)),
            int(0),
        )]
    };
    let cases: Vec<(&str, Vec<Expr>, Option<u64>)> = vec![
        (
            "short_circuit",
            vec![
                compare(ScalarFuncSig::LeInt, x(), int(5)),
                compare(ScalarFuncSig::GtInt, plus(x(), int(near_max)), int(0)),
            ],
            None,
        ),
        (
            "two_warnings",
            vec![
                compare(ScalarFuncSig::GtReal, as_real(2), real(0.0)),
                compare(ScalarFuncSig::GtReal, as_real(3), real(0.0)),
            ],
            None,
        ),
        (
            "overflow",
            vec![compare(
                ScalarFuncSig::GtInt,
                plus(x(), int(near_max)),
                int(0),
            )],
            None,
        ),
        ("late_overflow", late_overflow(), None),
        ("limit_before_late_overflow", late_overflow(), Some(10)),
    ];

    let mut failures = Vec::new();
    for (label, conditions, limit) in &cases {
        for flags in [TRUNCATE_AS_WARNING, 0] {
            let mode = if flags == 0 {
                "strict"
            } else {
                "truncate_as_warning"
            };
            let id = format!("selection-batch-{label}");
            let mut dag = DagRequest::default();
            dag.set_flags(flags);
            dag.set_max_warning_count(256);
            let mut scan = Executor::default();
            scan.set_tp(ExecType::TypeTableScan);
            scan.mut_tbl_scan().set_table_id(TABLE);
            scan.mut_tbl_scan().set_columns(columns.clone().into());
            dag.mut_executors().push(scan);
            let mut select = Executor::default();
            select.set_tp(ExecType::TypeSelection);
            select.set_executor_id(id.clone());
            select
                .mut_selection()
                .set_conditions(conditions.clone().into());
            dag.mut_executors().push(select);
            if let Some(limit) = limit {
                let mut executor = Executor::default();
                executor.set_tp(ExecType::TypeLimit);
                executor.mut_limit().set_limit(*limit);
                dag.mut_executors().push(executor);
            }
            dag.set_output_offsets(vec![0]);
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
            range.set_end(encode_row_key(TABLE, ROWS + 1));
            request.mut_ranges().push(range);

            let mut arms = Vec::new();
            for enabled in [false, true] {
                let _encoder = observe(&id);
                let stages = native_selections::observe(dag.get_executors());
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
                let rows = response
                    .get_chunks()
                    .iter()
                    .flat_map(|chunk| chunk.get_rows_data().iter().copied())
                    .collect::<Vec<_>>();
                let warnings: Vec<_> = response
                    .get_warnings()
                    .iter()
                    .map(|w| (w.get_code(), w.get_msg().to_string()))
                    .collect();
                let error = (
                    response.get_error().get_code(),
                    response.get_error().get_msg().to_string(),
                    outer.get_other_error().to_string(),
                );
                let [(1, observed)] = stages.stages.as_slice() else {
                    panic!("{id}: expected one observed stage at ordinal one");
                };
                let trace = observed.trace.lock().unwrap();
                let route = if trace.opens.is_empty() {
                    "native"
                } else {
                    "tiforth"
                };
                eprintln!(
                    "SELECTION_BATCH case={label} mode={mode} tiforth_switch={enabled} route={route} native={} opens={} continuations={} decline={:?} row_bytes={} warning_count={} warnings={warnings:?} error={error:?}",
                    trace.native,
                    trace.opens.len(),
                    trace.continuations,
                    trace.catalog_decline,
                    rows.len(),
                    response.get_warning_count(),
                );
                let mut fail =
                    |what: String| failures.push(format!("{id} {mode} on={enabled}: {what}"));
                if outer.has_region_error() {
                    fail(format!("region error {outer:?}"));
                }
                if endpoint.settled_memory_quota_in_use_for_test() != 0 {
                    fail("memory quota not released".into());
                }
                let expected_route = if enabled { "tiforth" } else { "native" };
                if route != expected_route
                    || enabled && (trace.native != 0 || trace.opens.len() != 1)
                {
                    fail(format!(
                        "route {route}, native {}, opens {}, decline {:?}",
                        trace.native,
                        trace.opens.len(),
                        trace.catalog_decline
                    ));
                }
                arms.push((rows, warnings, response.get_warning_count(), error));
            }
            let [off, on] = arms.as_slice() else {
                unreachable!()
            };
            // The value each warning names, in order.
            let named = |warnings: &[(i32, String)]| -> Vec<(i32, String)> {
                warnings
                    .iter()
                    .map(|(code, text)| (*code, text.rsplit(": ").next().unwrap().to_string()))
                    .collect()
            };
            if on.0 != off.0 {
                failures.push(format!("{id} {mode}: rows differ from native"));
            }
            if named(&on.1) != named(&off.1) {
                failures.push(format!(
                    "{id} {mode}: warnings {:?} differ from native {:?}",
                    on.1, off.1
                ));
            }
            if on.2 != on.1.len() as i64 {
                failures.push(format!(
                    "{id} {mode}: on warning_count {} for {} warnings",
                    on.2,
                    on.1.len()
                ));
            }
            if on.1.iter().any(|(code, text)| {
                *code != 1292 || !text.starts_with("Truncated incorrect DOUBLE value: '")
            }) {
                failures.push(format!(
                    "{id} {mode}: on warnings {:?} are not Go's 1292",
                    on.1
                ));
            }
            // Which row's error a failing page reports may differ from
            // native, but it must be an error some row really reports
            // (750fcacb): TiForth re-evaluates a failing page row by row, Go
            // 455ad14a's row-at-a-time reference, and reports the first error
            // in row order with the rows before it. In strict mode
            // two_warnings fails on row 2's t ('zz') that way, while native
            // BatchSelectionExecutor, condition by condition, fails on row 3's
            // s ('abc') first; native's error is recorded, not required. Every
            // other 1292 error names the same value as native's.
            let row_wise = *label == "two_warnings" && flags != TRUNCATE_AS_WARNING;
            let expected_1292 = if row_wise {
                vec![(1292, "'zz'".to_string())]
            } else {
                named(&[(off.3.0, off.3.1.clone())])
            };
            if row_wise && off.3.1.rsplit(": ").next() != Some("'abc'") {
                failures.push(format!(
                    "{id} {mode}: native error {:?} is not row 3's s",
                    off.3
                ));
            }
            if on.3.0 != off.3.0
                || !on.3.2.is_empty()
                || (on.3.0 == 1292 && named(&[(on.3.0, on.3.1.clone())]) != expected_1292)
            {
                failures.push(format!(
                    "{id} {mode}: error {:?} differs from native {:?}",
                    on.3, off.3
                ));
            }
            let go_text = match on.3.0 {
                0 => on.3.1.is_empty(),
                1292 => {
                    on.3.1
                        == if row_wise {
                            "Truncated incorrect DOUBLE value: 'zz'"
                        } else {
                            "Truncated incorrect DOUBLE value: 'abc'"
                        }
                }
                1690 => {
                    on.3.1 == "BIGINT value is out of range in '(Column#0 + 9223372036854775802)'"
                        && off.3.1.starts_with("BIGINT value is out of range in '(")
                }
                _ => false,
            };
            if !go_text {
                failures.push(format!(
                    "{id} {mode}: error text {:?} (native {:?})",
                    on.3, off.3
                ));
            }
            // Each subject exercises its semantics natively.
            let (rows, warnings, _, error) = off;
            let exercised = match (*label, flags) {
                ("short_circuit", _) => !rows.is_empty() && warnings.is_empty() && error.0 == 0,
                ("two_warnings", TRUNCATE_AS_WARNING) => {
                    !rows.is_empty() && warnings.iter().all(|w| w.0 == 1292) && warnings.len() > 1
                }
                ("two_warnings", _) => error.0 == 1292,
                ("overflow" | "late_overflow", _) => error.0 == 1690,
                ("limit_before_late_overflow", _) => !rows.is_empty() && error.0 == 0,
                _ => unreachable!(),
            };
            if !exercised {
                failures.push(format!(
                    "{id} {mode}: native {off:?} does not exercise the subject"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
