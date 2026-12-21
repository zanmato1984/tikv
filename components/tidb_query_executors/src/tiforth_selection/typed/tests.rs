// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use futures::executor::block_on;
use tidb_query_datatype::{
    FieldTypeTp,
    codec::{batch::LazyBatchColumnVec, data_type::VectorValue},
};
use tipb_helper::ExprDefBuilder as Expr;

use super::*;
use tipb::ScalarFuncSig;
use crate::{BatchSelectionExecutor, util::mock_executor::MockExecutor};

fn typed_nonnull(
    signature: ScalarFuncSig,
    left: Vec<Option<f64>>,
    right: Vec<Option<f64>>,
) -> Result<Vec<usize>> {
    use tidb_query_datatype::{FieldTypeFlag, codec::data_type::Real};
    let mut field: FieldType = FieldTypeTp::Double.into();
    field.set_flag(FieldTypeFlag::NOT_NULL.bits());
    let column = |slot| {
        let mut column = Expr::column_ref(slot, FieldTypeTp::Double).build();
        column.mut_field_type().set_flag(FieldTypeFlag::NOT_NULL.bits());
        column
    };
    let mut condition = Expr::scalar_func(signature, FieldTypeTp::LongLong).build();
    condition.mut_children().push(column(0));
    condition.mut_children().push(column(1));
    let mut desc = Selection::default();
    desc.set_conditions(vec![condition].into());
    let real = |values: Vec<Option<f64>>| {
        let values: Vec<_> = values
            .into_iter()
            .map(|value| value.map(|value| Real::new(value).unwrap()))
            .collect();
        VectorValue::Real(values.into())
    };
    let rows = (0..left.len()).collect();
    let source = MockExecutor::new(
        vec![field.clone(), field],
        vec![BatchExecuteResult {
            physical_columns: LazyBatchColumnVec::from(vec![real(left), real(right)]),
            logical_rows: rows,
            warnings: EvalConfig::default().new_eval_warnings(),
            is_drained: Ok(BatchExecIsDrain::Drain),
        }],
    );
    let config = Arc::new(EvalConfig::default());
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let plan = Plan::bind_resolved(&desc, source.schema(), quota, config.clone(), "typed-nonnull")
        .unwrap();
    let mut selected = plan.build(source, config, "typed-nonnull", std::num::NonZeroUsize::MIN).expect("valid pipeline");
    let BatchExecuteResult {
        logical_rows,
        is_drained,
        ..
    } = block_on(selected.next_batch(32));
    is_drained.map(|_| logical_rows)
}

#[test]
fn typed_nonnull_null_filtered_by_selection_passes() {
    let rows = typed_nonnull(
        ScalarFuncSig::LtReal,
        vec![Some(1.0), None, Some(3.0)],
        vec![Some(2.0), None, Some(2.0)],
    )
    .unwrap();
    assert_eq!(rows, [0]);
}

#[test]
fn typed_nonnull_surviving_null_is_rejected_at_receipt() {
    let error = typed_nonnull(
        ScalarFuncSig::NullEqReal,
        vec![Some(1.0), None, Some(3.0)],
        vec![Some(1.0), None, Some(2.0)],
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("NullabilityViolation"), "{error}");
}

// Raft #refine task #17: each page binds its own physical validity and keeps
// it until its survivors are received. SelectionExec drains a page inside one
// Fragment::push, so a later page with another validity binds only after
// the earlier page's compacted survivors were received. Page B stores NULLs in
// both NOT NULL operands of a filtered row; pages A and C store none.
// Survivors once came back one run at a time, hence the name (TiForth's
// host test list runs it by that name). The typed Selection now evaluates
// each page's whole mask and hands its survivors off once: Plan compiles a
// local program, which never requires invocation services, and sets no row
// demand, so the row-ordered path that still hands off runs is unreachable
// here.
#[cfg(feature = "testexport")]
#[test]
fn typed_nonnull_pages_keep_their_validity_binding_across_survivor_runs() {
    use tidb_query_datatype::{FieldTypeFlag, codec::data_type::Real};

    use crate::tiforth_projection_test::observe;

    let mut field: FieldType = FieldTypeTp::Double.into();
    field.set_flag(FieldTypeFlag::NOT_NULL.bits());
    let column = |slot| {
        let mut column = Expr::column_ref(slot, FieldTypeTp::Double).build();
        column.mut_field_type().set_flag(FieldTypeFlag::NOT_NULL.bits());
        column
    };
    let mut condition = Expr::scalar_func(ScalarFuncSig::LtReal, FieldTypeTp::LongLong).build();
    condition.mut_children().push(column(0));
    condition.mut_children().push(column(1));
    let mut desc = Selection::default();
    desc.set_conditions(vec![condition].into());
    let pages: [(Vec<Option<f64>>, Vec<Option<f64>>); 3] = [
        // A: rows 0, 2 and 4 survive as three runs, handed off as one page.
        (
            vec![Some(1.0), Some(5.0), Some(2.0), Some(6.0), Some(3.0)],
            vec![Some(2.0), Some(2.0), Some(4.0), Some(4.0), Some(4.0)],
        ),
        // B: rows 0 and 2 survive as two runs, handed off as one page; row 1
        // is NULL < NULL.
        (
            vec![Some(1.0), None, Some(0.0), Some(7.0), Some(2.0)],
            vec![Some(2.0), None, Some(3.0), Some(1.0), Some(1.0)],
        ),
        // C: rows 1 and 2 survive as one run.
        (
            vec![Some(4.0), Some(1.0), Some(1.0)],
            vec![Some(3.0), Some(2.0), Some(2.0)],
        ),
    ];
    let real = |values: &[Option<f64>]| {
        let values: Vec<_> = values
            .iter()
            .map(|value| value.map(|value| Real::new(value).unwrap()))
            .collect();
        VectorValue::Real(values.into())
    };
    let scan = || {
        let last = pages.len() - 1;
        MockExecutor::new(
            vec![field.clone(), field.clone()],
            pages
                .iter()
                .enumerate()
                .map(|(index, (left, right))| BatchExecuteResult {
                    physical_columns: LazyBatchColumnVec::from(vec![
                        real(left.as_slice()),
                        real(right.as_slice()),
                    ]),
                    logical_rows: (0..left.len()).collect(),
                    warnings: EvalConfig::default().new_eval_warnings(),
                    is_drained: Ok(if index == last {
                        BatchExecIsDrain::Drain
                    } else {
                        BatchExecIsDrain::Remain
                    }),
                })
                .collect(),
        )
    };
    let config = Arc::new(EvalConfig::default());
    let mut native =
        BatchSelectionExecutor::new(config.clone(), scan(), desc.get_conditions().to_vec())
            .unwrap();
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let source = scan();
    let id = "typed-nonnull-pages";
    let observation = observe(id);
    let plan = Plan::bind_resolved(&desc, source.schema(), quota.clone(), config.clone(), id)
        .unwrap();
    let mut selected = plan.build(source, config, id, std::num::NonZeroUsize::MIN).expect("valid pipeline");
    let declared = selected.input.clone();
    for rows in [&[0, 2, 4][..], &[0, 2][..], &[1, 2][..]] {
        let a = block_on(native.next_batch(32));
        let b = block_on(selected.next_batch(32));
        assert_eq!(a.logical_rows, rows);
        assert_eq!(b.logical_rows, a.logical_rows);
        assert_eq!(
            a.is_drained.map_err(|e| e.to_string()),
            b.is_drained.map_err(|e| e.to_string())
        );
    }
    let trace = observation.trace.lock().unwrap();
    assert_eq!(
        trace.source_pages,
        [(5, false, vec![3]), (5, false, vec![2]), (3, true, vec![2])]
    );
    assert_eq!(trace.pipe_inputs, 3);
    // The binding changes exactly at the page boundaries. A and C carry the
    // declared layout; B relaxes both operands and keeps the declared anchor.
    let layouts: Vec<_> = trace
        .input_layouts
        .iter()
        .map(|(task, schema)| {
            assert_eq!(*task, 0);
            schema.clone()
        })
        .collect();
    assert_eq!(layouts.len(), 3);
    assert_eq!(layouts[0], declared);
    assert_eq!(layouts[2], declared);
    let anchor = declared.fields().len() - 1;
    let relaxed: Vec<_> = layouts[1].fields().iter().map(|f| f.is_nullable()).collect();
    let wanted: Vec<_> = declared
        .fields()
        .iter()
        .enumerate()
        .map(|(slot, f)| f.is_nullable() || slot != anchor)
        .collect();
    assert_eq!(relaxed, wanted);
    assert!(declared.fields()[..anchor].iter().all(|f| !f.is_nullable()));
    assert_eq!(quota.in_use(), 0);
}

// TiForth stores an INT at its declared width (#bootstrap:#130). The typed
// Selection hands both INT operands over as Int32: the raw column decoded
// straight into that width (and left raw for the native consumers), the
// decoded one narrowed. The row anchor stays Int64.
#[cfg(feature = "testexport")]
#[test]
fn int_operands_cross_at_their_declared_width() {
    use arrow_schema::DataType;
    use tidb_query_datatype::{
        codec::{
            batch::LazyBatchColumn,
            datum::{Datum, DatumEncoder},
        },
        expr::EvalContext,
    };

    use crate::tiforth_projection_test::observe;

    let field: FieldType = FieldTypeTp::Long.into();
    let mut condition = Expr::scalar_func(ScalarFuncSig::LtInt, FieldTypeTp::LongLong).build();
    condition.mut_children().push(Expr::column_ref(0, FieldTypeTp::Long).build());
    condition.mut_children().push(Expr::column_ref(1, FieldTypeTp::Long).build());
    let mut desc = Selection::default();
    desc.set_conditions(vec![condition].into());
    let left = [Some(-2_147_483_648_i64), Some(5), None, Some(3)];
    let right = [Some(2_147_483_647_i64), Some(2), Some(1), Some(4)];
    let mut raw = LazyBatchColumn::raw_with_capacity(left.len());
    let mut ctx = EvalContext::default();
    for value in left {
        let mut encoded = Vec::new();
        encoded
            .write_datum(&mut ctx, &[value.map_or(Datum::Null, Datum::I64)], false)
            .unwrap();
        raw.mut_raw().push(&encoded);
    }
    let source = MockExecutor::new(
        vec![field.clone(), field],
        vec![BatchExecuteResult {
            physical_columns: LazyBatchColumnVec::from(vec![
                raw,
                LazyBatchColumn::Decoded(VectorValue::Int(right.to_vec().into())),
            ]),
            logical_rows: (0..left.len()).collect(),
            warnings: EvalConfig::default().new_eval_warnings(),
            is_drained: Ok(BatchExecIsDrain::Drain),
        }],
    );
    let config = Arc::new(EvalConfig::default());
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let id = "typed-int-operands";
    let observation = observe(id);
    let plan = Plan::bind_resolved(&desc, source.schema(), quota.clone(), config.clone(), id)
        .unwrap();
    let mut selected = plan
        .build(source, config, id, std::num::NonZeroUsize::MIN)
        .expect("valid pipeline");
    let output = block_on(selected.next_batch(32));
    assert!(output.is_drained.is_ok());
    assert_eq!(output.logical_rows, [0, 3]);
    assert!(output.physical_columns[0].is_raw());
    let trace = observation.trace.lock().unwrap();
    let [(_, layout)] = trace.input_layouts.as_slice() else {
        panic!("{:?}", trace.input_layouts);
    };
    let types: Vec<_> = layout.fields().iter().map(|f| f.data_type().clone()).collect();
    assert_eq!(types, [DataType::Int32, DataType::Int32, DataType::Int64]);
    drop(trace);
    drop(output);
    drop(selected);
    assert_eq!(quota.in_use(), 0);
}

// The typed Selection hands off each evaluated page's survivors as one
// compacted page, as native Selection keeps a batch's survivors together, and
// maps each survivor back through its anchor. Each case runs `a < b` over
// nullable DOUBLE columns natively and with TiForth and compares the logical
// rows page by page, including non-identity and duplicate physical indices
// from the child. Every page with survivors is handed off exactly once, and
// all host allocations are released.
#[cfg(feature = "testexport")]
fn compacted_survivors(id: &str, pages: &[(Vec<Option<f64>>, Vec<Option<f64>>, Vec<usize>)]) {
    use tidb_query_datatype::codec::data_type::Real;

    use crate::tiforth_projection_test::observe;

    let field: FieldType = FieldTypeTp::Double.into();
    let mut condition = Expr::scalar_func(ScalarFuncSig::LtReal, FieldTypeTp::LongLong).build();
    condition
        .mut_children()
        .push(Expr::column_ref(0, FieldTypeTp::Double).build());
    condition
        .mut_children()
        .push(Expr::column_ref(1, FieldTypeTp::Double).build());
    let mut desc = Selection::default();
    desc.set_conditions(vec![condition].into());
    let real = |values: &[Option<f64>]| {
        let values: Vec<_> = values
            .iter()
            .map(|value| value.map(|value| Real::new(value).unwrap()))
            .collect();
        VectorValue::Real(values.into())
    };
    let scan = || {
        let last = pages.len() - 1;
        MockExecutor::new(
            vec![field.clone(), field.clone()],
            pages
                .iter()
                .enumerate()
                .map(|(index, (left, right, rows))| BatchExecuteResult {
                    physical_columns: LazyBatchColumnVec::from(vec![real(left), real(right)]),
                    logical_rows: rows.clone(),
                    warnings: EvalConfig::default().new_eval_warnings(),
                    is_drained: Ok(if index == last {
                        BatchExecIsDrain::Drain
                    } else {
                        BatchExecIsDrain::Remain
                    }),
                })
                .collect(),
        )
    };
    let config = Arc::new(EvalConfig::default());
    let mut native =
        BatchSelectionExecutor::new(config.clone(), scan(), desc.get_conditions().to_vec())
            .unwrap();
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let source = scan();
    let observation = observe(id);
    let plan =
        Plan::bind_resolved(&desc, source.schema(), quota.clone(), config.clone(), id).unwrap();
    let mut selected = plan
        .build(source, config, id, std::num::NonZeroUsize::MIN)
        .expect("valid pipeline");
    let mut handoffs = Vec::new();
    for (_, _, rows) in pages {
        let a = block_on(native.next_batch(64));
        let b = block_on(selected.next_batch(64));
        assert_eq!(b.logical_rows, a.logical_rows, "{id}");
        assert_eq!(
            a.is_drained.map_err(|e| e.to_string()),
            b.is_drained.map_err(|e| e.to_string())
        );
        let survivors = a.logical_rows.len();
        handoffs.push((
            rows.len(),
            false,
            if survivors == 0 {
                vec![]
            } else {
                vec![survivors]
            },
        ));
    }
    if let Some(last) = handoffs.last_mut() {
        last.1 = true;
    }
    let trace = observation.trace.lock().unwrap();
    assert_eq!(trace.source_pages, handoffs, "{id}");
    drop(trace);
    drop(selected);
    assert_eq!(quota.in_use(), 0, "{id}");
}

#[cfg(feature = "testexport")]
#[test]
fn typed_selection_compacts_scattered_survivors() {
    // 64 rows: every third row and every NULL row fail.
    let left = (0..64)
        .map(|row| (row % 11 != 4).then_some(if row % 3 == 0 { 9.0 } else { 1.0 }))
        .collect::<Vec<_>>();
    let right = vec![Some(5.0); 64];
    compacted_survivors(
        "typed-compact-scattered",
        &[(left, right, (0..64).collect())],
    );
}

#[cfg(feature = "testexport")]
#[test]
fn typed_selection_compacts_all_and_no_survivors() {
    let page = |value: f64| {
        (
            vec![Some(value); 40],
            vec![Some(5.0); 40],
            (0..40).collect(),
        )
    };
    // All survive (one contiguous run), none survive, then all again.
    compacted_survivors("typed-compact-all-none", &[page(1.0), page(9.0), page(1.0)]);
}

#[cfg(feature = "testexport")]
#[test]
fn typed_selection_compacts_reordered_and_repeated_rows() {
    // Physical rows 0..8; survivors are the even physical rows. The child
    // repeats and reorders physical indices, so the survivors map back to
    // non-monotone, repeated physical rows in the child's order.
    let left = (0..8)
        .map(|row| Some(if row % 2 == 0 { 1.0 } else { 9.0 }))
        .collect::<Vec<_>>();
    let right = vec![Some(5.0); 8];
    compacted_survivors(
        "typed-compact-reordered",
        &[(left, right, vec![6, 3, 6, 0, 0, 5, 2, 7, 4, 4, 1, 6])],
    );
}

/// `CAST(text AS SIGNED)` as a predicate over one VARCHAR(width) column.
/// Returns the kept rows or the error, the warning messages and count, and
/// the rows of each predicate page.
fn cast_pages(
    values: &[Vec<u8>],
    width: i32,
    strict: bool,
    page_bytes: Option<usize>,
) -> (Result<Vec<usize>>, Vec<String>, usize, Vec<usize>) {
    use tidb_query_datatype::{FieldTypeFlag, expr::Flag};
    let id = format!("typed-byte-pages-{width}-{strict}-{page_bytes:?}");
    let mut text: FieldType = FieldTypeTp::VarString.into();
    text.set_flen(width);
    text.set_flag(FieldTypeFlag::BINARY.bits());
    text.set_collate(63);
    text.set_charset("binary".into());
    let mut column = Expr::column_ref(0, FieldTypeTp::VarString).build();
    column.set_field_type(text.clone());
    let mut condition =
        Expr::scalar_func(ScalarFuncSig::CastStringAsInt, FieldTypeTp::LongLong).build();
    condition.mut_field_type().set_flen(20);
    condition
        .mut_field_type()
        .set_flag(FieldTypeFlag::BINARY.bits());
    condition.mut_children().push(column);
    let mut desc = Selection::default();
    desc.set_conditions(vec![condition].into());
    let flags = if strict {
        Flag::IN_SELECT_STMT
    } else {
        Flag::IN_SELECT_STMT | Flag::TRUNCATE_AS_WARNING | Flag::OVERFLOW_AS_WARNING
    };
    // The request's flags, as the runner reads them.
    let mut request = tipb::DagRequest::default();
    request.set_flags(flags.bits());
    let config = Arc::new(EvalConfig::from_request(&request).unwrap());
    let source = MockExecutor::new(
        vec![text],
        vec![BatchExecuteResult {
            physical_columns: LazyBatchColumnVec::from(vec![VectorValue::Bytes(
                values
                    .iter()
                    .map(|value| Some(value.clone()))
                    .collect::<Vec<_>>()
                    .into(),
            )]),
            logical_rows: (0..values.len()).collect(),
            warnings: config.new_eval_warnings(),
            is_drained: Ok(BatchExecIsDrain::Drain),
        }],
    );
    let watch = crate::tiforth_projection_test::observe(&id);
    let quota = Arc::new(MemoryQuota::new(1 << 30));
    let plan = Plan::bind_resolved(&desc, source.schema(), quota, config.clone(), &id).unwrap();
    let mut selected = plan
        .build(source, config, &id, std::num::NonZeroUsize::MIN)
        .unwrap();
    if let Some(page_bytes) = page_bytes {
        selected = selected.with_page_bytes(page_bytes);
    }
    let result = block_on(selected.next_batch(1024));
    let warnings = result
        .warnings
        .warnings
        .iter()
        .map(|w| w.get_msg().to_owned())
        .collect();
    let pages = watch
        .trace
        .lock()
        .unwrap()
        .source_pages
        .iter()
        .map(|page| page.0)
        .collect();
    (
        result.is_drained.map(|_| result.logical_rows),
        warnings,
        result.warnings.warning_cnt,
        pages,
    )
}

#[test]
fn byte_bounded_pages_keep_rows_warnings_and_errors() {
    // Values of one to five bytes. From row 10 every seventh warns (or fails
    // when strict), and zeros are filtered out.
    let values: Vec<Vec<u8>> = (0..40)
        .map(|i| match i % 7 {
            3 if i >= 10 => format!("{i}x"),
            5 => "0".to_owned(),
            _ => format!("{}", i * 1000),
        })
        .map(String::into_bytes)
        .collect();
    for strict in [false, true] {
        let (rows, warnings, count, pages) = cast_pages(&values, 16, strict, None);
        let (split_rows, split_warnings, split_count, split_pages) =
            cast_pages(&values, 16, strict, Some(16));
        assert_eq!(split_warnings, warnings);
        assert_eq!(split_count, count);
        match (rows, split_rows) {
            (Ok(rows), Ok(split)) => {
                assert!(!strict && count == 5);
                let kept: Vec<usize> = (0..40).filter(|i| *i != 0 && i % 7 != 5).collect();
                assert_eq!(rows, kept);
                assert_eq!(split, rows);
                assert_eq!(pages, [40]);
                assert!(split_pages.len() > 4 && split_pages.iter().sum::<usize>() == 40);
            }
            (Err(error), Err(split)) => {
                assert!(strict);
                assert_eq!(split.to_string(), error.to_string());
                assert!(error.to_string().contains("'10x'"), "{error}");
                // The whole batch fails as one page; split, the pages before
                // row 10 complete first.
                assert!(pages.is_empty() && split_pages.len() > 1, "{split_pages:?}");
                assert!(split_pages.iter().sum::<usize>() < 10);
            }
            other => panic!("{other:?}"),
        }
    }
}

#[test]
fn a_value_at_the_warning_batch_width_limit_still_reads() {
    use crate::tiforth_projection::resolved::WARNING_BATCH_WIDTH_ROWS;
    let width = i32::MAX as usize / 4 / WARNING_BATCH_WIDTH_ROWS;
    let widest = vec![b'1'; width * 4];
    let (rows, warnings, count, pages) = cast_pages(
        &[widest, b"0".to_vec(), b"7".to_vec()],
        width as i32,
        false,
        None,
    );
    assert_eq!(rows.unwrap(), [0, 2]);
    // The value passes the 8 MiB page cap alone: it is a page of its own.
    assert_eq!(pages, [1, 2]);
    // The integer overflows: Go truncates it to BIGINT with a warning.
    assert_eq!((warnings.len(), count), (1, 1));
}

#[test]
fn a_batch_page_ends_before_8_mib_of_input_bytes() {
    // Three 3 MiB values fill 9 MiB: the page ends before the third.
    let wide = vec![b'1'; 3 << 20];
    let values = [
        wide.clone(),
        wide.clone(),
        wide,
        b"0".to_vec(),
        b"7".to_vec(),
    ];
    let (rows, warnings, count, pages) = cast_pages(&values, 4 << 20, false, None);
    assert_eq!(rows.unwrap(), [0, 1, 2, 4]);
    assert_eq!(pages, [2, 3]);
    // Each wide integer overflows with a warning, in row order.
    assert_eq!((warnings.len(), count), (3, 3));
}

/// One 200-row batch: a nullable BIGINT in column 0, NULL at `nulls`, and a
/// VARCHAR(16) column after it for each of `texts`. Returns the kept rows or
/// the error, the warning messages and count, and the rows of each predicate
/// page.
fn predicate_pages(
    id: &str,
    nulls: &[usize],
    texts: &[Vec<String>],
    conditions: Vec<tipb::Expr>,
    flags: tidb_query_datatype::expr::Flag,
) -> (Result<Vec<usize>>, Vec<String>, usize, Vec<usize>) {
    predicate_pages_of(id, None, nulls, texts, conditions, flags)
}

/// `predicate_pages` with at most `page_rows` rows per predicate page.
fn predicate_pages_of(
    id: &str,
    page_rows: Option<usize>,
    nulls: &[usize],
    texts: &[Vec<String>],
    conditions: Vec<tipb::Expr>,
    flags: tidb_query_datatype::expr::Flag,
) -> (Result<Vec<usize>>, Vec<String>, usize, Vec<usize>) {
    let mut integer: FieldType = FieldTypeTp::LongLong.into();
    integer.set_flen(20);
    predicate_pages_with(id, integer, page_rows, nulls, texts, conditions, flags)
}

/// `predicate_pages_of` with column 0 declared as `integer`; it still stores
/// NULL at `nulls`.
fn predicate_pages_with(
    id: &str,
    integer: FieldType,
    page_rows: Option<usize>,
    nulls: &[usize],
    texts: &[Vec<String>],
    conditions: Vec<tipb::Expr>,
    flags: tidb_query_datatype::expr::Flag,
) -> (Result<Vec<usize>>, Vec<String>, usize, Vec<usize>) {
    let n = 200;
    let mut fields = vec![integer];
    let mut columns = vec![VectorValue::Int(
        (0..n)
            .map(|row| (!nulls.contains(&row)).then_some(row as i64))
            .collect::<Vec<_>>()
            .into(),
    )];
    for values in texts {
        assert_eq!(values.len(), n);
        fields.push(text_field());
        columns.push(VectorValue::Bytes(
            values
                .iter()
                .map(|value| Some(value.clone().into_bytes()))
                .collect::<Vec<_>>()
                .into(),
        ));
    }
    let mut desc = Selection::default();
    desc.set_conditions(conditions.into());
    let mut request = tipb::DagRequest::default();
    request.set_flags(flags.bits());
    let config = Arc::new(EvalConfig::from_request(&request).unwrap());
    let source = MockExecutor::new(
        fields,
        vec![BatchExecuteResult {
            physical_columns: LazyBatchColumnVec::from(columns),
            logical_rows: (0..n).collect(),
            warnings: config.new_eval_warnings(),
            is_drained: Ok(BatchExecIsDrain::Drain),
        }],
    );
    let watch = crate::tiforth_projection_test::observe(id);
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let plan = Plan::bind_resolved(&desc, source.schema(), quota, config.clone(), id).unwrap();
    let mut selected = plan
        .build(source, config, id, std::num::NonZeroUsize::MIN)
        .unwrap();
    if let Some(page_rows) = page_rows {
        selected = selected.with_page_rows(page_rows);
    }
    let result = block_on(selected.next_batch(1024));
    let warnings = result
        .warnings
        .warnings
        .iter()
        .map(|w| {
            assert_eq!(w.get_code(), 1292);
            w.get_msg().to_owned()
        })
        .collect();
    let pages = watch
        .trace
        .lock()
        .unwrap()
        .source_pages
        .iter()
        .map(|page| page.0)
        .collect();
    (
        result.is_drained.map(|_| result.logical_rows),
        warnings,
        result.warnings.warning_cnt,
        pages,
    )
}

fn text_field() -> FieldType {
    use tidb_query_datatype::FieldTypeFlag;
    let mut text: FieldType = FieldTypeTp::VarString.into();
    text.set_flen(16);
    text.set_flag(FieldTypeFlag::BINARY.bits());
    text.set_collate(63);
    text.set_charset("binary".into());
    text
}

/// `CAST(column AS SIGNED)` as a predicate: it reports a truncated value
/// under TRUNCATE_AS_WARNING and fails without it.
fn cast_text(slot: usize) -> tipb::Expr {
    use tidb_query_datatype::FieldTypeFlag;
    let mut column = Expr::column_ref(slot, FieldTypeTp::VarString).build();
    column.set_field_type(text_field());
    let mut condition =
        Expr::scalar_func(ScalarFuncSig::CastStringAsInt, FieldTypeTp::LongLong).build();
    condition.mut_field_type().set_flen(20);
    condition
        .mut_field_type()
        .set_flag(FieldTypeFlag::BINARY.bits());
    condition.mut_children().push(column);
    condition
}

/// `column 0 IS NOT NULL`, which can report nothing.
fn integer_present() -> tipb::Expr {
    use tidb_query_datatype::FieldTypeFlag;
    let unary = |sig, child| {
        let mut expr = Expr::scalar_func(sig, FieldTypeTp::LongLong).build();
        expr.mut_field_type().set_flen(1);
        expr.mut_field_type().set_flag(FieldTypeFlag::BINARY.bits());
        expr.mut_children().push(child);
        expr
    };
    let mut column = Expr::column_ref(0, FieldTypeTp::LongLong).build();
    column.mut_field_type().set_flen(20);
    unary(
        ScalarFuncSig::UnaryNotInt,
        unary(ScalarFuncSig::IntIsNull, column),
    )
}

/// Row `i` holds `i + 1`, except `bad`: `"{row}x"`, which a cast truncates.
fn texts(bad: &[usize]) -> Vec<String> {
    (0..200)
        .map(|row| {
            if bad.contains(&row) {
                format!("{row}x")
            } else {
                format!("{}", row + 1)
            }
        })
        .collect()
}

fn truncated(values: &[&str]) -> Vec<String> {
    values
        .iter()
        .map(|value| format!("Truncated incorrect INTEGER value: '{value}'"))
        .collect()
}

#[test]
fn two_reporting_predicates_report_by_row_on_any_page() {
    use tidb_query_datatype::expr::Flag;
    let warn = Flag::IN_SELECT_STMT | Flag::TRUNCATE_AS_WARNING | Flag::OVERFLOW_AS_WARNING;
    // In one 200-row batch the first cast warns at rows 10 and 100, the
    // second at rows 20 and 70. TiForth evaluates each cast over a page
    // before the next, but reports by row, as Go's processSelection reads
    // one row at a time: 10x, 20x, 70x, 100x, whether the page is the batch
    // or 64 rows (cast by cast over 64-row pages was 10x, 20x, 100x, 70x).
    for (page_rows, pages_read) in [(None, vec![200]), (Some(64), vec![64, 64, 64, 8])] {
        let (rows, warnings, count, pages) = predicate_pages_of(
            "two-reporting-warn",
            page_rows,
            &[],
            &[texts(&[10, 100]), texts(&[20, 70])],
            vec![cast_text(1), cast_text(2)],
            warn,
        );
        assert_eq!(rows.unwrap(), (0..200).collect::<Vec<_>>(), "{page_rows:?}");
        assert_eq!(
            warnings,
            truncated(&["10x", "20x", "70x", "100x"]),
            "{page_rows:?}"
        );
        assert_eq!(count, 4, "{page_rows:?}");
        assert_eq!(pages, pages_read, "{page_rows:?}");
    }

    // Strict: the second cast fails at row 70, before the first cast
    // reaches its failure at row 130, on either page size. Over the whole
    // batch the first cast fails first; the page is read again by row.
    for (page_rows, pages_read) in [(None, vec![]), (Some(64), vec![64])] {
        let (rows, warnings, count, pages) = predicate_pages_of(
            "two-reporting-error",
            page_rows,
            &[],
            &[texts(&[130]), texts(&[70])],
            vec![cast_text(1), cast_text(2)],
            Flag::IN_SELECT_STMT,
        );
        let error = rows.unwrap_err().to_string();
        assert!(
            error.contains("'70x'") && !error.contains("130x"),
            "{page_rows:?}: {error}"
        );
        assert!(warnings.is_empty() && count == 0, "{warnings:?}");
        // Only the pages before the failure complete.
        assert_eq!(pages, pages_read, "{page_rows:?}");
    }
}

#[test]
fn one_reporting_predicate_reads_the_batch_as_one_page() {
    use tidb_query_datatype::expr::Flag;
    let warn = Flag::IN_SELECT_STMT | Flag::TRUNCATE_AS_WARNING | Flag::OVERFLOW_AS_WARNING;
    // The cast warns at rows 5, 50, 100 and 150 and reads 0 at row 75; the
    // BIGINT is NULL at rows 5 and 100.
    let mut text = texts(&[5, 50, 100, 150]);
    text[75] = "0".to_owned();
    let text = [text];
    let both: Vec<usize> = (0..200).filter(|row| ![5, 75, 100].contains(row)).collect();
    for (id, conditions, kept, expected) in [
        // Rows 5 and 100 never reach the cast.
        (
            "one-reporting-second",
            vec![integer_present(), cast_text(1)],
            both.clone(),
            truncated(&["50x", "150x"]),
        ),
        (
            "one-reporting-first",
            vec![cast_text(1), integer_present()],
            both,
            truncated(&["5x", "50x", "100x", "150x"]),
        ),
        (
            "one-reporting-single",
            vec![cast_text(1)],
            (0..200).filter(|&row| row != 75).collect(),
            truncated(&["5x", "50x", "100x", "150x"]),
        ),
    ] {
        let (rows, warnings, count, pages) =
            predicate_pages(id, &[5, 100], &text, conditions, warn);
        assert_eq!(rows.unwrap(), kept, "{id}");
        assert_eq!(warnings, expected, "{id}");
        assert_eq!(count, expected.len(), "{id}");
        assert_eq!(pages, [200], "{id}");
    }

    // Strict: the cast fails at the first bad row that reaches it.
    for (id, conditions, failure) in [
        (
            "one-reporting-second-error",
            vec![integer_present(), cast_text(1)],
            "'50x'",
        ),
        (
            "one-reporting-first-error",
            vec![cast_text(1), integer_present()],
            "'5x'",
        ),
    ] {
        let (rows, _, _, pages) =
            predicate_pages(id, &[5, 100], &text, conditions, Flag::IN_SELECT_STMT);
        let error = rows.unwrap_err().to_string();
        assert!(error.contains(failure), "{id}: {error}");
        assert!(pages.is_empty(), "{id}: {pages:?}");
    }

    // A cast can still overflow under IGNORE_TRUNCATE, but SQL truth over
    // text reports only a truncated value: under IGNORE_TRUNCATE two such
    // predicates report nothing. With TRUNCATE_AS_WARNING both report, by
    // row. Either way they read one page.
    let bad = [texts(&[10, 100]), texts(&[20, 70])];
    for (id, flags, pages_read, reported) in [
        (
            "silent-truths",
            Flag::IN_SELECT_STMT | Flag::IGNORE_TRUNCATE,
            vec![200],
            vec![],
        ),
        (
            "reporting-truths",
            warn,
            vec![200],
            vec!["'10x'", "'20x'", "'70x'", "'100x'"],
        ),
    ] {
        let (rows, warnings, count, pages) =
            predicate_pages(id, &[], &bad, vec![text_truth(1), text_truth(2)], flags);
        assert_eq!(rows.unwrap(), (0..200).collect::<Vec<_>>(), "{id}");
        assert_eq!(count, reported.len(), "{id}: {warnings:?}");
        assert_eq!(warnings.len(), reported.len(), "{id}: {warnings:?}");
        for (warning, value) in warnings.iter().zip(reported) {
            assert!(warning.contains(value), "{id}: {warnings:?}");
        }
        assert_eq!(pages, pages_read, "{id}");
    }
}

/// A VARCHAR column as a predicate. Its SQL truth reads the text as DOUBLE
/// and reports a truncated value unless IGNORE_TRUNCATE.
fn text_truth(slot: usize) -> tipb::Expr {
    let mut column = Expr::column_ref(slot, FieldTypeTp::VarString).build();
    column.set_field_type(text_field());
    column
}

#[test]
fn a_stored_null_in_a_not_null_input_keeps_64_row_pages() {
    use tidb_query_datatype::{FieldTypeFlag, expr::Flag};
    // Column 0 is BIGINT NOT NULL, yet stores a NULL. `column 0 <=> column 0`
    // keeps every row, the NULL too; the receipt check then refuses it.
    let mut integer: FieldType = FieldTypeTp::LongLong.into();
    integer.set_flen(20);
    integer.set_flag(FieldTypeFlag::NOT_NULL.bits());
    let column = || {
        let mut column = Expr::column_ref(0, FieldTypeTp::LongLong).build();
        column.set_field_type(integer.clone());
        column
    };
    let mut same = Expr::scalar_func(ScalarFuncSig::NullEqInt, FieldTypeTp::LongLong).build();
    same.mut_field_type().set_flen(1);
    same.mut_field_type()
        .set_flag(FieldTypeFlag::BINARY.bits() | FieldTypeFlag::NOT_NULL.bits());
    same.mut_children().push(column());
    same.mut_children().push(column());
    for (id, null, bad, failure, pages_read) in [
        // The NULL survives in the first 64-row page, before the cast
        // fails at row 100 in the second: the receipt check fails first. One
        // page per batch would report the cast's error.
        (
            "stored-null-first",
            5,
            100,
            "NullabilityViolation",
            vec![64],
        ),
        // The cast fails in the first page, before the NULL's page.
        ("stored-null-later", 150, 20, "'20x'", vec![]),
    ] {
        let (rows, _, _, pages) = predicate_pages_with(
            id,
            integer.clone(),
            None,
            &[null],
            &[texts(&[bad])],
            vec![cast_text(1), same.clone()],
            Flag::IN_SELECT_STMT,
        );
        let error = rows.unwrap_err().to_string();
        assert!(error.contains(failure), "{id}: {error}");
        assert_eq!(pages, pages_read, "{id}");
    }
    // Filtered out by the cast's 0, the stored NULL is no error, and the
    // batch still reads the 64-row pages of before.
    let mut text = texts(&[]);
    text[5] = "0".to_owned();
    let (rows, _, _, pages) = predicate_pages_with(
        "stored-null-filtered",
        integer.clone(),
        None,
        &[5],
        &[text],
        vec![cast_text(1), same],
        Flag::IN_SELECT_STMT,
    );
    assert_eq!(
        rows.unwrap(),
        (0..200).filter(|&row| row != 5).collect::<Vec<_>>()
    );
    assert_eq!(pages, [64, 64, 64, 8]);
}
