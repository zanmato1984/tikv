// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use futures::executor::block_on;
use tidb_query_datatype::{
    FieldTypeTp,
    codec::{batch::LazyBatchColumnVec, data_type::VectorValue},
};
use tikv_util::memory::MemoryQuota;
use tipb::ScalarFuncSig;
use tipb_helper::ExprDefBuilder as Expr;

use super::*;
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
        column
            .mut_field_type()
            .set_flag(FieldTypeFlag::NOT_NULL.bits());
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
    let plan = selection_for_test(
        &desc,
        source.schema(),
        quota,
        config.clone(),
        "typed-nonnull",
        NonZeroUsize::MIN,
    )
    .unwrap();
    let mut selected = plan
        .finish(
            source,
            None,
            &crate::runner::routes::Routes::new(true, None),
        )
        .expect("valid pipeline");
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

// Two Selections over one last page; the upper one's condition overflows
// on every row. Natively the lower Selection returned the page and
// finished. Here both nodes are stages of one fused fragment, which
// finishes or fails as a whole (`Fragment::feed`), so neither finishes. The
// meter_read checker accepts either count for an upstream stage.
#[cfg(feature = "testexport")]
#[test]
fn an_error_in_a_fused_fragment_ends_every_stage() {
    let column = || Expr::column_ref(0, FieldTypeTp::LongLong);
    let lower = Expr::scalar_func(ScalarFuncSig::GtInt, FieldTypeTp::LongLong)
        .push_child(column())
        .push_child(Expr::constant_int(0))
        .build();
    let upper = Expr::scalar_func(ScalarFuncSig::GtInt, FieldTypeTp::LongLong)
        .push_child(
            Expr::scalar_func(ScalarFuncSig::PlusInt, FieldTypeTp::LongLong)
                .push_child(column())
                .push_child(Expr::constant_int(i64::MAX)),
        )
        .push_child(Expr::constant_int(0))
        .build();
    let source = MockExecutor::new(
        vec![FieldTypeTp::LongLong.into()],
        vec![BatchExecuteResult {
            physical_columns: LazyBatchColumnVec::from(vec![VectorValue::Int(
                vec![Some(5); 3].into(),
            )]),
            logical_rows: vec![0, 1, 2],
            warnings: EvalConfig::default().new_eval_warnings(),
            is_drained: Ok(BatchExecIsDrain::Drain),
        }],
    );
    let (error, below, above) = two_selections("finish-fused", source, lower, upper);
    assert!(error.contains("BIGINT value is out of range"), "{error}");
    assert_eq!(below, (1, 0));
    assert_eq!(above, (1, 0));
}

// The upper Selection lets a physical NULL through its NOT NULL operands.
// The receipt rejects it on the fragment's output, after every filter, and
// belongs to no node: as the fragment's own failure, it ends every stage.
#[cfg(feature = "testexport")]
#[test]
fn a_receipt_failure_ends_every_stage() {
    use tidb_query_datatype::{FieldTypeFlag, codec::data_type::Real};

    let mut double: FieldType = FieldTypeTp::Double.into();
    double.set_flag(FieldTypeFlag::NOT_NULL.bits());
    let operand = |slot| {
        let mut column = Expr::column_ref(slot, FieldTypeTp::Double).build();
        column
            .mut_field_type()
            .set_flag(FieldTypeFlag::NOT_NULL.bits());
        column
    };
    let lower = Expr::scalar_func(ScalarFuncSig::GtInt, FieldTypeTp::LongLong)
        .push_child(Expr::column_ref(2, FieldTypeTp::LongLong))
        .push_child(Expr::constant_int(0))
        .build();
    let mut upper = Expr::scalar_func(ScalarFuncSig::NullEqReal, FieldTypeTp::LongLong).build();
    upper.mut_children().push(operand(0));
    upper.mut_children().push(operand(1));
    let real = |values: &[Option<f64>]| {
        let values: Vec<_> = values
            .iter()
            .map(|value| value.map(|value| Real::new(value).unwrap()))
            .collect();
        VectorValue::Real(values.into())
    };
    let source = MockExecutor::new(
        vec![double.clone(), double, FieldTypeTp::LongLong.into()],
        vec![BatchExecuteResult {
            physical_columns: LazyBatchColumnVec::from(vec![
                real(&[Some(1.0), None, Some(3.0)]),
                real(&[Some(1.0), None, Some(2.0)]),
                VectorValue::Int(vec![Some(5); 3].into()),
            ]),
            logical_rows: vec![0, 1, 2],
            warnings: EvalConfig::default().new_eval_warnings(),
            is_drained: Ok(BatchExecIsDrain::Drain),
        }],
    );
    let (error, below, above) = two_selections("finish-receipt", source, lower, upper);
    assert!(error.contains("NullabilityViolation"), "{error}");
    assert_eq!(below, (1, 0));
    assert_eq!(above, (1, 0));
}

/// Run `lower` then `upper` as two Selection nodes over `source`'s one page
/// and return the error with each node's (pipe inputs, finishes).
#[cfg(feature = "testexport")]
fn two_selections(
    id: &str,
    source: MockExecutor,
    lower: tipb::Expr,
    upper: tipb::Expr,
) -> (String, (usize, usize), (usize, usize)) {
    use crate::tiforth_projection_test::observe;

    let config = Arc::new(EvalConfig::default());
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let statement =
        RequestStatement::new(crate::tiforth_resolved::statement_settings(&config).unwrap());
    let ids = [format!("{id}-below"), format!("{id}-above")];
    let observed = ids.each_ref().map(|id| observe(id));
    let mut builder = Builder::new(
        source.schema(),
        config.clone(),
        crate::tiforth_memory::host_memory(quota.clone()),
        NonZeroUsize::MIN,
    );
    for (slot, (id, condition)) in ids.iter().zip([lower, upper]).enumerate() {
        let mut desc = Selection::default();
        desc.set_conditions(vec![condition].into());
        assert!(matches!(
            builder
                .selection(slot, id, &desc, config.clone(), &statement)
                .unwrap(),
            Binding::Bound(())
        ));
    }
    let mut selected = builder
        .finish(
            source,
            None,
            &crate::runner::routes::Routes::new(true, None),
        )
        .expect("valid pipeline");
    let error = block_on(selected.next_batch(32))
        .is_drained
        .unwrap_err()
        .to_string();
    drop(selected);
    assert_eq!(quota.in_use(), 0);
    let [below, above] = observed.map(|o| {
        let trace = o.trace.lock().unwrap();
        (trace.pipe_inputs, trace.finishes)
    });
    (error, below, above)
}

// A and C carry only valid values. B contains a physical NULL in a
// filtered row under each NOT NULL declaration. Each page keeps its own
// Arrow schema through Selection and the receipt of its final survivors.
#[cfg(feature = "testexport")]
#[test]
fn typed_nonnull_pages_keep_their_validity_binding_across_survivor_runs() {
    use tidb_query_datatype::{FieldTypeFlag, codec::data_type::Real};

    use crate::tiforth_projection_test::observe;

    let mut field: FieldType = FieldTypeTp::Double.into();
    field.set_flag(FieldTypeFlag::NOT_NULL.bits());
    let column = |slot| {
        let mut column = Expr::column_ref(slot, FieldTypeTp::Double).build();
        column
            .mut_field_type()
            .set_flag(FieldTypeFlag::NOT_NULL.bits());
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
    let plan = selection_for_test(
        &desc,
        source.schema(),
        quota.clone(),
        config.clone(),
        id,
        NonZeroUsize::MIN,
    )
    .unwrap();
    let mut selected = plan
        .finish(
            source,
            None,
            &crate::runner::routes::Routes::new(true, None),
        )
        .expect("valid pipeline");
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
    // declared layout; B relaxes both operands. The traversal is not an extra
    // column.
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
    assert_eq!(declared.fields().len(), 2);
    assert!(declared.fields().iter().all(|f| !f.is_nullable()));
    assert_eq!(layouts[1].fields().len(), 2);
    assert!(layouts[1].fields().iter().all(|f| f.is_nullable()));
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
    condition
        .mut_children()
        .push(Expr::column_ref(0, FieldTypeTp::Long).build());
    condition
        .mut_children()
        .push(Expr::column_ref(1, FieldTypeTp::Long).build());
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
    let plan = selection_for_test(
        &desc,
        source.schema(),
        quota.clone(),
        config.clone(),
        id,
        NonZeroUsize::MIN,
    )
    .unwrap();
    let mut selected = plan
        .finish(
            source,
            None,
            &crate::runner::routes::Routes::new(true, None),
        )
        .expect("valid pipeline");
    let output = block_on(selected.next_batch(32));
    assert!(output.is_drained.is_ok());
    assert_eq!(output.logical_rows, [0, 3]);
    assert!(output.physical_columns[0].is_raw());
    let trace = observation.trace.lock().unwrap();
    let [(_, layout)] = trace.input_layouts.as_slice() else {
        panic!("{:?}", trace.input_layouts);
    };
    let types: Vec<_> = layout
        .fields()
        .iter()
        .map(|f| f.data_type().clone())
        .collect();
    assert_eq!(types, [DataType::Int32, DataType::Int32]);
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
    let plan = selection_for_test(
        &desc,
        source.schema(),
        quota.clone(),
        config.clone(),
        id,
        NonZeroUsize::MIN,
    )
    .unwrap();
    let mut selected = plan
        .finish(
            source,
            None,
            &crate::runner::routes::Routes::new(true, None),
        )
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
