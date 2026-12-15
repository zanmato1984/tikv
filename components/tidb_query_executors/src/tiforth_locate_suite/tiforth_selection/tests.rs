// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use futures::executor::block_on;
use tidb_query_datatype::{
    FieldTypeTp,
    codec::{batch::LazyBatchColumnVec, data_type::VectorValue},
};
use tipb_helper::ExprDefBuilder as Expr;

use super::*;
use crate::{BatchSelectionExecutor, util::mock_executor::MockExecutor};

fn binding() -> Selection {
    let ty = FieldTypeTp::LongLong;
    let mut selection = Selection::default();
    selection.set_conditions(
        vec![
            Expr::scalar_func(ScalarFuncSig::LtInt, ty)
                .push_child(Expr::column_ref(2, ty))
                .push_child(Expr::column_ref(0, ty))
                .build(),
        ]
        .into(),
    );
    selection
}

fn source(status: Result<BatchExecIsDrain>) -> MockExecutor {
    let mut warnings = EvalConfig::default().new_eval_warnings();
    let mut warning = tipb::Error::default();
    warning.set_code(1210);
    warning.set_msg("scan warning before the final row".into());
    warnings.warnings.push(warning);
    warnings.warning_cnt = 1;
    MockExecutor::new(
        vec![FieldTypeTp::LongLong.into(); 3],
        vec![BatchExecuteResult {
            physical_columns: LazyBatchColumnVec::from(vec![
                VectorValue::Int(vec![Some(6), Some(2), Some(1), Some(7), None].into()),
                VectorValue::Int(vec![Some(14), Some(13), Some(12), Some(11), Some(10)].into()),
                VectorValue::Int(vec![Some(5), Some(5), Some(-1), None, Some(0)].into()),
            ]),
            logical_rows: vec![2, 1, 0, 2, 4, 3],
            warnings,
            is_drained: status,
        }],
    )
}

#[test]
fn reordered_and_repeated_offsets_survive_partial_child_error_with_warning() {
    let scan = || source(Err(other_err!("scan failed after its valid prefix")));
    let query = Arc::new(EvalConfig::default());
    let desc = binding();
    let mut native =
        BatchSelectionExecutor::new(query.clone(), scan(), desc.get_conditions().to_vec()).unwrap();
    let child = scan();
    let quota = Arc::new(MemoryQuota::new(4096));
    let mut selected = Plan::bind(&desc, child.schema(), quota.clone())
        .unwrap()
        .build(child, query, "").expect("valid pipeline");
    let a = block_on(native.next_batch(32));
    let b = block_on(selected.next_batch(32));
    assert_eq!(a.logical_rows, [2, 0, 2]);
    assert_eq!(a.logical_rows, b.logical_rows);
    assert_eq!(a.warnings.warning_cnt, 1);
    assert_eq!(a.warnings.warning_cnt, b.warnings.warning_cnt);
    assert_eq!(a.warnings.warnings, b.warnings.warnings);
    assert_eq!(
        a.is_drained.unwrap_err().to_string(),
        b.is_drained.unwrap_err().to_string()
    );
    assert_eq!(b.physical_columns.rows_len(), 5);
    assert_eq!(b.physical_columns.columns_len(), 3);
    assert_eq!(quota.in_use(), 0);
}

#[test]
fn selection_allocation_refusal_preserves_the_child_error_if_present() {
    for failed in [false, true] {
        let child = source(if failed {
            Err(other_err!("child error takes precedence"))
        } else {
            Ok(BatchExecIsDrain::Drain)
        });
        let quota = Arc::new(MemoryQuota::new(8));
        let mut selected = Plan::bind(&binding(), child.schema(), quota.clone())
            .unwrap()
            .build(child, Arc::new(EvalConfig::default()), "").expect("valid pipeline");
        let result = block_on(selected.next_batch(32));
        assert!(result.logical_rows.is_empty());
        assert_eq!(result.warnings.warning_cnt, 1);
        let detail = result.is_drained.unwrap_err().to_string();
        if failed {
            assert!(detail.contains("child error takes precedence"), "{detail}");
        } else {
            assert!(
                detail.contains("denied") || detail.contains("Denied"),
                "{detail}"
            );
        }
        assert_eq!(quota.in_use(), 0);
    }
}

// docs/requirements.md#declared-not-null-at-host-receipt: the typed route
// binds a stored NULL under a NOT NULL DOUBLE declaration and rejects it only
// when the row survives the Selection.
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
    let mut selected = plan.build(source, config, "typed-nonnull").expect("valid pipeline");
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
// it across its survivor runs. SelectionExec drains a page inside one
// Fragment::push, so a later page with another validity binds only after
// every run of the earlier page was received. Page B stores NULLs in both
// NOT NULL operands of a filtered row; pages A and C store none.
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
        // A: rows 0, 2 and 4 survive as three runs.
        (
            vec![Some(1.0), Some(5.0), Some(2.0), Some(6.0), Some(3.0)],
            vec![Some(2.0), Some(2.0), Some(4.0), Some(4.0), Some(4.0)],
        ),
        // B: rows 0 and 2 survive as two runs; row 1 is NULL < NULL.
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
    let mut selected = plan.build(source, config, id).expect("valid pipeline");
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
        [
            (5, false, vec![1, 1, 1]),
            (5, false, vec![1, 1]),
            (3, true, vec![2]),
        ]
    );
    assert_eq!(trace.pipe_inputs, 3);
    // A and B each resumed after a parked survivor run.
    assert!(trace.continuations >= 3, "{}", trace.continuations);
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
