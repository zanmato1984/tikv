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
use crate::{
    BatchSelectionExecutor, tiforth_bigint::integer_type, util::mock_executor::MockExecutor,
};

fn select(
    desc: &Selection,
    source: MockExecutor,
    quota: Arc<MemoryQuota>,
    config: Arc<EvalConfig>,
    id: &str,
    tasks: NonZeroUsize,
) -> Result<Stream<MockExecutor>> {
    selection_for_test(desc, source.schema(), quota, config, id, tasks)?.finish(
        source,
        None,
        &crate::runner::routes::Routes::new(true, None),
    )
}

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
    let mut selected = select(
        &desc,
        child,
        quota.clone(),
        query,
        "",
        std::num::NonZeroUsize::MIN,
    )
    .expect("valid pipeline");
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
        let mut selected = select(
            &binding(),
            child,
            quota.clone(),
            Arc::new(EvalConfig::default()),
            "",
            std::num::NonZeroUsize::MIN,
        )
        .expect("valid pipeline");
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

fn pair_binding(second: [usize; 2]) -> Selection {
    let ty = FieldTypeTp::LongLong;
    let condition = |a, b| {
        Expr::scalar_func(ScalarFuncSig::LtInt, ty)
            .push_child(Expr::column_ref(a, ty))
            .push_child(Expr::column_ref(b, ty))
            .build()
    };
    let mut desc = Selection::default();
    desc.set_conditions(vec![condition(0, 1), condition(second[0], second[1])].into());
    desc
}

#[test]
fn two_comparisons_keep_the_childs_physical_offsets_and_one_query_account() {
    let desc = pair_binding([2, 3]);
    let ty = FieldTypeTp::LongLong;
    let query = Arc::new(EvalConfig::default());
    let scan = || {
        MockExecutor::new(
            vec![ty.into(); 4],
            vec![BatchExecuteResult {
                physical_columns: LazyBatchColumnVec::from(vec![
                    VectorValue::Int(vec![Some(1), Some(2), None, Some(1), Some(2)].into()),
                    VectorValue::Int(vec![Some(4), Some(1), Some(4), Some(5), Some(3)].into()),
                    VectorValue::Int(vec![Some(5), Some(3), Some(1), None, Some(8)].into()),
                    VectorValue::Int(vec![Some(7), Some(4), Some(9), Some(1), Some(4)].into()),
                ]),
                logical_rows: vec![4, 0, 3, 2, 1, 0],
                warnings: EvalConfig::default().new_eval_warnings(),
                is_drained: Ok(BatchExecIsDrain::Drain),
            }],
        )
    };
    let mut native =
        BatchSelectionExecutor::new(query.clone(), scan(), desc.get_conditions().to_vec()).unwrap();
    let source = scan();
    let quota = Arc::new(MemoryQuota::new(4096));
    let mut selected =
        select(&desc, source, quota.clone(), query, "", NonZeroUsize::MIN).expect("valid pipeline");
    let expected = block_on(native.next_batch(32));
    let actual = block_on(selected.next_batch(32));
    assert_eq!(expected.logical_rows, [0, 0]);
    assert_eq!(actual.logical_rows, expected.logical_rows);
    assert_eq!(actual.is_drained.unwrap(), BatchExecIsDrain::Drain);
    assert_eq!(actual.warnings.warning_cnt, expected.warnings.warning_cnt);
    assert_eq!(actual.physical_columns.rows_len(), 5);
    assert_eq!(quota.in_use(), 0);
}

fn raw_source(
    columns: [&[&[u8]]; 4],
    rows: &[usize],
    status: Result<BatchExecIsDrain>,
) -> MockExecutor {
    use tidb_query_datatype::codec::batch::LazyBatchColumn;
    let encoded: Vec<_> = columns
        .iter()
        .map(|values| {
            let mut column = LazyBatchColumn::raw_with_capacity(values.len());
            for value in *values {
                column.mut_raw().push(value);
            }
            column
        })
        .collect();
    let handles = (0..columns[0].len()).map(|i| vec![i as u8]).collect();
    let mut warnings = EvalConfig::default().new_eval_warnings();
    let mut warning = tipb::Error::default();
    warning.set_code(1210);
    warning.set_msg("warning from the scan".into());
    warnings.warnings.push(warning);
    warnings.warning_cnt = 1;
    MockExecutor::new(
        vec![FieldTypeTp::LongLong.into(); 4],
        vec![BatchExecuteResult {
            physical_columns: LazyBatchColumnVec::with_columns_and_extra_common_handle_keys(
                encoded,
                Some(handles),
            ),
            logical_rows: rows.to_vec(),
            warnings,
            is_drained: status,
        }],
    )
}

#[test]
fn malformed_cells_follow_condition_slot_and_physical_row_order() {
    use tidb_query_datatype::codec::datum::{
        COMPACT_BYTES_FLAG, FLOAT_FLAG, NIL_FLAG, VAR_INT_FLAG,
    };
    let one = &[VAR_INT_FLAG, 2][..];
    let two = &[VAR_INT_FLAG, 4][..];
    let null = &[NIL_FLAG][..];
    let bytes = &[COMPACT_BYTES_FLAG][..];
    let float = &[FLOAT_FLAG][..];
    let query = Arc::new(EvalConfig::default());
    let demand = [3, 1, 2, 0, 3];
    for (a, c, d, second, error_flag) in [
        // A later bad first-predicate cell precedes an earlier bad second-predicate cell.
        (
            [one, two, null, float],
            [bytes, one, one, one],
            [two; 4],
            [2, 3],
            Some(FLOAT_FLAG),
        ),
        // TRUE runs at opposite ends. Column 2 wins over a bad earlier cell in column 3,
        // even when the expression spells its operands in reverse order.
        (
            [one, two, null, one],
            [one, bytes, bytes, float],
            [bytes, two, two, two],
            [3, 2],
            Some(FLOAT_FLAG),
        ),
        // The same native column has two different errors. Physical row zero is decoded
        // first despite row three appearing first (and twice) in the logical mapping.
        (
            [one, two, null, one],
            [float, one, one, bytes],
            [two; 4],
            [2, 3],
            Some(FLOAT_FLAG),
        ),
        // Neither FALSE nor UNKNOWN can expose a malformed second operand.
        (
            [one, two, null, one],
            [one, bytes, float, one],
            [two; 4],
            [2, 3],
            None,
        ),
    ] {
        let desc = pair_binding(second);
        let scan = || {
            raw_source(
                [&a, &[two; 4], &c, &d],
                &demand,
                Ok(BatchExecIsDrain::Drain),
            )
        };
        let mut native =
            BatchSelectionExecutor::new(query.clone(), scan(), desc.get_conditions().to_vec())
                .unwrap();
        let src = scan();
        let quota = Arc::new(MemoryQuota::new(4096));
        let mut selected = select(
            &desc,
            src,
            quota.clone(),
            query.clone(),
            "",
            std::num::NonZeroUsize::MIN,
        )
        .expect("valid pipeline");
        let mut expected = block_on(native.next_batch(64));
        let mut actual = block_on(selected.next_batch(64));
        assert_eq!(actual.logical_rows, expected.logical_rows);
        assert_eq!(actual.warnings.warnings, expected.warnings.warnings);
        assert_eq!(actual.warnings.warning_cnt, 1);
        assert_eq!(
            actual.physical_columns.take_extra_common_handle_keys(),
            expected.physical_columns.take_extra_common_handle_keys()
        );
        assert_eq!(
            (
                actual.physical_columns.rows_len(),
                actual.physical_columns.columns_len()
            ),
            (4, 4)
        );
        for slot in 0..4 {
            assert_eq!(
                actual.physical_columns[slot].is_raw(),
                expected.physical_columns[slot].is_raw()
            );
        }
        if let Some(flag) = error_flag {
            let error = expected.is_drained.unwrap_err().to_string();
            assert!(
                error.contains(&format!("Unsupported datum flag {flag} for Int vector")),
                "{error}"
            );
            assert_eq!(actual.is_drained.unwrap_err().to_string(), error);
            assert!(actual.logical_rows.is_empty());
        } else {
            assert_eq!(actual.logical_rows, [3, 0, 3]);
            assert_eq!(actual.is_drained.unwrap(), BatchExecIsDrain::Drain);
        }
        assert_eq!(quota.in_use(), 0);
    }
}

#[test]
fn invalid_second_condition_declines_the_complete_request() {
    use tidb_query_datatype::FieldTypeFlag;
    let fields = vec![FieldTypeTp::LongLong.into(); 4];
    let quota = Arc::new(MemoryQuota::new(4096));
    let accepts = |spec: &Selection| {
        let config = Arc::new(EvalConfig::default());
        let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
        let mut candidate = Builder::new(
            &fields,
            config.clone(),
            crate::tiforth_memory::host_memory(quota.clone()),
            NonZeroUsize::MIN,
        );
        let accepted = matches!(
            candidate.selection(
                0,
                "",
                spec,
                config,
                &crate::tiforth_resolved::RequestStatement::new(settings),
            ),
            Ok(Binding::Bound(()))
        );
        if !accepted {
            assert!(candidate.nodes.is_empty());
            assert!(candidate.stages.is_empty());
        }
        accepted
    };
    let good = pair_binding([2, 3]);
    assert!(accepts(&good));
    let mut sig = good.clone();
    sig.mut_conditions()[1].set_sig(ScalarFuncSig::GtInt);
    assert!(accepts(&sig));
    sig.mut_conditions()[1].set_sig(ScalarFuncSig::HexIntArg);
    assert!(!accepts(&sig));
    let mut nullable = good.clone();
    nullable.mut_conditions()[1]
        .mut_field_type()
        .set_flag(FieldTypeFlag::NOT_NULL.bits());
    assert!(!accepts(&nullable));
    let mut signed = good.clone();
    signed.mut_conditions()[1].mut_children()[0]
        .mut_field_type()
        .set_flag(FieldTypeFlag::UNSIGNED.bits());
    // A ColumnRef is an offset. The source's signed type takes
    // precedence over a conflicting wire hint, as in native RPN.
    assert!(accepts(&signed));
    let one = &[8, 2][..];
    let two = &[8, 4][..];
    let minus_one = &[8, 1][..];
    let src = raw_source(
        [&[one], &[two], &[minus_one], &[one]],
        &[0],
        Ok(BatchExecIsDrain::Drain),
    );
    let mut op = select(
        &signed,
        src,
        quota.clone(),
        Arc::new(EvalConfig::default()),
        "",
        NonZeroUsize::MIN,
    )
    .unwrap();
    let result = block_on(op.next_batch(1));
    assert_eq!(result.is_drained.unwrap(), BatchExecIsDrain::Drain);
    assert_eq!(result.logical_rows, [0]);
    drop(op);
    let mut index = good.clone();
    index.mut_conditions()[1].mut_children()[0].set_val(vec![0; 4]);
    assert!(!accepts(&index));
    let mut extra = good.clone();
    extra
        .mut_conditions()
        .push(good.get_conditions()[0].clone());
    // The complete descriptor can now have more than two conditions.
    assert!(accepts(&extra));
    assert_eq!(quota.in_use(), 0);
}

#[test]
fn nonnull_pair_binds_original_and_evaluates_a_physical_null_in_tiforth() {
    use tidb_query_datatype::FieldTypeFlag;
    let mut desc = pair_binding([2, 3]);
    desc.mut_conditions()[1].mut_children()[0]
        .mut_field_type()
        .set_flag(FieldTypeFlag::NOT_NULL.bits());
    let mut src = raw_source(
        [
            &[&[8, 2], &[8, 2]],
            &[&[8, 4], &[8, 4]],
            &[&[0], &[8, 2]],
            &[&[8, 4], &[8, 4]],
        ],
        &[0, 1],
        Ok(BatchExecIsDrain::Drain),
    );
    src.schema[2].set_flag(FieldTypeFlag::NOT_NULL.bits());
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let mut selected = select(
        &desc,
        src,
        quota.clone(),
        Arc::new(EvalConfig::default()),
        "nonnull-wire",
        NonZeroUsize::MIN,
    )
    .unwrap();
    assert!(!selected.input.field(2).is_nullable());
    assert_eq!(selected.nodes.len(), 1);
    assert_eq!(selected.nodes[0].typed.len(), 2);
    let result = block_on(selected.next_batch(32));
    assert_eq!(result.logical_rows, [1]);
    assert_eq!(result.is_drained.unwrap(), BatchExecIsDrain::Drain);
    assert_eq!(quota.in_use(), 0);
}

#[test]
fn fragment_errors_keep_native_sql_codes_and_report_program_failures() {
    use tidb_query_common::error::{Error, ErrorInner, EvaluateError};
    use tiforth_operator::expression_program::ProgramError;

    let native = Error::from(EvaluateError::Custom {
        code: 1292,
        msg: "native truncation".to_owned(),
    });
    let mut selected = select(
        &binding(),
        source(Err(native)),
        Arc::new(MemoryQuota::new(1 << 20)),
        Arc::new(EvalConfig::default()),
        "",
        NonZeroUsize::MIN,
    )
    .unwrap();
    let err = block_on(selected.next_batch(32)).is_drained.unwrap_err();
    let ErrorInner::Evaluate(native) = *err.0 else {
        panic!("expected a native evaluation error");
    };
    assert_eq!(native.code(), 1292);
    assert_eq!(native.to_string(), "native truncation");

    let failure = ProgramError::Layout(tiforth_types::ErrorCode::NullabilityViolation);
    let err = diagnostic(crate::tiforth_resolved::projection_failure(failure.into()));
    let ErrorInner::Evaluate(program) = *err.0 else {
        panic!("expected a TiForth diagnostic");
    };
    assert_eq!(program.code(), 10000);
    assert!(
        program
            .to_string()
            .ends_with("expression projection: Layout(NullabilityViolation)"),
        "{program}"
    );
}

#[cfg(feature = "testexport")]
#[test]
fn second_projection_refusal_returns_the_original_page_and_preserves_a_prior_error() {
    use crate::tiforth_projection_test::observe;
    let desc = pair_binding([2, 3]);
    let one = &[8, 2][..];
    let two = &[8, 4][..];
    let demand: Vec<_> = (0..64).collect();
    for child_failed in [false, true] {
        let status = if child_failed {
            Err(other_err!("scan stopped"))
        } else {
            Ok(BatchExecIsDrain::Drain)
        };
        let src = raw_source(
            [&[one; 64], &[two; 64], &[one; 64], &[two; 64]],
            &demand,
            status,
        );
        // Enough for the first pair. The second condition reads another
        // pair of columns while the original page is still resident.
        let quota = Arc::new(MemoryQuota::new(1408));
        let id = "ordered-second-refusal";
        let observation = observe(id);
        let mut selected = select(
            &desc,
            src,
            quota.clone(),
            Arc::new(EvalConfig::default()),
            id,
            std::num::NonZeroUsize::MIN,
        )
        .expect("valid pipeline");
        let mut actual = block_on(selected.next_batch(64));
        let error = actual.is_drained.unwrap_err().to_string();
        if child_failed {
            assert!(error.contains("scan stopped"), "{error}");
        } else {
            assert!(error.to_ascii_lowercase().contains("denied"), "{error}");
        }
        assert!(actual.logical_rows.is_empty());
        assert_eq!(actual.physical_columns.rows_len(), 64);
        assert_eq!(
            actual
                .physical_columns
                .take_extra_common_handle_keys()
                .unwrap()
                .len(),
            64
        );
        assert_eq!(actual.warnings.warning_cnt, 1);
        let trace = observation.trace.lock().unwrap();
        assert_eq!(trace.ordered_inputs, [(64, 64)]);
        assert_eq!((trace.native, trace.pipe_inputs, trace.finishes), (0, 1, 0));
        assert_eq!(trace.selection_fragments.len(), 1);
        assert_eq!(quota.in_use(), 0);
    }
}

#[cfg(feature = "testexport")]
#[test]
fn one_task_resumes_for_real_pages_and_continues_the_same_second_input() {
    use crate::tiforth_projection_test::observe;
    let desc = pair_binding([2, 3]);
    let one = &[8, 2][..];
    let two = &[8, 4][..];
    let query = Arc::new(EvalConfig::default());
    for child_failed in [false, true] {
        let scan = || {
            let page = |rows: &[usize], status| {
                raw_source(
                    [&[one; 3], &[two; 3], &[one, two, one], &[two; 3]],
                    rows,
                    status,
                )
                .results
                .next()
                .unwrap()
            };
            let final_status = if child_failed {
                Err(other_err!("valid prefix before scan error"))
            } else {
                Ok(BatchExecIsDrain::Drain)
            };
            MockExecutor::new(
                vec![FieldTypeTp::LongLong.into(); 4],
                vec![
                    page(&[2, 1, 0, 2], Ok(BatchExecIsDrain::Remain)),
                    page(&[], Ok(BatchExecIsDrain::Remain)),
                    page(&[1, 0], final_status),
                ],
            )
        };
        let mut native =
            BatchSelectionExecutor::new(query.clone(), scan(), desc.get_conditions().to_vec())
                .unwrap();
        let quota = Arc::new(MemoryQuota::new(4096));
        let src = scan();
        let observation = observe("ordered-task");
        let mut exec = select(
            &desc,
            src,
            quota.clone(),
            query.clone(),
            "ordered-task",
            std::num::NonZeroUsize::MIN,
        )
        .expect("valid pipeline");
        for rows in [&[2, 0, 2][..], &[][..], &[0][..]] {
            let a = block_on(native.next_batch(64));
            let b = block_on(exec.next_batch(64));
            assert_eq!(a.logical_rows, rows);
            assert_eq!(b.logical_rows, a.logical_rows);
            assert_eq!(a.warnings.warnings, b.warnings.warnings);
            assert_eq!(
                a.is_drained.map_err(|e| e.to_string()),
                b.is_drained.map_err(|e| e.to_string())
            );
        }
        let trace = observation.trace.lock().unwrap();
        assert_eq!(
            trace.selection_fragments,
            [(1, 1, vec!["selection".into(), "selection".into()])]
        );
        assert_eq!(trace.ordered_inputs, [(4, 4), (2, 2)]);
        assert_eq!(trace.pipe_inputs, 2);
        // A page's survivors leave in one offer (#187): no continuation.
        assert_eq!(trace.continuations, 0);
        assert_eq!(trace.resumes, 1);
        // An upstream failure is terminal after the prefix is delivered,
        // and, as a native Selection that returns it, the stage has not
        // finished.
        assert_eq!(trace.finishes, usize::from(!child_failed));
        assert_eq!(quota.in_use(), 0);
    }
}

#[cfg(feature = "testexport")]
#[test]
fn two_bp_tasks_share_the_complete_bound_selection_and_both_compiled_functions() {
    use crate::tiforth_projection_test::observe;
    let one = &[8, 2][..];
    let two = &[8, 4][..];
    let mut batches = Vec::new();
    for rows in [[2, 1, 0, 2], [1, 0, 1, 2]] {
        batches.push(
            raw_source(
                [&[one; 3], &[two; 3], &[one, two, one], &[two; 3]],
                &rows,
                Ok(BatchExecIsDrain::Remain),
            )
            .results
            .next()
            .unwrap(),
        );
    }
    batches.last_mut().unwrap().is_drained = Ok(BatchExecIsDrain::Drain);
    let source = MockExecutor::new(vec![FieldTypeTp::LongLong.into(); 4], batches);
    // Two parallel pipes each admit a continuation slot per task
    // (expression_program/parked.rs). Run under the normal host quota,
    // then separately exercise the 4 KiB budget of the old single pipe.
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let id = "two-task-binding";
    let observation = observe(id);
    let watch: crate::tiforth_stream::probe::Watch = Arc::default();
    observation.trace.lock().unwrap().stream = Some(watch.clone());
    let plan = selection_for_test(
        &pair_binding([2, 3]),
        source.schema(),
        quota.clone(),
        Arc::new(EvalConfig::default()),
        id,
        NonZeroUsize::new(2).unwrap(),
    )
    .unwrap();
    assert_eq!(plan.stages.len(), 2);
    assert_eq!(plan.nodes.len(), 1);
    // One bind per condition and one attempt for the whole descriptor.
    // Neither constructing the task group nor feeding the two lanes binds again.
    let binds = observation.trace.lock().unwrap().bind_attempts;
    assert_eq!(binds, plan.stages.len() + 1);
    let a = Arc::downgrade(&plan.stages[0]);
    let b = Arc::downgrade(&plan.stages[1]);
    assert!(!a.ptr_eq(&b));
    let mut selected = plan
        .finish(
            source,
            None,
            &crate::runner::routes::Routes::new(true, None),
        )
        .unwrap();
    for (expected, end) in [(vec![2, 0, 2], false), (vec![0, 2], true)] {
        let batch = block_on(selected.next_batch(64));
        assert_eq!(batch.logical_rows, expected);
        assert_eq!(batch.is_drained.unwrap().stop(), end);
    }
    let trace = observation.trace.lock().unwrap();
    assert_eq!(trace.pipe_inputs, 2);
    assert_eq!(trace.continuations, 0);
    assert_eq!(trace.bind_attempts, binds);
    assert_eq!(
        trace.selection_fragments,
        [(1, 2, vec!["selection".into(), "selection".into()])]
    );
    let probe = watch.lock().unwrap();
    for lane in [0, 1] {
        let calls: Vec<_> = probe.calls.iter().filter(|c| c.0 == lane).collect();
        assert_eq!(calls.len(), 2);
        assert!(calls[0].2.ptr_eq(&a));
        assert!(calls[1].2.ptr_eq(&b));
    }
    drop(probe);
    drop(trace);
    drop(selected);
    assert!(a.upgrade().is_none() && b.upgrade().is_none());
    assert_eq!(quota.in_use(), 0);

    let quota = Arc::new(MemoryQuota::new(4096));
    let watch = crate::tiforth_count_test::observe_first_page(&quota);
    let src = raw_source(
        [&[one; 3], &[two; 3], &[one, two, one], &[two; 3]],
        &[2, 1, 0, 2],
        Ok(BatchExecIsDrain::Drain),
    );
    let mut op = select(
        &pair_binding([2, 3]),
        src,
        quota.clone(),
        Arc::new(EvalConfig::default()),
        "",
        NonZeroUsize::new(2).unwrap(),
    )
    .unwrap();
    let result = block_on(op.next_batch(64));
    assert!(result.logical_rows.is_empty());
    assert!(
        result
            .is_drained
            .unwrap_err()
            .to_string()
            .to_ascii_lowercase()
            .contains("denied")
    );
    let denied = watch.denial().unwrap();
    assert_eq!(
        denied.site,
        ::tiforth_memory::SiteId::engine(::tiforth_memory::EngineSpace::Core, 0x490e)
    );
    assert!(denied.in_use + denied.layout.charge() > quota.capacity());
    drop(op);
    assert_eq!(quota.in_use(), 0);
}

#[test]
fn ordered_literal_inputs_bind_both_positions_and_signedness() {
    let ty = FieldTypeTp::LongLong;
    let signed = Expr::constant_int(-1);
    let unsigned = Expr::constant_uint(u64::MAX);
    for (left, right, expected) in [
        (signed, Expr::column_ref(2, ty), vec![1, 0, 4]),
        (Expr::column_ref(2, ty), unsigned, vec![2, 1, 0, 2, 4]),
    ] {
        let mut spec = Selection::default();
        spec.set_conditions(
            vec![
                Expr::scalar_func(ScalarFuncSig::NeInt, ty)
                    .push_child(left)
                    .push_child(right)
                    .build(),
            ]
            .into(),
        );
        let child = source(Ok(BatchExecIsDrain::Drain));
        let quota = Arc::new(MemoryQuota::new(4096));
        let mut filtered = select(
            &spec,
            child,
            quota.clone(),
            Arc::new(EvalConfig::default()),
            "",
            std::num::NonZeroUsize::MIN,
        )
        .expect("valid pipeline");
        let batch = block_on(filtered.next_batch(32));
        assert_eq!(batch.logical_rows, expected);
        assert_eq!(batch.is_drained.unwrap(), BatchExecIsDrain::Drain);
        assert_eq!(quota.in_use(), 0);
    }
}

// docs/requirements.md#declared-not-null-at-host-receipt: a stored NULL under
// a NOT NULL declaration that survives the Selection is rejected after the
// earlier pages were delivered; a NULL that the Selection filters passes.
fn nonnull_pages(pages: Vec<[Vec<Option<i64>>; 4]>) -> MockExecutor {
    use tidb_query_datatype::FieldTypeFlag;
    let mut schema: Vec<FieldType> = vec![FieldTypeTp::LongLong.into(); 4];
    for field in &mut schema {
        field.set_flag(FieldTypeFlag::NOT_NULL.bits());
    }
    let last = pages.len() - 1;
    let results = pages
        .into_iter()
        .enumerate()
        .map(|(index, columns)| {
            let rows = (0..columns[0].len()).collect();
            BatchExecuteResult {
                physical_columns: LazyBatchColumnVec::from(
                    columns
                        .map(|values| VectorValue::Int(values.into()))
                        .to_vec(),
                ),
                logical_rows: rows,
                warnings: EvalConfig::default().new_eval_warnings(),
                is_drained: Ok(if index == last {
                    BatchExecIsDrain::Drain
                } else {
                    BatchExecIsDrain::Remain
                }),
            }
        })
        .collect();
    MockExecutor::new(schema, results)
}

fn nonnull_condition(signature: ScalarFuncSig, a: usize, b: usize) -> tipb::Expr {
    use tidb_query_datatype::FieldTypeFlag;
    let ty = FieldTypeTp::LongLong;
    let column = |slot| {
        let mut column = Expr::column_ref(slot, ty).build();
        column
            .mut_field_type()
            .set_flag(FieldTypeFlag::NOT_NULL.bits());
        column
    };
    let mut condition = Expr::scalar_func(signature, ty).build();
    condition.mut_children().push(column(a));
    condition.mut_children().push(column(b));
    condition
}

/// Native TiKV Selection over the same NOT NULL pages, one result per page.
/// Native reads a cell's NULL from the column, as Go TiDB reads the chunk's
/// null bitmap, so a stored NULL that survives reaches the result.
fn native_nonnull_rows(pages: Vec<[Vec<Option<i64>>; 4]>, desc: &Selection) -> Vec<Vec<usize>> {
    let count = pages.len();
    let mut native = BatchSelectionExecutor::new(
        Arc::new(EvalConfig::default()),
        nonnull_pages(pages),
        desc.get_conditions().to_vec(),
    )
    .unwrap();
    (0..count)
        .map(|_| {
            let result = block_on(native.next_batch(32));
            result.is_drained.unwrap();
            result.logical_rows
        })
        .collect()
}

#[test]
fn surviving_physical_null_in_a_nonnull_pair_is_rejected_at_receipt() {
    let mut desc = Selection::default();
    desc.set_conditions(vec![nonnull_condition(ScalarFuncSig::NullEqInt, 0, 1)].into());
    let source = nonnull_pages(vec![
        [
            vec![Some(1), Some(2)],
            vec![Some(1), Some(3)],
            vec![None; 2],
            vec![None; 2],
        ],
        [
            vec![Some(4), None],
            vec![Some(4), None],
            vec![None; 2],
            vec![None; 2],
        ],
    ]);
    let mut selected = select(
        &desc,
        source,
        Arc::new(MemoryQuota::new(64 << 20)),
        Arc::new(EvalConfig::default()),
        "nonnull-survivor",
        std::num::NonZeroUsize::MIN,
    )
    .expect("valid pipeline");
    let first = block_on(selected.next_batch(32));
    assert_eq!(first.logical_rows, [0]);
    assert_eq!(first.is_drained.unwrap(), BatchExecIsDrain::Remain);
    let second = block_on(selected.next_batch(32));
    let error = second.is_drained.unwrap_err().to_string();
    assert!(error.contains("NullabilityViolation"), "{error}");
}

// Raft #refine:#52 (part E of #27): the single comparison that replaced the
// LOCATE suite's BIGINT Selection no longer rejects a stored NULL under a NOT
// NULL declaration on input. A NULL the comparison filters passes; a NULL
// that survives is rejected at receipt, after the earlier pages, on every
// task count.
#[test]
fn single_comparison_checks_a_nonnull_declaration_at_receipt() {
    for tasks in [1, 4] {
        let tasks = std::num::NonZeroUsize::new(tasks).unwrap();
        let mut desc = Selection::default();
        desc.set_conditions(vec![nonnull_condition(ScalarFuncSig::LtInt, 0, 1)].into());
        let pages = vec![
            [
                vec![None, Some(1)],
                vec![Some(5), Some(5)],
                vec![None; 2],
                vec![None; 2],
            ],
            [
                vec![Some(7), Some(2)],
                vec![Some(5), Some(5)],
                vec![None; 2],
                vec![None; 2],
            ],
        ];
        // The NULL is filtered: native returns the same rows.
        assert_eq!(
            native_nonnull_rows(pages.clone(), &desc),
            [vec![1], vec![1]]
        );
        let source = nonnull_pages(pages);
        let mut selected = select(
            &desc,
            source,
            Arc::new(MemoryQuota::new(64 << 20)),
            Arc::new(EvalConfig::default()),
            "nonnull-single-filtered",
            tasks,
        )
        .expect("valid pipeline");
        let first = block_on(selected.next_batch(32));
        assert_eq!(first.logical_rows, [1], "{tasks}");
        assert_eq!(first.is_drained.unwrap(), BatchExecIsDrain::Remain);
        let second = block_on(selected.next_batch(32));
        assert_eq!(second.logical_rows, [1], "{tasks}");
        assert_eq!(second.is_drained.unwrap(), BatchExecIsDrain::Drain);

        let mut desc = Selection::default();
        desc.set_conditions(vec![nonnull_condition(ScalarFuncSig::NullEqInt, 0, 1)].into());
        let pages = vec![
            [
                vec![Some(1), Some(2)],
                vec![Some(1), Some(3)],
                vec![None; 2],
                vec![None; 2],
            ],
            [
                vec![Some(4), None],
                vec![Some(4), None],
                vec![None; 2],
                vec![None; 2],
            ],
        ];
        // The NULL survives: native returns it as a row; TiForth rejects it.
        assert_eq!(
            native_nonnull_rows(pages.clone(), &desc),
            [vec![0], vec![0, 1]]
        );
        let source = nonnull_pages(pages);
        let mut selected = select(
            &desc,
            source,
            Arc::new(MemoryQuota::new(64 << 20)),
            Arc::new(EvalConfig::default()),
            "nonnull-single-survivor",
            tasks,
        )
        .expect("valid pipeline");
        let first = block_on(selected.next_batch(32));
        assert_eq!(first.logical_rows, [0], "{tasks}");
        assert_eq!(first.is_drained.unwrap(), BatchExecIsDrain::Remain);
        let second = block_on(selected.next_batch(32));
        let error = second.is_drained.unwrap_err().to_string();
        assert!(error.contains("NullabilityViolation"), "{tasks}: {error}");
    }
}

// Raft #refine:#52: the two-condition Selection keeps per-task state for the
// first comparison (`take_first_receipt(task)`), so the check runs on 1 and 4
// tasks with the surviving NULL on page 2, which task 1 takes when there are 4.
#[test]
fn ordered_pair_checks_the_first_comparison_on_final_survivors() {
    for tasks in [1, 4] {
        let tasks = std::num::NonZeroUsize::new(tasks).unwrap();
        for (second_left, survives) in [(Some(1), true), (Some(3), false)] {
            let mut desc = Selection::default();
            desc.set_conditions(
                vec![
                    nonnull_condition(ScalarFuncSig::NullEqInt, 0, 1),
                    nonnull_condition(ScalarFuncSig::LtInt, 2, 3),
                ]
                .into(),
            );
            let pages = vec![
                // Page 1: row 0 survives, row 1 fails the first comparison.
                [
                    vec![Some(4), Some(6)],
                    vec![Some(4), Some(7)],
                    vec![Some(1), Some(1)],
                    vec![Some(2), Some(2)],
                ],
                // Page 2: row 1 stores NULL in the NOT NULL pair and survives
                // the first comparison; the second decides whether it is kept.
                [
                    vec![Some(5), None],
                    vec![Some(5), None],
                    vec![Some(1), second_left],
                    vec![Some(2), Some(2)],
                ],
            ];
            // Native returns the stored NULL row when it survives both
            // comparisons; TiForth rejects it.
            let native_last = if survives { vec![0, 1] } else { vec![0] };
            assert_eq!(
                native_nonnull_rows(pages.clone(), &desc),
                [vec![0], native_last]
            );
            let source = nonnull_pages(pages);
            let mut selected = select(
                &desc,
                source,
                Arc::new(MemoryQuota::new(64 << 20)),
                Arc::new(EvalConfig::default()),
                "nonnull-ordered",
                tasks,
            )
            .expect("valid pipeline");
            let first = block_on(selected.next_batch(32));
            assert_eq!(first.logical_rows, [0], "{tasks}");
            assert_eq!(
                first.is_drained.unwrap(),
                BatchExecIsDrain::Remain,
                "{tasks}"
            );
            let second = block_on(selected.next_batch(32));
            if survives {
                let error = second.is_drained.unwrap_err().to_string();
                assert!(error.contains("NullabilityViolation"), "{tasks}: {error}");
            } else {
                assert_eq!(second.logical_rows, [0], "{tasks}");
                assert_eq!(
                    second.is_drained.unwrap(),
                    BatchExecIsDrain::Drain,
                    "{tasks}"
                );
            }
        }
    }
}

// Raft #refine task #17: a page keeps the validity binding it started with.
// Page B stores a NULL in NOT NULL `left` (so it is relaxed and binds the
// physical program). Pages A and C use the declared schema.
fn validity_pages() -> Vec<[Vec<Option<i64>>; 4]> {
    let page = |left: Vec<Option<i64>>, right: Vec<Option<i64>>| {
        let rows = left.len();
        [left, right, vec![None; rows], vec![None; rows]]
    };
    vec![
        // A: rows 0, 2 and 4 survive as three runs.
        page(
            vec![Some(1), Some(5), Some(2), Some(6), Some(3)],
            vec![Some(2), Some(2), Some(4), Some(4), Some(4)],
        ),
        // B: rows 0 and 2 survive as two runs; row 1 is NULL < 2.
        page(
            vec![Some(1), None, Some(0), Some(7), Some(2)],
            vec![Some(2), Some(2), Some(3), Some(1), Some(1)],
        ),
        // C: rows 1 and 2 survive as one run.
        page(
            vec![Some(4), Some(1), Some(1)],
            vec![Some(3), Some(2), Some(2)],
        ),
    ]
}

fn nonnull_less() -> Selection {
    let mut desc = Selection::default();
    desc.set_conditions(vec![nonnull_condition(ScalarFuncSig::LtInt, 0, 1)].into());
    desc
}

/// Native TiKV Selection over the same pages, one result per page.
fn native_validity_rows() -> Vec<Vec<usize>> {
    let pages = validity_pages();
    let count = pages.len();
    let mut native = BatchSelectionExecutor::new(
        Arc::new(EvalConfig::default()),
        nonnull_pages(pages),
        nonnull_less().get_conditions().to_vec(),
    )
    .unwrap();
    let rows: Vec<_> = (0..count)
        .map(|_| {
            let result = block_on(native.next_batch(32));
            result.is_drained.unwrap();
            result.logical_rows
        })
        .collect();
    assert_eq!(rows, [vec![0, 2, 4], vec![0, 2], vec![1, 2]]);
    rows
}

// The host feeds one page at a time, so B binds only
// after every run of A was received, and C only after B.
#[cfg(feature = "testexport")]
#[test]
fn nonnull_pages_keep_their_validity_binding_across_survivor_runs() {
    use crate::tiforth_projection_test::observe;
    let expected = native_validity_rows();
    let source = nonnull_pages(validity_pages());
    let quota = Arc::new(MemoryQuota::new(64 << 20));
    let id = "nonnull-page-bindings";
    let observation = observe(id);
    let mut selected = select(
        &nonnull_less(),
        source,
        quota.clone(),
        Arc::new(EvalConfig::default()),
        id,
        NonZeroUsize::MIN,
    )
    .unwrap();
    let declared = selected.input.clone();
    for rows in &expected {
        let result = block_on(selected.next_batch(32));
        assert_eq!(&result.logical_rows, rows);
        result.is_drained.unwrap();
    }
    let trace = observation.trace.lock().unwrap();
    assert_eq!(
        trace.source_pages,
        [(5, false, vec![3]), (5, false, vec![2]), (3, true, vec![2]),]
    );
    assert_eq!(trace.pipe_inputs, 3);
    // Each page's survivors leave in one offer (#187): nothing parks.
    assert_eq!(trace.continuations, 0);
    // The binding changes exactly at the page boundaries: A and C use the
    // declared layout and program, B the lazily adapted one.
    assert_eq!(trace.input_layouts.len(), 3);
    assert_eq!(trace.input_layouts[0], (0, declared.clone()));
    assert_eq!(trace.input_layouts[2], (0, declared.clone()));
    let (lane, relaxed) = &trace.input_layouts[1];
    assert_eq!(*lane, 0);
    assert_eq!(declared.fields().len(), 2);
    assert!(declared.fields().iter().all(|f| !f.is_nullable()));
    assert!(relaxed.field(0).is_nullable());
    assert!(!relaxed.field(1).is_nullable());
    assert_eq!(quota.in_use(), 0);
}

// BP finishes each page in one offer and parks the lane for another
// source page. Exercise both orders of physical validity on that lane.
#[cfg(feature = "testexport")]
#[test]
fn parked_tasks_resume_with_their_own_page_validity() {
    use crate::tiforth_projection_test::observe;
    for reverse in [false, true] {
        let mut pages = validity_pages();
        if reverse {
            pages.swap(0, 1);
        }
        let expected = native_nonnull_rows(pages.clone(), &nonnull_less());
        let quota = Arc::new(MemoryQuota::new(64 << 20));
        let observation = observe("nonnull-parked-binding");
        let watch: crate::tiforth_stream::probe::Watch = Arc::default();
        observation.trace.lock().unwrap().stream = Some(watch.clone());
        let mut selected = select(
            &nonnull_less(),
            nonnull_pages(pages),
            quota.clone(),
            Arc::new(EvalConfig::default()),
            "nonnull-parked-binding",
            NonZeroUsize::new(2).unwrap(),
        )
        .unwrap();
        for (i, rows) in expected.iter().enumerate() {
            let page = block_on(selected.next_batch(32));
            assert_eq!(&page.logical_rows, rows);
            assert_eq!(page.is_drained.unwrap().stop(), i == 2);
        }
        let trace = observation.trace.lock().unwrap();
        let layouts: Vec<_> = trace
            .input_layouts
            .iter()
            .map(|(lane, s)| (*lane, s.field(0).is_nullable()))
            .collect();
        assert_eq!(layouts, [(0, reverse), (1, !reverse), (0, false)]);
        assert_eq!(trace.continuations, 0);
        let probe = watch.lock().unwrap();
        for lane in [0, 1] {
            let wait = probe.waits.iter().find(|w| w.0 == lane && !w.1).unwrap();
            let wake = probe.waits.iter().find(|w| w.0 == lane && w.1).unwrap();
            assert!(wait.2.ptr_eq(&wake.2));
        }
        drop(probe);
        drop(trace);
        // The parallel continuation array belongs to the compiled pipe.
        drop(selected);
        assert_eq!(quota.in_use(), 0);
    }
}

/// TiForth #expression:#17 S2: CASE WHEN, IF, IFNULL and COALESCE bind by
/// ID with the planned result type. The native fallback check accepts them.
#[test]
fn special_forms_pass_the_native_integer_call_check() {
    let ty = FieldTypeTp::LongLong;
    let call = |sig, children: Vec<Expr>| {
        children
            .into_iter()
            .fold(Expr::scalar_func(sig, ty), |call, child| {
                call.push_child(child)
            })
            .build()
    };
    let column = |slot| Expr::column_ref(slot, ty);
    for expr in [
        call(ScalarFuncSig::IfInt, vec![column(0), column(1), column(2)]),
        // CASE without ELSE; TiForth supplies the NULL ELSE.
        call(ScalarFuncSig::CaseWhenInt, vec![column(0), column(1)]),
        call(
            ScalarFuncSig::IfNullInt,
            vec![column(1), Expr::constant_int(7)],
        ),
        call(
            ScalarFuncSig::CoalesceInt,
            vec![column(1), column(2), column(0)],
        ),
    ] {
        let statement =
            crate::tiforth_resolved::statement_settings(&EvalConfig::default()).unwrap();
        let result =
            crate::tiforth_bigint::check_integer_call(&expr, "special-form-check", &statement)
                .unwrap()
                .expect("an integer call");
        let (declared, _) = integer_type(expr.get_field_type()).unwrap();
        assert_eq!(result.sql_type, declared, "{:?}", expr.get_sig());
    }
}

/// Bind IFNULL and COALESCE as truth expressions through the catalog.
#[test]
fn value_returning_special_forms_bind_under_sql_truth() {
    let ty = FieldTypeTp::LongLong;
    for sig in [ScalarFuncSig::IfNullInt, ScalarFuncSig::CoalesceInt] {
        let mut desc = Selection::default();
        desc.set_conditions(
            vec![
                Expr::scalar_func(sig, ty)
                    .push_child(Expr::column_ref(2, ty))
                    .push_child(Expr::column_ref(0, ty))
                    .build(),
            ]
            .into(),
        );
        let child = source(Ok(BatchExecIsDrain::Drain));
        let config = Arc::new(EvalConfig::default());
        let mut native = BatchSelectionExecutor::new(
            config.clone(),
            source(Ok(BatchExecIsDrain::Drain)),
            desc.get_conditions().to_vec(),
        )
        .unwrap();
        let mut actual = select(
            &desc,
            child,
            Arc::new(MemoryQuota::new(4096)),
            config,
            "",
            NonZeroUsize::MIN,
        )
        .unwrap();
        let batch = block_on(actual.next_batch(32));
        assert_eq!(
            batch.logical_rows,
            block_on(native.next_batch(32)).logical_rows
        );
        assert_eq!(batch.is_drained.unwrap(), BatchExecIsDrain::Drain);
        let statement =
            crate::tiforth_resolved::statement_settings(&EvalConfig::default()).unwrap();
        for expr in desc.get_conditions() {
            assert!(
                crate::tiforth_bigint::check_integer_call(
                    expr,
                    "special-form-condition",
                    &statement
                )
                .unwrap()
                .is_some()
            );
        }
    }
}

#[test]
fn a_nested_first_predicate_preserves_the_valid_prefix() {
    use tiforth_types::SqlKind;

    use crate::tiforth_projection::resolved::BoundInputs;

    let mut bigint = FieldType::from(FieldTypeTp::LongLong);
    bigint.set_flen(20);
    let mut boolean = bigint.clone();
    boolean.set_flen(1);
    let config = Arc::new(EvalConfig::default());
    let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
    for nested in [false, true] {
        let column = Expr::column_ref(0, bigint.clone());
        let left = if nested {
            Expr::scalar_func(ScalarFuncSig::PlusInt, bigint.clone())
                .push_child(column)
                .push_child(Expr::constant_int(i64::MAX))
        } else {
            column
        };
        let comparison = Expr::scalar_func(ScalarFuncSig::GtInt, boolean.clone())
            .push_child(left)
            .push_child(Expr::column_ref(1, bigint.clone()))
            .build();
        let inputs = BoundInputs::new(
            std::slice::from_ref(&comparison),
            &[bigint.clone(), bigint.clone()],
            config.clone(),
            &settings,
            "first-mask",
            false,
        )
        .unwrap()
        .unwrap();
        let fields = BoundInputs::fields(&inputs.logical);
        let logical = inputs.logical_schema(&fields).unwrap();
        let predicate = &inputs.bound[0];
        assert_eq!(predicate.may_report(), nested);
        assert_eq!(predicate.result_type().sql_type.kind, SqlKind::Boolean);
        // Both trees can be compiled by a general Selection.
        SelectionPlan::compile_local(std::slice::from_ref(predicate), logical).unwrap();
        let mut desc = Selection::default();
        desc.set_conditions(vec![comparison].into());
        let src = MockExecutor::new(
            vec![bigint.clone(), bigint.clone()],
            vec![BatchExecuteResult {
                physical_columns: vec![
                    VectorValue::Int(vec![Some(0), Some(1)].into()),
                    VectorValue::Int(vec![Some(-1), Some(-1)].into()),
                ]
                .into(),
                logical_rows: vec![0, 1],
                warnings: EvalWarnings::default(),
                is_drained: Ok(BatchExecIsDrain::Drain),
            }],
        );
        let mut actual = select(
            &desc,
            src,
            Arc::new(MemoryQuota::new(1 << 20)),
            config.clone(),
            "first-mask",
            NonZeroUsize::MIN,
        )
        .unwrap();
        let batch = block_on(actual.next_batch(32));
        if nested {
            assert_eq!(batch.logical_rows, [0]);
            assert!(
                batch
                    .is_drained
                    .unwrap_err()
                    .to_string()
                    .contains("out of range")
            );
        } else {
            assert_eq!(batch.logical_rows, [0, 1]);
            assert_eq!(batch.is_drained.unwrap(), BatchExecIsDrain::Drain);
        }
    }
}

#[test]
fn receipt_uses_final_visits_after_limit_and_filter() {
    for n in [NonZeroUsize::MIN, NonZeroUsize::new(4).unwrap()] {
        for (filter, limit, violation) in [(false, 2, false), (true, 4, false), (false, 3, true)] {
            let mut scan = nonnull_pages(vec![[
                vec![Some(9), None, None],
                vec![Some(9), None, Some(4)],
                vec![Some(1), Some(2), None],
                vec![Some(2), Some(1), None],
            ]]);
            // The third physical row fails the first predicate. The second
            // passes it, but can be removed by a later predicate or LIMIT.
            scan.results.as_mut_slice()[0].logical_rows = vec![2, 0, 0, 1, 1];
            let mut desc = Selection::default();
            desc.mut_conditions()
                .push(nonnull_condition(ScalarFuncSig::NullEqInt, 0, 1));
            if filter {
                desc.mut_conditions()
                    .push(nonnull_condition(ScalarFuncSig::LtInt, 2, 3));
            }
            let mut plan = selection_for_test(
                &desc,
                scan.schema(),
                Arc::new(MemoryQuota::new(64 << 20)),
                Arc::new(EvalConfig::default()),
                "receipt-limit",
                n,
            )
            .unwrap();
            plan.limit(1, "prefix", limit, false);
            let mut op = plan
                .finish(scan, None, &crate::runner::routes::Routes::new(true, None))
                .unwrap();
            let page = block_on(op.next_batch(32));
            if violation {
                let error = page.is_drained.unwrap_err().to_string();
                assert!(error.contains("NullabilityViolation"), "{error}");
            } else {
                assert_eq!(page.is_drained.unwrap(), BatchExecIsDrain::Drain);
                assert_eq!(page.logical_rows, [0, 0]);
            }
        }
    }
}

#[test]
fn receipt_skips_unreferenced_columns_and_rejected_physical_nulls() {
    let mut scan = nonnull_pages(vec![[
        vec![Some(1), None],
        vec![Some(2), Some(3)],
        vec![None; 2],
        vec![None; 2],
    ]]);
    scan.results.as_mut_slice()[0].logical_rows = vec![1, 0, 1, 0];
    let mut op = select(
        &nonnull_less(),
        scan,
        Arc::new(MemoryQuota::new(64 << 20)),
        Arc::new(EvalConfig::default()),
        "receipt-filtered",
        NonZeroUsize::MIN,
    )
    .unwrap();
    let result = block_on(op.next_batch(32));
    assert_eq!(result.is_drained.unwrap(), BatchExecIsDrain::Drain);
    assert_eq!(result.logical_rows, [0, 0]);
    assert_eq!(result.physical_columns.columns_len(), 4);
}
