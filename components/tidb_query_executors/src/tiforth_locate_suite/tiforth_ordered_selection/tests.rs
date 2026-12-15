// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use futures::executor::block_on;
use tidb_query_datatype::{
    FieldTypeTp,
    codec::{batch::LazyBatchColumnVec, data_type::VectorValue},
};
use tipb_helper::ExprDefBuilder as Expr;

use super::*;
use crate::{BatchSelectionExecutor, util::mock_executor::MockExecutor};

thread_local! {
    static BIND_COUNTS: std::cell::Cell<[usize; 4]> = const { std::cell::Cell::new([0; 4]) };
}

pub(super) enum BoundEvent {
    Plan,
    Function,
    CompileExpression,
    Runtime,
}

impl BoundEvent {
    pub(super) fn record(self) {
        BIND_COUNTS.with(|counts| {
            let mut values = counts.get();
            values[self as usize] += 1;
            counts.set(values);
        });
    }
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
    let pair = Plan::bind(&desc, source.schema(), quota.clone()).unwrap();
    let mut selected = pair.build(source, query, "").expect("valid pipeline");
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
        let mut selected = Plan::bind(&desc, src.schema(), quota.clone())
            .unwrap()
            .build(src, query.clone(), "").expect("valid pipeline");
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
    let accepts = |spec: &Selection| Plan::bind(spec, &fields, quota.clone()).is_some();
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
    assert!(!accepts(&signed));
    let mut index = good.clone();
    index.mut_conditions()[1].mut_children()[0].set_val(vec![0; 4]);
    assert!(!accepts(&index));
    let mut extra = good.clone();
    extra
        .mut_conditions()
        .push(good.get_conditions()[0].clone());
    assert!(!accepts(&extra));
    let mut child = good.clone();
    child.set_child(tipb::Executor::default());
    assert!(!accepts(&child));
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
    BIND_COUNTS.with(|counts| counts.set([0; 4]));
    let plan = Plan::bind(&desc, src.schema(), Arc::new(MemoryQuota::new(64 << 20))).unwrap();
    let second = plan.bound.second.as_ref().unwrap();
    assert!(!second.operands.schema.field(0).is_nullable());
    let physical = second.operands.physical_nullable.as_ref().unwrap();
    assert!(physical.field(0).is_nullable());
    assert!(!physical.field(ROW_OFFSET).is_nullable());
    assert_eq!(BIND_COUNTS.with(|counts| counts.get()), [1, 2, 2, 0]);
    let mut selected = plan.build(src, Arc::new(EvalConfig::default()), "nonnull-wire").expect("valid pipeline");
    let result = block_on(selected.next_batch(32));
    assert_eq!(result.logical_rows, [1]);
    assert_eq!(result.is_drained.unwrap(), BatchExecIsDrain::Drain);
    // The host does not bind a second predicate for the physical page.
    assert_eq!(BIND_COUNTS.with(|counts| counts.get()), [1, 2, 2, 1]);
}

#[test]
fn fragment_errors_keep_native_sql_codes_and_report_program_failures() {
    use tidb_query_common::error::{ErrorInner, EvaluateError};
    use tiforth_operator::expression_program::ProgramError;

    let native = Error::from(EvaluateError::Custom {
        code: 1292,
        msg: "native truncation".to_owned(),
    });
    let err = fragment_error(ArrowError::ExternalError(Box::new(native)));
    let ErrorInner::Evaluate(native) = *err.0 else {
        panic!("expected a native evaluation error");
    };
    assert_eq!(native.code(), 1292);
    assert_eq!(native.to_string(), "native truncation");

    let failure = ProgramError::Layout(tiforth_types::ErrorCode::NullabilityViolation);
    let err = fragment_error(failure.into());
    let ErrorInner::Evaluate(program) = *err.0 else {
        panic!("expected a TiForth diagnostic");
    };
    assert_eq!(program.code(), 10000);
    assert!(
        program
            .to_string()
            .ends_with("TiForth Selection: Layout(NullabilityViolation)"),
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
        // Enough for two input columns and their predicate mask. The final
        // page also needs a third full-width column of physical row offsets.
        let quota = Arc::new(MemoryQuota::new(1408));
        let id = "ordered-second-refusal";
        let observation = observe(id);
        let mut selected = Plan::bind(&desc, src.schema(), quota.clone())
            .unwrap()
            .build(src, Arc::new(EvalConfig::default()), id).expect("valid pipeline");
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
        assert_eq!((trace.native, trace.pipe_inputs, trace.finishes), (0, 0, 0));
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
        let mut exec = Plan::bind(&desc, src.schema(), quota.clone())
            .unwrap()
            .build(src, query.clone(), "ordered-task").expect("valid pipeline");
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
            [(
                1,
                1,
                vec!["ordered selection input".into(), "selection".into()]
            )]
        );
        assert_eq!(trace.ordered_inputs, [(4, 4), (2, 2)]);
        assert_eq!(trace.pipe_inputs, 2);
        assert!(trace.continuations > 0);
        assert_eq!(trace.resumes, 1);
        assert_eq!(trace.finishes, usize::from(!child_failed));
        assert_eq!(quota.in_use(), 0);
    }
}

#[cfg(feature = "testexport")]
#[test]
fn two_bp_tasks_share_the_complete_bound_selection_and_both_compiled_functions() {
    use std::sync::Mutex;

    use broken_pipeline::{
        OpOutput, Pipeline, PipelineChannel, SinkOperator, SourceOperator, TaskContext, TaskStatus,
        compile, traits::arrow::Batch,
    };

    use crate::tiforth_projection_test::observe;

    struct Terminals {
        input: [Mutex<Option<Batch>>; 2],
        output: [Mutex<Vec<i64>>; 2],
    }
    type Output = std::result::Result<OpOutput<Batch>, ArrowError>;
    impl SourceOperator<ArrowTypes> for Terminals {
        fn name(&self) -> &str {
            "two native inputs"
        }
        fn source(&self, _: &TaskContext<ArrowTypes>, task: usize) -> Output {
            Ok(OpOutput::Finished(self.input[task].lock().unwrap().take()))
        }
    }
    impl SinkOperator<ArrowTypes> for Terminals {
        fn name(&self) -> &str {
            "two native outputs"
        }
        fn sink(&self, _: &TaskContext<ArrowTypes>, task: usize, page: Option<Batch>) -> Output {
            let batch = page.unwrap();
            let offsets = batch
                .column(ROW_OFFSET)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            self.output[task]
                .lock()
                .unwrap()
                .extend_from_slice(offsets.values());
            Ok(OpOutput::PipeSinkNeedsMore)
        }
    }

    let one = &[8, 2][..];
    let two = &[8, 4][..];
    let batches = [[2, 1, 0, 2], [1, 0, 1, 2]];
    let mut children = batches.each_ref().map(|rows| {
        raw_source(
            [&[one; 3], &[two; 3], &[one, two, one], &[two; 3]],
            rows,
            Ok(BatchExecIsDrain::Drain),
        )
        .results
        .next()
        .unwrap()
    });
    let schema = vec![FieldTypeTp::LongLong.into(); 4];
    let quota = Arc::new(MemoryQuota::new(4096));
    BIND_COUNTS.with(|counts| counts.set([0; 4]));
    let plan = Plan::bind(&pair_binding([2, 3]), &schema, quota.clone()).unwrap();
    let ids = (
        Arc::as_ptr(&plan.bound) as usize,
        Arc::as_ptr(&plan.bound.first.predicate) as usize,
        Arc::as_ptr(&plan.bound.second.as_ref().unwrap().predicate) as usize,
    );
    let observation = observe("two-task-binding");
    let (mut native, pipes) = plan.operators(
        Arc::new(EvalConfig::default()),
        2,
        Some(observation.trace.clone()),
    );
    let terminals = Arc::new(Terminals {
        input: std::array::from_fn(|task| {
            Mutex::new(Some(Arc::new(
                native
                    .prepare(
                        task,
                        &plan.bound.first.operands,
                        &mut children[task],
                        &plan.memory,
                    )
                    .unwrap(),
            )))
        }),
        output: Default::default(),
    });
    let pipeline = Pipeline::new(
        "two-task ordered selection",
        vec![PipelineChannel::new(terminals.clone(), pipes)],
        terminals.clone(),
    );
    let compiled = compile(&pipeline, 2).expect("valid pipeline");
    let [stage] = compiled.pipelinexes() else {
        panic!("expected one stage")
    };
    let group = stage.pipe_exec().task_group();
    assert_eq!(group.num_tasks(), 2);
    let ctx = TaskContext::new(
        (),
        Arc::new(|| unreachable!()),
        Arc::new(|_| unreachable!()),
    );
    let mut finished = [false; 2];
    while finished != [true, true] {
        for (task, done) in finished.iter_mut().enumerate() {
            if !*done {
                match group.task().run(&ctx, task).unwrap() {
                    TaskStatus::Continue => (),
                    TaskStatus::Finished => *done = true,
                    _ => panic!("unexpected BP task status"),
                }
            }
        }
    }
    for (id, child) in children.iter_mut().enumerate() {
        native.restore(id, child);
    }
    assert_eq!(*terminals.output[0].lock().unwrap(), [2, 0, 2]);
    assert_eq!(*terminals.output[1].lock().unwrap(), [0, 2]);
    let trace = observation.trace.lock().unwrap();
    assert_eq!(
        trace.ordered_task_bindings,
        [(0, ids.0, ids.1, ids.2), (1, ids.0, ids.1, ids.2)]
    );
    assert_eq!(trace.pipe_inputs, 2);
    assert!(trace.continuations >= 2);
    let counts = BIND_COUNTS.with(|counts| counts.get());
    assert_eq!(counts, [1, 2, 2, 1]);
    let [
        plan_binds,
        function_binds,
        expression_compiles,
        runtime_graphs,
    ] = counts;
    let task_ids: Vec<_> = trace
        .ordered_task_bindings
        .iter()
        .map(|visit| visit.0)
        .collect();
    let shared = trace
        .ordered_task_bindings
        .iter()
        .all(|&(_, p, a, b)| (p, a, b) == ids);
    eprintln!(
        concat!(
            r#"TIKV_WHERE_BINDING {{"plan_binds":{},"function_binds":{},"expression_compiles":{},"runtime_graphs":{},"#,
            r#""stages":{},"tasks":{},"task_ids":{:?},"same_plan_and_programs":{},"inputs":{},"continuations":{}}}"#
        ),
        plan_binds,
        function_binds,
        expression_compiles,
        runtime_graphs,
        compiled.pipelinexes().len(),
        group.num_tasks(),
        task_ids,
        shared,
        trace.pipe_inputs,
        trace.continuations
    );
    // The task group and both BP graphs retain the Selection pipe.
    drop(group);
    drop(compiled);
    drop(pipeline);
    assert_eq!(quota.in_use(), 0);
}

/// TiForth #expression:#17 S2: an IFNULL or COALESCE condition binds by ID
/// with its planned result type but returns a value, not a truth, so this
/// Selection keeps it native.
#[test]
fn value_returning_special_form_condition_stays_native() {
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
        assert!(Plan::bind(&desc, child.schema(), Arc::new(MemoryQuota::new(4096))).is_none());
    }
}
