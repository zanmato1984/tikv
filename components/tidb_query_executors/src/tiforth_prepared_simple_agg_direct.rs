// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use futures::executor::block_on;
use tipb_helper::ExprDefBuilder;

use super::*;
use crate::util::mock_executor::MockExecutor;

fn count(ordered: bool) -> Aggregation {
    let mut call = ExprDefBuilder::aggr_func(ExprType::Count, FieldTypeTp::LongLong)
        .push_child(ExprDefBuilder::column_ref(0, FieldTypeTp::LongLong))
        .build();
    call.set_agg_func_mode(AggFunctionMode::Partial1Mode);
    let mut aggregation = Aggregation::default();
    aggregation.mut_agg_func().push(call);
    if ordered {
        aggregation
            .mut_group_by()
            .push(ExprDefBuilder::column_ref(0, FieldTypeTp::LongLong).build());
    }
    aggregation
}

fn batch(
    keys: &[Option<i64>],
    selected: Vec<usize>,
    drained: BatchExecIsDrain,
) -> BatchExecuteResult {
    BatchExecuteResult {
        logical_rows: selected,
        physical_columns: vec![LazyBatchColumn::from(VectorValue::Int(
            keys.to_vec().into(),
        ))]
        .into(),
        warnings: EvalWarnings::default(),
        is_drained: Ok(drained),
    }
}

fn open(
    ordered: bool,
    feeds: Vec<BatchExecuteResult>,
    quota: Arc<MemoryQuota>,
) -> PreparedAggregateExec<MockExecutor> {
    let src = MockExecutor::new(vec![FieldTypeTp::LongLong.into()], feeds);
    let config = Arc::new(EvalConfig::default());
    let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
    PreparedSimpleAggPlan::bind(
        &count(ordered),
        src.schema(),
        config.clone(),
        &settings,
        ordered,
        std::num::NonZeroUsize::MIN,
    )
    .unwrap()
    .build(config, src, quota, "", Default::default())
}

fn ordered_feeds() -> Vec<BatchExecuteResult> {
    vec![
        batch(
            &[Some(90), None, None, Some(2)],
            vec![1, 2, 3],
            BatchExecIsDrain::Remain,
        ),
        batch(
            &[Some(90), Some(2), Some(4)],
            vec![1, 2],
            BatchExecIsDrain::Drain,
        ),
    ]
}

#[test]
fn ordered_delivers_before_next_feed_and_releases_on_drop() {
    fn read(rows: BatchExecuteResult) -> (Vec<(Option<i64>, i64)>, BatchExecIsDrain) {
        let status = rows.is_drained.unwrap();
        assert!(rows.warnings.warnings.is_empty());
        if rows.logical_rows.is_empty() {
            return (Vec::new(), status);
        }
        let counts = rows.physical_columns[0].decoded().to_int_vec();
        let keys = rows.physical_columns[1].decoded().to_int_vec();
        (
            rows.logical_rows
                .iter()
                .map(|&i| (keys[i], counts[i].unwrap()))
                .collect(),
            status,
        )
    }

    let quota = Arc::new(MemoryQuota::new(128 * 1024));
    for cancel in [true, false] {
        let mut exec = open(true, ordered_feeds(), quota.clone());
        assert_eq!(
            read(block_on(exec.next_batch(1))),
            (vec![], BatchExecIsDrain::Remain)
        );
        assert_eq!(
            read(block_on(exec.next_batch(1))),
            (vec![(None, 0)], BatchExecIsDrain::Remain)
        );
        assert!(quota.in_use() > 0);
        if !cancel {
            let mut rows = Vec::new();
            loop {
                let (page, status) = read(block_on(exec.next_batch(1)));
                rows.extend(page);
                if status == BatchExecIsDrain::Drain {
                    break;
                }
            }
            assert_eq!(rows, [(Some(2), 2), (Some(4), 1)]);
        }
        drop(exec);
        assert_eq!(quota.in_use(), 0);
    }
}

#[test]
fn scalar_waits_for_eof_and_empty_partial_has_no_row() {
    let quota = Arc::new(MemoryQuota::new(128 * 1024));
    let mut scalar = open(false, ordered_feeds(), quota.clone());
    for _ in 0..2 {
        let result = block_on(scalar.next_batch(1));
        assert!(result.logical_rows.is_empty());
        assert!(result.is_drained.unwrap().is_remain());
    }
    let result = block_on(scalar.next_batch(1));
    assert_eq!(result.physical_columns[0].decoded().to_int_vec(), [Some(3)]);
    assert!(result.is_drained.unwrap().is_remain());
    assert_eq!(
        block_on(scalar.next_batch(1)).is_drained.unwrap(),
        BatchExecIsDrain::Drain
    );
    assert_eq!(quota.in_use(), 0);

    let mut empty = open(
        false,
        vec![batch(&[Some(9)], vec![], BatchExecIsDrain::Drain)],
        quota.clone(),
    );
    loop {
        let result = block_on(empty.next_batch(1));
        assert!(result.logical_rows.is_empty());
        if result.is_drained.unwrap() == BatchExecIsDrain::Drain {
            break;
        }
    }
    assert_eq!(quota.in_use(), 0);
}

#[test]
fn integer_sum_avg_arguments_declare_decimal_65_0_from_the_native_rewrite() {
    // A TiDB BIGINT column, and the SUM and AVG result types TiDB sends for it
    // (typeInfer4Sum / typeInfer4Avg in pkg/expression/aggregation/base_func.go):
    // DECIMAL(20 + 21, 0) and DECIMAL(20 + 4, 4) at the default
    // div_precision_increment, with the binary flag.
    let bigint = || FieldTypeBuilder::new().tp(FieldTypeTp::LongLong).flen(20);
    let sent = |flen: isize, decimal: isize| {
        FieldTypeBuilder::new()
            .tp(FieldTypeTp::NewDecimal)
            .flag(FieldTypeFlag::BINARY)
            .flen(flen)
            .decimal(decimal)
            .build()
    };
    let (sum, avg) = (sent(41, 0), sent(24, 4));
    let mut aggregation = Aggregation::default();
    for (function, field) in [(ExprType::Sum, &sum), (ExprType::Avg, &avg)] {
        let mut call = ExprDefBuilder::aggr_func(function, field.clone())
            .push_child(ExprDefBuilder::column_ref(0, bigint()))
            .build();
        call.set_agg_func_mode(AggFunctionMode::Partial1Mode);
        aggregation.mut_agg_func().push(call);
    }
    let columns = [bigint().build()];
    let config = Arc::new(EvalConfig::default());
    let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
    let PreparedSimpleAggPlan(plan) = PreparedSimpleAggPlan::bind(
        &aggregation,
        &columns,
        config,
        &settings,
        false,
        std::num::NonZeroUsize::MIN,
    )
    .expect("bound");
    let decimal = |precision, scale| SqlType::new(SqlKind::Decimal { precision, scale }).unwrap();

    // Each argument is the CAST(... AS DECIMAL(65,0)) that the native SUM/AVG
    // parsers append (rewrite_exp_for_sum_avg), and binds as DECIMAL(65,0).
    assert_eq!(plan.projection.len(), 2);
    for (slot, argument) in plan.projection.iter().enumerate() {
        let cast = argument.ret_field_type(&columns);
        assert_eq!(
            (cast.get_tp(), cast.get_flen(), cast.get_decimal()),
            (FieldTypeTp::NewDecimal as i32, 65, 0)
        );
        let declared = DecimalIntermediateLayout::from_arrow_field(plan.input.field(slot));
        assert_eq!(declared.unwrap().map(|(_, ty)| ty), Some(decimal(65, 0)));
    }

    // Each result keeps the declaration TiDB sent.
    let PreparedAggregate::Scalar(agg, 2) = &plan.aggregate else {
        panic!("a scalar aggregate of two calls");
    };
    let result =
        |name: &str| agg.output_types()[agg.output_schema().index_of(name).unwrap()].sql_type;
    assert_eq!(result("aggregate_0"), decimal(41, 0));
    assert_eq!(decimal_type(&sum), Some(result("aggregate_0")));
    assert_eq!(result("aggregate_1"), decimal(24, 4));
    assert_eq!(decimal_type(&avg), Some(result("aggregate_1")));
}
