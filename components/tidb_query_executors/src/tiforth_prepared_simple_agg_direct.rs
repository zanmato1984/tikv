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
) -> BlockingExec<MockExecutor> {
    let src = MockExecutor::new(vec![FieldTypeTp::LongLong.into()], feeds);
    let config = Arc::new(EvalConfig::default());
    let settings = crate::tiforth_resolved::RequestStatement::new(
        crate::tiforth_resolved::statement_settings(&config).unwrap(),
    );
    BlockingPlan::bind_aggregate(
        if ordered {
            AggregateKind::Ordered
        } else {
            AggregateKind::Scalar
        },
        &count(ordered),
        src.schema(),
        config,
        &settings,
        quota.into(),
        NonZeroUsize::MIN,
        "",
        Default::default(),
    )
    .unwrap()
    .into_option()
    .expect("aggregate bound")
    .build(src)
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
        let mut agg = count(true);
        let mut native = crate::BatchStreamAggregationExecutor::new(
            Arc::new(EvalConfig::default()),
            MockExecutor::new(vec![FieldTypeTp::LongLong.into()], ordered_feeds()),
            agg.take_group_by().into(),
            agg.take_agg_func().into(),
        )
        .unwrap();
        // Return the complete runs on the very call that consumed their
        // input. The last run remains live across the batch boundary.
        let first = read(block_on(exec.next_batch(1)));
        assert_eq!(first, read(block_on(native.next_batch(1))));
        assert_eq!(first, (vec![(None, 0)], BatchExecIsDrain::Remain));
        assert!(quota.in_use() > 0);
        if !cancel {
            let last = read(block_on(exec.next_batch(1)));
            assert_eq!(last, read(block_on(native.next_batch(1))));
            assert_eq!(
                last,
                (vec![(Some(2), 2), (Some(4), 1)], BatchExecIsDrain::Drain)
            );
        }
        drop(exec);
        assert_eq!(quota.in_use(), 0);
    }
}

#[test]
fn scalar_waits_for_eof_and_empty_partial_has_no_row() {
    let quota = Arc::new(MemoryQuota::new(128 * 1024));
    let mut scalar = open(false, ordered_feeds(), quota.clone());
    let mut native = crate::BatchSimpleAggregationExecutor::new(
        Arc::new(EvalConfig::default()),
        MockExecutor::new(vec![FieldTypeTp::LongLong.into()], ordered_feeds()),
        count(false).take_agg_func().into(),
    )
    .unwrap();
    for status in [BatchExecIsDrain::Remain, BatchExecIsDrain::Drain] {
        let result = block_on(scalar.next_batch(1));
        let expected = block_on(native.next_batch(1));
        assert_eq!(expected.is_drained.unwrap(), status);
        assert_eq!(result.is_drained.unwrap(), status);
        assert_eq!(result.logical_rows, expected.logical_rows);
        if status.is_remain() {
            assert!(result.logical_rows.is_empty());
        } else {
            let values = result.physical_columns[0].decoded().to_int_vec();
            assert_eq!(values, expected.physical_columns[0].decoded().to_int_vec());
            assert_eq!(values, [Some(3)]);
        }
    }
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
    let quota = OperatorMemory::from(Arc::new(MemoryQuota::new(1 << 20)));
    let mut builder = Builder::new(&columns, config.clone(), quota.host(), NonZeroUsize::MIN);
    let (expressions, _, (declared, _)) =
        descriptor(AggregateKind::Scalar, "", &aggregation, &builder, &settings)
            .unwrap()
            .into_option()
            .expect("native subtotal declarations");
    let statement = crate::tiforth_resolved::RequestStatement::new(settings);
    let bound = builder
        .bind(&expressions.arguments, &statement, "", Role::Input)
        .unwrap()
        .into_option()
        .expect("the arguments bind");
    let input = Input::new(bound.iter()).unwrap();
    let binding = builder
        .aggregate(
            AggregateKind::Scalar,
            (0, ExecType::TypeAggregation, ""),
            &aggregation,
            &statement,
            &quota,
            Default::default(),
        )
        .unwrap();
    assert!(matches!(binding, Binding::Bound(())));
    assert_eq!(builder.schema(), declared);
    assert_eq!(builder.schema(), [sum, count_field(), avg]);

    // Compare against the upstream parser, including the exact field flags,
    // then inspect the logical declaration of the actual projected slot.
    use tidb_query_aggr::{AggrDefinitionParser, AllAggrDefinitionParser};
    use tidb_query_datatype::expr::EvalContext;
    let mut ctx = EvalContext::new(config);
    let mut fields = Vec::new();
    let mut args = Vec::new();
    for def in aggregation.get_agg_func() {
        AllAggrDefinitionParser
            .parse(def.clone(), &mut ctx, &columns, &mut fields, &mut args)
            .unwrap();
    }
    assert_eq!(fields, builder.schema());
    assert_eq!(expressions.arguments.len(), 2);
    for (slot, argument) in expressions.arguments.iter().enumerate() {
        let cast = argument.get_field_type();
        assert_eq!(cast, args[slot].ret_field_type(&columns));
        assert_eq!(
            (cast.get_tp(), cast.get_flen(), cast.get_decimal()),
            (FieldTypeTp::NewDecimal as i32, 65, 0)
        );
        assert_eq!(argument.get_sig(), tipb::ScalarFuncSig::CastIntAsDecimal);
        let actual = input.schema.field(slot);
        let ty = tiforth_types::SqlType::new(tiforth_types::SqlKind::Decimal {
            precision: 65,
            scale: 0,
        })
        .unwrap();
        let expected = tiforth_types::LogicalField {
            id: slot as u64,
            name: actual.name(),
            sql_type: ty,
            nullable: actual.is_nullable(),
        };
        let declared = tiforth_types::DecimalIntermediateLayout::from_arrow_field(actual).unwrap();
        if let Some((_, ty)) = declared {
            assert_eq!(ty, expected.sql_type);
        } else {
            assert_eq!(actual.data_type(), &DataType::Decimal256(65, 0));
        }
    }
}
