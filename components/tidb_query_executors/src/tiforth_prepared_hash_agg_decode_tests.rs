// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use futures::executor::block_on;
use tidb_query_datatype::codec::datum::NIL_FLAG;
use tipb_helper::ExprDefBuilder;
use tracker::{
    GLOBAL_TRACKERS, RequestInfo, RequestType, Tracker, clear_tls_tracker_token,
    set_tls_tracker_token,
};

use super::*;
use crate::{
    BatchProjectionExecutor, BatchSimpleAggregationExecutor, BatchStreamAggregationExecutor,
    fast_hash_aggr_executor::BatchFastHashAggregationExecutor, util::mock_executor::MockExecutor,
};

const INVALID_KEY: u8 = 255;
const INVALID_AVG_ARG: u8 = 254;

fn source(key_error: bool, argument_error: bool) -> MockExecutor {
    let make_column = |first, invalid| {
        let mut column = LazyBatchColumn::raw_with_capacity(3);
        for flag in [first, invalid, NIL_FLAG] {
            column.mut_raw().push(&[flag]);
        }
        column
    };
    let keys = make_column(if key_error { INVALID_KEY } else { NIL_FLAG }, INVALID_KEY);
    let arguments = make_column(
        if argument_error {
            INVALID_AVG_ARG
        } else {
            NIL_FLAG
        },
        INVALID_AVG_ARG,
    );
    MockExecutor::new(
        vec![FieldTypeTp::LongLong.into(), FieldTypeTp::Double.into()],
        vec![BatchExecuteResult {
            logical_rows: vec![2, 0],
            physical_columns: vec![keys, arguments].into(),
            warnings: EvalWarnings::default(),
            is_drained: Ok(BatchExecIsDrain::Drain),
        }],
    )
}

fn request() -> (Expr, Expr, Aggregation) {
    let key = ExprDefBuilder::column_ref(0, FieldTypeTp::LongLong).build();
    let argument = ExprDefBuilder::column_ref(1, FieldTypeTp::Double).build();
    let mut avg = ExprDefBuilder::aggr_func(ExprType::Avg, FieldTypeTp::Double)
        .push_child(argument.clone())
        .build();
    avg.set_agg_func_mode(AggFunctionMode::Partial1Mode);
    let mut request = Aggregation::default();
    request.mut_group_by().push(key.clone());
    request.mut_agg_func().push(avg);
    (key, argument, request)
}

fn read_error_and_work(exec: &mut impl BatchExecutor) -> (String, u64, u64) {
    let token = GLOBAL_TRACKERS.insert(Tracker::new(RequestInfo::new(
        &Default::default(),
        RequestType::CoprocessorDag,
        0,
    )));
    set_tls_tracker_token(token);
    let result = block_on(exec.next_batch(BATCH_MAX_SIZE));
    clear_tls_tracker_token();
    let tracker = GLOBAL_TRACKERS.remove(token).unwrap();
    assert!(result.logical_rows.is_empty());
    assert!(result.warnings.warnings.is_empty());
    let error = result.is_drained.unwrap_err().to_string();
    (
        error,
        tracker.metrics.executor_work_batch_fast_hash_aggr,
        tracker.metrics.executor_work_batch_simple_aggr,
    )
}

#[test]
fn direct_group_key_and_avg_decode_preserve_native_work_order() {
    let (key, argument, request) = request();
    let config = Arc::new(EvalConfig::default());
    for (key_error, argument_error, invalid_flag, expected_work) in [
        (true, true, INVALID_KEY, 0),
        (false, true, INVALID_AVG_ARG, 2),
    ] {
        let mut native = BatchFastHashAggregationExecutor::new(
            config.clone(),
            source(key_error, argument_error),
            request.get_group_by().to_vec(),
            request.get_agg_func().to_vec(),
        )
        .unwrap();
        let input = source(key_error, argument_error);
        let quota = Arc::new(MemoryQuota::new(128 * 1024));
        let settings = crate::tiforth_resolved::RequestStatement::new(
            crate::tiforth_resolved::statement_settings(&config).unwrap(),
        );
        let mut grouped = BlockingPlan::bind_aggregate(
            AggregateKind::Hash,
            &request,
            input.schema(),
            config.clone(),
            &settings,
            quota.clone().into(),
            NonZeroUsize::MIN,
            "direct_hash_agg_decode",
            Default::default(),
        )
        .unwrap()
        .into_option()
        .expect("grouped aggregation must bind")
        .build(input, "direct_hash_agg_decode");
        let off = read_error_and_work(&mut native);
        let on = read_error_and_work(&mut grouped);
        assert!(
            off.0.contains(&format!("datum flag {invalid_flag}")),
            "{off:?}"
        );
        assert_eq!(off.1, expected_work);
        assert_eq!(off.2, 0);
        assert_eq!(on, off);
        assert_eq!(quota.in_use(), 0);
        eprintln!(
            "invalid_flag={invalid_flag} grouped_work_off={} grouped_work_on={}",
            off.1, on.1
        );
    }

    let mut ordinary =
        BatchProjectionExecutor::new(config, source(true, true), vec![key, argument]).unwrap();
    let result = block_on(ordinary.next_batch(2));
    assert_eq!(result.is_drained.unwrap(), BatchExecIsDrain::Drain);
    assert_eq!(result.logical_rows, vec![2, 0]);
    assert_eq!(result.physical_columns[0].raw()[0], [INVALID_KEY]);
    assert_eq!(result.physical_columns[1].raw()[0], [INVALID_AVG_ARG]);
}

/// StreamAgg decodes its keys first and charges neither HashAgg nor SimpleAgg.
/// SimpleAgg charges all the calls even when the first argument fails.
/// The unused second physical row contains bad data in both columns.
#[test]
fn scalar_and_stream_charge_on_the_native_side_of_decode() {
    let config = Arc::new(EvalConfig::default());
    let settings = crate::tiforth_resolved::RequestStatement::new(
        crate::tiforth_resolved::statement_settings(&config).unwrap(),
    );
    for kind in [AggregateKind::Scalar, AggregateKind::Ordered] {
        for broken_key in [true, false] {
            let (_, _, mut request) = request();
            let (off, flag, simple_work) = match kind {
                AggregateKind::Scalar => {
                    request.clear_group_by();
                    let call = ExprDefBuilder::aggr_func(ExprType::Count, FieldTypeTp::LongLong)
                        .push_child(ExprDefBuilder::column_ref(0, FieldTypeTp::LongLong))
                        .build();
                    request.mut_agg_func().push(call);
                    let mut native = BatchSimpleAggregationExecutor::new(
                        config.clone(),
                        source(broken_key, true),
                        request.get_agg_func().to_vec(),
                    )
                    .unwrap();
                    (read_error_and_work(&mut native), INVALID_AVG_ARG, 4)
                }
                AggregateKind::Ordered => {
                    let mut native = BatchStreamAggregationExecutor::new(
                        config.clone(),
                        source(broken_key, true),
                        request.get_group_by().to_vec(),
                        request.get_agg_func().to_vec(),
                    )
                    .unwrap();
                    let flag = if broken_key {
                        INVALID_KEY
                    } else {
                        INVALID_AVG_ARG
                    };
                    (read_error_and_work(&mut native), flag, 0)
                }
                AggregateKind::Hash => unreachable!(),
            };
            let input = source(broken_key, true);
            let quota = Arc::new(MemoryQuota::new(1 << 20));
            let mut actual = BlockingPlan::bind_aggregate(
                kind,
                &request,
                input.schema(),
                config.clone(),
                &settings,
                quota.clone().into(),
                NonZeroUsize::new(4).unwrap(),
                "decode_work",
                Default::default(),
            )
            .unwrap()
            .into_option()
            .expect("bound before decode")
            .build(input, "decode_work");
            let on = read_error_and_work(&mut actual);
            assert!(off.0.contains(&format!("datum flag {flag}")), "{off:?}");
            assert_eq!((off.1, off.2), (0, simple_work));
            assert_eq!(on, off);
            assert_eq!(quota.in_use(), 0);
        }
    }
}
