// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! CASE WHEN, IF, IFNULL and COALESCE bound by ID (TiForth #expression:#17
//! S2). The adapter passes each call's planned result type; TiForth converts
//! the conditions, supplies a missing ELSE and infers nullability. Each test
//! runs the same request natively and through TiForth's product Projection.

use std::sync::Arc;

use codec::prelude::NumberEncoder;
use futures::executor::block_on;
use tidb_query_datatype::{
    FieldTypeFlag, FieldTypeTp,
    codec::{
        batch::{LazyBatchColumn, LazyBatchColumnVec},
        data_type::{ChunkRef, Real, VectorValue},
    },
    expr::{EvalConfig, Flag},
};
use tikv_util::memory::MemoryQuota;
use tipb::{Expr, ExprType, FieldType, Projection, ScalarFuncSig};

use crate::{
    interface::{BatchExecIsDrain, BatchExecuteResult, BatchExecutor},
    projection_executor::BatchProjectionExecutor,
    tiforth_projection::{Plan, resolved::requires_native_typed_value},
    tiforth_projection_test::observe,
    util::mock_executor::MockExecutor,
};

/// A declaration as TiDB sends it: BIGINT(20), INT(11), DOUBLE with
/// unspecified width and scale, VARBINARY with unspecified width.
fn field(kind: FieldTypeTp, not_null: bool) -> FieldType {
    let mut field = FieldType::from(kind);
    field.set_collate(63);
    match kind {
        FieldTypeTp::LongLong => field.set_flen(20),
        FieldTypeTp::Long => field.set_flen(11),
        FieldTypeTp::Double => {
            field.set_flen(22);
            field.set_decimal(-1);
        }
        _ => {
            field.set_flen(-1);
            field.set_collate(-63);
            field.set_charset("binary".into());
        }
    }
    if not_null {
        field.set_flag(FieldTypeFlag::NOT_NULL.bits());
    }
    field
}

fn slot(index: i64, field: &FieldType) -> Expr {
    let mut bytes = Vec::new();
    bytes.write_i64(index).unwrap();
    let mut expr = Expr::default();
    expr.set_tp(ExprType::ColumnRef);
    expr.set_val(bytes);
    expr.set_field_type(field.clone());
    expr
}

fn int(value: i64) -> Expr {
    let mut bytes = Vec::new();
    bytes.write_i64(value).unwrap();
    let mut expr = Expr::default();
    expr.set_tp(ExprType::Int64);
    expr.set_val(bytes);
    expr.set_field_type(field(FieldTypeTp::LongLong, true));
    expr
}

fn bytes(value: &[u8]) -> Expr {
    let mut expr = Expr::default();
    expr.set_tp(ExprType::Bytes);
    expr.set_val(value.to_vec());
    expr.set_field_type(field(FieldTypeTp::VarString, true));
    expr
}

fn call(signature: ScalarFuncSig, result: &FieldType, children: Vec<Expr>) -> Expr {
    let mut expr = Expr::default();
    expr.set_tp(ExprType::ScalarFunc);
    expr.set_sig(signature);
    expr.set_field_type(result.clone());
    expr.set_children(children.into());
    expr
}

/// TiDB wraps a DOUBLE condition, and a string condition cast to DOUBLE,
/// in `RealIsTrueWithNull`.
fn truth(argument: Expr) -> Expr {
    call(
        ScalarFuncSig::RealIsTrueWithNull,
        &field(FieldTypeTp::LongLong, false),
        vec![argument],
    )
}

fn source(fields: &[FieldType], columns: Vec<VectorValue>, config: &EvalConfig) -> MockExecutor {
    let rows = columns[0].len();
    MockExecutor::new(
        fields.to_vec(),
        vec![BatchExecuteResult {
            physical_columns: LazyBatchColumnVec::from(columns),
            logical_rows: (0..rows).collect(),
            warnings: config.new_eval_warnings(),
            is_drained: Ok(BatchExecIsDrain::Drain),
        }],
    )
}

/// Each output column's logical rows, rendered by value.
fn rows(batch: &BatchExecuteResult) -> Vec<Vec<String>> {
    assert!(batch.is_drained.is_ok(), "{:?}", batch.is_drained);
    (0..batch.physical_columns.columns_len())
        .map(|column| {
            let LazyBatchColumn::Decoded(values) = &batch.physical_columns[column] else {
                panic!("expected decoded output column {column}");
            };
            batch
                .logical_rows
                .iter()
                .map(|&row| match values {
                    VectorValue::Int(v) => format!("{:?}", v.get_option_ref(row)),
                    VectorValue::Real(v) => format!("{:?}", v.get_option_ref(row)),
                    VectorValue::Bytes(v) => format!("{:?}", v.get_option_ref(row)),
                    other => panic!("unexpected output {other:?}"),
                })
                .collect()
        })
        .collect()
}

fn warnings(batch: &BatchExecuteResult) -> Vec<(i32, String)> {
    batch
        .warnings
        .warnings
        .iter()
        .map(|warning| (warning.get_code(), warning.get_msg().to_owned()))
        .collect()
}

/// The same request through the native Projection and TiForth's, under a
/// SELECT's flags: truncation is a warning.
fn both(
    exprs: Vec<Expr>,
    fields: &[FieldType],
    columns: impl Fn() -> Vec<VectorValue>,
    tag: &str,
) -> (
    BatchExecuteResult,
    BatchExecuteResult,
    crate::tiforth_projection_test::Observation,
) {
    let config = Arc::new(EvalConfig::from_flag(Flag::TRUNCATE_AS_WARNING));
    assert!(!requires_native_typed_value(&exprs, fields, &config));
    let mut native = BatchProjectionExecutor::new(
        config.clone(),
        source(fields, columns(), &config),
        exprs.clone(),
    )
    .unwrap();
    let expected = block_on(native.next_batch(64));
    let mut desc = Projection::default();
    desc.set_exprs(exprs.into());
    let quota = Arc::new(MemoryQuota::new(1 << 20));
    let observer = observe(tag);
    let mut product = Plan::bind_resolved(&desc, fields, quota.clone(), config.clone(), tag)
        .unwrap()
        .build(
            source(fields, columns(), &config),
            tag,
            desc.get_exprs(),
            quota.clone(),
            config.clone(),
        )
        .expect("valid pipeline");
    let actual = block_on(product.next_batch(64));
    assert_eq!(product.schema(), native.schema());
    drop(product);
    assert_eq!(quota.in_use(), 0);
    (expected, actual, observer)
}

#[test]
fn real_multiply_returns_native_double_columns() {
    let double = field(FieldTypeTp::Double, false);
    let fields = [double.clone(), double.clone()];
    let product = call(
        ScalarFuncSig::MultiplyReal,
        &double,
        vec![slot(0, &double), slot(1, &double)],
    );
    let columns = || {
        [
            [Some(2.0), Some(-0.0), None],
            [Some(0.5), Some(3.0), Some(1.0)],
        ]
        .map(|values| {
            VectorValue::Real(
                values
                    .map(|v| v.map(|v| Real::new(v).unwrap()))
                    .to_vec()
                    .into(),
            )
        })
        .into()
    };
    let (native, routed, observer) = both(vec![product], &fields, columns, "multiply-real");
    assert_eq!(rows(&routed), rows(&native));
    let LazyBatchColumn::Decoded(VectorValue::Real(values)) = &routed.physical_columns[0] else {
        panic!("expected a native DOUBLE result");
    };
    assert_eq!(
        values.get_option_ref(1).unwrap().into_inner().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(observer.trace.lock().unwrap().opens, ["projection"]);
}

fn check_real_overflow(
    tag: &str,
    expression: Expr,
    values: &[f64],
    native_message: String,
    go_expression: &str,
    operator: &[u8],
) {
    use tidb_query_common::error::ErrorInner;

    let fields = vec![field(FieldTypeTp::Double, false); values.len()];
    let columns = || {
        values
            .iter()
            .map(|&value| VectorValue::Real(vec![Some(Real::new(value).unwrap())].into()))
            .collect()
    };
    let (native, routed, observer) = both(vec![expression], &fields, columns, tag);
    // The native executor prints evaluated values. Go reports the SQL
    // expression, including nested calls and the original literal scale.
    let go_message = format!("DOUBLE value is out of range in '{go_expression}'");
    for (side, result, expected) in [
        ("native", native, &native_message),
        ("TiForth", routed, &go_message),
    ] {
        assert!(result.logical_rows.is_empty());
        assert_eq!(result.warnings.warning_cnt, 0);
        let error = result.is_drained.unwrap_err();
        let ErrorInner::Evaluate(error) = error.0.as_ref() else {
            panic!("expected a SQL error: {error:?}");
        };
        assert_eq!(error.code(), 1690);
        assert_eq!(&error.to_string(), expected, "{side}");
    }
    let trace = observer.trace.lock().unwrap();
    assert_eq!(trace.opens, ["projection"]);
    let [(_, level, code, state, message, args)] = trace.sql_conditions.as_slice() else {
        panic!("expected one SQL condition: {:?}", trace.sql_conditions);
    };
    assert_eq!(
        (level.as_str(), *code, state.as_str()),
        ("Error", 1690, "22003")
    );
    assert_eq!(message, &go_message);
    assert_eq!(args[1], go_expression.as_bytes());
    assert_eq!(args[2], operator);
}

#[test]
fn real_addition_reports_the_nested_go_expression() {
    let double = field(FieldTypeTp::Double, false);
    let product = call(
        ScalarFuncSig::MultiplyReal,
        &double,
        vec![slot(0, &double), slot(1, &double)],
    );
    let sum = call(
        ScalarFuncSig::PlusReal,
        &double,
        vec![product, slot(2, &double)],
    );
    let lhs = 1.4e308_f64;
    let rhs = 1.6e308_f64;
    check_real_overflow(
        "plus-real-nested",
        sum,
        &[lhs / 2.0, 2.0, rhs],
        format!("DOUBLE value is out of range in '({lhs} + {rhs})'"),
        "(sig_*expression.builtinarithmeticmultiplyrealsig(Column#0, Column#0) + Column#0)",
        b"+",
    );
}

#[test]
fn real_multiply_reports_the_go_expression() {
    let double = field(FieldTypeTp::Double, false);
    let product = call(
        ScalarFuncSig::MultiplyReal,
        &double,
        vec![slot(0, &double), slot(1, &double)],
    );
    let lhs = -1.4e308_f64;
    check_real_overflow(
        "multiply-real-overflow",
        product,
        &[lhs, 2.0],
        format!("REAL value is out of range in '({lhs} * 2)'"),
        "(Column#0 * Column#0)",
        b"*",
    );
}

#[test]
fn nested_real_multiply_reports_the_go_expression_and_literal() {
    let double = field(FieldTypeTp::Double, false);
    let product = call(
        ScalarFuncSig::MultiplyReal,
        &double,
        vec![slot(0, &double), slot(1, &double)],
    );
    let mut literal = Expr::default();
    literal.set_tp(ExprType::Float64);
    let mut value = Vec::new();
    value.write_f64(1e308).unwrap();
    literal.set_val(value);
    literal.set_field_type(double.clone());
    let nested = call(ScalarFuncSig::MultiplyReal, &double, vec![product, literal]);
    let operand = 1e308_f64;
    check_real_overflow(
        "multiply-real-nested",
        nested,
        &[1.0, operand],
        format!("REAL value is out of range in '({operand} * {operand})'"),
        "(sig_*expression.builtinarithmeticmultiplyrealsig(Column#0, Column#0) * 1e+308)",
        b"*",
    );
}

#[test]
fn special_forms_match_the_native_projection() {
    use FieldTypeTp::{Double, LongLong, VarString};
    // c, a, b BIGINT, d DOUBLE, s VARBINARY.
    let fields = [
        field(LongLong, false),
        field(LongLong, false),
        field(LongLong, false),
        field(Double, false),
        field(VarString, false),
    ];
    let [c, a, b, d, s] = [0, 1, 2, 3, 4].map(|i| slot(i as i64, &fields[i]));
    let bigint = field(LongLong, false);
    let double = field(Double, false);
    let text = field(VarString, false);
    let as_real = call(ScalarFuncSig::CastStringAsReal, &double, vec![s.clone()]);
    let exprs = vec![
        // IF over BIGINT with a BIGINT condition read as SQL truth.
        call(
            ScalarFuncSig::IfInt,
            &bigint,
            vec![c.clone(), a.clone(), b.clone()],
        ),
        // IF over DOUBLE with a DOUBLE condition. This adapter writes no
        // DOUBLE output column, so the DOUBLE results are read through
        // RealIsTrueWithNull and an equality with d.
        call(
            ScalarFuncSig::EqReal,
            &bigint,
            vec![
                call(
                    ScalarFuncSig::IfReal,
                    &double,
                    vec![
                        truth(d.clone()),
                        d.clone(),
                        call(ScalarFuncSig::CastIntAsReal, &double, vec![b.clone()]),
                    ],
                ),
                d.clone(),
            ],
        ),
        // CASE without ELSE over DOUBLE.
        truth(call(
            ScalarFuncSig::CaseWhenReal,
            &double,
            vec![truth(d.clone()), d.clone()],
        )),
        // CASE over BIGINT with a string condition and an ELSE.
        call(
            ScalarFuncSig::CaseWhenInt,
            &bigint,
            vec![truth(as_real), a.clone(), c.clone(), b.clone(), int(-1)],
        ),
        call(
            ScalarFuncSig::IfNullString,
            &text,
            vec![s.clone(), bytes(b"none")],
        ),
        call(
            ScalarFuncSig::IfNullInt,
            &bigint,
            vec![a.clone(), b.clone()],
        ),
        call(ScalarFuncSig::CoalesceInt, &bigint, vec![a, b, int(9)]),
    ];
    let columns = || {
        vec![
            VectorValue::Int(vec![Some(1), Some(0), None, Some(2), Some(0)].into()),
            VectorValue::Int(vec![Some(5), None, None, Some(7), Some(3)].into()),
            VectorValue::Int(vec![Some(6), Some(6), None, None, Some(4)].into()),
            VectorValue::Real(
                [Some(0.5), Some(0.0), None, Some(-1.5), Some(2.0)]
                    .map(|value| value.map(|value| Real::new(value).unwrap()))
                    .to_vec()
                    .into(),
            ),
            VectorValue::Bytes(
                vec![
                    Some(b"1.5".to_vec()),
                    Some(b"abc".to_vec()),
                    None,
                    Some(b"0".to_vec()),
                    Some(b"0.0tail".to_vec()),
                ]
                .into(),
            ),
        ]
    };
    let (expected, actual, observer) = both(exprs, &fields, columns, "special-forms-native");
    assert_eq!(rows(&actual), rows(&expected));
    // The string condition's truncation warnings: the same code on the same
    // rows. TiForth reports Go TiDB's text (the Go record of the Rust TiDB
    // case special/if_text_condition); native TiKV words them as an INTEGER
    // evaluation failure.
    let codes = |batch: &BatchExecuteResult| {
        warnings(batch)
            .into_iter()
            .map(|(code, _)| code)
            .collect::<Vec<_>>()
    };
    assert_eq!(codes(&actual), codes(&expected));
    assert_eq!(
        warnings(&actual),
        ["abc", "0.0tail"]
            .map(|text| (1292, format!("Truncated incorrect DOUBLE value: '{text}'")))
    );
    let trace = observer.trace.lock().unwrap();
    assert_eq!(trace.opens, ["projection"]);
    // One attempt for each of the 14 calls, each special form among them
    // bound like any other call, and one for the Projection.
    assert_eq!(trace.bind_attempts, 15);
}

#[test]
fn special_forms_skip_the_unselected_overflowing_branch() {
    use FieldTypeTp::LongLong;
    let fields = [
        field(LongLong, false),
        field(LongLong, false),
        field(LongLong, false),
    ];
    let [c, a, b] = [0, 1, 2].map(|i| slot(i as i64, &fields[i]));
    let bigint = field(LongLong, false);
    let sum = call(ScalarFuncSig::PlusInt, &bigint, vec![a.clone(), b.clone()]);
    let exprs = || {
        vec![
            call(
                ScalarFuncSig::IfInt,
                &bigint,
                vec![c.clone(), sum.clone(), int(0)],
            ),
            call(
                ScalarFuncSig::CaseWhenInt,
                &bigint,
                vec![c.clone(), sum.clone()],
            ),
            call(
                ScalarFuncSig::CoalesceInt,
                &bigint,
                vec![a.clone(), sum.clone()],
            ),
        ]
    };
    // Every row overflows a + b, but no row selects the sum. TiForth, like
    // TiDB, evaluates only the selected branch. TiKV's native RPN evaluates
    // every argument before IF, CASE or COALESCE chooses, so it fails; the
    // CASE WHEN DECIMAL control
    // `product_decimal_case_skips_unselected_overflow_and_refunds` records the
    // same difference.
    let skipped = || {
        vec![
            VectorValue::Int(vec![Some(0), None, Some(0)].into()),
            VectorValue::Int(vec![Some(i64::MAX), Some(i64::MAX), Some(i64::MAX)].into()),
            VectorValue::Int(vec![Some(1), Some(1), Some(1)].into()),
        ]
    };
    let (expected, actual, observer) = both(exprs(), &fields, skipped, "special-forms-skipped");
    let native = expected.is_drained.unwrap_err().to_string();
    assert!(native.contains("out of range"), "{native}");
    // IF and CASE take 0 and NULL; COALESCE takes the non-NULL a.
    let column = |text: &str| vec![text.to_owned(); 3];
    assert_eq!(
        rows(&actual),
        [
            column("Some(0)"),
            column("None"),
            column(&format!("Some({})", i64::MAX))
        ]
    );
    assert!(warnings(&actual).is_empty());
    assert_eq!(observer.trace.lock().unwrap().opens, ["projection"]);
    drop(observer);
    // A row that selects the sum fails with the native error.
    let selected = || {
        vec![
            VectorValue::Int(vec![Some(0), Some(1)].into()),
            VectorValue::Int(vec![Some(i64::MAX); 2].into()),
            VectorValue::Int(vec![Some(1); 2].into()),
        ]
    };
    let (expected, actual, _observer) = both(exprs(), &fields, selected, "special-forms-selected");
    // The same SQL error; TiForth names the operands as Go's storage plan
    // does ("(Column#0 + Column#0)"), TiKV by their values.
    let expected = expected.is_drained.unwrap_err().to_string();
    let actual = actual.is_drained.unwrap_err().to_string();
    for message in [&expected, &actual] {
        assert!(
            message.contains("BIGINT value is out of range in"),
            "{message}"
        );
    }
}

#[test]
fn special_form_result_may_be_narrower_than_the_nullable_declaration() {
    use FieldTypeTp::LongLong;
    let fields = [
        field(LongLong, true),
        field(LongLong, true),
        field(LongLong, true),
    ];
    let [c, a, b] = [0, 1, 2].map(|i| slot(i as i64, &fields[i]));
    // TiDB declares CASE nullable. The output carries that declaration, and
    // NOT NULL branches with an ELSE yield a page without NULL values.
    let declared = field(LongLong, false);
    let exprs = vec![call(ScalarFuncSig::CaseWhenInt, &declared, vec![c, a, b])];
    let columns = || {
        vec![
            VectorValue::Int(vec![Some(1), Some(0)].into()),
            VectorValue::Int(vec![Some(5), Some(6)].into()),
            VectorValue::Int(vec![Some(7), Some(8)].into()),
        ]
    };
    let (expected, actual, observer) = both(exprs, &fields, columns, "special-form-narrower");
    assert_eq!(rows(&actual), rows(&expected));
    assert_eq!(
        rows(&actual),
        [["Some(5)", "Some(8)"].map(String::from).to_vec()]
    );
    let trace = observer.trace.lock().unwrap();
    assert_eq!(trace.opens, ["projection"]);
    assert_eq!(trace.arrow_nullable, [true]);
    assert_eq!(trace.arrow_null_counts, [0]);
}

/// TiForth stores an INT at its declared width (#bootstrap:#130). The typed
/// Projection hands the INT columns over as Int32, narrowing TiKV's decoded
/// words, and widens an INT result back into TiKV's 64-bit column.
#[test]
fn int_columns_cross_at_their_declared_width() {
    use FieldTypeTp::{Long, LongLong};
    use arrow_schema::DataType;
    let fields = [field(Long, false), field(Long, false)];
    let [a, b] = [0, 1].map(|i| slot(i as i64, &fields[i]));
    let bigint = field(LongLong, false);
    let exprs = vec![a.clone(), call(ScalarFuncSig::PlusInt, &bigint, vec![a, b])];
    let columns = || {
        vec![
            VectorValue::Int(vec![Some(i32::MAX as i64), Some(-7), None].into()),
            VectorValue::Int(vec![Some(1), Some(i32::MIN as i64), Some(3)].into()),
        ]
    };
    let (expected, actual, observer) = both(exprs, &fields, columns, "int-declared-width");
    assert_eq!(rows(&actual), rows(&expected));
    assert_eq!(
        rows(&actual),
        [
            vec!["Some(2147483647)", "Some(-7)", "None"],
            vec!["Some(2147483648)", "Some(-2147483655)", "None"],
        ]
    );
    let trace = observer.trace.lock().unwrap();
    assert_eq!(trace.opens, ["projection"]);
    let (input, ..) = trace.projection_input.clone().expect("first page");
    let imported: Vec<_> = input
        .fields()
        .iter()
        .map(|f| f.data_type().clone())
        .collect();
    assert_eq!(imported, [DataType::Int32, DataType::Int32]);
    assert_eq!(trace.arrow_types, [DataType::Int32, DataType::Int64]);
}
