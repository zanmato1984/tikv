// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::sync::Arc;

use codec::prelude::NumberEncoder;
use futures::executor::block_on;
use protobuf::Message;
use tidb_query_datatype::{
    FieldTypeFlag, FieldTypeTp,
    codec::{
        batch::{LazyBatchColumn, LazyBatchColumnVec},
        convert::ToStringValue,
        data_type::{ChunkRef, Decimal, VectorValue},
    },
    expr::{EvalConfig, Flag},
};
use tikv_util::memory::MemoryQuota;
use tipb::{Expr, ExprType, FieldType, InUnionMetadata, Projection, ScalarFuncSig};

use crate::{
    interface::{BatchExecIsDrain, BatchExecuteResult, BatchExecutor},
    projection_executor::BatchProjectionExecutor,
    tiforth_projection::Plan,
    tiforth_projection_test::observe,
    util::mock_executor::MockExecutor,
};

pub(super) fn field(kind: FieldTypeTp, width: i32, scale: i32) -> FieldType {
    let mut field = FieldType::from(kind);
    field.set_flen(width);
    field.set_decimal(scale);
    field
}

fn decimal(width: i32, scale: i32) -> FieldType {
    field(FieldTypeTp::NewDecimal, width, scale)
}

pub(super) fn slot(index: i64, field: &FieldType) -> Expr {
    let mut bytes = Vec::new();
    bytes.write_i64(index).unwrap();
    let mut expr = Expr::default();
    expr.set_tp(ExprType::ColumnRef);
    expr.set_val(bytes);
    expr.set_field_type(field.clone());
    expr
}

pub(super) fn call(signature: ScalarFuncSig, result: &FieldType, children: Vec<Expr>) -> Expr {
    let mut expr = Expr::default();
    expr.set_tp(ExprType::ScalarFunc);
    expr.set_sig(signature);
    expr.set_field_type(result.clone());
    expr.set_children(children.into());
    expr
}

fn vector(values: &[Option<&str>]) -> VectorValue {
    VectorValue::Decimal(
        values
            .iter()
            .map(|text| text.map(|text| text.parse::<Decimal>().unwrap()))
            .collect::<Vec<_>>()
            .into(),
    )
}

pub(super) fn input(
    fields: Vec<FieldType>,
    columns: Vec<VectorValue>,
    rows: usize,
    config: &EvalConfig,
) -> MockExecutor {
    MockExecutor::new(
        fields,
        vec![BatchExecuteResult {
            physical_columns: LazyBatchColumnVec::from(columns),
            logical_rows: (0..rows).collect(),
            warnings: config.new_eval_warnings(),
            is_drained: Ok(BatchExecIsDrain::Drain),
        }],
    )
}

fn decimals(batch: &BatchExecuteResult, column: usize) -> Vec<Option<Decimal>> {
    assert!(batch.is_drained.is_ok(), "{:?}", batch.is_drained);
    let LazyBatchColumn::Decoded(VectorValue::Decimal(values)) = &batch.physical_columns[column]
    else {
        panic!("expected decoded native decimal output");
    };
    batch
        .logical_rows
        .iter()
        .map(|&row| values.get_option_ref(row).copied())
        .collect()
}

fn integers(batch: &BatchExecuteResult, column: usize) -> Vec<Option<i64>> {
    assert!(batch.is_drained.is_ok(), "{:?}", batch.is_drained);
    let LazyBatchColumn::Decoded(VectorValue::Int(values)) = &batch.physical_columns[column] else {
        panic!("expected decoded native integer output");
    };
    batch
        .logical_rows
        .iter()
        .map(|&row| values.get_option_ref(row).copied())
        .collect()
}

fn bridge<Source: BatchExecutor>(
    source: Source,
    fields: &[FieldType],
    config: Arc<EvalConfig>,
    id: &str,
    quota: Arc<MemoryQuota>,
) -> impl BatchExecutor<StorageStats = Source::StorageStats> {
    let mut projection = Projection::default();
    let mut outputs: Vec<_> = fields
        .iter()
        .enumerate()
        .map(|(index, field)| slot(index as i64, field))
        .collect();
    outputs.push(call(
        ScalarFuncSig::UnaryNotDecimal,
        &field(FieldTypeTp::LongLong, 1, 0),
        vec![slot(0, &fields[0])],
    ));
    projection.set_exprs(outputs.into());
    Plan::bind_resolved(&projection, fields, quota.clone(), config.clone(), id)
        .unwrap()
        .build(source)
        .expect("valid pipeline")
}

fn record_product_words(label: &str, arm: &str, values: &[Option<Decimal>]) {
    for (row, value) in values.iter().enumerate() {
        let words = value.map(|value| value.tiforth_words());
        eprintln!("DECIMAL_PRODUCT_WORDS\t{label}\t{arm}\t{row}\t{words:?}");
    }
}

pub(super) fn run_decimal_projection(
    desc: &Projection,
    fields: &[FieldType],
    config: &Arc<EvalConfig>,
    source: impl BatchExecutor,
    tag: &str,
    rows: usize,
) -> BatchExecuteResult {
    let quota = Arc::new(MemoryQuota::new(1 << 16));
    let observer = observe(tag);
    let mut projection = Plan::bind_resolved(desc, fields, quota.clone(), config.clone(), tag)
        .unwrap()
        .build(source)
        .unwrap();
    let batch = block_on(projection.next_batch(rows));
    let trace = observer.trace.lock().unwrap();
    assert_eq!(trace.opens, ["projection"], "{tag}");
    assert_eq!(trace.native, 0, "{tag}");
    assert_eq!(trace.catalog_decline, None, "{tag}");
    batch
}

#[test]
fn native_projections_read_the_same_decimal_working_words_across_arrow() {
    let mut config = EvalConfig::new();
    config.set_div_precision_incr(4).set_max_warning_cnt(8);
    let config = Arc::new(config);
    let wide = decimal(65, 0);
    let small = decimal(5, 4);
    let scale30 = decimal(65, 30);
    let boolean = field(FieldTypeTp::LongLong, 1, 0);
    let worst = "9".repeat(64);
    let rhs = "9".repeat(17);
    let negative = format!("-{worst}");
    let frac16 = format!("0.{}1", "0".repeat(15));
    let frac20 = format!("0.{}1", "0".repeat(19));
    let one = [Some("1"), Some("0"), None];
    let six = [Some("6"); 3];
    let cases = [
        (
            "81-digits",
            ScalarFuncSig::MultiplyDecimal,
            [decimal(64, 0), decimal(17, 0)],
            wide.clone(),
            vector(&[Some(&worst), None, Some(&negative)]),
            vector(&[Some(rhs.as_str()); 3]),
            vec![Some(0), None, Some(0)],
        ),
        (
            "division",
            ScalarFuncSig::DivideDecimal,
            [decimal(1, 0), decimal(1, 0)],
            small.clone(),
            vector(&one),
            vector(&six),
            vec![Some(0), Some(1), None],
        ),
        (
            "hidden",
            ScalarFuncSig::MultiplyDecimal,
            [decimal(17, 16), decimal(17, 16)],
            scale30.clone(),
            vector(&[Some(&frac16), Some("0.0000000000000000"), None]),
            vector(&[Some(frac16.as_str()); 3]),
            vec![Some(0), Some(1), None],
        ),
        (
            "tail",
            ScalarFuncSig::MultiplyDecimal,
            [decimal(21, 20), decimal(21, 20)],
            scale30,
            vector(&[Some(&frac20), Some("0.00000000000000000000"), None]),
            vector(&[Some(frac20.as_str()); 3]),
            vec![Some(1), Some(1), None],
        ),
    ];
    for (name, signature, inputs, output, lhs, rhs, expected_truth) in cases {
        let arithmetic = || {
            BatchProjectionExecutor::new(
                config.clone(),
                input(inputs.to_vec(), vec![lhs.clone(), rhs.clone()], 3, &config),
                vec![call(
                    signature,
                    &output,
                    vec![slot(0, &inputs[0]), slot(1, &inputs[1])],
                )],
            )
            .unwrap()
        };
        let original = block_on(arithmetic().next_batch(3));
        let image = decimals(&original, 0);
        if name == "81-digits" {
            assert_eq!(image[0].unwrap().prec_and_frac().0, 81);
            assert!(!image[0].unwrap().is_negative());
            assert!(image[2].unwrap().is_negative());
            let mut multiply = Projection::default();
            multiply.set_exprs(
                vec![call(
                    signature,
                    &output,
                    vec![slot(0, &inputs[0]), slot(1, &inputs[1])],
                )]
                .into(),
            );
            let enabled = run_decimal_projection(
                &multiply,
                &inputs,
                &config,
                input(inputs.to_vec(), vec![lhs.clone(), rhs.clone()], 3, &config),
                "working-product-81-digit-boundary",
                3,
            );
            let actual = decimals(&enabled, 0);
            record_product_words("81-digit-boundary", "native", &image[..1]);
            record_product_words("81-digit-boundary", "tiforth", &actual[..1]);
            for (native, tiforth) in image.iter().zip(actual) {
                assert_eq!(
                    native.map(|value| value.tiforth_words()),
                    tiforth.map(|value| value.tiforth_words()),
                );
            }
        } else if name == "division" {
            assert_eq!(image[0].unwrap().to_string_value(), "0.166666666");
            assert_eq!(image[0].unwrap().frac_cnt(), 9);
            assert_eq!(image[1].unwrap().frac_cnt(), 4);
        } else {
            let words = image[0].unwrap().tiforth_words();
            assert_eq!(words.2, 31);
            let hidden_index = if name == "hidden" { 4 } else { 5 };
            assert_ne!(words.4[hidden_index], 0, "{words:?}");
        }
        let quota = Arc::new(MemoryQuota::new(4096));
        let id = format!("work-decimal-{name}");
        let observer = observe(&id);
        let mut mid = bridge(
            arithmetic(),
            std::slice::from_ref(&output),
            config.clone(),
            &id,
            quota.clone(),
        );
        let bridged = block_on(mid.next_batch(3));
        assert_eq!(
            decimals(&bridged, 0)
                .iter()
                .map(|v| v.map(|d| d.tiforth_words()))
                .collect::<Vec<_>>(),
            image
                .iter()
                .map(|v| v.map(|d| d.tiforth_words()))
                .collect::<Vec<_>>()
        );
        // The enabled SQL kernel follows Go's all-words zero test.
        let expected_enabled = if name == "tail" {
            vec![Some(0), Some(1), None]
        } else {
            expected_truth.clone()
        };
        assert_eq!(integers(&bridged, 1), expected_enabled, "{name}");
        assert_eq!(mid.schema()[0], output);
        let mut above = BatchProjectionExecutor::new(
            config.clone(),
            bridge(
                arithmetic(),
                std::slice::from_ref(&output),
                config.clone(),
                &id,
                quota.clone(),
            ),
            vec![call(
                ScalarFuncSig::UnaryNotDecimal,
                &boolean,
                vec![slot(0, &output)],
            )],
        )
        .unwrap();
        assert_eq!(
            integers(&block_on(above.next_batch(3)), 0),
            expected_truth,
            "{name}"
        );
        drop(above);
        drop(mid);
        assert_eq!(quota.in_use(), 0);
        let watch = observer.trace.lock().unwrap();
        assert_eq!(watch.opens, ["projection", "projection"]);
        assert_eq!(watch.pages, [(3, true), (3, true)]);
    }
}

fn product_bytes(value: Decimal) -> (Vec<u8>, Vec<u8>) {
    use tidb_query_datatype::codec::mysql::{Res, decimal::DecimalEncoder};

    let mut datum = Vec::new();
    let mut chunk = Vec::new();
    let (precision, scale) = value.prec_and_frac();
    assert!(matches!(
        datum.write_decimal(&value, precision, scale).unwrap(),
        Res::Ok(())
    ));
    chunk.write_decimal_to_chunk(&value).unwrap();
    (datum, chunk)
}

#[test]
fn product_value_boundaries_reach_both_decimal_encoders() {
    let config = Arc::new(EvalConfig::new());
    let power = |n| format!("1{}", "0".repeat(n));
    let parse = |s: &str| s.parse::<Decimal>().unwrap();
    let words = |digits, frac, display, limbs| {
        Decimal::from_tiforth_words(false, digits, frac, display, limbs).unwrap()
    };
    let half = words(0, 1, 1, [500_000_000, 0, 0, 0, 0, 0, 0, 0, 0]);
    let quarter = words(0, 2, 2, [250_000_000, 0, 0, 0, 0, 0, 0, 0, 0]);
    let a = words(
        0,
        30,
        30,
        [
            999_999_999,
            999_999_999,
            999_999_999,
            999_000_000,
            0,
            0,
            0,
            0,
            0,
        ],
    );
    let b = words(9, 30, 30, [123_456_789, 0, 0, 0, 999_000_000, 0, 0, 0, 0]);
    let precise = words(
        9,
        31,
        30,
        [
            123_456_788,
            999_999_999,
            999_999_999,
            999_876_544,
            209_999_999,
            999_999_999,
            999_999_999,
            999_001_000,
            0,
        ],
    );
    let big = parse(&format!("{}.{}", power(45), "0".repeat(18)));
    let low = parse(&format!("{}123", power(30)));
    let exact = words(81, 0, 18, [1_000_000, 0, 0, 123, 0, 0, 0, 0, 0]);
    let wide = words(81, 0, 2, [10_000_000, 0, 0, 0, 0, 0, 0, 0, 0]);
    let chain = words(
        81,
        0,
        0,
        [
            999,
            999_999_899,
            999_990_000,
            999,
            999_999_999,
            999_999_999,
            0,
            100_000_009,
            999_999_999,
        ],
    );
    let first = parse("99999999999999998999999999999999999999999999999900000000000000001");
    let factor = parse("9999999999");
    let d = decimal;
    for (id, left, right, output, x, y, expected, native_agrees) in [
        (
            "half",
            d(10, 1),
            d(10, 1),
            d(20, 2),
            half,
            half,
            quarter,
            true,
        ),
        (
            "precision",
            d(40, 30),
            d(40, 30),
            d(65, 30),
            a,
            b,
            precise,
            true,
        ),
        (
            "left-fraction",
            d(64, 18),
            d(34, 0),
            d(65, 18),
            big,
            low,
            exact,
            false,
        ),
        (
            "right-fraction",
            d(34, 0),
            d(64, 18),
            d(65, 18),
            low,
            big,
            exact,
            false,
        ),
        (
            "wide",
            d(57, 1),
            d(27, 1),
            d(65, 2),
            parse(&format!("0{}.0", power(54))),
            parse(&format!("{}.0", power(25))),
            wide,
            false,
        ),
        (
            "stored",
            d(65, 0),
            d(10, 0),
            d(65, 0),
            first,
            factor,
            chain,
            true,
        ),
        (
            "inline",
            d(48, 0),
            d(17, 0),
            d(65, 0),
            parse(&"9".repeat(48)),
            parse(&"9".repeat(17)),
            chain,
            false,
        ),
    ] {
        let mut fields = vec![left.clone(), right.clone()];
        let mut values = vec![x, y];
        let mut expr = call(
            ScalarFuncSig::MultiplyDecimal,
            &output,
            vec![slot(0, &left), slot(1, &right)],
        );
        if id == "inline" {
            fields.push(d(10, 0));
            values.push(factor);
            expr = call(
                ScalarFuncSig::MultiplyDecimal,
                &output,
                vec![expr, slot(2, &fields[2])],
            );
        }
        let make = || {
            input(
                fields.clone(),
                values
                    .iter()
                    .map(|v| VectorValue::Decimal(vec![Some(*v)].into()))
                    .collect(),
                1,
                &config,
            )
        };
        let mut desc = Projection::default();
        desc.set_exprs(vec![expr.clone()].into());
        let enabled = run_decimal_projection(
            &desc,
            &fields,
            &config,
            make(),
            &format!("working-boundary-{id}"),
            1,
        );
        assert!(enabled.is_drained.is_ok(), "{id}: {:?}", enabled.is_drained);
        assert_eq!(enabled.logical_rows.len(), 1, "{id}");
        assert_eq!(enabled.warnings.warning_cnt, 0, "{id}");
        let actual = decimals(&enabled, 0)[0].unwrap();
        assert_eq!(actual.tiforth_words(), expected.tiforth_words(), "{id}");
        let wire = product_bytes(actual);
        assert_eq!(wire, product_bytes(expected), "{id}");
        if native_agrees {
            let mut native =
                BatchProjectionExecutor::new(config.clone(), make(), vec![expr]).unwrap();
            let result = block_on(native.next_batch(1));
            let v = decimals(&result, 0)[0].unwrap();
            assert_eq!(actual.tiforth_words(), v.tiforth_words(), "{id}");
            assert_eq!(wire, product_bytes(v), "{id}");
        }
        eprintln!("DECIMAL_BOUNDARY\t{id}\t{wire:?}");
    }
}

#[test]
fn downstream_native_decimal_cast_and_width_diagnostics_survive_arrow() {
    let arithmetic_output = decimal(5, 4);
    let after_cast = decimal(65, 0);
    let rhs_field = decimal(17, 0);
    let string = field(FieldTypeTp::VarString, 65, 0);
    let id = "working-decimal-downstream";
    let observer = observe(id);
    let quota = Arc::new(MemoryQuota::new(4096));
    let mut unpadded = None;
    for padded in [false, true] {
        let config = Arc::new(EvalConfig::new());
        let text = format!("{}1{}", if padded { "0" } else { "" }, "0".repeat(63));
        let power = format!("1{}", "0".repeat(16));
        let native = || {
            BatchProjectionExecutor::new(
                config.clone(),
                input(
                    vec![string.clone(), rhs_field.clone()],
                    vec![
                        VectorValue::Bytes(vec![Some(text.as_bytes().to_vec())].into()),
                        vector(&[Some(&power)]),
                    ],
                    1,
                    &config,
                ),
                vec![
                    call(
                        ScalarFuncSig::CastStringAsDecimal,
                        &after_cast,
                        vec![slot(0, &string)],
                    ),
                    slot(1, &rhs_field),
                ],
            )
            .unwrap()
        };
        let source = block_on(native().next_batch(1));
        assert_eq!(
            decimals(&source, 0)[0].unwrap().tiforth_words().1,
            if padded { 65 } else { 64 }
        );
        let mut final_projection = BatchProjectionExecutor::new(
            config.clone(),
            bridge(
                native(),
                &[after_cast.clone(), rhs_field.clone()],
                config.clone(),
                id,
                quota.clone(),
            ),
            vec![call(
                ScalarFuncSig::MultiplyDecimal,
                &after_cast,
                vec![slot(0, &after_cast), slot(1, &rhs_field)],
            )],
        )
        .unwrap();
        let result = block_on(final_projection.next_batch(1));
        if padded {
            assert!(format!("{:?}", result.is_drained).contains("1690"));
        } else {
            assert_eq!(decimals(&result, 0)[0].unwrap().prec_and_frac().0, 80);
        }
        let mut desc = Projection::default();
        desc.set_exprs(
            vec![call(
                ScalarFuncSig::MultiplyDecimal,
                &after_cast,
                vec![slot(0, &after_cast), slot(1, &rhs_field)],
            )]
            .into(),
        );
        let enabled = run_decimal_projection(
            &desc,
            &[after_cast.clone(), rhs_field.clone()],
            &config,
            native(),
            "working-product-after-native-cast",
            1,
        );
        let label = format!("cast-input-padded-{}", u8::from(padded));
        let actual = decimals(&enabled, 0);
        record_product_words(&label, "tiforth", &actual);
        assert_eq!(enabled.warnings.warning_cnt, 0);
        if padded {
            eprintln!("DECIMAL_PRODUCT_WORDS\t{label}\tnative\t0\terror:1690");
        } else {
            let native = decimals(&result, 0);
            record_product_words(&label, "native", &native);
            unpadded = native[0];
        }
        let expected = unpadded.unwrap();
        assert_eq!(actual[0].unwrap().tiforth_words(), expected.tiforth_words());
        assert_eq!(product_bytes(actual[0].unwrap()), product_bytes(expected));
        assert_eq!(quota.in_use(), 0);
    }
    for (scale, warn) in [(9, false), (4, false), (4, true)] {
        let input_field = decimal(1, 0);
        let mut config = EvalConfig::new();
        config.set_div_precision_incr(4).set_max_warning_cnt(8);
        if warn {
            config.set_flag(Flag::TRUNCATE_AS_WARNING);
        }
        let config = Arc::new(config);
        let arithmetic = BatchProjectionExecutor::new(
            config.clone(),
            input(
                vec![input_field.clone(), input_field.clone()],
                vec![vector(&[Some("1")]), vector(&[Some("6")])],
                1,
                &config,
            ),
            vec![call(
                ScalarFuncSig::DivideDecimal,
                &arithmetic_output,
                vec![slot(0, &input_field), slot(1, &input_field)],
            )],
        )
        .unwrap();
        let mut final_projection = BatchProjectionExecutor::new(
            config.clone(),
            bridge(
                arithmetic,
                std::slice::from_ref(&arithmetic_output),
                config,
                id,
                quota.clone(),
            ),
            vec![call(
                ScalarFuncSig::CastDecimalAsDecimal,
                &decimal(scale + 1, scale),
                vec![slot(0, &arithmetic_output)],
            )],
        )
        .unwrap();
        let result = block_on(final_projection.next_batch(1));
        match (scale, warn) {
            (9, false) => assert_eq!(
                decimals(&result, 0)[0].unwrap().to_string_value(),
                "0.166666666"
            ),
            (4, false) => assert!(format!("{:?}", result.is_drained).contains("1265")),
            (4, true) => {
                assert_eq!(decimals(&result, 0)[0].unwrap().to_string_value(), "0.1667");
                assert_eq!(result.warnings.warning_cnt, 1);
                assert_eq!(result.warnings.warnings[0].get_code(), 1265);
            }
            _ => unreachable!(),
        }
    }
    assert_eq!(observer.trace.lock().unwrap().opens.len(), 5);
    assert_eq!(quota.in_use(), 0);
}

#[test]
fn wire_literals_match_native_working_words_and_binary_json() {
    use tidb_query_datatype::codec::{data_type::Json, mysql::json::JsonEncoder};

    fn literal(kind: ExprType, field: &FieldType, bytes: &[u8]) -> Expr {
        let mut expr = Expr::default();
        expr.set_tp(kind);
        expr.set_field_type(field.clone());
        expr.set_val(bytes.to_vec());
        expr
    }

    let declared = decimal(5, 4);
    let boolean = field(FieldTypeTp::LongLong, 1, 0);
    let json = field(FieldTypeTp::Json, -1, -1);
    let wire = [
        (&[9, 9, 0x89, 0xef, 0x21, 0xaa][..], false, 9, 166_666_666),
        (&[1, 1, 0x81][..], false, 1, 100_000_000),
        (&[1, 1, 0x7e][..], true, 1, 100_000_000),
    ];
    let mut exprs: Vec<_> = wire
        .iter()
        .map(|(bytes, ..)| literal(ExprType::MysqlDecimal, &declared, bytes))
        .collect();
    let doc = Json::from_array(vec![
        Json::none().unwrap(),
        Json::from_u64(u64::MAX).unwrap(),
    ])
    .unwrap();
    let mut json_bytes = Vec::new();
    json_bytes.write_json(doc.as_ref()).unwrap();
    exprs.push(literal(ExprType::MysqlJson, &json, &json_bytes));
    let json_null = literal(ExprType::MysqlJson, &json, &[0x04, 0x00]);
    exprs.push(json_null);
    exprs.push(literal(ExprType::Null, &json, &[]));
    exprs.push(call(
        ScalarFuncSig::UnaryNotDecimal,
        &boolean,
        vec![exprs[0].clone()],
    ));

    let config = Arc::new(EvalConfig::new());
    let source = || input(vec![], vec![], 2, &config);
    let mut native = BatchProjectionExecutor::new(config.clone(), source(), exprs.clone()).unwrap();
    let mut desc = Projection::default();
    desc.set_exprs(exprs.into());
    let id = "native-wire-literal-images";
    let observer = observe(id);
    let quota = Arc::new(MemoryQuota::new(4096));
    let mut enabled = Plan::bind_resolved(&desc, &[], quota.clone(), config.clone(), id)
        .unwrap()
        .build(source())
        .expect("valid pipeline");
    assert_eq!(native.schema(), enabled.schema());
    let original = block_on(native.next_batch(2));
    let delegated = block_on(enabled.next_batch(2));
    assert_eq!(original.logical_rows, delegated.logical_rows);
    assert_eq!(original.warnings.warning_cnt, 0);
    assert_eq!(delegated.warnings.warning_cnt, 0);
    // Go evaluates a literal with fewer fractional digits than its
    // declaration at the declared scale (`Constant.adjustDecimal`); TiKV's native
    // evaluator keeps the wire scale (#refine:#231). The padded literals fit
    // (5,4), so they come back through the fitted writer with one integer
    // word, as any fitted DECIMAL does. A wider wire scale is kept by both.
    for (index, (encoded, negative, scale, fraction)) in wire.into_iter().enumerate() {
        let native = (
            negative,
            0,
            scale,
            scale,
            [fraction, 0, 0, 0, 0, 0, 0, 0, 0],
        );
        let go = if scale < 4 {
            (negative, 1, 4, 4, [0, fraction, 0, 0, 0, 0, 0, 0, 0])
        } else {
            native
        };
        for (batch, image) in [(&original, native), (&delegated, go)] {
            assert_eq!(
                decimals(batch, index)
                    .iter()
                    .map(|n| n.unwrap().tiforth_words())
                    .collect::<Vec<_>>(),
                [image; 2]
            );
        }
        println!("DECIMAL literal {encoded:02x?} declaration=(5,4) native={native:?} go={go:?}");
    }
    for (index, expected) in [
        (3, Some(json_bytes.as_slice())),
        (4, Some(&[0x04, 0x00][..])),
        (5, None),
    ] {
        for batch in [&original, &delegated] {
            let LazyBatchColumn::Decoded(VectorValue::Json(values)) =
                &batch.physical_columns[index]
            else {
                panic!("expected decoded native BinaryJSON output");
            };
            for &row in &batch.logical_rows {
                let actual = values.get(row).map(|value| {
                    let mut bytes = Vec::new();
                    bytes.write_json(value).unwrap();
                    bytes
                });
                assert_eq!(actual.as_deref(), expected);
            }
        }
    }
    assert_eq!(integers(&original, 6), [Some(0); 2]);
    assert_eq!(integers(&delegated, 6), [Some(0); 2]);
    let watch = observer.trace.lock().unwrap();
    assert_eq!(watch.opens, ["projection"]);
    assert_eq!(watch.native, 0);
    // The wider literal keeps its working words; the padded ones fit (5,4).
    assert_eq!(
        watch.arrow_types[..3],
        [
            arrow_schema::DataType::FixedSizeBinary(40),
            arrow_schema::DataType::Decimal128(5, 4),
            arrow_schema::DataType::Decimal128(5, 4),
        ]
    );
    assert_eq!(quota.in_use(), 0);
}

#[test]
fn product_decimal_multiply_preserves_native_fractional_words() {
    let config = Arc::new(EvalConfig::new());
    let input_field = decimal(65, 30);
    let fields = vec![input_field.clone(); 2];
    let hidden = format!("0.{}1", "0".repeat(15));
    let tiny = format!("0.{}1", "0".repeat(19));
    let crowded = format!("{}.123456789", "9".repeat(70));
    let left = [
        Some("1.25"),
        Some("-10.001"),
        Some("0.00"),
        Some(hidden.as_str()),
        Some(tiny.as_str()),
        Some(crowded.as_str()),
        None,
    ];
    let right = [
        Some("2.1"),
        Some("2.0"),
        Some("-1.2"),
        Some(hidden.as_str()),
        Some(tiny.as_str()),
        Some("0.987654321"),
        Some("2.0"),
    ];
    let source = || {
        input(
            fields.clone(),
            vec![vector(&left), vector(&right)],
            left.len(),
            &config,
        )
    };
    let multiply = call(
        ScalarFuncSig::MultiplyDecimal,
        &input_field,
        vec![slot(0, &input_field), slot(1, &input_field)],
    );
    let mut native =
        BatchProjectionExecutor::new(config.clone(), source(), vec![multiply.clone()]).unwrap();
    let expected = block_on(native.next_batch(left.len()));
    assert_eq!(expected.warnings.warning_cnt, 0);
    let mut desc = Projection::default();
    desc.set_exprs(vec![multiply].into());
    let enabled = run_decimal_projection(
        &desc,
        &fields,
        &config,
        source(),
        "working-fractional-product",
        left.len(),
    );
    assert_eq!(enabled.warnings.warning_cnt, 0);
    let words = |batch: &BatchExecuteResult| {
        decimals(batch, 0)
            .into_iter()
            .map(|value| value.map(|decimal| decimal.tiforth_words()))
            .collect::<Vec<_>>()
    };
    let native = decimals(&expected, 0);
    record_product_words("native-working-words", "native", &native);
    record_product_words("native-working-words", "tiforth", &decimals(&enabled, 0));
    let mut expected_words = words(&expected);
    assert_eq!(expected_words[2], Some((false, 1, 0, 0, [0; 9])));
    // Go's row evaluator clears the sign and preserves the display scale in
    // the zero result; the TiKV native evaluator resets the scale.
    expected_words[2] = Some((false, 0, 3, 3, [0; 9]));
    assert_eq!(words(&enabled), expected_words);
    assert_eq!(native[0], Some("2.625".parse().unwrap()));
    assert_eq!(native[1], Some("-20.002".parse().unwrap()));
    assert_eq!(native[2], Some("0".parse().unwrap()));
    assert_eq!(native[3].unwrap().frac_cnt(), 31);
    assert_eq!(native[4], Some("0".parse().unwrap()));
    assert_eq!(native[6], None);
}

#[test]
fn working_product_in_case_evaluates_only_the_selected_arm() {
    let config = Arc::new(EvalConfig::new());
    let lhs = decimal(64, 0);
    let rhs = decimal(18, 0);
    let amount = decimal(65, 0);
    let condition = field(FieldTypeTp::LongLong, 1, 0);
    let fields = vec![lhs.clone(), rhs.clone(), condition.clone()];
    let too_wide_left = "9".repeat(64);
    let too_wide_right = "9".repeat(18);
    let source = |take_product: bool| {
        input(
            fields.clone(),
            vec![
                vector(&[Some(&too_wide_left)]),
                vector(&[Some(&too_wide_right)]),
                VectorValue::Int(vec![Some(i64::from(take_product))].into()),
            ],
            1,
            &config,
        )
    };
    let multiply = call(
        ScalarFuncSig::MultiplyDecimal,
        &amount,
        vec![slot(0, &lhs), slot(1, &rhs)],
    );
    let mut fallback = Expr::default();
    fallback.set_tp(ExprType::MysqlDecimal);
    fallback.set_field_type(amount.clone());
    fallback.set_val(vec![1, 0, 0x87]);
    let choose = call(
        ScalarFuncSig::CaseWhenDecimal,
        &amount,
        vec![slot(2, &condition), multiply.clone(), fallback.clone()],
    );
    let mut desc = Projection::default();
    desc.set_exprs(vec![choose.clone()].into());
    for chosen in [false, true] {
        let enabled = run_decimal_projection(
            &desc,
            &fields,
            &config,
            source(chosen),
            "working-product-in-case",
            1,
        );
        if chosen {
            use tidb_query_common::error::ErrorInner;
            let error = enabled.is_drained.unwrap_err();
            let ErrorInner::Evaluate(error) = error.0.as_ref() else {
                panic!("expected a DECIMAL overflow");
            };
            assert!(enabled.logical_rows.is_empty());
            assert_eq!(error.code(), 1690);
            assert_eq!(
                error.to_string(),
                "DECIMAL value is out of range in '(Column#0 * Column#0)'"
            );
        } else {
            assert_eq!(decimals(&enabled, 0), [Some("7".parse().unwrap())]);
        }
    }
    let separate_product = call(
        ScalarFuncSig::MultiplyDecimal,
        &amount,
        vec![slot(1, &rhs), fallback],
    );
    desc.set_exprs(vec![separate_product, choose.clone()].into());
    let enabled = run_decimal_projection(
        &desc,
        &fields,
        &config,
        source(false),
        "working-product-after-case",
        1,
    );
    assert_eq!(
        decimals(&enabled, 0),
        [Some(
            (7 * too_wide_right.parse::<u128>().unwrap())
                .to_string()
                .parse()
                .unwrap()
        )],
    );
    assert_eq!(decimals(&enabled, 1), [Some("7".parse().unwrap())]);

    // Native TiKV evaluates the unselected THEN arm eagerly.
    for chosen in [false, true] {
        let mut case =
            BatchProjectionExecutor::new(config.clone(), source(chosen), vec![choose.clone()])
                .unwrap();
        let batch = block_on(case.next_batch(1));
        assert!(batch.logical_rows.is_empty());
        let error = batch.is_drained.unwrap_err();
        let tidb_query_common::error::ErrorInner::Evaluate(error) = error.0.as_ref() else {
            panic!("expected native DECIMAL overflow");
        };
        assert_eq!(error.code(), 1690);
        assert_eq!(error.to_string(), " value is out of range in ''");
    }
}

#[test]
fn working_product_selection_skips_overflow_on_excluded_rows() {
    let config = Arc::new(EvalConfig::new());
    let lhs = decimal(64, 0);
    let rhs = decimal(18, 0);
    let amount = decimal(65, 0);
    let boolean = field(FieldTypeTp::LongLong, 1, 0);
    let fields = vec![lhs.clone(), rhs.clone(), boolean.clone()];
    let product = call(
        ScalarFuncSig::MultiplyDecimal,
        &amount,
        vec![slot(0, &lhs), slot(1, &rhs)],
    );
    let predicate = call(ScalarFuncSig::DecimalIsNull, &boolean, vec![product]);
    let left = "9".repeat(64);
    let right = "9".repeat(18);
    let source = || {
        input(
            fields.clone(),
            vec![
                vector(&[Some(&left), None]),
                vector(&[Some(&right), Some(&right)]),
                VectorValue::Int(vec![Some(0), Some(1)].into()),
            ],
            2,
            &config,
        )
    };
    let tag = "working-multiply-multiple-conditions";
    let observer = observe(tag);
    let quota = Arc::new(MemoryQuota::new(1 << 16));
    let mut selection = tipb::Selection::default();
    selection.set_conditions(vec![predicate.clone()].into());
    let execute = |selection: &tipb::Selection| {
        let mut runner = crate::tiforth_stream::linear::selection_for_test(
            selection,
            &fields,
            quota.clone(),
            config.clone(),
            tag,
            std::num::NonZeroUsize::MIN,
        )
        .expect("Working product selection binds")
        .finish(
            source(),
            None,
            &crate::runner::routes::Routes::new(true, None),
        )
        .unwrap();
        block_on(runner.next_batch(2))
    };
    assert!(format!("{:?}", execute(&selection).is_drained).contains("1690"));

    let conditions = vec![slot(2, &boolean), predicate];
    selection.set_conditions(conditions.clone().into());
    let enabled = execute(&selection);
    assert!(enabled.is_drained.is_ok(), "{:?}", enabled.is_drained);
    assert_eq!(enabled.logical_rows.len(), 1);
    assert_eq!(enabled.warnings.warning_cnt, 0);
    assert_eq!(observer.trace.lock().unwrap().opens.len(), 2);

    let mut native = crate::selection_executor::BatchSelectionExecutor::new(
        config.clone(),
        source(),
        conditions,
    )
    .unwrap();
    let native = block_on(native.next_batch(2));
    assert!(native.is_drained.is_ok());
    assert_eq!(native.logical_rows, [1]);
    assert_eq!(native.warnings.warning_cnt, 0);
    assert_eq!(quota.in_use(), 0);
}

#[test]
fn product_integer_multiply_retains_native_decimal_display_scale() {
    use tidb_query_datatype::codec::mysql::Res;

    let config = Arc::new(EvalConfig::new());
    let amount = decimal(65, 0);
    let fields = [amount.clone(), amount.clone()];
    let fractional: Decimal = format!("1{}.1", "0".repeat(63)).parse().unwrap();
    let integer: Decimal = "100000000".parse().unwrap();
    let Res::Truncated(native) = &fractional * &integer else {
        panic!("expected native fractional capacity to be exhausted");
    };
    let zero = Decimal::from_tiforth_words(false, 1, 0, 4, [0; 9]).unwrap();
    let integer: Decimal = "1".parse().unwrap();
    let mut desc = Projection::default();
    let mul = call(
        ScalarFuncSig::MultiplyDecimal,
        &amount,
        vec![slot(0, &amount), slot(1, &amount)],
    );
    desc.set_exprs(vec![mul.clone()].into());
    for (left, expected_scale) in [(native, 1), (zero, 4)] {
        let (_, _, actual, display, _) = left.tiforth_words();
        assert_eq!((actual, display), (0, expected_scale));
        let source = || {
            input(
                fields.to_vec(),
                vec![
                    VectorValue::Decimal(vec![Some(left)].into()),
                    VectorValue::Decimal(vec![Some(integer)].into()),
                ],
                1,
                &config,
            )
        };
        let mut native_executor =
            BatchProjectionExecutor::new(config.clone(), source(), vec![mul.clone()]).unwrap();
        let expected = decimals(&block_on(native_executor.next_batch(1)), 0)[0].unwrap();
        let enabled = run_decimal_projection(
            &desc,
            &fields,
            &config,
            source(),
            "working-product-integer-display-scale",
            1,
        );
        assert_eq!(expected.tiforth_words().3, expected_scale);
        assert_eq!(
            decimals(&enabled, 0)[0].unwrap().tiforth_words(),
            expected.tiforth_words(),
        );
    }
}

/// IFNULL preserves a Working product's hidden fractional digits.
#[test]
fn product_decimal_ifnull_keeps_working_product_words() {
    let config = Arc::new(EvalConfig::new());
    let input_field = decimal(65, 30);
    let fields = vec![input_field.clone(); 3];
    let hidden = format!("0.{}1", "0".repeat(15));
    let left = [
        Some(hidden.as_str()),
        Some("1.25"),
        None,
        Some("-0.5"),
        None,
    ];
    let right = [Some(hidden.as_str()), Some("2.1"), Some("3"), None, None];
    let other = [Some("8"), None, Some("7"), Some("-0.000001"), None];
    let source = || {
        input(
            fields.clone(),
            vec![vector(&left), vector(&right), vector(&other)],
            left.len(),
            &config,
        )
    };
    let multiply = call(
        ScalarFuncSig::MultiplyDecimal,
        &input_field,
        vec![slot(0, &input_field), slot(1, &input_field)],
    );
    let ifnull = call(
        ScalarFuncSig::IfNullDecimal,
        &input_field,
        vec![multiply, slot(2, &input_field)],
    );
    let mut native =
        BatchProjectionExecutor::new(config.clone(), source(), vec![ifnull.clone()]).unwrap();
    let expected = block_on(native.next_batch(left.len()));
    assert_eq!(expected.warnings.warning_cnt, 0);
    // The first row's product keeps 31 working fraction digits over the
    // declared 30.
    let first = decimals(&expected, 0)[0].unwrap();
    eprintln!(
        "ifnull working arm: actual frac {} declared frac {}",
        first.frac_cnt(),
        input_field.get_decimal()
    );
    assert!(i32::from(first.frac_cnt()) > input_field.get_decimal());
    let mut desc = Projection::default();
    desc.set_exprs(vec![ifnull].into());
    let enabled = run_decimal_projection(
        &desc,
        &fields,
        &config,
        source(),
        "working-product-in-ifnull",
        left.len(),
    );
    assert_eq!(enabled.warnings.warning_cnt, 0);
    for (enabled, expected) in decimals(&enabled, 0)
        .into_iter()
        .zip(decimals(&expected, 0))
    {
        assert_eq!(
            enabled.map(|value| value.tiforth_words()),
            expected.map(|value| value.tiforth_words()),
        );
    }
    assert_eq!(decimals(&expected, 0)[2], Some("7".parse().unwrap()));
    assert_eq!(decimals(&expected, 0)[4], None);
}

/// The words of each value of a DECIMAL output.
fn words(batch: &BatchExecuteResult, column: usize) -> Vec<Option<(bool, u8, u8, u8, [u32; 9])>> {
    decimals(batch, column)
        .into_iter()
        .map(|value| value.map(|value| value.tiforth_words()))
        .collect()
}

/// Go returns the selected argument of IFNULL and COALESCE with the scale it
/// has (`builtin_compare.go:248-256`), so an argument of another DECIMAL type
/// than the result keeps its words. `7` as DECIMAL(1,0) stands in for a
/// product of DECIMAL(65,30).
#[test]
fn ifnull_returns_a_literal_of_another_scale_unchanged() {
    let config = Arc::new(EvalConfig::new());
    let input_field = decimal(65, 30);
    let fields = vec![input_field.clone(); 2];
    let source = || {
        input(
            fields.clone(),
            vec![
                vector(&[Some("1.25"), None, Some("-0.5")]),
                vector(&[Some("2.1"), Some("3"), None]),
            ],
            3,
            &config,
        )
    };
    let multiply = call(
        ScalarFuncSig::MultiplyDecimal,
        &input_field,
        vec![slot(0, &input_field), slot(1, &input_field)],
    );
    let ifnull = call(
        ScalarFuncSig::IfNullDecimal,
        &input_field,
        vec![multiply, decimal_literal("7", &decimal(1, 0), false)],
    );
    let mut native =
        BatchProjectionExecutor::new(config.clone(), source(), vec![ifnull.clone()]).unwrap();
    let native = block_on(native.next_batch(3));
    let mut desc = Projection::default();
    desc.set_exprs(vec![ifnull].into());
    let tag = "working-decimal-ifnull-literal";
    let enabled = run_decimal_projection(&desc, &fields, &config, source(), tag, 3);
    for batch in [&native, &enabled] {
        assert_eq!(batch.warnings.warning_cnt, 0);
        assert_eq!(
            decimals(batch, 0),
            ["2.625", "7", "7"].map(|text| Some(text.parse().unwrap()))
        );
    }
    assert_eq!(words(&enabled, 0), words(&native, 0));
}

/// Go sends the arguments of COALESCE as they are when all of them are
/// DECIMAL (`builtin_cast.go:2736-2739`). DECIMAL(10,2) and DECIMAL(5,3) give
/// DECIMAL(11,3), whose value from the first argument is 1.23, not 1.230. A
/// division extends the scale of the value it reads.
#[test]
fn coalesce_returns_each_decimal_at_its_own_scale() {
    let mut config = EvalConfig::new();
    config.set_div_precision_incr(4);
    let config = Arc::new(config);
    let (d1, d2, result) = (decimal(10, 2), decimal(5, 3), decimal(11, 3));
    let fields = vec![d1.clone(), d2.clone()];
    let source = || {
        input(
            fields.clone(),
            vec![
                vector(&[Some("1.23"), None, Some("-45.60"), None]),
                vector(&[Some("9.999"), Some("-1.234"), None, None]),
            ],
            4,
            &config,
        )
    };
    let coalesce = |rest: Vec<Expr>| {
        let mut arguments = vec![slot(0, &d1), slot(1, &d2)];
        arguments.extend(rest);
        call(ScalarFuncSig::CoalesceDecimal, &result, arguments)
    };
    let expressions = vec![
        coalesce(vec![]),
        coalesce(vec![decimal_literal("1.5", &decimal(2, 1), false)]),
        call(
            ScalarFuncSig::DivideDecimal,
            &decimal(15, 7),
            vec![
                coalesce(vec![]),
                decimal_literal("3", &decimal(1, 0), false),
            ],
        ),
        call(
            ScalarFuncSig::EqDecimal,
            &field(FieldTypeTp::LongLong, 1, 0),
            vec![
                coalesce(vec![]),
                decimal_literal("1.230", &decimal(4, 3), false),
            ],
        ),
    ];
    let mut native =
        BatchProjectionExecutor::new(config.clone(), source(), expressions.clone()).unwrap();
    let native = block_on(native.next_batch(4));
    let mut desc = Projection::default();
    desc.set_exprs(expressions.into());
    let tag = "coalesce-decimal-scales";
    let enabled = run_decimal_projection(&desc, &fields, &config, source(), tag, 4);
    // The digits after the point that a value has and that Go prints.
    let scales = |batch: &BatchExecuteResult, column| {
        words(batch, column)
            .into_iter()
            .map(|value| value.map(|(_, _, scale, printed, _)| (scale, printed)))
            .collect::<Vec<_>>()
    };
    for batch in [&native, &enabled] {
        assert_eq!(batch.warnings.warning_cnt, 0);
        assert_eq!(
            decimals(batch, 0),
            [Some("1.23"), Some("-1.234"), Some("-45.60"), None]
                .map(|text| text.map(|text| text.parse().unwrap()))
        );
        assert_eq!(
            scales(batch, 0),
            [Some((2, 2)), Some((3, 3)), Some((2, 2)), None]
        );
        assert_eq!(
            scales(batch, 1),
            [Some((2, 2)), Some((3, 3)), Some((2, 2)), Some((1, 1))]
        );
        assert_eq!(
            scales(batch, 2),
            [Some((9, 6)), Some((9, 7)), Some((9, 6)), None]
        );
        assert_eq!(integers(batch, 3), [Some(1), Some(0), Some(0), None]);
    }
    for column in 0..2 {
        assert_eq!(words(&enabled, column), words(&native, column), "{column}");
    }
    // Native counts the integer digits of a quotient in whole words.
    assert_eq!(decimals(&enabled, 2), decimals(&native, 2));
}

#[test]
fn decimal_comparison_binds_working_columns_and_fitted_or_working_literals() {
    use crate::tiforth_projection::resolved::BoundInputs;

    let amount = decimal(18, 4);
    let boolean = field(FieldTypeTp::LongLong, 1, 0);
    let config = Arc::new(EvalConfig::new());
    let statement = crate::tiforth_resolved::statement_settings(&config).unwrap();
    let tag = "working-decimal-comparison";
    let columns = [amount.clone(), amount.clone()];
    let mut constant = Expr::default();
    constant.set_tp(ExprType::MysqlDecimal);
    constant.set_field_type(amount.clone());
    // The native wire image preserves all four declared fractional digits.
    constant.set_val(vec![5, 4, 0x89, 0x26, 0xac]);
    let literal = BoundInputs::new(
        &[constant.clone()],
        &columns,
        config.clone(),
        &statement,
        "fitted-comparison-literal",
        false,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        literal.bound[0].physical_layout(),
        tiforth_types::PhysicalLayout::Default
    );
    // Go 455ad14a sends a folded LEAST(1, 2.5) as `1` at scale 0 under its
    // DECIMAL(4,1) declaration (the pushed DAG in `GO_LEAST_PRODUCT`) and
    // evaluates it as 1.0: Go pads a literal to its declared scale
    // (`Constant.adjustDecimal`), so it binds fitted.
    let go_literal = go_product(GO_LEAST_PRODUCT).get_children()[1].clone();
    assert_eq!(go_literal.get_val(), [1, 0, 0x81]);
    let padded = BoundInputs::new(
        &[go_literal.clone()],
        &columns,
        config.clone(),
        &statement,
        "padded-comparison-literal",
        false,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        padded.bound[0].physical_layout(),
        tiforth_types::PhysicalLayout::Default
    );
    // Go keeps more fractional digits than declared, so that literal binds at
    // its working scale.
    let wider_wire = decimal_literal("0.123456", &amount, false);
    let working = BoundInputs::new(
        &[wider_wire.clone()],
        &columns,
        config.clone(),
        &statement,
        "working-comparison-literal",
        false,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        working.bound[0].physical_layout(),
        tiforth_types::PhysicalLayout::DecimalIntermediate(
            tiforth_types::DecimalIntermediateLayout::Words
        ),
    );
    for sig in [
        ScalarFuncSig::EqDecimal,
        ScalarFuncSig::NeDecimal,
        ScalarFuncSig::LtDecimal,
        ScalarFuncSig::LeDecimal,
        ScalarFuncSig::GtDecimal,
        ScalarFuncSig::GeDecimal,
        ScalarFuncSig::NullEqDecimal,
    ] {
        for right in [
            slot(1, &amount),
            constant.clone(),
            go_literal.clone(),
            wider_wire.clone(),
        ] {
            let comparison = call(sig, &boolean, vec![slot(0, &amount), right]);
            for selection in [false, true] {
                assert!(
                    BoundInputs::new(
                        &[comparison.clone()],
                        &columns,
                        config.clone(),
                        &statement,
                        tag,
                        selection,
                    )
                    .unwrap()
                    .is_some(),
                    "{sig:?}"
                );
            }
        }
        let fitted = call(sig, &boolean, vec![constant.clone(), constant.clone()]);
        assert!(
            BoundInputs::new(&[fitted], &columns, config.clone(), &statement, tag, false)
                .unwrap()
                .is_some(),
            "{sig:?}",
        );
    }
}

#[test]
fn working_decimal_branches_preserve_skipped_diagnostics() {
    use crate::tiforth_projection::resolved::BoundInputs;

    let amount = decimal(18, 4);
    let boolean = field(FieldTypeTp::LongLong, 1, 0);
    let mut text = field(FieldTypeTp::VarString, 20, 0);
    text.set_charset("binary".into());
    text.set_collate(-63);
    let fields = [
        amount.clone(),
        amount.clone(),
        boolean.clone(),
        text.clone(),
    ];
    let mut settings = EvalConfig::new();
    settings.set_flag(Flag::TRUNCATE_AS_WARNING);
    let config = Arc::new(settings);
    let statement = crate::tiforth_resolved::statement_settings(&config).unwrap();
    let native_source = || {
        input(
            fields.to_vec(),
            vec![
                vector(&[Some("2.0000")]),
                vector(&[Some("3.0000")]),
                VectorValue::Int(vec![Some(1)].into()),
                VectorValue::Bytes(vec![Some(b"bad".to_vec())].into()),
            ],
            1,
            &config,
        )
    };
    let cast = call(
        ScalarFuncSig::CastStringAsInt,
        &boolean,
        vec![slot(3, &text)],
    );
    let cast_arm = call(
        ScalarFuncSig::IfDecimal,
        &amount,
        vec![cast.clone(), slot(0, &amount), slot(1, &amount)],
    );
    let safe = |sig, value| match sig {
        ScalarFuncSig::IfDecimal | ScalarFuncSig::CaseWhenDecimal => call(
            sig,
            &amount,
            vec![slot(2, &boolean), slot(0, &amount), value],
        ),
        _ => call(sig, &amount, vec![slot(0, &amount), value]),
    };
    for sig in [
        ScalarFuncSig::IfDecimal,
        ScalarFuncSig::CaseWhenDecimal,
        ScalarFuncSig::IfNullDecimal,
        ScalarFuncSig::CoalesceDecimal,
    ] {
        let plain = safe(sig, slot(1, &amount));
        assert!(
            BoundInputs::new(
                &[plain.clone()],
                &fields,
                config.clone(),
                &statement,
                "safe-working-branch",
                false,
            )
            .unwrap()
            .is_some(),
            "{sig:?}"
        );
        let mut native =
            BatchProjectionExecutor::new(config.clone(), native_source(), vec![plain]).unwrap();
        let batch = block_on(native.next_batch(1));
        assert_eq!(decimals(&batch, 0)[0].unwrap().to_string(), "2.0000");
        assert_eq!(batch.warnings.warning_cnt, 0);

        let guarded = safe(sig, cast_arm.clone());
        let tag = format!("guarded-working-branch-{sig:?}");
        let mut desc = Projection::default();
        desc.set_exprs(vec![guarded.clone()].into());
        let quota = Arc::new(MemoryQuota::new(1 << 20));
        let plan = Plan::try_bind_resolved(
            &desc,
            &fields,
            quota.clone(),
            config.clone(),
            &statement,
            &tag,
        )
        .unwrap()
        .expect("skipped diagnostic keeps the projection in TiForth");
        let mut enabled = plan.build(native_source()).unwrap();
        let batch = block_on(enabled.next_batch(1));
        assert_eq!(
            decimals(&batch, 0)[0].unwrap().to_string(),
            "2.0000",
            "{sig:?}"
        );
        assert_eq!(batch.warnings.warning_cnt, 0, "{sig:?}");
        let mut native =
            BatchProjectionExecutor::new(config.clone(), native_source(), vec![guarded]).unwrap();
        assert_eq!(
            block_on(native.next_batch(1)).warnings.warning_cnt,
            1,
            "{sig:?}"
        );
    }

    let comparison = call(
        ScalarFuncSig::EqDecimal,
        &boolean,
        vec![slot(0, &amount), slot(1, &amount)],
    );
    let lazy = call(
        ScalarFuncSig::IfInt,
        &boolean,
        vec![slot(2, &boolean), slot(2, &boolean), cast.clone()],
    );
    assert!(
        BoundInputs::new(
            &[comparison.clone(), lazy],
            &fields,
            config.clone(),
            &statement,
            "guarded-output-list",
            false,
        )
        .unwrap()
        .is_some()
    );
    assert!(
        BoundInputs::new(
            &[comparison.clone(), cast.clone()],
            &fields,
            config.clone(),
            &statement,
            "guarded-predicate-list",
            true,
        )
        .unwrap()
        .is_some()
    );
    assert!(
        BoundInputs::new(
            &[cast, comparison],
            &fields,
            config,
            &statement,
            "eager-first-predicate",
            true,
        )
        .unwrap()
        .is_some()
    );
}

#[test]
fn working_decimal_case_keeps_implicit_byte_truth_in_a_later_condition() {
    let amount = decimal(18, 4);
    let boolean = field(FieldTypeTp::LongLong, 1, 0);
    let mut text = field(FieldTypeTp::VarString, 20, 0);
    text.set_charset("binary".into());
    text.set_collate(-63);
    let fields = [
        amount.clone(),
        amount.clone(),
        boolean.clone(),
        text.clone(),
    ];
    let config = Arc::new(EvalConfig::from_flag(Flag::TRUNCATE_AS_WARNING));
    let statement = crate::tiforth_resolved::statement_settings(&config).unwrap();
    let source = |first: i64| {
        input(
            fields.to_vec(),
            vec![
                vector(&[Some("2.0000")]),
                vector(&[Some("3.0000")]),
                VectorValue::Int(vec![Some(first)].into()),
                VectorValue::Bytes(vec![Some(b"bad".to_vec())].into()),
            ],
            1,
            &config,
        )
    };
    let choose = call(
        ScalarFuncSig::CaseWhenDecimal,
        &amount,
        vec![
            slot(2, &boolean),
            slot(0, &amount),
            slot(3, &text),
            slot(0, &amount),
            slot(1, &amount),
        ],
    );
    let mut desc = Projection::default();
    desc.set_exprs(vec![choose.clone()].into());
    for (first, result, warnings) in [(1, "2.0000", 0), (0, "3.0000", 1)] {
        let tag = format!("working-decimal-case-byte-condition-{first}");
        let quota = Arc::new(MemoryQuota::new(1 << 20));
        let plan = Plan::try_bind_resolved(
            &desc,
            &fields,
            quota.clone(),
            config.clone(),
            &statement,
            &tag,
        )
        .unwrap()
        .expect("a later WHEN can report during implicit byte truth conversion");
        let mut projection = plan.build(source(first)).unwrap();
        let output = block_on(projection.next_batch(1));
        assert_eq!(decimals(&output, 0)[0].unwrap().to_string(), result);
        assert_eq!(output.warnings.warning_cnt, warnings);
        if warnings != 0 {
            assert_eq!(output.warnings.warnings[0].get_code(), 1292);
        }
    }
    // This synthetic wire plan exercises the adapter's implicit conversion.
    // The native CASE compiler accepts only integer-typed conditions.
    assert!(BatchProjectionExecutor::new(config.clone(), source(1), vec![choose]).is_err());
}

/// Go 455ad14a's pushed `d * LEAST(1, 2.5)`: MultiplyDecimal over column 1
/// (DECIMAL(10,2)) and the folded literal `1` at scale 0 declared
/// DECIMAL(4,1), result DECIMAL(14,3). Taken from the coprocessor DAG Go sent
/// for `select id from t where cast(d * least(1, 2.5) as char) = '1.250'`.
const GO_LEAST_PRODUCT: &str = "08904e1a3108c9011208800000000000000120002a1e08f6011000180a200228\
    c1ffffffffffffffff01320662696e617279400038001a2c0866120301008120002a1f08f601108101180420\
    0128c1ffffffffffffffff01320662696e6172794000380020d1012a1f08f601108001180e200328c1ffffff\
    ffffffffff01320662696e61727940003800";

/// Go 455ad14a's pushed `d * COALESCE(1.5, 2.25)`: the folded literal `1.5` at
/// scale 1 declared DECIMAL(5,2), result DECIMAL(15,4). From the DAG Go sent
/// for `cast(d * coalesce(1.5, 2.25) as char) like '%.____'`.
const GO_COALESCE_PRODUCT: &str = "08904e1a3108c9011208800000000000000120002a1e08f6011000180a2002\
    28c1ffffffffffffffff01320662696e617279400038001a2d086612040201810520002a1f08f60110810118\
    05200228c1ffffffffffffffff01320662696e6172794000380020d1012a1f08f601108001180f200428c1ff\
    ffffffffffffff01320662696e61727940003800";

fn go_product(hex: &str) -> Expr {
    let hex: String = hex.split_whitespace().collect();
    let bytes: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect();
    protobuf::parse_from_bytes(&bytes).unwrap()
}

#[test]
fn short_decimal_literals_evaluate_at_their_declared_scale_as_in_go() {
    let config = Arc::new(EvalConfig::new());
    let fields = vec![field(FieldTypeTp::Long, 11, 0), decimal(10, 2)];
    let amounts = [
        Some("1.25"),
        Some("-3.33"),
        Some("0.00"),
        Some("12345678.99"),
        None,
        Some("0.05"),
    ];
    let source = || {
        input(
            fields.clone(),
            vec![
                VectorValue::Int((1..=6).map(Some).collect::<Vec<_>>().into()),
                vector(&amounts),
            ],
            6,
            &config,
        )
    };
    let text = |batch: &BatchExecuteResult| -> Vec<Option<String>> {
        decimals(batch, 0)
            .iter()
            .map(|value| value.map(|value| value.to_string()))
            .collect()
    };
    let expected = |values: [&str; 5]| -> Vec<Option<String>> {
        let [a, b, c, d, e] = values.map(|value| Some(value.to_owned()));
        vec![a, b, c, d, None, e]
    };
    // Go 455ad14a returns the declared scale on its root (vectorized and row)
    // and coprocessor evaluators.
    for (tag, hex, go, native) in [
        (
            "go-least-product",
            GO_LEAST_PRODUCT,
            ["1.250", "-3.330", "0.000", "12345678.990", "0.050"],
            ["1.25", "-3.33", "0.00", "12345678.99", "0.05"],
        ),
        (
            "go-coalesce-product",
            GO_COALESCE_PRODUCT,
            ["1.8750", "-4.9950", "0.0000", "18518518.4850", "0.0750"],
            ["1.875", "-4.995", "0.000", "18518518.485", "0.075"],
        ),
    ] {
        let product = go_product(hex);
        let mut desc = Projection::default();
        desc.set_exprs(vec![product.clone()].into());
        let enabled = run_decimal_projection(&desc, &fields, &config, source(), tag, 6);
        assert_eq!(text(&enabled), expected(go), "{tag}");
        // TiKV's native evaluator reads the literal at its wire scale; the
        // difference from Go is recorded, not followed (#refine:#231).
        let mut native_projection =
            BatchProjectionExecutor::new(config.clone(), source(), vec![product]).unwrap();
        let original = block_on(native_projection.next_batch(6));
        assert_eq!(text(&original), expected(native), "{tag}");
    }
}

fn decimal_literal(text: &str, field: &FieldType, fitted_operand: bool) -> Expr {
    use tidb_query_datatype::codec::mysql::decimal::{DecimalDecoder, DecimalEncoder};
    use tiforth_types::{DecimalIntermediate, DecimalIntermediateLayout};

    let native: Decimal = text.parse().unwrap();
    let (precision, scale) = native.prec_and_frac();
    let mut bytes = Vec::new();
    bytes
        .write_decimal(&native, precision, scale)
        .unwrap()
        .unwrap();
    if fitted_operand {
        let decoded = bytes.as_slice().read_decimal().unwrap();
        let coefficient = text.replace('.', "").parse().unwrap();
        let restored =
            DecimalIntermediate::from_fitted(coefficient, scale, DecimalIntermediateLayout::Words)
                .unwrap();
        assert_eq!(
            Some(decoded.tiforth_words()),
            restored.words(),
            "{text}: a division operand must round-trip through the fitted carrier"
        );
    }
    let mut expr = Expr::default();
    expr.set_tp(ExprType::MysqlDecimal);
    expr.set_val(bytes);
    expr.set_field_type(field.clone());
    expr
}

#[test]
fn decimal_division_preserves_the_quotient_for_nested_comparisons() {
    use tiforth_types::{DecimalIntermediateLayout, PhysicalLayout};

    use crate::tiforth_projection::resolved::BoundInputs;

    for setting in [0, 4, 8] {
        // The pinned Go SQL session reads back zero, but its expression
        // context and result type use 4 (tidbOptPositiveInt32).
        let increment = if setting == 0 { 4 } else { setting };
        let mut config = EvalConfig::new();
        config.set_div_precision_incr(increment);
        let config = Arc::new(config);
        for (class, left_width, right_width, left_fitted, right_fitted) in [
            ("d128-d128", 14, 10, true, true),
            ("d128-d256", 14, 45, true, true),
            ("d256-d128", 45, 10, true, true),
            ("d256-d256", 45, 45, true, true),
            ("d128-words", 14, 10, true, false),
            ("d256-words", 45, 10, true, false),
            ("words-d128", 65, 10, false, true),
            ("words-d256", 65, 45, false, true),
            ("words-words", 65, 10, false, false),
        ] {
            let fitted_result = left_fitted && right_fitted;
            let (scale, exact_scale, exact, rounded) = if fitted_result {
                (9, 9, "0.166666666", "0.166666667")
            } else {
                (13, 18, "0.166666666666666666", "0.1666666666667")
            };
            let left_scale = scale - i32::from(increment);
            let left_type = decimal(left_width, left_scale);
            let right_type = decimal(right_width, 0);
            let result_type = decimal((left_width + i32::from(increment)).min(65), scale);
            let left_text = format!("1.{}", "0".repeat(left_scale.try_into().unwrap()));
            let fields = vec![left_type.clone(), right_type.clone()];
            let source = || {
                input(
                    fields.clone(),
                    vec![vector(&[Some(&left_text)]), vector(&[Some("6")])],
                    1,
                    &config,
                )
            };
            let left = if left_fitted {
                decimal_literal(&left_text, &left_type, true)
            } else {
                slot(0, &left_type)
            };
            let right = if right_fitted {
                decimal_literal("6", &right_type, true)
            } else {
                slot(1, &right_type)
            };
            let id = format!("nested-decimal-{class}-{setting}");
            let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
            let operands = BoundInputs::new(
                &[left.clone(), right.clone()],
                &fields,
                config.clone(),
                &settings,
                &id,
                false,
            )
            .unwrap()
            .unwrap();
            for (operand, fitted) in operands.bound.iter().zip([left_fitted, right_fitted]) {
                let layout = if fitted {
                    PhysicalLayout::Default
                } else {
                    PhysicalLayout::DecimalIntermediate(DecimalIntermediateLayout::Words)
                };
                assert_eq!(operand.physical_layout(), layout, "{id}");
            }
            let divide = call(
                ScalarFuncSig::DivideDecimal,
                &result_type,
                vec![left, right],
            );
            let compare = |text: &str, precision: i32| {
                call(
                    ScalarFuncSig::EqDecimal,
                    &field(FieldTypeTp::LongLong, 1, 0),
                    vec![
                        divide.clone(),
                        decimal_literal(text, &decimal(precision, precision), false),
                    ],
                )
            };
            let expressions = vec![
                divide.clone(),
                compare(exact, exact_scale),
                compare(rounded, scale),
            ];
            let mut native =
                BatchProjectionExecutor::new(config.clone(), source(), expressions.clone())
                    .unwrap();
            let native = block_on(native.next_batch(1));
            let trace = observe(&id);
            let quota = Arc::new(MemoryQuota::new(1 << 20));
            let mut descriptor = Projection::default();
            descriptor.set_exprs(expressions.into());
            let mut enabled = Plan::try_bind_resolved(
                &descriptor,
                &fields,
                quota.clone(),
                config.clone(),
                &settings,
                &id,
            )
            .unwrap()
            .unwrap_or_else(|| {
                panic!(
                    "{id}: nested division comparison declined: {:?}",
                    trace.trace.lock().unwrap()
                )
            })
            .build(source())
            .unwrap();
            let enabled = block_on(enabled.next_batch(1));
            assert_eq!(trace.trace.lock().unwrap().opens.len(), 1, "{id}");
            assert_eq!(native.warnings.warning_cnt, 0, "{id}");
            assert_eq!(enabled.warnings.warning_cnt, 0, "{id}");
            for arm in [&native, &enabled] {
                let actual = decimals(arm, 0);
                assert_eq!(actual[0].unwrap().to_string_value(), exact, "{id}");
                assert_eq!(integers(arm, 1), [Some(1)], "{id}");
                assert_eq!(integers(arm, 2), [Some(0)], "{id}");
            }
            eprintln!("{id}: quotient={exact}, exact=true, rounded=false");
            if setting != 4 {
                continue;
            }
            for strict in [false, true] {
                use tidb_query_common::error::ErrorInner;
                use tidb_query_datatype::expr::SqlMode;

                let mut zero_config = EvalConfig::new();
                zero_config.set_div_precision_incr(increment);
                zero_config
                    .set_sql_mode(SqlMode::STRICT_ALL_TABLES | SqlMode::ERROR_FOR_DIVISION_BY_ZERO);
                zero_config.set_flag(if strict {
                    Flag::IN_INSERT_STMT
                } else {
                    Flag::DIVIDED_BY_ZERO_AS_WARNING
                });
                let zero_config = Arc::new(zero_config);
                let source = || {
                    input(
                        fields.clone(),
                        vec![vector(&[Some(&left_text)]), vector(&[Some("0")])],
                        1,
                        &zero_config,
                    )
                };
                let mut zero = descriptor.get_exprs()[0].clone();
                if right_fitted {
                    zero.mut_children()[1] = decimal_literal("0", &right_type, true);
                }
                let mut native =
                    BatchProjectionExecutor::new(zero_config.clone(), source(), vec![zero.clone()])
                        .unwrap();
                let native = block_on(native.next_batch(1));
                let zero_id = format!("{id}-zero-strict-{strict}");
                let mut zero_projection = Projection::default();
                zero_projection.set_exprs(vec![zero].into());
                let enabled = run_decimal_projection(
                    &zero_projection,
                    &fields,
                    &zero_config,
                    source(),
                    &zero_id,
                    1,
                );
                for (native, result) in [(true, native), (false, enabled)] {
                    if strict {
                        let error = result.is_drained.unwrap_err();
                        let ErrorInner::Evaluate(error) = error.0.as_ref() else {
                            panic!("{zero_id}: expected the division-by-zero SQL condition");
                        };
                        assert_eq!(error.code(), 1365, "{zero_id}");
                        assert_eq!(error.to_string(), "Division by 0", "{zero_id}");
                        assert!(result.logical_rows.is_empty(), "{zero_id}");
                    } else {
                        assert_eq!(decimals(&result, 0), [None], "{zero_id}");
                        assert_eq!(result.warnings.warning_cnt, 1, "{zero_id}");
                        let warning = &result.warnings.warnings[0];
                        assert_eq!(warning.get_code(), 1365, "{zero_id}");
                        let message = if native {
                            "evaluation failed: Division by 0"
                        } else {
                            "Division by 0"
                        };
                        assert_eq!(warning.get_msg(), message, "{zero_id}");
                    }
                }
            }
        }
    }
}

#[test]
fn decimal_division_reports_overflow_from_working_columns() {
    use tidb_query_common::error::ErrorInner;

    let dividend = "9".repeat(65);
    let divisor = "0.000000000000000000000000000001";
    let left_type = decimal(65, 0);
    let right_type = decimal(45, 30);
    let fields = [left_type.clone(), right_type.clone()];
    for setting in [0, 4, 8] {
        let increment = if setting == 0 { 4 } else { setting };
        let mut config = EvalConfig::new();
        config.set_div_precision_incr(increment);
        let config = Arc::new(config);
        let source = || {
            input(
                fields.to_vec(),
                vec![vector(&[Some(&dividend)]), vector(&[Some(divisor)])],
                1,
                &config,
            )
        };
        let divide = call(
            ScalarFuncSig::DivideDecimal,
            &decimal(65, i32::from(increment)),
            vec![slot(0, &left_type), slot(1, &right_type)],
        );
        let mut native =
            BatchProjectionExecutor::new(config.clone(), source(), vec![divide.clone()]).unwrap();
        let native = block_on(native.next_batch(1));
        let mut descriptor = Projection::default();
        descriptor.set_exprs(vec![divide].into());
        let id = format!("divide-decimal/overflow/{setting}");
        let tiforth = run_decimal_projection(&descriptor, &fields, &config, source(), &id, 1);
        for (arm, result) in [("native", native), ("tiforth", tiforth)] {
            let error = result.is_drained.unwrap_err();
            let ErrorInner::Evaluate(error) = error.0.as_ref() else {
                panic!("{id}/{arm}: expected a DECIMAL overflow");
            };
            assert_eq!(error.code(), 1690, "{id}/{arm}");
            assert!(result.logical_rows.is_empty(), "{id}/{arm}");
            eprintln!("DECIMAL_DIVISION_ERROR\t{id}\t{arm}\t{}", error);
        }
    }
}

#[test]
fn decimal_overflow_names_the_nested_product_and_the_scaled_literal() {
    use tidb_query_common::error::ErrorInner;
    let config = Arc::new(EvalConfig::new());
    let lhs = decimal(64, 0);
    let fields = vec![lhs.clone()];
    let value = "9".repeat(64);
    for nested in [false, true] {
        let mut left = slot(0, &lhs);
        if nested {
            left = call(
                ScalarFuncSig::MultiplyDecimal,
                &decimal(65, 0),
                vec![left, decimal_literal("1", &decimal(1, 0), true)],
            );
        }
        let right = decimal_literal("999999999999999999.00", &decimal(20, 2), false);
        let mut desc = Projection::default();
        desc.set_exprs(
            vec![call(
                ScalarFuncSig::MultiplyDecimal,
                &decimal(65, 2),
                vec![left, right],
            )]
            .into(),
        );
        let batch = run_decimal_projection(
            &desc,
            &fields,
            &config,
            input(fields.clone(), vec![vector(&[Some(&value)])], 1, &config),
            "decimal-overflow-literal",
            1,
        );
        let error = batch.is_drained.unwrap_err();
        let ErrorInner::Evaluate(error) = error.0.as_ref() else {
            panic!("expected a DECIMAL overflow");
        };
        assert_eq!(error.code(), 1690);
        let operand = if nested {
            "sig_*expression.builtinarithmeticmultiplydecimalsig(Column#0, 1)"
        } else {
            "Column#0"
        };
        assert_eq!(
            error.to_string(),
            format!("DECIMAL value is out of range in '({operand} * 999999999999999999.00)'")
        );
    }
}

/// CAST of a BIGINT column to `DECIMAL(width, 0)`, signed or UNSIGNED.
fn integer_cast(operand: &FieldType, width: i32, unsigned: bool, in_union: bool) -> Expr {
    let mut result = decimal(width, 0);
    if unsigned {
        result.set_flag(FieldTypeFlag::UNSIGNED.bits());
    }
    let mut cast = call(
        ScalarFuncSig::CastIntAsDecimal,
        &result,
        vec![slot(0, operand)],
    );
    let mut metadata = InUnionMetadata::default();
    metadata.set_in_union(in_union);
    cast.set_val(metadata.write_to_bytes().unwrap());
    cast
}

/// Values, warnings and errors of Go 455ad14a's builtinCastIntAsDecimalSig:
/// TiForth's captured rows in
/// tests/function-oracle/families/cast-int-as-decimal, and for the UNION flag,
/// which no pushed plan carries there, builtin_cast.go:1063.
#[test]
fn integer_to_decimal_casts_follow_go_with_tiforth_on_and_off() {
    use tidb_query_common::error::ErrorInner;

    let signed = field(FieldTypeTp::LongLong, 20, 0);
    let mut unsigned = signed.clone();
    unsigned.set_flag(FieldTypeFlag::UNSIGNED.bits());
    let warn = Flag::TRUNCATE_AS_WARNING | Flag::OVERFLOW_AS_WARNING;
    let max = u64::MAX as i64;
    let config = Arc::new(EvalConfig::from_flag(warn));
    // Operand, target width, UNSIGNED target, UNION; then value, result and
    // whether the row reports 1690.
    type Row<'a> = (i64, &'a str, bool);
    let cases: [(&FieldType, i32, bool, bool, &[Row<'_>]); 8] = [
        (
            &signed,
            20,
            false,
            false,
            &[(-1, "-1", false), (i64::MIN, "-9223372036854775808", false)],
        ),
        (
            &signed,
            20,
            true,
            false,
            &[
                (1, "1", false),
                (-1, "18446744073709551615", false),
                (i64::MIN, "9223372036854775808", false),
            ],
        ),
        (
            &signed,
            20,
            true,
            true,
            &[(7, "7", false), (-1, "0", false)],
        ),
        (
            &unsigned,
            20,
            false,
            false,
            &[(max, "18446744073709551615", false)],
        ),
        (
            &unsigned,
            20,
            true,
            false,
            &[(max, "18446744073709551615", false)],
        ),
        (
            &signed,
            5,
            false,
            false,
            &[
                (99999, "99999", false),
                (100000, "99999", true),
                (-100000, "-99999", true),
            ],
        ),
        (
            &signed,
            10,
            true,
            false,
            &[(5, "5", false), (-1, "9999999999", true)],
        ),
        (
            &unsigned,
            5,
            true,
            false,
            &[(99999, "99999", false), (max, "99999", true)],
        ),
    ];
    for (index, (operand, width, target, in_union, rows)) in cases.into_iter().enumerate() {
        let fields = [operand.clone()];
        let id = format!("cast-int-as-decimal-{index}");
        let count = rows.len() + 1;
        let source = || {
            let values = rows.iter().map(|row| Some(row.0)).chain([None]);
            input(
                fields.to_vec(),
                vec![VectorValue::Int(values.collect::<Vec<_>>().into())],
                count,
                &config,
            )
        };
        let cast = integer_cast(operand, width, target, in_union);
        let mut descriptor = Projection::default();
        descriptor.set_exprs(vec![cast.clone()].into());
        let on = run_decimal_projection(&descriptor, &fields, &config, source(), &id, count);
        let mut native =
            BatchProjectionExecutor::new(config.clone(), source(), vec![cast]).unwrap();
        let off = block_on(native.next_batch(count));
        let expected: Vec<_> = rows
            .iter()
            .map(|row| Some(row.1.to_owned()))
            .chain([None])
            .collect();
        let overflows = rows.iter().filter(|row| row.2).count();
        // Go and TiForth write DECIMAL. TiKV's own message has Decimal, and its
        // warnings, unlike its errors, start with "evaluation failed: ".
        let native_name = "evaluation failed: Decimal";
        for (arm, batch, name) in [("on", on, "DECIMAL"), ("off", off, native_name)] {
            let actual: Vec<_> = decimals(&batch, 0)
                .iter()
                .map(|value| value.map(|value| value.to_string()))
                .collect();
            assert_eq!(actual, expected, "{id}/{arm}");
            assert_eq!(batch.warnings.warning_cnt, overflows, "{id}/{arm}");
            for warning in &batch.warnings.warnings {
                assert_eq!(warning.get_code(), 1690, "{id}/{arm}");
                assert_eq!(
                    warning.get_msg(),
                    format!("{name} value is out of range in '({width}, 0)'"),
                    "{id}/{arm}"
                );
            }
        }
    }
    // Without the warning flags the first overflow fails the statement.
    let config = Arc::new(EvalConfig::new());
    for (index, (width, target, value)) in [(5, false, -100000), (10, true, -1)].iter().enumerate()
    {
        let id = format!("cast-int-as-decimal-error-{index}");
        let source = || {
            let column = VectorValue::Int(vec![Some(*value)].into());
            input(vec![signed.clone()], vec![column], 1, &config)
        };
        let cast = integer_cast(&signed, *width, *target, false);
        let mut descriptor = Projection::default();
        descriptor.set_exprs(vec![cast.clone()].into());
        let fields = [signed.clone()];
        let on = run_decimal_projection(&descriptor, &fields, &config, source(), &id, 1);
        let mut native =
            BatchProjectionExecutor::new(config.clone(), source(), vec![cast]).unwrap();
        let off = block_on(native.next_batch(1));
        for (arm, batch, name) in [("on", on, "DECIMAL"), ("off", off, "Decimal")] {
            let error = batch.is_drained.unwrap_err();
            let ErrorInner::Evaluate(error) = error.0.as_ref() else {
                panic!("{id}/{arm}: expected a DECIMAL overflow");
            };
            assert_eq!(error.code(), 1690, "{id}/{arm}");
            assert_eq!(
                error.to_string(),
                format!("{name} value is out of range in '({width}, 0)'"),
                "{id}/{arm}"
            );
        }
    }
}
