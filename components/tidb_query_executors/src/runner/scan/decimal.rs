// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! A DECIMAL result with more fraction digits than its declaration.
//!
//! Go sends a folded constant with the digits of its value and not of its type
//! (`encodeDatum`): 1/3 is 0.333333333 declared DECIMAL(5,4). So `d * (1/3)`
//! over a DECIMAL(12,3) has 12 fraction digits and is declared with 7. TiKV
//! sends all 12, and so does TiForth but for MIN and MAX. Go rounds to the
//! declaration where it writes the final result of SUM, AVG, MIN, MAX and
//! FIRST_ROW (`AppendFinalResult2Chunk`), so a rounded partial SUM would lose
//! digits.
use tidb_query_datatype::codec::mysql::{DecimalDecoder, DecimalEncoder};

use super::{
    numbered::{Input, aggregate},
    *,
};

fn decimal(flen: i32, scale: i32) -> FieldType {
    field(FieldTypeTp::NewDecimal, flen, scale, FieldTypeFlag::empty())
}

/// Runs of three rows with one value: NULL, 0, both signs and nine integer
/// digits.
fn values(i: i64, _: usize) -> Datum {
    let run = i / 3;
    let value = match run {
        _ if run % 10 == 0 => return Datum::Null,
        1 => 0,
        2 => 999_999_999_999,
        3 => 9_989,
        _ => (run - 50) * 1_001,
    };
    let text = format!(
        "{}{}.{:03}",
        if value < 0 { "-" } else { "" },
        value.abs() / 1000,
        value.abs() % 1000
    );
    Datum::Dec(text.parse().unwrap())
}

/// A constant with the digits of its text, as Go sends it.
fn constant(text: &str, declared: FieldType) -> Expr {
    let value: Decimal = text.parse().unwrap();
    let (precision, fraction) = value.prec_and_frac();
    let mut expr = Expr::default();
    expr.set_tp(ExprType::MysqlDecimal);
    expr.set_field_type(declared);
    let bytes = expr.mut_val();
    let _ = bytes.write_decimal(&value, precision, fraction).unwrap();
    expr
}

fn binary(sig: ScalarFuncSig, result: FieldType, left: Expr, right: Expr) -> Expr {
    let mut expr = call(sig, left, right);
    expr.set_field_type(result);
    expr
}

/// Every way a DECIMAL leaves a fragment, and every operator that reads one
/// inside of it.
#[test]
fn a_product_keeps_the_digits_past_its_declaration() {
    use EncodeType::{TypeChunk, TypeDefault};

    let input = Input::of(vec![decimal(12, 3)], values);
    let declared = decimal(18, 7);
    let third = || constant("0.333333333", decimal(5, 4));
    let product = || {
        binary(
            ScalarFuncSig::MultiplyDecimal,
            declared.clone(),
            column(1, &input.fields),
            third(),
        )
    };
    let below = project(vec![column(0, &input.fields), product()]);
    let fields = [input.fields[0].clone(), declared.clone()];
    let slot = || column(1, &fields);
    let more = |value: Expr| {
        call(
            ScalarFuncSig::GtDecimal,
            value,
            constant("3.3296666", decimal(8, 7)),
        )
    };
    let read = |value: &dyn Fn() -> Expr| {
        project(vec![
            value(),
            binary(
                ScalarFuncSig::IfNullDecimal,
                declared.clone(),
                value(),
                // Go casts each operand to the type of the result.
                constant("1.0000000", declared.clone()),
            ),
            binary(
                ScalarFuncSig::MultiplyDecimal,
                decimal(23, 11),
                value(),
                third(),
            ),
            more(value()),
        ])
    };

    // Projections, one above the other, and a Selection.
    for encode in [TypeDefault, TypeChunk] {
        let rows = input.both(vec![below.clone()], vec![0, 1], encode, None);
        if encode == TypeDefault {
            // 9.989 * 0.333333333, and not 3.3296667.
            let rows = rows.concat();
            assert!(
                rows.iter().any(|row| row.contains("3.329666663337")),
                "{rows:?}"
            );
        }
        let output = vec![0, 1, 2, 3];
        input.both(vec![read(&product)], output.clone(), encode, None);
        let stages = vec![below.clone(), read(&slot)];
        input.both(stages, output, encode, Some(33));
        let stages = vec![below.clone(), selection(vec![more(slot())])];
        input.both(stages, vec![0, 1], encode, None);
    }

    // TopN: the product as the key only, and as key and payload.
    let by = |expr, desc| {
        let mut item = tipb::ByItem::default();
        item.set_expr(expr);
        item.set_desc(desc);
        item
    };
    for (stages, fields, key) in [
        (vec![], &input.fields[..], product()),
        (vec![below.clone()], &fields[..], slot()),
    ] {
        let mut top = Executor::default();
        top.set_tp(ExecType::TypeTopN);
        top.mut_top_n().set_limit(40);
        top.mut_top_n()
            .set_order_by(vec![by(key, true), by(column(0, fields), false)].into());
        for encode in [TypeDefault, TypeChunk] {
            let stages = [&stages[..], &[top.clone()]].concat();
            input.both(stages, vec![0, 1], encode, None);
        }
    }

    // Aggregates of the product, of a slot that holds it, and by it. SUM and
    // AVG return their partial sums.
    let count = || field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::UNSIGNED);
    let values: [(Vec<Executor>, Expr); 2] = [(vec![], product()), (vec![below], slot())];
    for (stages, value) in values {
        for (tp, grouped) in [
            (ExecType::TypeAggregation, false),
            (ExecType::TypeAggregation, true),
            (ExecType::TypeStreamAgg, true),
        ] {
            let mut executor = Executor::default();
            executor.set_tp(tp);
            let plan = executor.mut_aggregation();
            for (tp, result) in [
                (ExprType::Count, count()),
                (ExprType::Sum, decimal(40, 7)),
                (ExprType::Avg, decimal(22, 11)),
                (ExprType::First, declared.clone()),
            ] {
                plan.mut_agg_func()
                    .push(aggregate(tp, result, value.clone()));
            }
            if grouped {
                plan.mut_group_by().push(value.clone());
            }
            // AVG has a count and a sum.
            let output: Vec<_> = (0..5 + u32::from(grouped)).collect();
            let stages = [&stages[..], &[executor]].concat();
            for encode in [TypeDefault, TypeChunk] {
                if encode == TypeChunk && tp == ExecType::TypeAggregation && grouped {
                    // The groups come in any order, which `both` sorts for
                    // datums only.
                    continue;
                }
                input.both(stages.clone(), output.clone(), encode, None);
            }
        }
    }
}

/// A partial MIN or MAX is the same final result as native's.
///
/// TiForth rounds the extremum to its declaration and native sends its 12
/// digits. The final MIN and MAX of Go round to the declaration
/// (func_max_min.go, `AppendFinalResult2Chunk`). Rounding keeps the order, so
/// the largest rounded value is the rounded largest value, and each value is
/// rounded once, from all of its digits.
#[test]
fn a_partial_extremum_has_the_final_result_of_native() {
    use tidb_query_datatype::codec::mysql::RoundMode;

    let input = Input::of(vec![decimal(12, 3)], values);
    let declared = decimal(18, 7);
    let mut product = call(
        ScalarFuncSig::MultiplyDecimal,
        column(1, &input.fields),
        constant("0.333333333", decimal(5, 4)),
    );
    product.set_field_type(declared.clone());
    let mut executor = Executor::default();
    executor.set_tp(ExecType::TypeAggregation);
    for tp in [ExprType::Min, ExprType::Max] {
        executor.mut_aggregation().mut_agg_func().push(aggregate(
            tp,
            declared.clone(),
            product.clone(),
        ));
    }
    // What the final MIN and MAX of Go show for the partial result.
    let [native, tiforth] = [false, true].map(|tiforth| {
        let datums = EncodeType::TypeDefault;
        let pages = input.pages(&[executor.clone()], vec![0, 1], datums, None, tiforth);
        let mut row = Vec::new();
        for page in &pages {
            assert_eq!(page.error, None);
            for chunk in &page.chunks {
                row.extend(datum::decode(&mut &chunk[..]).unwrap());
            }
        }
        <[Datum; 2]>::try_from(row)
            .unwrap()
            .map(|datum| match datum {
                Datum::Dec(value) => value.round(7, RoundMode::HalfEven).unwrap().to_string(),
                other => panic!("{other:?}"),
            })
    });
    assert_eq!(native[1], "333333332.9996667");
    assert_eq!(tiforth, native);
}

/// Go declares the partial SUM of an AVG over an expression as it declares the
/// AVG (`TypeInfer4AvgSum`), with four fraction digits more than the argument
/// and no limit: 34 for an argument of 30. A DECIMAL type has 30 at most.
#[test]
fn a_partial_sum_declared_past_30_fraction_digits_is_as_native() {
    // TiDB stores a value with the scale of its column.
    let input = Input::of(vec![decimal(40, 30), decimal(38, 18)], |i, column| {
        let Datum::Dec(value) = values(i, column) else {
            return Datum::Null;
        };
        let scale = [30, 18][column];
        let (precision, fraction) = value.prec_and_frac();
        let mut bytes = Vec::new();
        let _ = bytes
            .write_decimal(&value, precision - fraction + scale, scale)
            .unwrap();
        Datum::Dec(bytes.as_slice().read_decimal().unwrap())
    });
    let product = |left, right| {
        let result = decimal(65, 30);
        binary(ScalarFuncSig::MultiplyDecimal, result, left, right)
    };
    let (v, a) = (column(1, &input.fields), column(2, &input.fields));
    let once = product(v, constant("1", decimal(1, 0)));
    let square = product(a.clone(), a);
    let declared = decimal(65, 34);
    for value in [once, square] {
        for (tp, grouped) in [
            (ExecType::TypeAggregation, false),
            (ExecType::TypeAggregation, true),
            (ExecType::TypeStreamAgg, true),
        ] {
            let mut executor = Executor::default();
            executor.set_tp(tp);
            let plan = executor.mut_aggregation();
            let count = field(FieldTypeTp::LongLong, 21, 0, FieldTypeFlag::empty());
            for (tp, result) in [
                (ExprType::Count, count),
                (ExprType::Sum, declared.clone()),
                (ExprType::Avg, declared.clone()),
            ] {
                plan.mut_agg_func()
                    .push(aggregate(tp, result, value.clone()));
            }
            if grouped {
                plan.mut_group_by().push(column(0, &input.fields));
            }
            // AVG has a count and a sum.
            let output: Vec<_> = (0..4 + u32::from(grouped)).collect();
            for encode in [EncodeType::TypeDefault, EncodeType::TypeChunk] {
                if encode == EncodeType::TypeChunk && tp == ExecType::TypeAggregation && grouped {
                    // `both` sorts the groups of datums only.
                    continue;
                }
                input.both(vec![executor.clone()], output.clone(), encode, None);
            }
        }
    }
}
