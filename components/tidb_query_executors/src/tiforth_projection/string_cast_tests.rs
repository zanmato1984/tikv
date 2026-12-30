// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! CAST to a string with a declared length, with TiForth on and off. TiForth
//! returns the values and warnings of Go 455ad14a, as recorded in its
//! tests/function-oracle/families/cast-as-string. The native cast differs in
//! three points, which have rows of their own.

use std::sync::Arc;

use futures::executor::block_on;
use tidb_query_datatype::{
    FieldTypeFlag, FieldTypeTp,
    codec::{
        batch::LazyBatchColumn,
        data_type::{ChunkRef, Real, VectorValue},
        mysql::Time,
    },
    expr::{EvalConfig, EvalContext, Flag},
};
use tipb::{FieldType, Projection, ScalarFuncSig};

use super::decimal_projection_tests::{
    call, field, input, run_decimal_projection as run_projection, slot,
};
use crate::{
    interface::{BatchExecuteResult, BatchExecutor},
    projection_executor::BatchProjectionExecutor,
};

/// The value of a row, and the code and message of the warning it reports.
type Row<'a> = (Option<&'a [u8]>, Option<(i32, &'a str)>);

struct Case<'a> {
    id: &'a str,
    signature: ScalarFuncSig,
    operand: FieldType,
    values: VectorValue,
    target: FieldType,
    expected: &'a [Row<'a>],
    /// What native TiKV returns, if it is not that.
    native: Option<&'a [Row<'a>]>,
}

fn text(kind: FieldTypeTp, width: i32) -> FieldType {
    let mut text = field(kind, width, -1);
    text.set_charset("utf8mb4".into());
    text.set_collate(-46);
    text
}

fn binary(width: i32) -> FieldType {
    let mut binary = field(FieldTypeTp::String, width, -1);
    binary.set_charset("binary".into());
    binary.set_collate(-63);
    binary.set_flag(FieldTypeFlag::BINARY.bits());
    binary
}

fn words(values: &[&str]) -> VectorValue {
    let values = values.iter().map(|value| Some(value.as_bytes().to_vec()));
    VectorValue::Bytes(values.chain([None]).collect::<Vec<_>>().into())
}

fn integers(values: &[i64]) -> VectorValue {
    let values = values.iter().copied().map(Some);
    VectorValue::Int(values.chain([None]).collect::<Vec<_>>().into())
}

fn check(arm: &str, id: &str, batch: &BatchExecuteResult, expected: &[Row<'_>], prefix: &str) {
    assert!(
        batch.is_drained.is_ok(),
        "{id}/{arm}: {:?}",
        batch.is_drained
    );
    let LazyBatchColumn::Decoded(VectorValue::Bytes(values)) = &batch.physical_columns[0] else {
        panic!("{id}/{arm}: expected decoded bytes");
    };
    let actual: Vec<_> = batch
        .logical_rows
        .iter()
        .map(|&row| values.get_option_ref(row))
        .collect();
    let bytes: Vec<_> = expected.iter().map(|row| row.0).collect();
    assert_eq!(actual, bytes, "{id}/{arm}");
    let warnings: Vec<_> = batch
        .warnings
        .warnings
        .iter()
        .map(|warning| (warning.get_code(), warning.get_msg().to_owned()))
        .collect();
    let reported: Vec<_> = expected
        .iter()
        .filter_map(|row| row.1)
        .map(|(code, message)| (code, format!("{prefix}{message}")))
        .collect();
    assert_eq!(warnings, reported, "{id}/{arm}");
}

fn run(case: Case<'_>) {
    let Case {
        id,
        signature,
        operand,
        values,
        target,
        expected,
        native,
    } = case;
    let config = Arc::new(EvalConfig::from_flag(Flag::TRUNCATE_AS_WARNING));
    let fields = [operand];
    let source = || {
        input(
            fields.to_vec(),
            vec![values.clone()],
            expected.len(),
            &config,
        )
    };
    let cast = call(signature, &target, vec![slot(0, &fields[0])]);
    let mut descriptor = Projection::default();
    descriptor.set_exprs(vec![cast.clone()].into());
    let on = run_projection(&descriptor, &fields, &config, source(), id, expected.len());
    let mut off = BatchProjectionExecutor::new(config.clone(), source(), vec![cast]).unwrap();
    let off = block_on(off.next_batch(expected.len()));
    check("on", id, &on, expected, "");
    // TiKV's own warnings start with "evaluation failed: ".
    check(
        "off",
        id,
        &off,
        native.unwrap_or(expected),
        "evaluation failed: ",
    );
}

/// Cast one column of strings to `target`.
fn cast(id: &str, target: FieldType, expected: &[Row<'_>], native: Option<&[Row<'_>]>) {
    run(Case {
        id,
        signature: ScalarFuncSig::CastStringAsString,
        operand: text(FieldTypeTp::VarChar, 64),
        values: words(&["一二三四五六七八九十", "ab", "é二", "ab    "]),
        target,
        expected,
        native,
    });
}

#[test]
fn casts_of_strings_follow_go() {
    let characters: [Row<'_>; 5] = [
        (
            Some("一二三".as_bytes()),
            Some((1406, "Data Too Long, field len 3, data len 10")),
        ),
        (Some(b"ab"), None),
        (Some("é二".as_bytes()), None),
        (
            Some(b"ab "),
            Some((1406, "Data Too Long, field len 3, data len 6")),
        ),
        (None, None),
    ];
    // `CAST(c AS CHAR(3))` declares VAR_STRING.
    cast(
        "string-char3",
        text(FieldTypeTp::VarString, 3),
        &characters,
        None,
    );
    cast(
        "string-binary4",
        binary(4),
        &[
            (
                Some(b"\xe4\xb8\x80\xe4"),
                Some((1406, "Data Too Long, field len 4, data len 30")),
            ),
            (Some(b"ab\0\0"), None),
            (
                Some(&"é二".as_bytes()[..4]),
                Some((1406, "Data Too Long, field len 4, data len 5")),
            ),
            (
                Some(b"ab  "),
                Some((1406, "Data Too Long, field len 4, data len 6")),
            ),
            (None, None),
        ],
        None,
    );
    // Native TiKV does not look at what was cut.
    let mut blanks = characters;
    blanks[3].1 = Some((1265, "Data truncated, field len 3, data len 6"));
    cast(
        "string-varchar3",
        text(FieldTypeTp::VarChar, 3),
        &blanks,
        Some(&characters),
    );
    blanks[3].1 = None;
    cast(
        "string-fixed3",
        text(FieldTypeTp::String, 3),
        &blanks,
        Some(&characters),
    );
    // Go counts the bytes of a TEXT target, native TiKV its characters.
    cast(
        "string-text4",
        text(FieldTypeTp::Blob, 4),
        &[
            (
                Some("一".as_bytes()),
                Some((1406, "Data Too Long, field len 4, data len 30")),
            ),
            (Some(b"ab"), None),
            (
                Some("é".as_bytes()),
                Some((1406, "Data Too Long, field len 4, data len 5")),
            ),
            (
                Some(b"ab  "),
                Some((1406, "Data Too Long, field len 4, data len 6")),
            ),
            (None, None),
        ],
        Some(&[
            (
                Some("一二三四".as_bytes()),
                Some((1406, "Data Too Long, field len 4, data len 10")),
            ),
            (Some(b"ab"), None),
            (Some("é二".as_bytes()), None),
            (
                Some(b"ab  "),
                Some((1406, "Data Too Long, field len 4, data len 6")),
            ),
            (None, None),
        ]),
    );
}

#[test]
fn casts_of_numbers_follow_go() {
    let signed = field(FieldTypeTp::LongLong, 20, 0);
    let mut unsigned = signed.clone();
    unsigned.set_flag(FieldTypeFlag::UNSIGNED.bits());
    let mut year = field(FieldTypeTp::Year, 4, 0);
    year.set_flag(FieldTypeFlag::UNSIGNED.bits());
    let reals = |values: [f64; 3]| {
        let values = values.into_iter().map(|value| Real::new(value).ok());
        VectorValue::Real(values.chain([None]).collect::<Vec<_>>().into())
    };
    run(Case {
        id: "int-binary9",
        signature: ScalarFuncSig::CastIntAsString,
        operand: signed,
        values: integers(&[-5, i64::MIN]),
        target: binary(9),
        expected: &[
            (Some(b"-5\0\0\0\0\0\0\0"), None),
            (
                Some(b"-92233720"),
                Some((1406, "Data Too Long, field len 9, data len 20")),
            ),
            (None, None),
        ],
        native: None,
    });
    run(Case {
        id: "uint-char3",
        signature: ScalarFuncSig::CastIntAsString,
        operand: unsigned,
        values: integers(&[-1, 7]),
        target: text(FieldTypeTp::VarString, 3),
        expected: &[
            (
                Some(b"184"),
                Some((1406, "Data Too Long, field len 3, data len 20")),
            ),
            (Some(b"7"), None),
            (None, None),
        ],
        native: None,
    });
    run(Case {
        id: "year-char4",
        signature: ScalarFuncSig::CastIntAsString,
        operand: year,
        values: integers(&[2020, 0]),
        target: text(FieldTypeTp::VarString, 4),
        expected: &[(Some(b"2020"), None), (Some(b"0000"), None), (None, None)],
        native: None,
    });
    run(Case {
        id: "double-char20",
        signature: ScalarFuncSig::CastRealAsString,
        operand: field(FieldTypeTp::Double, 22, -1),
        values: reals([0.1, -1e20, 123456789.125]),
        target: text(FieldTypeTp::VarString, 20),
        expected: &[
            (Some(b"0.1"), None),
            (
                Some(b"-1000000000000000000"),
                Some((1406, "Data Too Long, field len 20, data len 22")),
            ),
            (Some(b"123456789.125"), None),
            (None, None),
        ],
        native: None,
    });
    run(Case {
        id: "float-char3",
        signature: ScalarFuncSig::CastRealAsString,
        operand: field(FieldTypeTp::Float, 12, -1),
        values: reals([0.1_f32.into(), 16777216.0, -3.5e10]),
        target: text(FieldTypeTp::VarString, 3),
        expected: &[
            (Some(b"0.1"), None),
            (
                Some(b"167"),
                Some((1406, "Data Too Long, field len 3, data len 8")),
            ),
            (
                Some(b"-35"),
                Some((1406, "Data Too Long, field len 3, data len 12")),
            ),
            (None, None),
        ],
        native: None,
    });
}

#[test]
fn casts_of_dates_follow_go() {
    let mut ctx = EvalContext::default();
    let date = Time::parse_date(&mut ctx, "2020-01-02").unwrap();
    let zero = Time::parse_date(&mut ctx, "0000-00-00").unwrap();
    let time = Time::parse_datetime(&mut ctx, "2020-01-02 03:04:05.678", 3, true).unwrap();
    let times = |values: &[Time]| {
        let values = values.iter().copied().map(Some);
        VectorValue::DateTime(values.chain([None]).collect::<Vec<_>>().into())
    };
    let cast = |id, operand, values: &[Time], target, expected: &[Row<'_>]| {
        run(Case {
            id,
            signature: ScalarFuncSig::CastTimeAsString,
            operand,
            values: times(values),
            target,
            expected,
            native: None,
        });
    };
    let dates = [date, zero];
    cast(
        "date-binary12",
        field(FieldTypeTp::Date, 10, 0),
        &dates,
        binary(12),
        &[
            (Some(b"2020-01-02\0\0"), None),
            (Some(b"0000-00-00\0\0"), None),
            (None, None),
        ],
    );
    cast(
        "date-char4",
        field(FieldTypeTp::Date, 10, 0),
        &dates,
        text(FieldTypeTp::VarString, 4),
        &[
            (
                Some(b"2020"),
                Some((1406, "Data Too Long, field len 4, data len 10")),
            ),
            (
                Some(b"0000"),
                Some((1406, "Data Too Long, field len 4, data len 10")),
            ),
            (None, None),
        ],
    );
    cast(
        "datetime3-char26",
        field(FieldTypeTp::DateTime, 23, 3),
        &[time],
        text(FieldTypeTp::VarString, 26),
        &[(Some(b"2020-01-02 03:04:05.678"), None), (None, None)],
    );
}
