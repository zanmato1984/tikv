// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use arrow_array::{Decimal128Array, Decimal256Array};
use tidb_query_datatype::codec::data_type::Json;
use tikv_util::memory::MemoryQuota;

use super::*;
use crate::tiforth_memory::host_memory;

#[test]
fn decimal_import_preserves_declarations_values_and_last_owner() {
    let cases = [
        (38, 9, "99999999999999999999999999999.999999999"),
        (39, 9, "999999999999999999999999999999.999999999"),
        (
            65,
            30,
            "99999999999999999999999999999999999.999999999999999999999999999999",
        ),
    ];
    for (precision, scale, maximum) in cases {
        let minimum = format!("-{maximum}");
        let native = ChunkedVecSized::from_vec(vec![
            Some(maximum.parse().unwrap()),
            Some(minimum.parse().unwrap()),
            Some(Decimal::zero()),
            None,
        ]);
        let ty = if precision <= 38 {
            DataType::Decimal128(precision, scale)
        } else {
            DataType::Decimal256(precision, scale)
        };
        let field = Field::new("amount", ty, true);
        let quota = Arc::new(MemoryQuota::new(4096));
        let memory = host_memory(quota.clone());
        let imported = read_decimal(&native, &[3, 1, 2, 0, 1], &field, &memory).unwrap();
        let verify = |label: &dyn Fn(usize) -> String| {
            assert_eq!(label(1), minimum);
            assert_eq!(label(3), maximum);
            assert_eq!(label(1), label(4));
            assert_eq!(label(2), format!("0.{}", "0".repeat(scale as usize)));
        };
        assert_eq!(imported.data_type(), field.data_type());
        assert!(imported.is_null(0));
        assert_eq!(imported.null_count(), 1);
        let native_round_trip = match precision {
            38 => {
                let values = imported.as_any().downcast_ref::<Decimal128Array>().unwrap();
                verify(&|row| values.value_as_string(row));
                write_decimal(values).unwrap()
            }
            _ => {
                let values = imported.as_any().downcast_ref::<Decimal256Array>().unwrap();
                verify(&|row| values.value_as_string(row));
                write_decimal(values).unwrap()
            }
        };
        let LazyBatchColumn::Decoded(VectorValue::Decimal(round_trip)) = native_round_trip else {
            panic!("expected native DECIMAL vector");
        };
        assert_eq!(
            round_trip.to_vec(),
            vec![
                None,
                Some(minimum.parse().unwrap()),
                Some(Decimal::zero()),
                Some(maximum.parse().unwrap()),
                Some(minimum.parse().unwrap()),
            ]
        );
        let slice = imported.slice(1, 2);
        let charge = quota.in_use();
        assert!(charge > 0);
        drop(imported);
        drop(memory);
        assert_eq!(quota.in_use(), charge);
        drop(slice);
        assert_eq!(quota.in_use(), 0);
    }
    let small = Field::new("amount", DataType::Decimal128(3, 2), true);
    let quota = Arc::new(MemoryQuota::new(4096));
    let memory = host_memory(quota.clone());
    for text in ["10.00", "1.234"] {
        let invalid = ChunkedVecSized::from_vec(vec![Some(text.parse().unwrap())]);
        assert!(read_decimal(&invalid, &[0], &small, &memory).is_err());
        assert_eq!(quota.in_use(), 0);
    }
    assert_eq!(
        coefficient(&"1.2300".parse().unwrap(), 3, 2).unwrap(),
        i256::from(123)
    );
    let amount = ChunkedVecSized::from_vec(vec![Some(Decimal::from(1))]);
    let charge = ScalarLayout::<i128>::try_new(1, 0)
        .unwrap()
        .retained_layout()
        .charge();
    let quota = Arc::new(MemoryQuota::new(charge));
    assert!(read_decimal(&amount, &[0], &small, &host_memory(quota.clone())).is_err());
    assert_eq!(
        quota.in_use(),
        0,
        "validity refusal must refund the first grant"
    );
}

#[test]
fn binary_json_preserves_type_payload_offsets_and_shared_allocation() {
    let native = ChunkedVecJson::from_vec(vec![
        Some(Json::from_i64(0).unwrap()),
        None,
        Some(Json::none().unwrap()),
        Some(Json::from_array(vec![Json::from_u64(u64::MAX).unwrap()]).unwrap()),
    ]);
    let quota = Arc::new(MemoryQuota::new(4096));
    let host = host_memory(quota.clone());
    let rows = [2, 1, 3, 0, 2];
    let imported = read_binary(&rows, true, &host, |row| native.get(row).map(Into::into)).unwrap();
    let array = imported.as_any().downcast_ref::<BinaryArray>().unwrap();
    let nested_len = native.get(3).unwrap().value().len() as i32 + 1;
    assert_eq!(
        array.value_offsets(),
        &[0, 2, 2, 2 + nested_len, 11 + nested_len, 13 + nested_len]
    );
    assert_eq!(array.iter().flatten().count(), 4);
    assert_eq!(array.value(0), &[JsonType::Literal as u8, 0]);
    assert!(array.is_null(1));
    let LazyBatchColumn::Decoded(VectorValue::Json(output)) = write_json(array).unwrap() else {
        panic!("expected native JSON vector");
    };
    for (index, &row) in rows.iter().enumerate() {
        let raw = |v: JsonRef<'_>| (v.get_type() as u8, v.value().to_vec());
        assert_eq!(output.get(index).map(raw), native.get(row).map(raw));
    }
    let charge = quota.in_use();
    assert!(charge > 0);
    let offsets = array.offsets().clone();
    let values = array.values().clone();
    let validity = array.nulls().unwrap().clone();
    drop(imported);
    drop(host);
    drop(offsets);
    drop(values);
    assert_eq!(quota.in_use(), charge);
    drop(validity);
    assert_eq!(quota.in_use(), 0);

    let quota = Arc::new(MemoryQuota::new(charge - 1));
    let host = host_memory(quota.clone());
    assert!(read_binary(&rows, true, &host, |row| native.get(row).map(Into::into)).is_err());
    assert_eq!(quota.in_use(), 0);
    assert!(read_binary(&rows, false, &host, |row| native.get(row).map(Into::into)).is_err());
    assert_eq!(quota.in_use(), 0);
}

#[cfg(feature = "testexport")]
#[path = "decimal_projection_tests.rs"]
mod decimal_projection_tests;

#[cfg(feature = "testexport")]
#[path = "special_form_tests.rs"]
mod special_form_tests;

#[test]
fn working_decimal_grant_tracks_the_last_slice_owner_and_denial() {
    let image = [0, 0, 0, 0, 0, 100_000, 0, 0, 0];
    let value = Decimal::from_tiforth_words(true, 9, 31, 30, image).unwrap();
    let values = ChunkedVecSized::from_vec(vec![Some(value), None, Some(value)]);
    let rows = [0, 1, 2];
    let quota = Arc::new(MemoryQuota::new(4096));
    let memory = host_memory(quota.clone());
    let array = read_decimal_intermediate(&values, &rows, true, &memory).unwrap();
    let charge = quota.in_use();
    assert!(charge >= 3 * DecimalIntermediate::WIDTH + 1);
    let slice = array.slice(1, 2);
    let native = write_decimal_intermediate(slice.as_any().downcast_ref().unwrap()).unwrap();
    let LazyBatchColumn::Decoded(VectorValue::Decimal(native)) = native else {
        panic!("expected native working decimals");
    };
    let rows = native.to_vec();
    assert!(rows[0].is_none());
    assert_eq!(rows[1].unwrap().tiforth_words(), (true, 9, 31, 30, image));
    drop(array);
    drop(memory);
    assert_eq!(quota.in_use(), charge);
    drop(slice);
    assert_eq!(quota.in_use(), 0);

    let quota = Arc::new(MemoryQuota::new(charge - 1));
    assert!(
        read_decimal_intermediate(&values, &[0, 1, 2], true, &host_memory(quota.clone())).is_err()
    );
    assert_eq!(quota.in_use(), 0);
}
