// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! TiForth reads a DECIMAL column of the scan as coefficients of its declared
//! scale. A stored value has the digits of its column; one with fewer fraction
//! digits gets zeros, and any other is an error, never another value.
use super::{decimal_stages::*, *};

/// A word, 128 bits and 256 bits.
fn columns() -> [FieldType; 3] {
    [decimal(10, 2), decimal(38, 10), decimal(65, 30)]
}

fn cell(text: Option<&str>) -> Datum {
    text.map_or(Datum::Null, |text| Datum::Dec(text.parse().unwrap()))
}

/// What a double, a product and the columns themselves return.
fn request() -> DagRequest {
    let columns = columns();
    let product = function(
        ScalarFuncSig::MultiplyDecimal,
        decimal(48, 12),
        vec![column(0, &columns), column(1, &columns)],
    );
    let mut exprs = doubled(&columns).take_projection().take_exprs().into_vec();
    exprs.push(product);
    let width = exprs.len() as u32;
    let mut request = dag(vec![scan(&columns), project(exprs)], (0..width).collect());
    request.set_flags(482);
    request
}

fn run_request(request: &DagRequest, input: &[Vec<Datum>], enabled: bool) -> PageResult {
    run_over(fixture_storage(request, input), request, enabled)
}

fn run_over(
    (store, range): (FixtureStorage, KeyRange),
    request: &DagRequest,
    enabled: bool,
) -> PageResult {
    let (result, routes) = submit_page(request, &store, &range, None, None, enabled);
    let engine = if enabled { "tiforth" } else { "native" };
    assert_eq!(routes[1]["engine"], engine, "{routes:?}");
    result
}

#[test]
fn stored_decimals_of_every_storage_are_those_of_native() {
    let nines = |digits: usize| "9".repeat(digits);
    let widest = [
        format!("{}.99", nines(8)),
        format!("-{}.{}", nines(28), nines(10)),
        format!("{}.{}", nines(34), nines(30)),
    ];
    let input: Vec<_> = [
        [
            Some("1.50"),
            Some("2.5000000000"),
            Some("-0.000000000000000000000000000001"),
        ],
        [None, Some("0.0000000001"), None],
        [
            Some("0.00"),
            None,
            Some("1234567890123456789012345678901234.500000000000000000000000000000"),
        ],
        [
            Some("-0.01"),
            Some("-1000000000.0000000000"),
            Some("0.000000000000000000000000000000"),
        ],
        widest.each_ref().map(|text| Some(text.as_str())),
    ]
    .map(|row| row.map(cell).to_vec())
    .to_vec();
    // Its double leaves the 65 digits of the declaration.
    let request = request();
    let [native, tiforth] = [false, true].map(|enabled| {
        let (response, _) = run_request(&request, &input[..4], enabled).unwrap();
        decode(&response, 7)
    });
    assert_eq!(tiforth, native);
    let mut plain = request.clone();
    let columns = columns();
    let mut exprs = vec![
        column(0, &columns),
        column(1, &columns),
        column(2, &columns),
    ];
    exprs.push(column(0, &columns));
    plain.mut_executors()[1] = project(exprs);
    plain.set_output_offsets(vec![0, 1, 2, 3]);
    let [native, tiforth] = [false, true].map(|enabled| {
        let (response, _) = run_request(&plain, &input, enabled).unwrap();
        decode(&response, 4)
    });
    assert_eq!(tiforth, native);
}

#[test]
fn a_shorter_stored_decimal_gets_the_zeros_of_its_column() {
    let input = [vec![
        cell(Some("7")),
        cell(Some("-3.25")),
        cell(Some("1.5")),
    ]];
    let (response, _) = run_request(&request(), &input, true).unwrap();
    let rows = decode(&response, 7);
    let cells = [
        "7.00",
        "14.00",
        "-3.2500000000",
        "-6.5000000000",
        "1.500000000000000000000000000000",
        "3.000000000000000000000000000000",
        "-22.750000000000",
    ];
    assert!(has(&rows, &cells), "{rows:?}");
}

/// A row that was written before its column was added has the column's default.
#[test]
fn a_column_added_later_reads_its_default() {
    let columns = columns();
    let before = dag(vec![scan(&columns[..1])], vec![0]);
    let rows = [vec![cell(Some("0.25"))], vec![cell(None)]];
    let mut request = request();
    let descriptor = request.mut_executors()[0].mut_tbl_scan();
    for (slot, default) in [(1, "2.5000000000"), (2, "1.5")] {
        let value = cell(Some(default));
        let value = datum::encode_value(&mut EvalContext::default(), &[value]).unwrap();
        descriptor.mut_columns()[slot].set_default_val(value);
    }
    let [native, tiforth] = [false, true].map(|enabled| {
        let (response, _) = run_over(fixture_storage(&before, &rows), &request, enabled).unwrap();
        decode(&response, 7)
    });
    let cells = [
        "0.25",
        "0.50",
        "2.5000000000",
        "5.0000000000",
        "1.500000000000000000000000000000",
        "3.000000000000000000000000000000",
        "0.625000000000",
    ];
    assert_eq!(tiforth.len(), 2);
    assert!(has(&tiforth[..1], &cells), "{tiforth:?}");
    // Native hands the shorter default on as it is.
    for (tiforth, native) in tiforth.iter().zip(&native) {
        assert_eq!(
            tiforth.as_array().unwrap()[..4],
            native.as_array().unwrap()[..4]
        );
    }
}

#[test]
fn a_stored_decimal_past_its_declaration_is_an_error() {
    let good = ["1.50", "2.5000000000", "0.000000000000000000000000000001"];
    let (long, wide) = ("1".repeat(29), "1".repeat(36));
    for (slot, text) in [
        (0, "1.505"),
        (0, "123456789.00"),
        (1, "0.00000000001"),
        (1, &long),
        (2, "0.0000000000000000000000000000001"),
        (2, &wide),
    ] {
        let mut row = good.map(|text| cell(Some(text)));
        row[slot] = cell(Some(text));
        let error = match run_request(&request(), &[row.to_vec()], true) {
            Err(error) => format!("{error:?}"),
            Ok((response, _)) => format!("{:?}", response.get_error()),
        };
        assert!(
            error.contains("does not fit its bound precision and scale"),
            "{text}: {error}"
        );
    }
}
