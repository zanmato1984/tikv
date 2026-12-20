// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use super::*;

#[test]
fn mixed_fsp_after_time_projection() {
    use tidb_query_datatype::codec::mysql::Time;
    let mut int = field(FieldTypeTp::LongLong, 20, 128);
    int.set_collate(63);
    let mut t0 = field(FieldTypeTp::DateTime, 19, 128);
    t0.set_charset("binary".into());
    t0.set_collate(63);
    t0.set_decimal(0);
    let mut t6 = t0.clone();
    t6.set_flen(26);
    t6.set_decimal(6);
    let mut text = field(FieldTypeTp::VarString, 40, 0);
    text.set_charset("utf8mb4".into());
    text.set_collate(46);
    text.set_decimal(-1);
    let fields = [int, t0, t6.clone()];
    let mut choose = Expr::default();
    choose.set_tp(ExprType::ScalarFunc);
    choose.set_sig(ScalarFuncSig::IfTime);
    choose.set_field_type(t6.clone());
    choose.set_children(
        (0..3)
            .map(|k| column(k, &fields))
            .collect::<Vec<_>>()
            .into(),
    );
    let mut stringify = Expr::default();
    stringify.set_tp(ExprType::ScalarFunc);
    stringify.set_sig(ScalarFuncSig::CastTimeAsString);
    stringify.set_field_type(text);
    stringify.set_children(vec![column(0, std::slice::from_ref(&t6))].into());
    let mut ctx = EvalContext::default();
    let base = Time::parse_datetime(&mut ctx, "2024-10-24 17:18:19", 0, true)
        .unwrap()
        .to_packed_u64(&mut ctx)
        .unwrap();
    let input = vec![
        vec![Datum::I64(1), Datum::U64(base), Datum::U64(base)],
        vec![Datum::I64(0), Datum::U64(base), Datum::U64(base)],
        vec![Datum::I64(0), Datum::U64(base), Datum::U64(base + 456789)],
    ];
    // Go 455ad14a PBToExpr selects each branch's actual precision. The
    // first two values are numerically equal but format differently.
    let expected = [
        "2024-10-24 17:18:19",
        "2024-10-24 17:18:19.000000",
        "2024-10-24 17:18:19.456789",
    ];
    for (name, parent, encoding) in [
        (
            "chunk",
            column(0, std::slice::from_ref(&t6)),
            EncodeType::TypeChunk,
        ),
        (
            "datum",
            column(0, std::slice::from_ref(&t6)),
            EncodeType::TypeDefault,
        ),
        ("cast", stringify, EncodeType::TypeDefault),
    ] {
        let mut req = dag(
            vec![
                scan(&fields),
                project(vec![choose.clone()]),
                project(vec![parent]),
            ],
            vec![0],
        );
        req.set_encode_type(encoding);
        req.set_flags(482);
        req.set_time_zone_name("UTC".into());
        for enabled in [false, true] {
            let capture = RouteCapture::new(format!("{name}:1"), name.into());
            let mut runner = fixture_runner(
                req.clone(),
                fixture_storage(&req, &input),
                TiforthOptions {
                    quota: enabled.then(|| Arc::new(MemoryQuota::new(64 << 20))),
                    capture: Some(capture.clone()),
                    ..Default::default()
                },
            );
            let (resp, _) = block_on(runner.handle_request()).unwrap();
            assert!(!resp.has_error(), "{resp:?}");
            assert_eq!(resp.get_encode_type(), encoding);
            assert_eq!(resp.get_chunks().len(), 1);
            let wire = resp.get_chunks()[0].get_rows_data();
            let routes = capture.take();
            assert_eq!(routes.len(), 3);
            assert_eq!(resp.get_warning_count(), 0);
            match name {
                "chunk" => {
                    // 8-byte header, no NULL bitmap. DateTime stores its
                    // three precision bits above the timestamp bit.
                    assert_eq!(wire.len(), 32);
                    let tags = wire[8..]
                        .chunks_exact(8)
                        .map(|v| v[0] & 15)
                        .collect::<Vec<_>>();
                    assert_eq!(tags, [0, 12, 12]);
                }
                "datum" => {
                    // Datum carries the microseconds with no precision tag.
                    assert_eq!(
                        decode(&resp, 1),
                        vec![json!([base]), json!([base]), json!([base + 456789])]
                    );
                }
                "cast" => {
                    assert_eq!(
                        routes[2]["engine"],
                        if enabled { "tiforth" } else { "native" }
                    );
                    let mut bytes = wire;
                    let actual = datum::decode(&mut bytes).unwrap();
                    assert_eq!(
                        actual,
                        expected.map(|s| Datum::Bytes(s.as_bytes().to_vec()))
                    );
                }
                _ => unreachable!(),
            }
        }
    }
}
