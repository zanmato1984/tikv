// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

#[path = "locate_resources.rs"]
mod resources;
#[path = "locate_scenarios.rs"]
mod scenarios;

#[path = "integer_fixture.rs"]
mod integer_fixture;
use integer_fixture::*;
#[path = "bounded_read.rs"]
mod bounded_read;
#[path = "legacy_relational.rs"]
mod legacy;
use codec::prelude::NumberDecoder;
use tidb_query_datatype::FieldTypeTp;
use tipb::{
    Expr,
    ScalarFuncSig::{GtInt, LtInt},
};

use super::*;
use crate::tiforth_projection_test::Trace;

pub(super) fn trace_detail(trace: &Trace) -> Value {
    // Bound function addresses are process-local. Preserve distinctness and page
    // coverage without publishing addresses in the report.
    let calls: Vec<_> = trace
        .locate_calls
        .iter()
        .map(|(name, _, slots, rows)| json!({"signature": name, "slots": slots, "rows": rows}))
        .collect();
    json!({"locate_binds": trace.locate_binds, "calls": calls,
           "distinct_bindings": trace.locate_calls.iter().map(|c|c.1).collect::<std::collections::HashSet<_>>().len()})
}

fn scan_fields(request: &DagRequest) -> Vec<FieldType> {
    request.get_executors()[0]
        .get_tbl_scan()
        .get_columns()
        .iter()
        .map(crate::util::scan_executor::field_type_from_column_info)
        .collect()
}

fn expression_field(field: &FieldType) -> Value {
    let mut value = describe(field);
    value["charset"] = json!(field.get_charset());
    value
}

fn bound_call(call: &Expr) -> Value {
    assert_eq!(call.get_tp(), ExprType::ScalarFunc);
    let arguments: Vec<_> = call
        .get_children()
        .iter()
        .map(|argument| {
            assert!(argument.get_children().is_empty());
            let mut argument_value = match argument.get_tp() {
                ExprType::ColumnRef => {
                    json!({"slot": crate::tiforth_bigint::column_offset(argument).unwrap()})
                }
                ExprType::String | ExprType::Bytes => {
                    json!({"literal_hex": json_datum(&Datum::Bytes(argument.get_val().to_vec()))})
                }
                ExprType::Int64 => {
                    let mut value = argument.get_val();
                    let integer = value.read_i64().unwrap();
                    assert!(value.is_empty());
                    json!({"integer": integer})
                }
                kind => panic!("unexpected LOCATE operand {kind:?}"),
            };
            argument_value["kind"] = json!(format!("{:?}", argument.get_tp()));
            argument_value["field"] = expression_field(argument.get_field_type());
            argument_value
        })
        .collect();
    json!({"signature": format!("{:?}", call.get_sig()), "arguments": arguments,
           "field": expression_field(call.get_field_type())})
}

fn storage_projection(name: &str, wire: &[u8], rows: &Value, selected: bool) -> Value {
    let outer: kvproto::coprocessor::Request = protobuf::parse_from_bytes(wire).unwrap();
    assert_eq!(outer.get_tp(), 103);
    let request: DagRequest = protobuf::parse_from_bytes(outer.get_data()).unwrap();
    let [scan, project] = request.get_executors() else {
        panic!("expected scan and projection")
    };
    assert_eq!(scan.get_tp(), ExecType::TypeTableScan);
    assert_eq!(project.get_tp(), ExecType::TypeProjection);
    let calls = project.get_projection().get_exprs();
    for call in calls {
        let field = call.get_field_type();
        assert_eq!(
            field.get_tp(),
            tidb_query_datatype::FieldTypeTp::LongLong as i32
        );
        assert_eq!(field.get_flen(), 20);
        assert_eq!(field.get_flag(), FieldTypeFlag::BINARY.bits());
        assert_eq!(field.get_decimal(), 0);
        assert_eq!(field.get_charset(), "binary");
    }
    assert_eq!(
        request.get_output_offsets(),
        (0..calls.len() as u32).collect::<Vec<_>>()
    );
    let bound: Vec<_> = calls.iter().map(bound_call).collect();
    let fields = scan_fields(&request);
    let scan_schema: Vec<_> = fields.iter().map(describe).collect();
    let encoder: Vec<_> = calls
        .iter()
        .map(|call| describe(call.get_field_type()))
        .collect();
    let input = input_rows(rows, &fields);
    let mut pair = Case {
        id: format!("locate/{name}"),
        dag: request,
        input,
        selected,
        detail: trace_detail,
    }
    .pair();
    assert_eq!(pair["off"]["fields"], json!(encoder));
    assert_eq!(pair["on"]["fields"], json!(encoder));
    pair["scan_fields"] = json!(scan_schema);
    pair["bound_projection"] = json!(bound);
    pair["request_wire_hex"] = json_datum(&Datum::Bytes(wire.to_vec()));
    pair
}

fn archived_binary_controls() -> Vec<Value> {
    let archive: Value = serde_json::from_slice(
        &fs::read(std::env::var_os("TIFORTH_LOCATE_CONTROLS").unwrap()).unwrap(),
    )
    .unwrap();
    [
        ("empty", true, 0),
        ("charset", true, 3),
        ("nonliteral", true, 3),
        ("multipage", true, 75),
        ("constant_pages", true, 69),
        ("constant_1", true, 2),
        ("constant_32", true, 64),
        ("constant_320", true, 640),
    ]
    .into_iter()
    .map(|(name, selected, count)| {
        let original = &archive[name]["observations"]["off"];
        assert_eq!(
            original["bare_scan"]["rows"].as_array().unwrap().len(),
            count
        );
        let wire = original["projection"]["request_wire_hex"].as_str().unwrap();
        assert_eq!(wire.len() % 2, 0);
        let bytes: Vec<_> = (0..wire.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&wire[i..i + 2], 16).unwrap())
            .collect();
        let mut pair = storage_projection(
            &format!("binary_{name}"),
            &bytes,
            &original["bare_scan"]["rows"],
            selected,
        );
        if name == "multipage" {
            assert!(pair["on"]["witness"]["pages"].as_array().unwrap().len() > 1);
        }
        let prefix = original["projection"]["first_page_after_close"]
            .as_array()
            .unwrap()
            .len();
        resources::archived(&bytes, original, prefix, selected, &mut pair);
        if name.starts_with("constant_") {
            pair["scope"] = json!("original scan and projection values in TiKV FixtureStorage");
        }
        pair
    })
    .collect()
}

fn project_subset(wire: &[u8], expressions: &[usize]) -> Vec<u8> {
    use protobuf::Message;
    let mut outer: kvproto::coprocessor::Request = protobuf::parse_from_bytes(wire).unwrap();
    let mut request: DagRequest = protobuf::parse_from_bytes(outer.get_data()).unwrap();
    let projection = request.mut_executors()[1].mut_projection();
    let retained: Vec<_> = expressions
        .iter()
        .map(|&n| projection.get_exprs()[n].clone())
        .collect();
    projection.set_exprs(retained.into());
    request.set_output_offsets((0..expressions.len() as u32).collect());
    outer.set_data(request.write_to_bytes().unwrap());
    outer.write_to_bytes().unwrap()
}

fn character_projections() -> Vec<Value> {
    // The storage schema retains every original column, including src.p,
    // which the literal-start projection does not read.
    [
        (
            "character_overloads_literal",
            json!([["61", "41", "31"]]),
            &[-46, -46, -46][..],
            [0, 1],
        ),
        (
            "not_null_arguments_nullable_result",
            json!([["e4b880", "e4b880", "d2bb", "e4b880", 1]]),
            &[-63, -63, -46, -28][..],
            [0, 2],
        ),
    ]
    .into_iter()
    .flat_map(|(name, rows, collations, two_argument_outputs)| {
        let wire = fs::read(fixture_path(&format!("host-tests/tikv/locate/{name}.pb"))).unwrap();
        let pair = storage_projection(name, &wire, &rows, true);
        // TiDB embeds the *comparison* collation in a pushed scalar function's
        // FieldType. Its SQL result is a binary-charset nullable signed BIGINT.
        let fields = pair["off"]["fields"].as_array().unwrap();
        assert_eq!(fields.len(), collations.len());
        for (field, collation) in fields.iter().zip(collations) {
            assert_eq!(field["collation"], *collation);
        }
        // Remove the three-argument nodes before planning, just as in the
        // stock TiFlash companion, so an unsupported arity cannot affect it.
        let mut subset = storage_projection(
            &format!("{name}_two_arg"),
            &project_subset(&wire, &two_argument_outputs),
            &rows,
            true,
        );
        subset["source_projection_indices"] = json!(two_argument_outputs);
        [pair, subset]
    })
    .collect()
}

fn binary_case(label: &str, input: &Value, dual: bool) -> Case {
    let mut request = from_wire(if dual {
        "locate/tikv-overloads/projection.pb"
    } else {
        "locate/tikv/projection.pb"
    });
    let fields = scan_fields(&request);
    assert_eq!(fields.len(), 3);
    let reverse = input["reverse_arguments"] == true;
    if !dual {
        let expr = &mut request.mut_executors()[1].mut_projection().mut_exprs()[0];
        assert_eq!(expr.get_sig(), ScalarFuncSig::Locate2Args);
        assert_eq!(expr.get_children()[0].get_tp(), ExprType::Bytes);
        let replacement = input_rows(&json!([[input["needle_hex"]]]), &fields[..1]);
        let Datum::Bytes(needle) = &replacement[0][0] else {
            unreachable!()
        };
        expr.mut_children()[0].set_val(needle.clone());
        if reverse {
            expr.mut_children().as_mut_slice().swap(0, 1);
        }
    }
    Case {
        id: format!("locate/{label}"),
        dag: request,
        input: input_rows(&input["rows"], &fields),
        selected: true,
        detail: trace_detail,
    }
}

pub(super) fn run() -> Vec<Value> {
    let canonical = fixture("locate/tikv/binary-literal.json");
    let boundaries: Value = serde_json::from_slice(
        &fs::read(std::env::var_os("TIFORTH_LOCATE_BOUNDARIES").unwrap()).unwrap(),
    )
    .unwrap();
    assert_eq!(boundaries["rows"].as_array().unwrap().len(), 28);
    let mut cases = Vec::new();
    for (label, input, dual) in [
        ("binary_literal", canonical.clone(), false),
        (
            "binary_null_zero",
            fixture("locate/tikv-bp/binary_null_zero.json"),
            false,
        ),
        (
            "binary_native_reversed",
            fixture("locate/tikv-bp/binary_native_reversed.json"),
            false,
        ),
        ("binary_overloads", canonical, true),
        ("binary_boundaries", boundaries, true),
    ] {
        let case = binary_case(label, &input, dual);
        let mut result = case.pair();
        if matches!(
            label,
            "binary_literal" | "binary_null_zero" | "binary_native_reversed"
        ) {
            resources::retained(&case, 3, label == "binary_literal", &mut result);
        }
        if label == "binary_boundaries" {
            resources::split(&case, &mut result);
        }
        if dual {
            let trace = &result["on"]["witness"]["adapter"];
            assert_eq!(trace["locate_binds"], 2);
            assert_eq!(trace["distinct_bindings"], 2);
            for pair in trace["calls"].as_array().unwrap().chunks(2) {
                assert_eq!(pair.len(), 2);
                assert_eq!(pair[0]["signature"], "Locate2Args");
                assert_eq!(pair[1]["signature"], "Locate3Args");
                assert_eq!(pair[0]["slots"], json!([0, 1]));
                assert_eq!(pair[1]["slots"], json!([0, 1, 2]));
                assert_eq!(pair[0]["rows"], pair[1]["rows"]);
            }
        }
        cases.push(result);
    }
    cases.extend(archived_binary_controls());
    cases.extend(character_projections());
    cases.extend(scenarios::run());
    cases
}

#[test]
fn concurrent_locate_requests_keep_their_literals() {
    let literals: &[&[u8]] = &[&[0xff], &[0], &[], b"b", &[0xb8, 0xad]];
    let template = from_wire("locate/tikv/projection.pb");
    let input = fixture("locate/tikv/binary-literal.json");
    let snapshot = fixture_storage(
        &template,
        &input_rows(&input["rows"], &scan_fields(&template)),
    );
    let requests: Vec<_> = literals
        .iter()
        .enumerate()
        .map(|(i, &needle)| {
            let go = &go_case(&format!("locate/concurrent_{i}"))["permissive"];
            assert_eq!(json_datum(&Datum::Bytes(needle.to_vec())), go["needle_hex"]);
            assert_eq!(input["rows"], go["scan_rows"]);
            let mut request = template.clone();
            let root = request.mut_executors().last_mut().unwrap();
            root.set_executor_id(format!("host-unit-concurrent-locate-{i}"));
            let expr = &mut root.mut_projection().mut_exprs()[0];
            assert_eq!(expr.get_sig(), ScalarFuncSig::Locate2Args);
            let literal = &mut expr.mut_children()[0];
            assert_eq!(literal.get_tp(), ExprType::Bytes);
            literal.set_val(needle.to_vec());
            literal
                .mut_field_type()
                .set_flen(i32::try_from(needle.len()).unwrap());
            (request, go)
        })
        .collect();

    const REPEATS: usize = 8;
    let mut observations = json!({});
    for enabled in [false, true] {
        let quota = Arc::new(MemoryQuota::new(64 << 20));
        let watches: Vec<_> = requests
            .iter()
            .map(|(dag, _)| observe(dag.get_executors().last().unwrap().get_executor_id()))
            .collect();
        let mut rounds = Vec::with_capacity(REPEATS);
        for _ in 0..REPEATS {
            // All five expressions are bound to live requests before any output is
            // consumed.
            let runners: Vec<_> = requests
                .iter()
                .map(|(dag, expected)| {
                    let options = TiforthOptions {
                        quota: enabled.then(|| quota.clone().into()),
                        ..Default::default()
                    };
                    (
                        fixture_runner(dag.clone(), snapshot.clone(), options),
                        expected,
                    )
                })
                .collect();
            let start = std::sync::Barrier::new(runners.len());
            let results = std::thread::scope(|scope| {
                let mut threads = Vec::with_capacity(runners.len());
                for (mut runner, go) in runners {
                    let start = &start;
                    threads.push(scope.spawn(move || {
                        start.wait();
                        let (response, range) = block_on(runner.handle_request()).unwrap();
                        assert!(range.is_none());
                        let rows = decode(&response, 1);
                        if enabled {
                            assert!(!response.has_error());
                            assert_eq!(json!(response.get_warning_count()), go["warning_count"]);
                            assert_eq!(json!(rows), go["rows"]);
                        }
                        json!({"needle_hex":go["needle_hex"], "rows":rows,
                               "warning_count":response.get_warning_count(),
                               "error":response.has_error().then(|| response.get_error().get_msg())})
                    }));
                }
                threads
                    .into_iter()
                    .map(|thread| thread.join().unwrap())
                    .collect::<Vec<_>>()
            });
            rounds.push(results);
        }
        observations[if enabled { "on" } else { "off" }] = json!(rounds);
        for watch in watches {
            let trace = watch.trace.lock().unwrap();
            if enabled {
                assert_eq!(trace.native, 0);
                assert_eq!(trace.opens, vec!["projection"; REPEATS]);
                assert_eq!(trace.pages, vec![(3, true); REPEATS]);
                assert_eq!(trace.finishes, REPEATS);
            } else {
                assert_eq!(trace.native, REPEATS);
                assert!(trace.opens.is_empty() && trace.pages.is_empty());
                assert_eq!(trace.finishes, 0);
            }
        }
        assert_eq!(quota.in_use(), 0);
    }
    if let Some(path) = std::env::var_os("TIFORTH_TIKV_CONCURRENT_LOCATE_REPORT") {
        fs::write(path, observations.to_string()).unwrap();
    }
}
