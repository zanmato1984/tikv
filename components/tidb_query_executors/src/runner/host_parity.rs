// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Native coprocessor executor tests. Only the storage backend is a fixture.
use std::{fs, path::PathBuf, time::Duration};

use api_version::ApiV1;
use futures::executor::block_on;
use serde_json::{Value, json};
use tidb_query_common::storage::{StubAccessor, test_fixture::FixtureStorage};
use tidb_query_datatype::{
    FieldTypeFlag, FieldTypeTp,
    codec::{
        Datum,
        convert::ToStringValue,
        datum,
        mysql::{Duration as MysqlDuration, MAX_FSP},
        table,
    },
};
use tipb::{Executor, ExprType, ScalarFuncSig};

use super::*;
use crate::tiforth_projection_test::observe;

// The relational cases and the LOCATE cases. Each reports its own adapter
// trace detail.
#[path = "cases.rs"]
mod cases;
#[path = "locate.rs"]
mod locate;
// Bind once: what building a request constructs, in both orders.
#[path = "bind_once.rs"]
mod bind_once;
// A BOOLEAN slot between the Projections of one fragment.
#[path = "fused_boolean.rs"]
mod fused_boolean;

fn fixture(name: &str) -> Value {
    serde_json::from_slice(&fs::read(fixture_path(name)).unwrap()).unwrap()
}

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os("TIFORTH_PARITY_FIXTURES").unwrap()).join(name)
}

fn describe(f: &FieldType) -> Value {
    json!({"type_code": f.get_tp(), "width": f.get_flen(), "flags": f.get_flag(),
           "collation": f.get_collate(), "decimal": f.get_decimal()})
}

fn dag(exec: Vec<Executor>, output: Vec<u32>) -> DagRequest {
    let mut request = DagRequest::default();
    request.set_executors(exec.into());
    request.set_output_offsets(output);
    request.set_encode_type(EncodeType::TypeDefault);
    request.set_collect_execution_summaries(true);
    request
}

fn from_wire(path: &str) -> DagRequest {
    let outer: kvproto::coprocessor::Request =
        protobuf::parse_from_bytes(&fs::read(fixture_path(path)).unwrap()).unwrap();
    protobuf::parse_from_bytes(outer.get_data()).unwrap()
}

fn input_rows(rows: &Value, fields: &[FieldType]) -> Vec<Vec<Datum>> {
    rows.as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let row = row.as_array().unwrap();
            assert_eq!(row.len(), fields.len());
            row.iter()
                .zip(fields)
                .map(|(cell, f)| {
                    if cell.is_null() {
                        Datum::Null
                    } else if let Some(decimal) = cell.get("decimal") {
                        assert_eq!(f.get_tp(), FieldTypeTp::NewDecimal as i32);
                        Datum::Dec(decimal.as_str().unwrap().parse().unwrap())
                    } else if let Some(duration) = cell.get("duration_nanos") {
                        assert_eq!(f.get_tp(), FieldTypeTp::Duration as i32);
                        let nanos = duration.as_str().unwrap().parse().unwrap();
                        Datum::Dur(MysqlDuration::from_nanos(nanos, MAX_FSP).unwrap())
                    } else if let Some(hex) = cell.as_str() {
                        assert_eq!(hex.len() % 2, 0);
                        Datum::Bytes(
                            (0..hex.len())
                                .step_by(2)
                                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                                .collect(),
                        )
                    } else if f.get_tp() == FieldTypeTp::Double as i32 {
                        Datum::F64(cell.as_f64().unwrap())
                    } else if f.get_tp() == FieldTypeTp::DateTime as i32
                        || f.get_flag() & FieldTypeFlag::UNSIGNED.bits() != 0
                    {
                        Datum::U64(cell.as_u64().unwrap())
                    } else {
                        Datum::I64(cell.as_i64().unwrap())
                    }
                })
                .collect()
        })
        .collect()
}

fn json_datum(cell: &Datum) -> Value {
    match cell {
        Datum::Null => Value::Null,
        Datum::I64(x) => json!(x),
        Datum::U64(x) => json!(x),
        Datum::F64(x) => json!(x),
        Datum::Dec(x) => json!({"decimal": x.to_string_value()}),
        Datum::Dur(x) => json!({"duration_nanos": x.to_nanos().to_string()}),
        Datum::Bytes(bytes) => json!(bytes.iter().map(|b| format!("{b:02x}")).collect::<String>()),
        other => panic!("unexpected encoded datum {other:?}"),
    }
}

fn decode(response: &SelectResponse, width: usize) -> Vec<Value> {
    decode_rows(response, width, &[])
}

fn decode_rows(response: &SelectResponse, width: usize, fields: &[&FieldType]) -> Vec<Value> {
    assert_eq!(response.get_encode_type(), EncodeType::TypeDefault);
    assert!(width > 0);
    assert!(fields.is_empty() || fields.len() == width);
    let mut rows = Vec::new();
    for chunk in response.get_chunks() {
        let mut data = chunk.get_rows_data();
        let decoded = datum::decode(&mut data).unwrap();
        assert!(data.is_empty());
        assert_eq!(decoded.len() % width, 0);
        rows.extend(decoded.chunks_exact(width).map(|row| {
            Value::Array(
                row.iter()
                    .enumerate()
                    .map(|(i, cell)| {
                        // A v1 scan can forward a flattened duration as a
                        // signed integer. The result schema restores its type.
                        match (cell, fields.get(i)) {
                            (Datum::I64(nanos), Some(field))
                                if field.get_tp() == FieldTypeTp::Duration as i32 =>
                            {
                                let duration = MysqlDuration::from_nanos(*nanos, MAX_FSP).unwrap();
                                json_datum(&Datum::Dur(duration))
                            }
                            _ => json_datum(cell),
                        }
                    })
                    .collect(),
            )
        }));
    }
    rows
}

struct Case {
    id: String,
    dag: DagRequest,
    input: Vec<Vec<Datum>>,
    selected: bool,
    detail: fn(&crate::tiforth_projection_test::Trace) -> Value,
}

fn go_case(id: &str) -> &'static Value {
    static CASES: std::sync::LazyLock<Value> = std::sync::LazyLock::new(|| {
        let path = std::env::var_os("TIFORTH_TIKV_GO_ROWS").unwrap();
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    });
    CASES
        .get(id)
        .unwrap_or_else(|| panic!("no fixed Go row result for {id}"))
}

fn compare_go_rows(id: &str, actual: &Value, enabled: bool) -> bool {
    let reference = go_case(id);
    let mut expected = reference["rows"].as_array().unwrap().clone();
    let mut observed = actual.as_array().unwrap().clone();
    if reference["unordered"] == true {
        expected.sort_by_cached_key(Value::to_string);
        observed.sort_by_cached_key(Value::to_string);
    }
    if enabled {
        assert_eq!(observed, expected, "{id} Go rows");
    }
    observed == expected
}

fn fixture_storage(request: &DagRequest, input: &[Vec<Datum>]) -> (FixtureStorage, KeyRange) {
    fixture_storage_handles(request, input, None)
}

fn fixture_storage_handles(
    request: &DagRequest,
    input: &[Vec<Datum>],
    handles: Option<&[i64]>,
) -> (FixtureStorage, KeyRange) {
    if let Some(handles) = handles {
        assert_eq!(handles.len(), input.len());
    }
    let descriptor = request.get_executors()[0].get_tbl_scan();
    let table_id = descriptor.get_table_id();
    let ids: Vec<_> = descriptor
        .get_columns()
        .iter()
        .map(|c| c.get_column_id())
        .collect();
    let mut ctx = EvalContext::default();
    let entries: Vec<_> = input
        .iter()
        .enumerate()
        .map(|(i, row)| {
            assert_eq!(row.len(), ids.len());
            (
                table::encode_row_key(table_id, handles.map_or(i as i64, |h| h[i])),
                table::encode_row(&mut ctx, row.clone(), &ids).unwrap(),
            )
        })
        .collect();
    (FixtureStorage::from(entries), full_record_range(table_id))
}

fn full_record_range(table_id: i64) -> KeyRange {
    let mut range = KeyRange::default();
    range.set_start(table::encode_row_key(table_id, i64::MIN));
    let mut after_max = table::encode_row_key(table_id, i64::MAX);
    after_max.push(0);
    range.set_end(after_max);
    range
}

fn try_fixture_runner(
    request: DagRequest,
    (store, range): (FixtureStorage, KeyRange),
    options: TiforthOptions,
) -> Result<BatchExecutorsRunner<()>> {
    try_fixture_ranges(request, store, vec![range], options)
}

fn try_fixture_ranges(
    request: DagRequest,
    store: FixtureStorage,
    ranges: Vec<KeyRange>,
    options: TiforthOptions,
) -> Result<BatchExecutorsRunner<()>> {
    BatchExecutorsRunner::from_request::<_, ApiV1>(
        request,
        ranges,
        store,
        StubAccessor::none(),
        Deadline::from_now(Duration::from_secs(300)),
        1024,
        false,
        None,
        None,
        None,
        Arc::new(QuotaLimiter::default()),
        options,
    )
}

fn fixture_runner(
    request: DagRequest,
    storage: (FixtureStorage, KeyRange),
    options: TiforthOptions,
) -> BatchExecutorsRunner<()> {
    try_fixture_runner(request, storage, options).unwrap()
}

impl Case {
    fn runner(&self, request: DagRequest, options: TiforthOptions) -> BatchExecutorsRunner<()> {
        fixture_runner(request, fixture_storage(&self.dag, &self.input), options)
    }

    fn scan_rows(&self) -> Value {
        let scan = self.dag.get_executors()[0].clone();
        let width = scan.get_tbl_scan().get_columns().len();
        let mut runner = self.runner(
            dag(vec![scan], (0..width as u32).collect()),
            TiforthOptions::default(),
        );
        let (response, range) = block_on(runner.handle_request()).unwrap();
        assert!(range.is_none() && !response.has_error());
        assert_eq!(response.get_warning_count(), 0);
        let fields: Vec<_> = runner.out_most_executor.schema().iter().collect();
        let rows = decode_rows(&response, width, &fields);
        let inputs: Vec<Vec<_>> = self
            .input
            .iter()
            .map(|row| row.iter().map(json_datum).collect())
            .collect();
        assert_eq!(
            rows,
            json!(inputs).as_array().unwrap().as_slice(),
            "bare scan {}",
            self.id
        );
        Value::Array(rows)
    }

    fn execute(&self, enabled: bool, quota: &Arc<MemoryQuota>) -> Value {
        self.execute_storage(enabled, quota, fixture_storage(&self.dag, &self.input))
    }

    fn execute_storage(
        &self,
        enabled: bool,
        quota: &Arc<MemoryQuota>,
        storage: (FixtureStorage, KeyRange),
    ) -> Value {
        let mut request = self.dag.clone();
        let root_index = request.get_executors().len() - 1;
        let parents: Vec<_> = request.mut_executors().as_mut_slice()[1..root_index]
            .iter_mut()
            .enumerate()
            .map(|(index, exec)| {
                if exec.get_executor_id().is_empty() {
                    exec.set_executor_id(format!("host-unit-{}-stage-{}", self.id, index + 1));
                }
                observe(exec.get_executor_id())
            })
            .collect();
        let root = request.mut_executors().last_mut().unwrap();
        if root.get_executor_id().is_empty() {
            root.set_executor_id(format!("host-unit-{}", self.id));
        }
        let id = root.get_executor_id().to_owned();
        let watch = observe(&id);
        let count = (request.get_executors().last().unwrap().get_tp() == ExecType::TypeAggregation)
            .then(|| crate::tiforth_count_test::observe_first_page(quota));
        // Counts every granted host allocation of this run by site.
        let sites = crate::tiforth_count_test::observe_first_page(quota);
        let options = TiforthOptions {
            quota: enabled.then(|| quota.clone().into()),
            task_count: crate::runner::harness_task_count(),
            ..TiforthOptions::default()
        };
        let submitted = json_datum(&Datum::Bytes(request.write_to_bytes().unwrap()));
        let built = try_fixture_runner(request, storage, options);
        let mut runner = match built {
            Ok(runner) => runner,
            Err(err) => {
                let trace = watch.trace.lock().unwrap();
                let mut rejected = trace.core_rejection.clone();
                let mut attempts = trace.bind_attempts;
                let mut child_routes = Vec::new();
                for child in &parents {
                    let stage = child.trace.lock().unwrap();
                    attempts += stage.bind_attempts;
                    if stage.core_rejection.is_some() {
                        rejected = stage.core_rejection.clone();
                    }
                    child_routes.push(
                        json!({"native":stage.native,"opens":stage.opens,"pages":stage.pages,
                        "finishes":stage.finishes,"bind_attempts":stage.bind_attempts}),
                    );
                }
                let (code, sqlstate, message) = rejected
                    .unwrap_or_else(|| panic!("{}: unexpected construction error {err}", self.id));
                let tidb_query_common::error::ErrorInner::Evaluate(e) = *err.0 else {
                    panic!("unexpected storage error")
                };
                assert_eq!(
                    (e.code(), e.to_string()),
                    (i32::from(code), message.clone())
                );
                assert!(
                    enabled
                        && attempts > 0
                        && trace.native == 0
                        && trace.encoded_schema.is_empty()
                        && trace.pages.is_empty()
                );
                let condition = json!({"code":code,"sqlstate":sqlstate,"message":message});
                return json!({"dag_hex":submitted,"route":"tiforth_unsupported","rows":[],"fields":[],"warning_count":0,"warnings":[],
                    "error":condition,"rows_produced":[],"witness":{"native":trace.native,"bind_attempts":attempts,
                    "core_rejection":condition,"opens":trace.opens,"pages":trace.pages,"finishes":trace.finishes,"child_routes":child_routes}});
            }
        };
        let result = block_on(runner.handle_request());
        drop(runner);
        let trace = watch.trace.lock().unwrap();
        let fields: Vec<_> = trace.encoded_schema.iter().map(describe).collect();
        assert!(
            !fields.is_empty(),
            "{} has no observed result schema",
            self.id
        );
        let route = match (trace.native, trace.opens.len()) {
            (1, 0) => "native",
            (0, 1) => "tiforth",
            events => panic!("{}: ambiguous route {events:?} {trace:?}", self.id),
        };
        assert_eq!(
            route == "tiforth",
            enabled && self.selected,
            "{}: {trace:?}",
            self.id
        );
        let mut rows = Vec::new();
        let mut produced = Vec::new();
        let mut warnings = Vec::new();
        let mut warning_count = 0;
        let mut error = Value::Null;
        match result {
            Ok((response, range)) => {
                assert!(range.is_none());
                assert_eq!(response.get_encode_type(), EncodeType::TypeDefault);
                assert!(!response.has_error(), "{:?}", response.get_error());
                warning_count = response.get_warning_count();
                warnings.extend(
                    response
                        .get_warnings()
                        .iter()
                        .map(|w| json!({"code": w.get_code(), "message": w.get_msg()})),
                );
                produced.extend(
                    response
                        .get_execution_summaries()
                        .iter()
                        .map(|s| s.get_num_produced_rows()),
                );
                assert_eq!(
                    produced.first(),
                    Some(&(self.input.len() as u64)),
                    "{}",
                    self.id
                );
                rows = decode(&response, fields.len());
                assert_eq!(produced.last(), Some(&(rows.len() as u64)));
            }
            Err(err) => match *err.0 {
                tidb_query_common::error::ErrorInner::Evaluate(e) => {
                    error = json!({"code": e.code(), "message": e.to_string()})
                }
                other => panic!("unexpected storage error: {other}"),
            },
        }

        let count_output = count.as_ref().and_then(|watch| watch.take()).map(|page| {
            assert_eq!(page.len(), 1);
            json!({"retained_value": page.value(0), "array_length": page.len()})
        });
        let count_denial = count.as_ref().and_then(|watch| watch.denial()).map(|event| {
            json!({"site": [event.site.version(), event.site.site()], "bytes": event.layout.charge(), "attempts": event.attempts})
        });
        let child_routes: Vec<_> = parents
            .iter()
            .map(|watch| {
                let t = watch.trace.lock().unwrap();
                assert_eq!(t.native + t.opens.len(), 1, "nested TiKV stage {}: {t:?}", self.id);
                json!({"native":t.native, "opens":t.opens,"pages":t.pages,"source_pages":t.source_pages,
                    "finishes":t.finishes,"bind_attempts":t.bind_attempts})
            })
            .collect();
        let count_eof = count.as_ref().is_some_and(|watch| watch.observed_eof());
        let host_site_grants: serde_json::Map<String, Value> = sites
            .all_grants()
            .into_iter()
            .map(|(site, n)| {
                (
                    format!("{:#06x}:{:#06x}", site.version(), site.site()),
                    json!(n),
                )
            })
            .collect();
        drop(sites);
        if count.is_some() {
            assert_eq!(
                route == "tiforth",
                count_output.is_some() || count_denial.is_some() || count_eof
            );
            assert!(!(count_output.is_some() && count_denial.is_some()));
        }
        json!({
            "dag_hex": submitted, "route": route, "rows": rows, "fields": fields,
            "warning_count": warning_count, "warnings": warnings, "error": error,
            "rows_produced": produced,
            "witness": {"native": trace.native, "bind_attempts": trace.bind_attempts,
                        "opens": trace.opens, "pages": trace.pages,
                        "finishes": trace.finishes, "pipe_inputs": trace.pipe_inputs,
                        "shared_arrow_columns": trace.shared_columns,
                        "arrow_types": trace.arrow_types.iter().map(|ty| format!("{ty:?}")).collect::<Vec<_>>(),
                        "source_pages": trace.source_pages, "count_output": count_output,
                        "count_denial": count_denial, "count_eof": count_eof, "child_routes": child_routes,
                        "host_site_grants": host_site_grants, "adapter": (self.detail)(&trace)}
        })
    }

    fn compare_go(&self, mode: &mut Value, enabled: bool) {
        let reference = go_case(&self.id);
        let rows = compare_go_rows(&self.id, &mode["rows"], enabled);
        let terminal_matches = mode["error"] == reference["error"];
        let warnings_match = mode["warnings"] == reference["warnings"]
            && mode["warning_count"].as_u64()
                == reference["warnings"].as_array().map(|w| w.len() as u64);
        if enabled {
            assert_eq!(mode["error"], reference["error"], "{} Go terminal", self.id);
            assert!(
                warnings_match,
                "{} Go warnings: {}",
                self.id, mode["warnings"]
            );
        }
        mode["go_row_comparison"] = json!({
            "rows":rows,"terminal":terminal_matches,"warnings":warnings_match
        });
    }

    fn pair(&self) -> Value {
        let quota = Arc::new(MemoryQuota::new(64 << 20));
        let mut off = self.execute(false, &quota);
        self.compare_go(&mut off, false);
        assert_eq!(quota.in_use(), 0);
        let mut on = self.execute(true, &quota);
        if on["route"] == "tiforth_unsupported" {
            assert_eq!(on["error"], on["witness"]["core_rejection"]);
            assert_eq!(on["witness"]["native"], 0);
        } else {
            self.compare_go(&mut on, true);
        }
        assert_eq!(quota.in_use(), 0);
        use protobuf::Message;
        let request = json_datum(&Datum::Bytes(self.dag.write_to_bytes().unwrap()));
        json!({"id": self.id, "scan_rows": self.scan_rows(), "dag_hex": request, "off": off, "on": on})
    }
}

#[test]
fn functional_cases() {
    let report = cases::run();
    let path = std::env::var_os("TIFORTH_PARITY_REPORT").unwrap();
    fs::write(path, serde_json::to_vec(&report).unwrap()).unwrap();
}

#[test]
fn locate_functional_cases() {
    let report = locate::run();
    let path = std::env::var_os("TIFORTH_LOCATE_PARITY_REPORT").unwrap();
    fs::write(path, serde_json::to_vec(&report).unwrap()).unwrap();
}
