// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::{
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use kvproto::{coprocessor::Request, kvrpcpb::Context};
use protobuf::Message;
use test_coprocessor::{
    DagChunkSpliter, DagSelect, ProductTable, handle_request, handle_select, init_data_with_details,
};
use tidb_query_datatype::{FieldTypeFlag, codec::Datum};
use tidb_query_executors::tiforth_count_test::observe_first_page;
use tikv::{coprocessor::Endpoint, server::Config, storage::TestEngineBuilder};
use tikv_kv::RocksEngine;
use tikv_util::memory::{MemoryQuota, OwnedAllocated};
use tipb::SelectResponse;

fn endpoint(
    product: &ProductTable,
    data: &[(i64, Option<&str>, i64)],
    enable: bool,
) -> Endpoint<RocksEngine> {
    let engine = TestEngineBuilder::new().build().unwrap();
    let cfg = Config {
        end_point_enable_tiforth: enable,
        ..Default::default()
    };
    init_data_with_details(Context::default(), engine, product, data, true, &cfg).1
}

// The product fixture stores signed BIGINTs but its minimal schema has no
// NOT NULL flags. Declare the constraint in the scan and its column refs.
// Request [key, count] to exercise the native wire column mapping as well.
pub(super) fn count_request(product: &ProductTable, not_null: bool) -> Request {
    let key = &product["count"];
    let mut dag = DagSelect::from(product)
        .count(key)
        .group_by(&[key])
        .output_offsets(Some(vec![1, 0]));
    if not_null {
        let flag = FieldTypeFlag::NOT_NULL.bits();
        let columns = dag.execs[0].mut_tbl_scan().mut_columns();
        let key_column = columns
            .iter_mut()
            .find(|c| c.get_column_id() == key.id)
            .unwrap();
        key_column.set_flag(flag as i32);
        dag.group_by[0].mut_field_type().set_flag(flag);
        dag.aggregate[0].mut_children()[0]
            .mut_field_type()
            .set_flag(flag);
    }
    dag.aggregate[0]
        .mut_field_type()
        .set_flag(FieldTypeFlag::UNSIGNED.bits());
    dag.build()
}

fn rows(mut response: SelectResponse) -> Vec<(i64, u64)> {
    assert!(!response.has_error(), "{:?}", response.get_error());
    DagChunkSpliter::new(response.take_chunks().into(), 2)
        .map(|row| match row.as_slice() {
            [Datum::I64(key), Datum::U64(count)] => (*key, *count),
            _ => panic!("expected signed key followed by unsigned count, got {row:?}"),
        })
        .collect()
}

fn run_count(endpoint: &Endpoint<RocksEngine>, req: Request, input_rows: usize) -> Vec<(i64, u64)> {
    let response = handle_request(endpoint, req);
    assert!(!response.has_region_error(), "{response:?}");
    assert!(
        response.get_other_error().is_empty(),
        "{}",
        response.get_other_error()
    );
    let work = response
        .get_exec_details_v2()
        .get_ru_v2()
        .get_executor_inputs();
    assert_eq!(
        work.get_tikv_coprocessor_executor_work_total_batch_fast_hash_aggr(),
        input_rows as u64,
    );
    let mut select = SelectResponse::default();
    select.merge_from_bytes(response.get_data()).unwrap();
    rows(select)
}

fn await_charge(quota: &MemoryQuota, bytes: usize) {
    // The worker can send its response just before dropping the endpoint
    // request reservation. Wait for that drop, not an arbitrary fixed delay.
    let deadline = Instant::now() + Duration::from_secs(5);
    while quota.in_use() != bytes && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(quota.in_use(), bytes);
}

#[test]
fn test_tiforth_grouped_count_default_endpoint() {
    let product = ProductTable::new();
    let data = [(1, None, 9), (2, None, 9)];
    let engine = TestEngineBuilder::new().build().unwrap();
    let config = Config::default();
    let endpoint =
        init_data_with_details(Context::default(), engine, &product, &data, true, &config).1;
    let observation = observe_first_page(endpoint.tiforth_memory_quota_for_test());
    let result = run_count(&endpoint, count_request(&product, true), data.len());
    assert_eq!(result, vec![(9, 2)]);
    assert!(observation.take().is_some());
    drop(observation);
    await_charge(endpoint.memory_quota_for_test(), 0);
    await_charge(endpoint.tiforth_memory_quota_for_test(), 0);
}

#[test]
fn test_tiforth_grouped_count_wire_and_retained_page() {
    let product = ProductTable::new();
    let mut data = Vec::new();
    let mut expected = Vec::new();
    for key in -20_i64..20 {
        let count = 1 + key.rem_euclid(5) as u64;
        for _ in 0..count {
            data.push((data.len() as i64 + 1, None, key));
        }
        expected.push((key, count));
    }
    let native = endpoint(&product, &data, false);
    let enabled = endpoint(&product, &data, true);
    let req = count_request(&product, true);
    {
        let observation = observe_first_page(native.tiforth_memory_quota_for_test());
        let mut result = run_count(&native, req.clone(), data.len());
        result.sort_unstable();
        assert_eq!(result, expected);
        assert!(observation.take().is_none());
    }
    await_charge(native.memory_quota_for_test(), 0);

    let origin = Arc::clone(enabled.tiforth_memory_quota_for_test());
    let observation = observe_first_page(&origin);
    let mut result = run_count(&enabled, req, data.len());
    let first_count = result[0].1 as i64;
    result.sort_unstable();
    assert_eq!(result, expected);
    let retained = observation
        .take()
        .expect("expected a TiForth output backing");
    drop(observation);
    await_charge(enabled.memory_quota_for_test(), 0);
    drop(enabled);

    // All 40 counts fit in one page. Its backing also retains the 32-byte
    // owner. A live canary makes a double refund observable
    // even though the quota clamps negative balances to zero.
    let retained_bytes = expected.len() * size_of::<i64>() + 32;
    await_charge(&origin, retained_bytes);
    let mut origin_canary = OwnedAllocated::new(Arc::clone(&origin));
    origin_canary.alloc(501).unwrap();
    let mut control_canary = OwnedAllocated::new(Arc::clone(native.memory_quota_for_test()));
    control_canary.alloc(607).unwrap();
    let last = retained.clone();
    drop(retained);
    assert_eq!(origin.in_use(), retained_bytes + 501);
    thread::spawn(move || {
        assert_eq!(last.len(), 1);
        assert_eq!(last.value(0), first_count);
        drop(last);
    })
    .join()
    .unwrap();
    assert_eq!(origin.in_use(), 501);
    assert_eq!(native.memory_quota_for_test().in_use(), 607);
    drop(origin_canary);
    drop(control_canary);
    assert_eq!(origin.in_use(), 0);
    assert_eq!(native.memory_quota_for_test().in_use(), 0);
}

#[test]
fn test_tiforth_grouped_count_refuses_admitted_growth() {
    let product = ProductTable::new();
    let data: Vec<_> = (-256_i64..=256).map(|key| (key + 257, None, key)).collect();
    let expected: Vec<_> = (-256_i64..=256).map(|key| (key, 1_u64)).collect();
    let native = endpoint(&product, &data, false);
    let enabled = endpoint(&product, &data, true);
    // The key declaration is nullable but none of the input values is NULL.
    // Both routes must fit the same 32 KiB read-pool admission budget.
    let req = count_request(&product, false);
    for (host, on) in [(&native, false), (&enabled, true)] {
        let admission = host.memory_quota_for_test();
        let operators = host.tiforth_memory_quota_for_test();
        assert!(!Arc::ptr_eq(admission, operators));
        admission.set_capacity(32 * 1024);
        let observation = observe_first_page(operators);
        let mut actual = run_count(host, req.clone(), data.len());
        actual.sort_unstable();
        assert_eq!(actual, expected);
        assert_eq!(!observation.all_grants().is_empty(), on);
        drop(observation);
        await_charge(admission, 0);
        await_charge(operators, 0);
    }

    let admission = enabled.memory_quota_for_test();
    let operators = enabled.tiforth_memory_quota_for_test();
    let original_capacity = operators.capacity();
    operators.set_capacity(32 * 1024);
    let observation = observe_first_page(operators);
    let outer = handle_request(&enabled, req.clone());
    assert!(!outer.has_region_error() && outer.get_other_error().is_empty());
    let denied: SelectResponse = protobuf::parse_from_bytes(outer.get_data()).unwrap();
    assert_eq!(denied.get_error().get_code(), 8001);
    assert_eq!(
        denied.get_error().get_msg(),
        "TiForth operator memory exceeded server.end-point-tiforth-memory-quota"
    );
    assert!(denied.get_chunks().is_empty());
    assert!(observation.denial().is_some());
    drop(observation);
    await_charge(admission, 0);
    await_charge(operators, 0);

    operators.set_capacity(original_capacity);
    assert_eq!(admission.capacity(), 32 * 1024);
    admission.set_capacity(1);
    let busy = handle_request(&enabled, req.clone());
    let message = "Coprocessor task canceled due to exceeding memory quota";
    assert!(busy.get_data().is_empty() && busy.get_other_error().is_empty());
    assert_eq!(busy.get_region_error().get_message(), message);
    assert_eq!(
        busy.get_region_error().get_server_is_busy().get_reason(),
        message
    );
    await_charge(admission, 0);
    await_charge(operators, 0);

    admission.set_capacity(32 * 1024);
    let mut recovered = rows(handle_select(&enabled, req));
    recovered.sort_unstable();
    assert_eq!(recovered, expected);
    await_charge(admission, 0);
    await_charge(operators, 0);
}
