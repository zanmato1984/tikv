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
        end_point_enable_tiforth_count: enable,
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
        let observation = observe_first_page(native.memory_quota_for_test());
        let mut result = run_count(&native, req.clone(), data.len());
        result.sort_unstable();
        assert_eq!(result, expected);
        assert!(observation.take().is_none());
    }
    await_charge(native.memory_quota_for_test(), 0);

    let origin = Arc::clone(enabled.memory_quota_for_test());
    let observation = observe_first_page(&origin);
    let mut result = run_count(&enabled, req, data.len());
    let first_count = result[0].1 as i64;
    result.sort_unstable();
    assert_eq!(result, expected);
    let retained = observation
        .take()
        .expect("expected a TiForth output backing");
    drop(observation);
    drop(enabled);

    // The one-element slice keeps the first 32-row count backing, not the
    // keys or the whole query. A live canary makes a double refund observable
    // even though the quota clamps negative balances to zero.
    let retained_bytes = 32 * size_of::<i64>();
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
    // 513 distinct groups require a 1024-slot backing, 32 KiB by itself;
    // the same quota has room to admit the DAG and to scan it natively.
    let data: Vec<_> = (-256_i64..=256).map(|key| (key + 257, None, key)).collect();
    let enabled = endpoint(&product, &data, true);
    let origin = enabled.memory_quota_for_test();
    let original_capacity = origin.capacity();
    origin.set_capacity(32 * 1024);

    // Nullable group keys are not eligible; all rows happen to be non-null.
    // This must take the native branch on the exact same endpoint and quota.
    let expected: Vec<_> = (-256_i64..=256).map(|key| (key, 1_u64)).collect();
    let mut native = rows(handle_select(&enabled, count_request(&product, false)));
    native.sort_unstable();
    assert_eq!(native, expected);
    await_charge(origin, 0);

    let req = count_request(&product, true);
    let denied = handle_select(&enabled, req.clone());
    // Query-layer error, not a region-busy rejection at request admission.
    let error = denied.get_error().get_msg();
    assert!(
        error.contains("TiForth grouped COUNT:") && error.contains("Denied"),
        "{error}"
    );
    assert!(denied.get_chunks().is_empty());
    await_charge(origin, 0);

    origin.set_capacity(original_capacity);
    let mut recovered = rows(handle_select(&enabled, req));
    recovered.sort_unstable();
    assert_eq!(recovered, expected);
    await_charge(origin, 0);
}
