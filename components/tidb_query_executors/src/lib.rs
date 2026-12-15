// Copyright 2020 TiKV Project Authors. Licensed under Apache-2.0.

//! This crate implements a simple SQL query engine to work with TiDB pushed
//! down executors.
//!
//! The query engine is able to scan and understand rows stored by TiDB, run
//! against a series of executors and then return the execution result. The
//! query engine is provided via TiKV Coprocessor interface. However standalone
//! UDF functions are also exported and can be used standalone.

#![allow(incomplete_features)]
#![deny(clippy::disallowed_methods, clippy::disallowed_types)]
#![feature(proc_macro_hygiene)]
#![feature(specialization)]
#![feature(stmt_expr_attributes)]

#[macro_use(box_try, warn)]
extern crate tikv_util;

#[macro_use(other_err)]
extern crate tidb_query_common;

#[cfg(test)]
pub use tidb_query_aggr::*;
#[cfg(test)]
pub use tidb_query_expr::function::*;
#[cfg(test)]
pub use tidb_query_expr::*;
mod fast_hash_aggr_executor;
mod index_lookup_executor;
mod index_scan_executor;
pub mod interface;
mod limit_executor;
mod partition_top_n_executor;
mod projection_executor;
// The LOCATE host suite pins its own revision of the TiForth adapter modules
// below (feature `tiforth-locate`, see tiforth/README.md).
#[cfg_attr(feature = "tiforth-locate", path = "tiforth_locate_suite/runner/mod.rs")]
pub mod runner;
mod selection_executor;
mod simple_aggr_executor;
mod slow_hash_aggr_executor;
mod stream_aggr_executor;
mod table_scan_executor;
#[cfg_attr(feature = "tiforth-locate", path = "tiforth_locate_suite/tiforth_bigint.rs")]
mod tiforth_bigint;
#[cfg_attr(feature = "tiforth-locate", path = "tiforth_locate_suite/tiforth_count/mod.rs")]
mod tiforth_count;
#[cfg(feature = "testexport")]
#[cfg_attr(feature = "tiforth-locate", path = "tiforth_locate_suite/tiforth_count_test.rs")]
pub mod tiforth_count_test;
// Both suites map every column declaration through this one module.
mod tiforth_field;
mod tiforth_memory;
#[cfg_attr(feature = "tiforth-locate", path = "tiforth_locate_suite/tiforth_projection/mod.rs")]
mod tiforth_projection;
#[cfg(feature = "testexport")]
#[cfg_attr(feature = "tiforth-locate", path = "tiforth_locate_suite/tiforth_projection_test/mod.rs")]
pub mod tiforth_projection_test;
mod tiforth_resolved;
#[cfg(feature = "tiforth-locate")]
#[path = "tiforth_locate_suite/tiforth_ordered_bigint.rs"]
mod tiforth_ordered_bigint;
#[cfg(feature = "tiforth-locate")]
#[path = "tiforth_locate_suite/tiforth_ordered_selection/mod.rs"]
mod tiforth_ordered_selection;
#[cfg_attr(feature = "tiforth-locate", path = "tiforth_locate_suite/tiforth_selection/mod.rs")]
mod tiforth_selection;
#[cfg_attr(feature = "tiforth-locate", path = "tiforth_locate_suite/tiforth_stream/mod.rs")]
mod tiforth_stream;
mod top_n_executor;
mod util;

pub use self::{
    fast_hash_aggr_executor::BatchFastHashAggregationExecutor,
    index_lookup_executor::BatchIndexLookUpExecutor, index_scan_executor::BatchIndexScanExecutor,
    limit_executor::BatchLimitExecutor, partition_top_n_executor::BatchPartitionTopNExecutor,
    projection_executor::BatchProjectionExecutor, selection_executor::BatchSelectionExecutor,
    simple_aggr_executor::BatchSimpleAggregationExecutor,
    slow_hash_aggr_executor::BatchSlowHashAggregationExecutor,
    stream_aggr_executor::BatchStreamAggregationExecutor,
    table_scan_executor::BatchTableScanExecutor, top_n_executor::BatchTopNExecutor,
};
