// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use kvproto::coprocessor::Request;
use test_coprocessor::{DagSelect, ProductTable};
use tidb_query_datatype::FieldTypeFlag;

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
