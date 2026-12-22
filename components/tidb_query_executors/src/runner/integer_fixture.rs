// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Native descriptor builders shared by the integer DAG fixtures.
use tidb_query_datatype::FieldTypeTp;
use tikv_util::codec::number::NumberEncoder;
use tipb::{ColumnInfo, Executor, Expr, TableScan};

use super::*;

pub(super) fn field(tp: FieldTypeTp, width: i32, flags: u32) -> FieldType {
    let mut f = FieldType::default();
    f.set_tp(tp as i32);
    f.set_flen(width);
    f.set_flag(flags);
    f
}

pub(super) fn column(slot: usize, fields: &[FieldType]) -> Expr {
    let mut expr = Expr::default();
    expr.set_tp(ExprType::ColumnRef);
    expr.set_field_type(fields[slot].clone());
    expr.mut_val().encode_i64(slot as i64).unwrap();
    expr
}

pub(super) fn call(sig: ScalarFuncSig, left: Expr, right: Expr) -> Expr {
    let mut expr = Expr::default();
    expr.set_tp(ExprType::ScalarFunc);
    expr.set_sig(sig);
    expr.set_field_type(field(
        FieldTypeTp::LongLong,
        1,
        FieldTypeFlag::BINARY.bits(),
    ));
    expr.set_children(vec![left, right].into());
    expr
}

pub(super) fn scan(fields: &[FieldType]) -> Executor {
    let mut descriptor = TableScan::default();
    descriptor.set_table_id(41);
    for (i, f) in fields.iter().enumerate() {
        let mut c = ColumnInfo::default();
        c.set_column_id((i + 1) as i64);
        c.set_tp(f.get_tp());
        c.set_flag(f.get_flag() as i32);
        c.set_column_len(f.get_flen());
        c.set_decimal(f.get_decimal());
        c.set_collation(f.get_collate());
        descriptor.mut_columns().push(c);
    }
    let mut executor = Executor::default();
    executor.set_tp(ExecType::TypeTableScan);
    executor.set_tbl_scan(descriptor);
    executor
}

pub(super) fn fields(table: &Value) -> Vec<FieldType> {
    table["columns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|definition| {
            let (width, flags) = if let Some(sql) = definition.as_str() {
                let width = sql.split_once('(').map_or(20, |(_, tail)| {
                    tail.split_once(')').unwrap().0.parse().unwrap()
                });
                let flags = if sql.ends_with(" NOT NULL") {
                    4097
                } else if sql.ends_with(" UNSIGNED") {
                    32
                } else {
                    0
                };
                (width, flags)
            } else {
                (
                    definition["mysql_width"].as_i64().unwrap() as i32,
                    definition["mysql_flags"].as_u64().unwrap() as u32,
                )
            };
            field(FieldTypeTp::LongLong, width, flags)
        })
        .collect()
}

pub(super) fn project(expressions: Vec<Expr>) -> Executor {
    let mut root = Executor::default();
    root.set_tp(ExecType::TypeProjection);
    root.mut_projection().set_exprs(expressions.into());
    root
}

pub(super) fn selection(conditions: Vec<Expr>) -> Executor {
    let mut root = Executor::default();
    root.set_tp(ExecType::TypeSelection);
    root.mut_selection().set_conditions(conditions.into());
    root
}

pub(super) fn literal(n: i64) -> Expr {
    let mut expr = Expr::default();
    expr.set_tp(ExprType::Int64);
    expr.set_field_type(field(
        FieldTypeTp::LongLong,
        20,
        FieldTypeFlag::NOT_NULL.bits(),
    ));
    expr.mut_val().encode_i64(n).unwrap();
    expr
}
