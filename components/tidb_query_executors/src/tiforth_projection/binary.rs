// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Binary strings: the declarations LOCATE binds bytewise, and the columns
//! TiKV decodes.
use std::sync::Arc;

use arrow_array::ArrayRef;
use tidb_query_common::Result;
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeFlag, FieldTypeTp,
    codec::{
        batch::LazyBatchColumn,
        data_type::{LogicalRows, VectorValue},
    },
    expr::EvalContext,
};
use tiforth_memory::HostMemory;
use tiforth_types::{ByteSemantics, SqlKind, SqlType, mysql::FieldPurpose};
use tipb::FieldType;

use super::{column_values::read_binary, diagnostic};

/// The shared entry's SQL type of an admitted binary declaration and the byte
/// semantics LOCATE binds with.
pub(super) fn binary_field(field: &FieldType) -> Option<(SqlType, ByteSemantics)> {
    let accessor = field.as_accessor();
    if field.get_array()
        || accessor.tp() != FieldTypeTp::VarString
        || !accessor.flag().contains(FieldTypeFlag::BINARY)
        || !matches!(field.get_charset(), "" | "binary")
    {
        return None;
    }
    // Both versions of the binary collation search the original byte
    // sequence, including invalid UTF-8.
    if !matches!(field.get_collate(), 63 | -63) {
        return None;
    }
    let ty = crate::tiforth_field::sql_type(field, FieldPurpose::InputColumn).ok()?;
    let SqlKind::Binary(semantics) = ty.kind else {
        return None;
    };
    Some((ty, semantics))
}

pub(super) struct BinaryInput<'a> {
    field: &'a FieldType,
    ctx: EvalContext,
}

impl<'a> BinaryInput<'a> {
    pub(super) fn new(
        field: &'a FieldType,
        config: Arc<tidb_query_datatype::expr::EvalConfig>,
    ) -> Self {
        Self {
            field,
            ctx: super::resolved::input_context(config),
        }
    }

    pub(super) fn read(
        &mut self,
        column: &mut LazyBatchColumn,
        rows: &[usize],
        memory: &HostMemory,
    ) -> Result<ArrayRef> {
        column.ensure_decoded(&mut self.ctx, self.field, LogicalRows::from_slice(rows))?;
        let LazyBatchColumn::Decoded(VectorValue::Bytes(values)) = column else {
            return Err(diagnostic("unexpected VARBINARY input"));
        };
        let nullable = !self
            .field
            .as_accessor()
            .flag()
            .contains(FieldTypeFlag::NOT_NULL);
        read_binary(rows, nullable, memory, |row| {
            values.get(row).map(Into::into)
        })
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{Array, BinaryArray};
    use tiforth_memory::ScalarLayout;
    use tikv_util::memory::MemoryQuota;

    use super::*;

    #[test]
    fn binary_input_keeps_logical_order_duplicates_nulls_and_native_quota() {
        let mut ty = FieldType::default();
        ty.set_tp(FieldTypeTp::VarString as i32);
        ty.set_collate(63);
        ty.set_flag(FieldTypeFlag::BINARY.bits());
        assert!(binary_field(&ty).is_some());
        let mut text = ty.clone();
        text.set_collate(46);
        assert!(binary_field(&text).is_none());
        let mut input = BinaryInput {
            field: &ty,
            ctx: EvalContext::default(),
        };
        let mut native = LazyBatchColumn::Decoded(VectorValue::Bytes(
            vec![Some(vec![0, 255]), None, Some(vec![])].into(),
        ));
        let rows = [2, 0, 1, 0];
        let quota = Arc::new(MemoryQuota::new(8192));
        let memory = crate::tiforth_memory::host_memory(quota.clone());
        let page = input.read(&mut native, &rows, &memory).unwrap();
        let bytes = page.as_any().downcast_ref::<BinaryArray>().unwrap();
        assert_eq!(
            bytes.iter().collect::<Vec<_>>(),
            [
                Some(&[][..]),
                Some(&[0, 255][..]),
                None,
                Some(&[0, 255][..])
            ]
        );
        // Five i32 offsets, four bytes of payload and one validity byte share one
        // charged block.
        let charge = ScalarLayout::<u8>::try_new(5 * size_of::<i32>() + 4 + 1, 0)
            .unwrap()
            .retained_layout()
            .charge();
        assert_eq!(quota.in_use(), charge);
        let retained = page.slice(1, 2);
        drop(page);
        assert!(quota.in_use() > 0);
        drop(retained);
        assert_eq!(quota.in_use(), 0);

        let tiny = Arc::new(MemoryQuota::new(charge - 1));
        let memory = crate::tiforth_memory::host_memory(tiny.clone());
        assert!(input.read(&mut native, &rows, &memory).is_err());
        assert_eq!(tiny.in_use(), 0);
    }
}
