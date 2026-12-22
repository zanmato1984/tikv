// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Typed BIGINT slot validation and native-to-Arrow input for the streaming
//! pipes.
use std::sync::Arc;

use arrow_array::ArrayRef;
use arrow_schema::{Field, Schema};
use codec::prelude::NumberDecoder;
use tidb_query_common::Result;
use tidb_query_datatype::{FieldTypeAccessor, FieldTypeFlag, FieldTypeTp};
use tiforth_types::{SqlType, mysql::FieldPurpose};
use tipb::{Expr, ExprType, FieldType};

pub(crate) fn integer_type(field: &FieldType) -> Option<(SqlType, bool)> {
    let ty = field.as_accessor();
    if ty.tp() != FieldTypeTp::LongLong {
        return None;
    }
    // The shared rules decline an ARRAY declaration and a malformed width.
    let sql = crate::tiforth_field::sql_type(field, FieldPurpose::InputColumn).ok()?;
    Some((sql, !ty.flag().contains(FieldTypeFlag::NOT_NULL)))
}

/// A signed BIGINT declaration (the LOCATE projections' integer operands).
pub(crate) fn signed_type(field: &FieldType) -> Option<(SqlType, bool)> {
    if field.as_accessor().is_unsigned() {
        return None;
    }
    integer_type(field)
}

pub(crate) fn column_offset(expr: &Expr) -> Option<usize> {
    if expr.get_tp() != ExprType::ColumnRef
        || !expr.get_children().is_empty()
        || expr.get_val().len() != 8
    {
        return None;
    }
    usize::try_from(expr.get_val().read_i64().ok()?).ok()
}

pub(crate) fn column_slot(expr: &Expr, input: &[FieldType]) -> Option<usize> {
    let slot = column_offset(expr)?;
    (integer_type(input.get(slot)?)? == integer_type(expr.get_field_type())?).then_some(slot)
}

/// The Arrow schema of an input page built from `arrays`, relaxing only the
/// NOT NULL fields that hold a stored NULL.
pub(crate) fn observed_schema(declared: &Arc<Schema>, arrays: &[ArrayRef]) -> Arc<Schema> {
    let relax = |field: &Field, array: &ArrayRef| !field.is_nullable() && array.null_count() != 0;
    if !declared
        .fields()
        .iter()
        .zip(arrays)
        .any(|(f, a)| relax(f.as_ref(), a))
    {
        return declared.clone();
    }
    let fields: Vec<_> = declared
        .fields()
        .iter()
        .zip(arrays)
        .map(|(field, array)| {
            if relax(field.as_ref(), array) {
                Arc::new(field.as_ref().clone().with_nullable(true))
            } else {
                field.clone()
            }
        })
        .collect();
    Arc::new(Schema::new_with_metadata(
        fields,
        declared.metadata().clone(),
    ))
}

pub(crate) fn check_integer_call(
    expr: &Expr,
    id: &str,
    statement: &tiforth_functions::statement::StatementSettings,
) -> Result<Option<tiforth_functions::scalar::ResultType>> {
    check_integer_operand(expr, id, None, statement)
}

fn check_integer_operand(
    expr: &Expr,
    id: &str,
    parent: Option<&str>,
    statement: &tiforth_functions::statement::StatementSettings,
) -> Result<Option<tiforth_functions::scalar::ResultType>> {
    use tiforth_functions::scalar::ResultType;
    use tiforth_host_binding::{CallMetadata, WireCall, WireOperand};
    use tiforth_types::PhysicalLayout;

    use crate::{
        tiforth_field::wire,
        tiforth_resolved::{attempt, bind_call, binding_error, decline_catalog_call, operand_node},
    };
    let Some((sql_type, nullable)) = crate::tiforth_bigint::integer_type(expr.get_field_type())
    else {
        return Ok(None);
    };
    if expr.get_tp() != ExprType::ScalarFunc {
        return Ok(Some(ResultType { sql_type, nullable }));
    }
    let sig = format!("{:?}", expr.get_sig());
    let mut args = Vec::with_capacity(expr.get_children().len());
    for child in expr.get_children() {
        let Some(operand) = check_integer_operand(child, id, Some(sig.as_str()), statement)? else {
            return Ok(None);
        };
        args.push(operand);
    }
    let child_sigs: Vec<_> = expr
        .get_children()
        .iter()
        .map(|child| format!("{:?}", child.get_sig()))
        .collect();
    let operands: Vec<_> = expr
        .get_children()
        .iter()
        .zip(args)
        .zip(&child_sigs)
        .map(|((child, bound), child_sig)| WireOperand {
            bound,
            // BIGINT operands: the default layout.
            layout: PhysicalLayout::Default,
            declared: wire(child.get_field_type()),
            node: operand_node(child, child_sig),
        })
        .collect();
    attempt(id);
    let call = WireCall {
        sig: &sig,
        result: wire(expr.get_field_type()),
        arguments: &operands,
        metadata: CallMetadata::Raw(expr.get_val()),
        explicit_cast_policy: None,
        parent,
    };
    let fun = match bind_call(&call, statement) {
        Ok(fun) => fun,
        Err(error) if decline_catalog_call(id, &error) => return Ok(None),
        Err(error) => return Err(binding_error(id, error)),
    };
    Ok(Some(fun.result_type()))
}

#[cfg(test)]
mod tests {
    use arrow_array::{Array, Int32Array, Int64Array, UInt32Array};
    use arrow_schema::DataType;
    use tidb_query_datatype::{
        codec::{
            batch::{LazyBatchColumn, LazyBatchColumnVec},
            data_type::VectorValue,
            datum::{Datum, DatumEncoder},
        },
        expr::EvalContext,
    };
    use tikv_util::memory::MemoryQuota;

    use super::*;

    fn input(
        column: LazyBatchColumn,
        rows: &[usize],
        field: &Field,
        memory: &tiforth_memory::HostMemory,
    ) -> ArrayRef {
        use crate::tiforth_projection::resolved::SourceColumns;
        let mut reader = SourceColumns {
            slots: vec![0],
            native: vec![
                match field.data_type() {
                    DataType::Int64 => FieldTypeTp::LongLong,
                    _ => FieldTypeTp::Long,
                }
                .into(),
            ],
            context: EvalContext::default(),
        };
        let mut columns = LazyBatchColumnVec::from(vec![column]);
        let schema = Schema::new(vec![field.clone()]);
        reader
            .array(0, &mut columns, rows, &schema, memory, None)
            .unwrap()
    }

    #[test]
    fn pages_materialize_the_bitmap_at_the_first_null() {
        let rows: Vec<_> = (0..17).collect();
        let quota = Arc::new(MemoryQuota::new(4096));
        let memory = crate::tiforth_memory::host_memory(quota.clone());
        for nullable in [true, false] {
            let field = Field::new("value", DataType::Int64, nullable);
            for first in [None, Some(0), Some(1), Some(7), Some(8), Some(16)] {
                let expected: Vec<_> = rows
                    .iter()
                    .map(|&i| (Some(i) != first).then_some(i as i64))
                    .collect();
                let column = LazyBatchColumn::Decoded(VectorValue::Int(expected.clone().into()));
                let page = input(column, &rows, &field, &memory);
                let array = page.as_any().downcast_ref::<Int64Array>().unwrap();
                assert_eq!(array.iter().collect::<Vec<_>>(), expected);
                assert_eq!(array.nulls().is_some(), first.is_some());
                drop(page);
                assert_eq!(quota.in_use(), 0);
            }
        }
    }

    // A narrower declaration is imported at its own width: a raw column is
    // decoded straight into it, a decoded one is narrowed.
    #[test]
    fn narrow_declarations_import_at_their_width() {
        let rows = [2, 0, 1];
        let words = [Some(-8_388_608), None, Some(8_388_607)];
        let quota = Arc::new(MemoryQuota::new(4096));
        let memory = crate::tiforth_memory::host_memory(quota.clone());
        let mut raw = LazyBatchColumn::raw_with_capacity(words.len());
        let mut ctx = EvalContext::default();
        for word in words {
            let datum = word.map_or(Datum::Null, Datum::I64);
            let mut encoded = Vec::new();
            encoded.write_datum(&mut ctx, &[datum], false).unwrap();
            raw.mut_raw().push(&encoded);
        }
        let decoded = LazyBatchColumn::Decoded(VectorValue::Int(words.to_vec().into()));
        let expected = [Some(8_388_607), Some(-8_388_608), None];
        let field = Field::new("start", DataType::Int32, true);
        for column in [raw, decoded] {
            let page = input(column, &rows, &field, &memory);
            let array = page.as_any().downcast_ref::<Int32Array>().unwrap();
            assert_eq!(array.iter().collect::<Vec<_>>(), expected);
            drop(page);
            assert_eq!(quota.in_use(), 0);
        }
        // An unsigned declaration keeps the low bits of TiKV's word.
        let unsigned =
            LazyBatchColumn::Decoded(VectorValue::Int(vec![Some(u32::MAX as i64)].into()));
        let field = Field::new("value", DataType::UInt32, false);
        let page = input(unsigned, &[0], &field, &memory);
        let array = page.as_any().downcast_ref::<UInt32Array>().unwrap();
        assert_eq!(array.value(0), u32::MAX);
    }
}
