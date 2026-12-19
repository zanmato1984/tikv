// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::sync::Arc;

use arrow_schema::{Field, Schema};
use tiforth_expression::BoundExpression;
use tiforth_functions::statement::StatementSettings;
use tiforth_host_binding::{CallMetadata, WireCall, WireOperand};
use tiforth_memory::HostMemory;
use tiforth_operator::projection::Projection as ProjectionOperator;
use tiforth_types::{LogicalField, LogicalSchema, SqlKind};
use tikv_util::memory::MemoryQuota;
use tipb::{Expr, ExprType, FieldType, Projection};

use crate::{
    tiforth_bigint::{column_slot, integer_type},
    tiforth_field::wire,
    tiforth_resolved::{bind_call, operand_node},
};

pub(crate) struct Plan {
    pub(super) input: Arc<Schema>,
    pub(super) slots: Vec<usize>,
    pub(super) result: Vec<FieldType>,
    pub(crate) typed: Option<super::resolved::TypedInputs>,
    pub(super) binary: Option<Box<super::binary::BinaryInput>>,
    pub(super) dual_binary: Option<Box<[super::binary::BinaryInput; 2]>>,
    pub(super) pipe: super::BoundPipe,
    pub(super) memory: HostMemory,
}

// Bind against the compact input layout: `dense[slot]` is the position of
// a referenced physical slot among the imported columns.
fn bind_expr(
    expr: &Expr,
    input: &[FieldType],
    dense: &[Option<usize>],
    logical: LogicalSchema<'_>,
    parent: Option<&str>,
    statement: &StatementSettings,
) -> Option<(BoundExpression, FieldType)> {
    let (_, nullable) = integer_type(expr.get_field_type())?;
    match expr.get_tp() {
        ExprType::ColumnRef => {
            let slot = column_slot(expr, input)?;
            Some((
                BoundExpression::column(dense[slot]?, logical).ok()?,
                input[slot].clone(),
            ))
        }
        ExprType::ScalarFunc if expr.get_val().is_empty() => {
            let sig = format!("{:?}", expr.get_sig());
            let children = expr
                .get_children()
                .iter()
                .map(|child| {
                    bind_expr(child, input, dense, logical, Some(sig.as_str()), statement)
                        .map(|(bound, _)| bound)
                })
                .collect::<Option<Vec<_>>>()?;
            let child_sigs: Vec<_> = expr
                .get_children()
                .iter()
                .map(|child| format!("{:?}", child.get_sig()))
                .collect();
            let operands: Vec<_> = expr
                .get_children()
                .iter()
                .zip(&children)
                .zip(&child_sigs)
                .map(|((child, bound), child_sig)| WireOperand {
                    bound: bound.result_type(),
                    // BIGINT operands: the default layout.
                    layout: bound.physical_layout(),
                    declared: wire(child.get_field_type()),
                    node: operand_node(child, child_sig),
                })
                .collect();
            let function = bind_call(&WireCall {
                sig: &sig,
                result: wire(expr.get_field_type()),
                arguments: &operands,
                metadata: CallMetadata::Raw(expr.get_val()),
                explicit_cast_policy: None,
                parent,
            }, statement)
            .ok()?;
            let bound = BoundExpression::from_bound_call(function, children).ok()?;
            let result = bound.result_type();
            (result.sql_type.kind == SqlKind::Boolean && (!result.nullable || nullable))
                .then(|| (bound, expr.get_field_type().clone()))
        }
        _ => None,
    }
}

// Mark the physical slots an expression references.
fn reference(expr: &Expr, input: &[FieldType], dense: &mut [Option<usize>]) -> Option<()> {
    match expr.get_tp() {
        ExprType::ColumnRef => dense[column_slot(expr, input)?] = Some(0),
        _ => {
            for child in expr.get_children() {
                reference(child, input, dense)?;
            }
        }
    }
    Some(())
}

impl Plan {
    // Resolve every physical slot and return type before opening a fragment.
    pub(crate) fn bind(
        desc: &Projection,
        input: &[FieldType],
        quota: Arc<MemoryQuota>,
        statement: &StatementSettings,
    ) -> Option<Self> {
        if desc.get_exprs().is_empty() || desc.has_child() || !desc.get_rpn_exprs().is_empty() {
            return None;
        }
        // Keep the whole-schema eligibility gate, then import only the
        // physical operands this projection references.
        let types = input.iter().map(integer_type).collect::<Option<Vec<_>>>()?;
        let mut dense = vec![None; input.len()];
        for expr in desc.get_exprs() {
            reference(expr, input, &mut dense)?;
        }
        let mut slots = Vec::new();
        for (physical, position) in dense.iter_mut().enumerate() {
            if position.is_some() {
                *position = Some(slots.len());
                slots.push(physical);
            }
        }
        let input_names: Vec<_> = slots.iter().map(|slot| format!("col_{slot}")).collect();
        let fields: Vec<_> = slots
            .iter()
            .zip(&input_names)
            .map(|(&slot, name)| {
                let (sql_type, nullable) = types[slot];
                LogicalField {
                    id: slot as u64,
                    name,
                    sql_type,
                    nullable,
                }
            })
            .collect();
        let logical = LogicalSchema::new(&fields).ok()?;
        let (outputs, result): (Vec<_>, Vec<_>) = desc
            .get_exprs()
            .iter()
            .enumerate()
            .map(|(i, expr)| {
                let (bound, native) = bind_expr(expr, input, &dense, logical, None, statement)?;
                Some(((format!("out_{i}"), bound), native))
            })
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .unzip();
        let memory = crate::tiforth_memory::host_memory(quota);
        let pipe = ProjectionOperator::build_bound(&outputs, logical, memory.clone(), 0).ok()?;
        let arrow = fields
            .iter()
            .map(|f| {
                Some(Field::new(
                    f.name,
                    f.sql_type.arrow_data_type().ok()?,
                    f.nullable,
                ))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            input: Arc::new(Schema::new(arrow)),
            slots,
            result,
            pipe: super::BoundPipe::Projection(pipe),
            memory,
            typed: None,
            binary: None,
            dual_binary: None,
        })
    }
}
