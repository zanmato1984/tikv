// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::sync::Arc;

use arrow_schema::{Field, Schema};
use tiforth_expression::BoundExpression;
use tiforth_functions::scalar::bind_resolved_call;
use tiforth_memory::HostMemory;
use tiforth_operator::projection::Projection as ProjectionOperator;
use tiforth_types::{LogicalField, LogicalSchema, SqlKind};
use tikv_util::memory::MemoryQuota;
use tipb::{Expr, ExprType, FieldType, Projection};

use crate::tiforth_bigint::{column_slot, integer_type};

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
) -> Option<(BoundExpression, FieldType)> {
    let (sql_type, nullable) = integer_type(expr.get_field_type())?;
    match expr.get_tp() {
        ExprType::ColumnRef => {
            let slot = column_slot(expr, input)?;
            Some((
                BoundExpression::column(dense[slot]?, logical).ok()?,
                input[slot].clone(),
            ))
        }
        ExprType::ScalarFunc if expr.get_val().is_empty() => {
            let children = expr
                .get_children()
                .iter()
                .map(|child| bind_expr(child, input, dense, logical).map(|(bound, _)| bound))
                .collect::<Option<Vec<_>>>()?;
            let args: Vec<_> = children.iter().map(BoundExpression::result_type).collect();
            let name = format!("{:?}", expr.get_sig());
            let options = crate::tiforth_resolved::result_options(expr.get_sig(), sql_type);
            let function = bind_resolved_call(&name, &args, options).ok()?;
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
                let (bound, native) = bind_expr(expr, input, &dense, logical)?;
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
