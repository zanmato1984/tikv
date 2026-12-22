// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::sync::Arc;

use arrow_schema::{Field, Schema};
use tiforth_expression::BoundExpression;
use tiforth_functions::{scalar::SessionCapabilities, statement::StatementSettings};
use tiforth_host_binding::{CallMetadata, HostTree, NodeBinding, NodeKind, WireField};
use tiforth_memory::HostMemory;
use tiforth_operator::projection::Projection as ProjectionOperator;
use tiforth_types::{LogicalField, LogicalSchema, SqlKind};
use tipb::{Expr, ExprType, FieldType, Projection};

use crate::{
    tiforth_bigint::{column_slot, integer_type},
    tiforth_field::wire,
    tiforth_resolved::{host_binding, node_kind},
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

/// Columns and calls without metadata over them, every node declared an
/// integer: the expressions this plan binds.
fn eligible(expr: &Expr, input: &[FieldType]) -> bool {
    integer_type(expr.get_field_type()).is_some()
        && match expr.get_tp() {
            ExprType::ColumnRef => column_slot(expr, input).is_some(),
            ExprType::ScalarFunc => {
                expr.get_val().is_empty()
                    && expr
                        .get_children()
                        .iter()
                        .all(|child| eligible(child, input))
            }
            _ => false,
        }
}

// Bind against the compact input layout: `dense[slot]` is the position of
// a referenced physical slot among the imported columns.
struct Integers<'a> {
    input: &'a [FieldType],
    dense: &'a [Option<usize>],
    logical: LogicalSchema<'a>,
}

impl<'a> HostTree for Integers<'a> {
    type Node = &'a Expr;
    /// Every refusal keeps the projection native.
    type Error = ();

    fn kind(&self, expr: &'a Expr) -> NodeKind {
        node_kind(expr)
    }

    fn child_count(&self, expr: &'a Expr) -> usize {
        expr.get_children().len()
    }

    fn child(&self, expr: &'a Expr, index: usize) -> &'a Expr {
        &expr.get_children()[index]
    }

    fn declared(&self, expr: &'a Expr) -> WireField<'_> {
        wire(expr.get_field_type())
    }

    fn metadata(&self, expr: &'a Expr) -> CallMetadata<'_> {
        CallMetadata::Raw(expr.get_val())
    }

    fn leaf(&mut self, expr: &'a Expr) -> Result<BoundExpression, ()> {
        let slot = column_slot(expr, self.input).ok_or(())?;
        BoundExpression::column(self.dense[slot].ok_or(())?, self.logical).map_err(|_| ())
    }

    fn on_bound(&mut self, expr: &'a Expr, bound: &NodeBinding) -> Result<(), ()> {
        // No session services in a coprocessor batch; each call returns a
        // Boolean at most as nullable as its declaration.
        let (_, nullable) = integer_type(expr.get_field_type()).ok_or(())?;
        let result = bound.call.result_type();
        let boolean = result.sql_type.kind == SqlKind::Boolean && (!result.nullable || nullable);
        (boolean && !bound.call.requirements().may_suspend())
            .then_some(())
            .ok_or(())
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
        quota: impl Into<crate::tiforth_memory::OperatorMemory>,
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
                if !eligible(expr, input) {
                    return None;
                }
                let mut tree = Integers {
                    input,
                    dense: &dense,
                    logical,
                };
                let bound = host_binding()
                    .bind_tree(&mut tree, expr, SessionCapabilities::default(), statement)
                    .ok()?;
                let native = match expr.get_tp() {
                    ExprType::ColumnRef => input[column_slot(expr, input)?].clone(),
                    _ => expr.get_field_type().clone(),
                };
                Some(((format!("out_{i}"), bound), native))
            })
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .unzip();
        let memory = quota.into().host();
        let output_nullable: Vec<_> = result
            .iter()
            .map(|field| crate::tiforth_field::wire(field).declared_nullable())
            .collect();
        let pipe =
            ProjectionOperator::build_bound(&outputs, logical, memory.clone(), 0, &output_nullable)
                .ok()?;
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
