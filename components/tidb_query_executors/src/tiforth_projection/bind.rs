// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema};
use tiforth_expression::BoundExpression;
use tiforth_functions::{scalar::SessionCapabilities, statement::StatementSettings};
use tiforth_host_binding::{CallMetadata, HostTree, NodeBinding, NodeKind, WireField};
use tiforth_operator::projection::Projection as ProjectionOperator;
use tiforth_types::{LogicalField, LogicalSchema, SqlKind};
use tipb::{Expr, ExprType, FieldType, Projection};

use crate::{
    tiforth_bigint::{column_slot, integer_type},
    tiforth_field::wire,
    tiforth_resolved::{host_binding, node_kind, scalar_sig},
};

pub(crate) struct Plan {
    pub(super) input: Arc<Schema>,
    pub(super) slots: Vec<usize>,
    pub(super) result: Vec<FieldType>,
    pub(crate) typed: Option<super::resolved::TypedInputs>,
    pub(super) pipe: super::BoundPipe,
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

    #[cfg(test)]
    fn on_attempt(&mut self, _: &'a Expr) {
        crate::tiforth_construction_test::catalog_call();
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

/// A call `Integers::on_bound` refuses whatever the catalog binds: every
/// entry of its signature returns a fixed result that is not BOOLEAN. The
/// Projection's integer plan then need not ask the catalog to bind it; the
/// resolved binder that runs next binds it once.
fn bound_non_boolean(expr: &Expr) -> bool {
    expr.get_tp() == ExprType::ScalarFunc
        && (host_binding().boolean_result(scalar_sig(expr)) == Some(false)
            || expr.get_children().iter().any(bound_non_boolean))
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

/// The decision of [`Plan::check`]: every refusal has run and every output is
/// bound against the imported columns. Nothing is named and nothing is
/// built.
pub(crate) struct Checked {
    slots: Vec<usize>,
    /// The imported columns; TiForth reads no input name.
    fields: Vec<LogicalField<'static>>,
    arrow_types: Vec<DataType>,
    outputs: Vec<BoundExpression>,
}

impl Plan {
    /// Resolve every physical slot and return type before opening a
    /// fragment: every refusal of the integer plan, those that allocate
    /// nothing first. [`Checked::build`] builds it.
    ///
    /// Allocates only the slot map and the bound trees the decision needs.
    pub(crate) fn check(
        desc: &Projection,
        input: &[FieldType],
        statement: &StatementSettings,
    ) -> Option<Checked> {
        let exprs = desc.get_exprs();
        if exprs.is_empty() || desc.has_child() || !desc.get_rpn_exprs().is_empty() {
            return None;
        }
        // Keep the whole-schema eligibility gate, then import only the
        // physical operands this projection references.
        if !input.iter().all(|field| integer_type(field).is_some()) {
            return None;
        }
        // The order before bind once checked eligibility after allocating
        // the imported columns, and let the catalog bind a call that cannot
        // return BOOLEAN.
        #[cfg(test)]
        let legacy = crate::tiforth_construction_test::legacy();
        #[cfg(not(test))]
        let legacy = false;
        if !legacy && !exprs.iter().all(|expr| eligible(expr, input)) {
            return None;
        }
        // `Integers::on_bound` refuses a call that cannot return BOOLEAN
        // only after the catalog has bound it.
        if !legacy && exprs.iter().any(bound_non_boolean) {
            return None;
        }
        #[cfg(test)]
        crate::tiforth_construction_test::plan_allocation();
        let mut dense = vec![None; input.len()];
        for expr in exprs {
            reference(expr, input, &mut dense)?;
        }
        let mut slots = Vec::new();
        for (physical, position) in dense.iter_mut().enumerate() {
            if position.is_some() {
                *position = Some(slots.len());
                slots.push(physical);
            }
        }
        let fields: Vec<_> = slots
            .iter()
            .map(|&slot| {
                let (sql_type, nullable) = integer_type(&input[slot])?;
                Some(LogicalField {
                    id: slot as u64,
                    name: "",
                    sql_type,
                    nullable,
                })
            })
            .collect::<Option<_>>()?;
        let logical = LogicalSchema::new(&fields).ok()?;
        let outputs = exprs
            .iter()
            .map(|expr| {
                if legacy && !eligible(expr, input) {
                    return None;
                }
                let mut tree = Integers {
                    input,
                    dense: &dense,
                    logical,
                };
                host_binding()
                    .bind_tree(&mut tree, expr, SessionCapabilities::default(), statement)
                    .ok()
            })
            .collect::<Option<Vec<_>>>()?;
        let arrow_types = fields
            .iter()
            .map(|f| f.sql_type.arrow_data_type().ok())
            .collect::<Option<Vec<_>>>()?;
        Some(Checked {
            slots,
            fields,
            arrow_types,
            outputs,
        })
    }
}

impl Checked {
    /// Build the chosen route. Names are made here, once. `None` only when
    /// the bound trees do not compile against the columns they were bound
    /// against, which [`Plan::check`] rules out.
    pub(crate) fn build(
        self,
        desc: &Projection,
        input: &[FieldType],
        quota: impl Into<crate::tiforth_memory::OperatorMemory>,
    ) -> Option<Plan> {
        #[cfg(test)]
        crate::tiforth_construction_test::projection_build();
        let result: Vec<_> = desc
            .get_exprs()
            .iter()
            .map(|expr| match expr.get_tp() {
                ExprType::ColumnRef => Some(input[column_slot(expr, input)?].clone()),
                _ => Some(expr.get_field_type().clone()),
            })
            .collect::<Option<_>>()?;
        let outputs: Vec<_> = self
            .outputs
            .into_iter()
            .enumerate()
            .map(|(i, bound)| (format!("out_{i}"), bound))
            .collect();
        let logical = LogicalSchema::new(&self.fields).ok()?;
        let memory = quota.into().host();
        let output_nullable: Vec<_> = result
            .iter()
            .map(|field| crate::tiforth_field::wire(field).declared_nullable())
            .collect();
        let pipe =
            ProjectionOperator::build_bound(&outputs, logical, memory, 0, &output_nullable).ok()?;
        let arrow: Vec<_> = self
            .slots
            .iter()
            .zip(&self.fields)
            .zip(self.arrow_types)
            .map(|((slot, f), data_type)| Field::new(format!("col_{slot}"), data_type, f.nullable))
            .collect();
        Some(Plan {
            input: Arc::new(Schema::new(arrow)),
            slots: self.slots,
            result,
            pipe: super::BoundPipe::Projection(pipe),
            typed: None,
        })
    }
}
