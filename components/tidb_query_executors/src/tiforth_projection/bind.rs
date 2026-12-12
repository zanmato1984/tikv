// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::sync::Arc;

use arrow_schema::{Field, Schema};
use broken_pipeline::traits::arrow::ArrowTypes;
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
    pub(super) result: Vec<FieldType>,
    pub(super) pipe: ProjectionOperator<ArrowTypes>,
    pub(super) memory: HostMemory,
}

fn bind_expr(
    expr: &Expr,
    input: &[FieldType],
    logical: LogicalSchema<'_>,
) -> Option<(BoundExpression, FieldType)> {
    let (sql_type, nullable) = integer_type(expr.get_field_type())?;
    match expr.get_tp() {
        ExprType::ColumnRef => {
            let slot = column_slot(expr, input)?;
            Some((
                BoundExpression::column(slot, logical).ok()?,
                input[slot].clone(),
            ))
        }
        ExprType::ScalarFunc if expr.get_val().is_empty() => {
            let children = expr
                .get_children()
                .iter()
                .map(|child| bind_expr(child, input, logical).map(|(bound, _)| bound))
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
        let input_names: Vec<_> = (0..input.len()).map(|i| format!("col_{i}")).collect();
        let fields = input
            .iter()
            .enumerate()
            .map(|(i, field)| {
                let (sql_type, nullable) = integer_type(field)?;
                Some(LogicalField {
                    id: i as u64,
                    name: &input_names[i],
                    sql_type,
                    nullable,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let logical = LogicalSchema::new(&fields, [0; 32]).ok()?;
        let (outputs, result): (Vec<_>, Vec<_>) = desc
            .get_exprs()
            .iter()
            .enumerate()
            .map(|(i, expr)| {
                let (bound, native) = bind_expr(expr, input, logical)?;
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
            result,
            pipe,
            memory,
        })
    }
}
