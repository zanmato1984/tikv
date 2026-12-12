// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema};
use tiforth_expression::BoundExpression;
use tiforth_functions::scalar::ScalarFunction;
use tiforth_memory::HostMemory;
use tiforth_operator::projection::Projection as ProjectionOperator;
use tiforth_types::{LogicalField, LogicalSchema, SqlKind, SqlType};
use tikv_util::memory::MemoryQuota;
use tipb::{Expr, ExprType, FieldType, Projection, ScalarFuncSig};

use crate::tiforth_bigint::{column_offset, signed_type};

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

// Lower the native tree once. A post-order pass records validated physical
// operands while discovering the compact input layout. The next pass binds
// these already-resolved nodes with that layout; it never re-walks the DAG.
enum Node<'a> {
    Column(usize),
    Call(ScalarFunction, bool),
    Output(&'a FieldType),
}

fn lower<'a>(
    expr: &'a Expr,
    input: &'a [FieldType],
    types: &[(SqlType, bool)],
    dense: &mut [Option<usize>],
    nodes: &mut Vec<Node<'a>>,
) -> Option<&'a FieldType> {
    let declared = signed_type(expr.get_field_type())?;
    match expr.get_tp() {
        ExprType::ColumnRef => {
            let slot = column_offset(expr)?;
            if declared != *types.get(slot)? {
                return None;
            }
            dense[slot] = Some(0);
            nodes.push(Node::Column(slot));
            Some(&input[slot])
        }
        ExprType::ScalarFunc if expr.get_val().is_empty() => {
            let fun = match expr.get_sig() {
                ScalarFuncSig::LtInt => ScalarFunction::LtI64,
                ScalarFuncSig::LogicalAnd => ScalarFunction::And,
                _ => return None,
            };
            let [left, right] = expr.get_children() else {
                return None;
            };
            lower(left, input, types, dense, nodes)?;
            lower(right, input, types, dense, nodes)?;
            nodes.push(Node::Call(fun, declared.1));
            Some(expr.get_field_type())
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
        // Retain the original whole-schema eligibility gate, then adapt
        // only physical operands actually referenced by this projection.
        let types = input.iter().map(signed_type).collect::<Option<Vec<_>>>()?;
        let mut dense = vec![None; input.len()];
        let mut nodes = Vec::new();
        for expr in desc.get_exprs() {
            let native = lower(expr, input, &types, &mut dense, &mut nodes)?;
            nodes.push(Node::Output(native));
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
        let logical = LogicalSchema::new(&fields, [0; 32]).ok()?;
        let mut outputs = Vec::with_capacity(desc.get_exprs().len());
        let mut result = Vec::with_capacity(desc.get_exprs().len());
        let mut stack = Vec::new();
        for node in nodes {
            match node {
                Node::Column(slot) => {
                    stack.push(BoundExpression::column(dense[slot]?, logical).ok()?)
                }
                Node::Call(fun, nullable) => {
                    let right = stack.pop()?;
                    let left = stack.pop()?;
                    let bound = BoundExpression::call(fun, vec![left, right]).ok()?;
                    let ty = bound.result_type();
                    if ty.sql_type.kind != SqlKind::Boolean || (ty.nullable && !nullable) {
                        return None;
                    }
                    stack.push(bound);
                }
                Node::Output(native) => {
                    outputs.push((format!("out_{}", outputs.len()), stack.pop()?));
                    debug_assert!(stack.is_empty());
                    result.push(native.clone());
                }
            }
        }
        let memory = crate::tiforth_memory::host_memory(quota);
        let pipe = ProjectionOperator::build_bound(&outputs, logical, memory.clone(), 0).ok()?;
        let arrow = fields
            .iter()
            .map(|f| Field::new(f.name, DataType::Int64, f.nullable))
            .collect::<Vec<_>>();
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
