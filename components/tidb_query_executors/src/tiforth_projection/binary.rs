// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! A bound bytewise LOCATE(literal, column) over a unary table scan.
use std::sync::{Arc, OnceLock};

use arrow_array::ArrayRef;
use arrow_schema::{DataType, Field, Schema};
use tidb_query_common::Result;
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeFlag, FieldTypeTp,
    codec::{
        batch::LazyBatchColumn,
        data_type::{LogicalRows, VectorValue},
    },
    expr::{EvalConfig, EvalContext},
};
use tiforth_expression::{BoundExpression, RuntimeInputKind};
use tiforth_functions::{
    scalar::{BoundCall, ResultType, Scalar},
    statement::StatementSettings,
};
use tiforth_host_binding::{CallMetadata, ConstantKind, OperandNode, WireCall, WireOperand};
use tiforth_memory::HostMemory;
use tiforth_operator::{
    expression_program::ExpressionConfig, expression_step::ExpressionSchedule,
    projection::Projection as ProductProjection,
};
use tiforth_types::{
    ByteSemantics, LogicalField, LogicalSchema, PhysicalLayout, SqlKind, SqlType,
    mysql::FieldPurpose,
};
#[cfg(test)]
use tikv_util::memory::MemoryQuota;
use tipb::{Expr, ExprType, FieldType, Projection, ScalarFuncSig};

use super::{Plan, column_values::read_binary, diagnostic};
use crate::{
    tiforth_bigint::{column_offset, signed_type},
    tiforth_field::wire,
};

pub(crate) struct BinaryLocate {
    slot: usize,
    field: FieldType,
    binary: (SqlType, ByteSemantics),
    /// The request's statement snapshot the call binds under.
    statement: StatementSettings,
}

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

// The shared binding reads the call as the first request of a variant states
// it: the result declaration (whose collation selects LOCATE's comparison),
// the needle and haystack declarations, `Expr.val` and that request's
// statement. A variant is keyed only by the binary collation and haystack
// nullability, which is enough because `inspect` admits only a call with an
// empty `Expr.val`, a nullable signed BIGINT result under the haystack's
// collation (63 or -63) and needle and haystack declarations of that binary
// type; LOCATE reads nothing else of the statement. Dense column zero has the
// same type in each invocation of a variant. The physical column ID, bytes and
// memory registration belong to each request, which builds the product
// Projection from the shared bound call with its literal as runtime parameter
// 0.
struct Shape {
    ty: SqlType,
    call: BoundCall,
    needle: ResultType,
    input: Arc<Schema>,
}
impl Shape {
    fn get(
        binary: (SqlType, ByteSemantics),
        call: &Expr,
        statement: &StatementSettings,
        new_collation: bool,
        nullable: bool,
    ) -> Result<&'static Self> {
        // Only the inspected two-argument binary LOCATE has this cache.
        // Its binding is independent of the statement (including the time
        // zone). Revisit the key before admitting a statement-dependent
        // rule. The literal itself is supplied by each request.
        type Cached = OnceLock<std::result::Result<Shape, String>>;
        static SHAPES: [[Cached; 2]; 2] = [const { [const { OnceLock::new() }; 2] }; 2];
        SHAPES[usize::from(new_collation)][usize::from(nullable)]
            .get_or_init(|| Self::prepare(binary, call, statement, nullable))
            .as_ref()
            .map_err(diagnostic)
    }

    fn prepare(
        (ty, _): (SqlType, ByteSemantics),
        call: &Expr,
        statement: &StatementSettings,
        nullable: bool,
    ) -> std::result::Result<Self, String> {
        let needle = ResultType {
            sql_type: ty,
            nullable: false,
        };
        let [needle_expr, haystack_expr] = call.get_children() else {
            return Err("LOCATE takes a needle and a haystack".into());
        };
        let operands = [
            WireOperand {
                bound: needle,
                // The request's literal, bound as runtime parameter 0.
                layout: PhysicalLayout::Default,
                declared: wire(needle_expr.get_field_type()),
                node: OperandNode::Constant(ConstantKind::Other),
            },
            WireOperand {
                bound: ResultType {
                    sql_type: ty,
                    nullable,
                },
                layout: crate::tiforth_resolved::host_binding()
                    .column_layout(&wire(haystack_expr.get_field_type())),
                declared: wire(haystack_expr.get_field_type()),
                node: OperandNode::Column,
            },
        ];
        let call = crate::tiforth_resolved::bind_call(
            &WireCall {
                sig: crate::tiforth_resolved::scalar_sig(call),
                result: wire(call.get_field_type()),
                arguments: &operands,
                metadata: CallMetadata::Raw(call.get_val()),
                explicit_cast_policy: None,
                parent: None,
            },
            statement,
        )
        .map_err(|e| format!("{e:?}"))?;
        Ok(Self {
            ty,
            call,
            needle,
            input: Arc::new(Schema::new(vec![Field::new(
                "haystack",
                DataType::Binary,
                nullable,
            )])),
        })
    }
}

impl Shape {
    fn bind<T>(
        &self,
        literal: Vec<u8>,
        schema: LogicalSchema<'_>,
        memory: HostMemory,
        output_nullable: bool,
    ) -> Result<ProductProjection<T>> {
        locate_projection(
            self.call.clone(),
            self.needle,
            literal,
            schema,
            memory,
            ExpressionSchedule::default(),
            output_nullable,
        )
        .map_err(diagnostic)
    }
}

/// The product Projection of `call`(parameter 0, column 0) for one request:
/// the request's literal is the execution's only runtime parameter.
pub(crate) fn locate_projection<T>(
    call: BoundCall,
    needle: ResultType,
    literal: Vec<u8>,
    schema: LogicalSchema<'_>,
    memory: HostMemory,
    schedule: ExpressionSchedule,
    output_nullable: bool,
) -> std::result::Result<ProductProjection<T>, String> {
    let needle = BoundExpression::runtime_input(RuntimeInputKind::Parameter, 0, needle)
        .map_err(|e| format!("{e:?}"))?;
    let haystack = BoundExpression::column(0, schema).map_err(|e| format!("{e:?}"))?;
    let locate =
        BoundExpression::from_bound_call(call, [needle, haystack]).map_err(|e| format!("{e:?}"))?;
    let config = ExpressionConfig::default()
        .bindings(vec![Scalar::OwnedBytes(literal.into())], Vec::new())
        .schedule(schedule);
    ProductProjection::build_bound(
        &[("out_0".to_owned(), locate)],
        schema,
        memory,
        0,
        &[output_nullable],
    )
    .and_then(|pipe| pipe.with_config(config))
    .map_err(|e| e.to_string())
}

impl BinaryLocate {
    // All refusals occur while the native executor still owns the literal.
    pub(crate) fn inspect(
        desc: &Projection,
        input: &[FieldType],
        statement: &StatementSettings,
    ) -> Option<Self> {
        let [call] = desc.get_exprs() else {
            return None;
        };
        if desc.has_child()
            || !desc.get_rpn_exprs().is_empty()
            || call.get_tp() != ExprType::ScalarFunc
            || call.get_sig() != ScalarFuncSig::Locate2Args
            || !call.get_val().is_empty()
            || !signed_type(call.get_field_type())?.1
        {
            return None;
        }
        let [needle, haystack] = call.get_children() else {
            return None;
        };
        if needle.get_tp() != ExprType::Bytes || !needle.get_children().is_empty() {
            return None;
        }
        let binary = binary_field(needle.get_field_type())?;
        let slot = column_offset(haystack)?;
        let field = input.get(slot)?;
        let declared = haystack.get_field_type();
        if binary_field(field)? != binary
            || binary_field(declared)? != binary
            // The call's evaluation collation selects LOCATE's comparison.
            || call.get_field_type().get_collate() != field.get_collate()
            || declared.get_flen() != field.get_flen()
            || declared
                .as_accessor()
                .flag()
                .contains(FieldTypeFlag::NOT_NULL)
                != field.as_accessor().flag().contains(FieldTypeFlag::NOT_NULL)
        {
            return None;
        }
        Some(Self {
            slot,
            field: field.clone(),
            binary,
            statement: statement.clone(),
        })
    }

    pub(crate) fn build(
        self,
        mut desc: Projection,
        quota: impl Into<crate::tiforth_memory::OperatorMemory>,
        config: Arc<EvalConfig>,
    ) -> Result<Plan> {
        let nullable = !self
            .field
            .as_accessor()
            .flag()
            .contains(FieldTypeFlag::NOT_NULL);
        let shape = Shape::get(
            self.binary,
            &desc.get_exprs()[0],
            &self.statement,
            self.field.get_collate() < 0,
            nullable,
        )?;
        let call = &mut desc.mut_exprs()[0];
        let fields = [LogicalField {
            id: self.slot as u64,
            name: "haystack",
            sql_type: shape.ty,
            nullable,
        }];
        let schema = LogicalSchema::new(&fields).map_err(diagnostic)?;
        let literal = call.mut_children()[0].take_val();
        let memory = quota.into().host();
        let pipe = shape.bind(
            literal,
            schema,
            memory.clone(),
            wire(call.get_field_type()).declared_nullable(),
        )?;
        Ok(Plan {
            input: shape.input.clone(),
            slots: vec![self.slot],
            result: vec![call.take_field_type()],
            pipe: super::BoundPipe::Locate(pipe),
            memory,
            typed: None,
            dual_binary: None,
            binary: Some(Box::new(BinaryInput {
                field: self.field,
                ctx: EvalContext::new(config),
            })),
        })
    }
}

pub(super) struct BinaryInput {
    field: FieldType,
    ctx: EvalContext,
}

impl BinaryInput {
    pub(super) fn new(field: FieldType, config: Arc<EvalConfig>) -> Self {
        Self {
            field,
            ctx: EvalContext::new(config),
        }
    }

    pub(super) fn read(
        &mut self,
        column: &mut LazyBatchColumn,
        rows: &[usize],
        memory: &HostMemory,
    ) -> Result<ArrayRef> {
        column.ensure_decoded(&mut self.ctx, &self.field, LogicalRows::from_slice(rows))?;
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
            field: ty,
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
