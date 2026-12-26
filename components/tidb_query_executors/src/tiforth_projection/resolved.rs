// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Lower already-resolved tipb expressions to TiForth. Result fields are the
//! host's wire declarations and each column refers to the actual child slot.
use std::{
    borrow::Cow,
    sync::{Arc, Mutex},
};

use arrow_array::{
    ArrayRef, DurationNanosecondArray, Float64Array, PrimitiveArray, StructArray, UInt8Array,
    UInt64Array,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, FieldRef};
use codec::prelude::NumberDecoder;
use smallvec::SmallVec;
use tidb_query_common::{Result, error::Error};
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeTp,
    codec::{
        batch::LazyBatchColumn,
        data_type::{ChunkRef, LogicalRows, VectorValue},
        datum_codec::decode_int_datum,
        mysql::{
            Decimal, DecimalDecoder, Duration, MAX_FSP, Time, TimeType, VectorFloat32Decoder,
            check_fsp,
        },
    },
    expr::{Error as CodecError, EvalConfig, EvalContext, EvalWarnings},
};
use tiforth_collation::charset::CharsetCondition;
use tiforth_expression::BoundExpression;
#[cfg(test)]
use tiforth_functions::statement::StatementSettings;
use tiforth_functions::{
    cast::IntegerCondition,
    scalar::{ConditionLevel, KernelError, RegistryError, Scalar, SessionCapabilities},
};
#[cfg(all(test, feature = "testexport"))]
use tiforth_host_binding::NodeBinding;
use tiforth_host_binding::{
    CallMetadata, ConstantValue, Decline, HostTree, NodeKind, TreeError, WireField,
};
use tiforth_memory::{BitmapLayout, HostMemory, ScalarLayout, SiteId};
use tiforth_types::{
    DateTimeValue, DecimalIntermediateLayout, IntegerStorage, IntegerWord, LogicalField,
    LogicalSchema, PhysicalLayout, SqlKind, SqlType,
    binary_json::JsonEncoding,
    mysql::{FieldMetadata, FieldPurpose},
    statement::RenderedCondition,
};
use tipb::{Expr, ExprType, FieldType, Projection, ScalarFuncSig};

use super::{binary::BinaryInput, column_values, diagnostic};
use crate::{
    tiforth_field::{TIKV_CARRIERS, column_offset, wire},
    tiforth_resolved::{
        RequestStatement, attempt, host_binding, node_kind, record_decline, record_reason,
        unrenderable_call,
    },
    tiforth_scan::set_prefix,
};

/// Apply the shared wire field rules to a declaration this reader decodes.
fn field_metadata(f: &FieldType, purpose: FieldPurpose) -> Result<FieldMetadata> {
    let declared = wire(f);
    // Reader capabilities: the codes these typed inputs and literals decode.
    // `BoundInputs::new` declines an uncarried declaration before lowering.
    TIKV_CARRIERS.check(&declared).map_err(diagnostic)?;
    // The shared rules ignore a DATE precision, as Go does. TiKV's native
    // Time decoder still validates it with check_fsp, so keep that limit.
    if f.as_accessor().tp() == FieldTypeTp::Date {
        let fsp = i8::try_from(f.get_decimal()).map_err(diagnostic)?;
        check_fsp(fsp).map_err(|error| diagnostic(format!("{error:?}")))?;
    }
    declared.metadata(purpose).map_err(diagnostic)
}

/// ColumnRef is an offset. Both TiKV RPN ret_field_type and Go PBToExpr
/// read its type from the child schema, even if a producer attached a
/// placeholder type (e.g. Long on the name column of an index lookup).
/// Preserve an existing expression's collation mode when its ID matches
/// the scan column: a TableReader can carry the other framework sign.
fn input_field<'a>(expr: &'a Expr, native: &'a [FieldType]) -> &'a FieldType {
    let hint = expr.get_field_type();
    if expr.get_tp() != ExprType::ColumnRef {
        return hint;
    }
    let Some(field) = column_offset(expr).and_then(|slot| native.get(slot)) else {
        // referenced() reports malformed offsets and out-of-range slots.
        return hint;
    };
    if hint.get_collate() != field.get_collate()
        && hint.get_collate().unsigned_abs() == field.get_collate().unsigned_abs()
        && matches!((field_type(field), field_type(hint)), (Ok(a), Ok(b))
           if matches!((a.kind,b.kind), (SqlKind::Binary(x),SqlKind::Binary(y))
               if x.charset_id == y.charset_id && x.collation_id == y.collation_id))
    {
        return hint;
    }
    field
}

/// The first declaration, in the expressions or the scan columns they read,
/// that TiKV's data path does not carry.
fn uncarried(exprs: &[Expr], native: &[FieldType]) -> Option<Decline> {
    let mut pending: Vec<&Expr> = exprs.iter().collect();
    while let Some(expr) = pending.pop() {
        if let Err(decline) = TIKV_CARRIERS.check(&wire(input_field(expr, native))) {
            return Some(decline);
        }
        pending.extend(expr.get_children());
    }
    None
}

/// The SQL type of a stored column or an already materialized literal.
pub(crate) fn field_type(f: &FieldType) -> Result<SqlType> {
    field_metadata(f, FieldPurpose::InputColumn)?
        .sql_type()
        .map_err(diagnostic)
}

/// The SQL type of a conversion target or an expression result, whose values
/// TiForth would produce.
fn result_type(f: &FieldType) -> Result<SqlType> {
    field_metadata(f, FieldPurpose::Result)?
        .sql_type()
        .map_err(diagnostic)
}

#[cfg(test)]
mod tests {
    use codec::prelude::NumberEncoder;
    use protobuf::Message;

    use super::{
        Arc, EvalConfig, Expr, ExprType, FieldType, FieldTypeTp, ScalarFuncSig, SqlKind,
        field_type, requires_native_typed_value, result_type,
    };

    fn column(slot: i64, field: FieldType) -> Expr {
        let mut offset = Vec::new();
        offset.write_i64(slot).unwrap();
        let mut column = Expr::default();
        column.set_tp(ExprType::ColumnRef);
        column.set_val(offset);
        column.set_field_type(field);
        column
    }

    fn call(sig: ScalarFuncSig, result: FieldType, children: Vec<Expr>) -> Expr {
        let mut call = Expr::default();
        call.set_tp(ExprType::ScalarFunc);
        call.set_sig(sig);
        call.set_field_type(result);
        call.set_children(children.into());
        call
    }

    // FLOAT(7,2), DOUBLE UNSIGNED and DECIMAL(10,2) UNSIGNED, as TiDB sends them.
    fn rewritten_declarations() -> [FieldType; 3] {
        use tidb_query_datatype::FieldTypeFlag;
        let mut float = FieldType::from(FieldTypeTp::Float);
        float.set_flen(7);
        float.set_decimal(2);
        let mut double = FieldType::from(FieldTypeTp::Double);
        double.set_flag(FieldTypeFlag::UNSIGNED.bits());
        let mut decimal = FieldType::from(FieldTypeTp::NewDecimal);
        decimal.set_flen(10);
        decimal.set_decimal(2);
        decimal.set_flag(FieldTypeFlag::UNSIGNED.bits());
        [float, double, decimal]
    }

    #[test]
    fn rewritten_real_and_decimal_declarations_read_but_never_produce() {
        let config = Arc::new(EvalConfig::default());
        for field in rewritten_declarations() {
            assert!(field_type(&field).is_ok(), "{field:?}");
            assert!(result_type(&field).is_err(), "{field:?}");
            // A stored column with these declarations stays delegated.
            assert!(!requires_native_typed_value(
                &[column(0, field.clone())],
                std::slice::from_ref(&field),
                &config,
            ));
            // TiForth would produce a value of this declaration: stay native.
            let mut bigint = FieldType::from(FieldTypeTp::LongLong);
            bigint.set_flen(20);
            let produced = call(
                ScalarFuncSig::CastIntAsReal,
                field.clone(),
                vec![column(0, bigint.clone())],
            );
            assert!(requires_native_typed_value(&[produced], &[bigint], &config));
        }
    }

    #[test]
    fn float_argument_to_cast_real_as_string_is_native_before_binding() {
        // Go formats castRealAsString by the source type; TiForth binds only
        // CastDoubleAsBytes. See
        // docs/mysql-field-mapping.md#input-real-and-decimal-attributes.
        let config = Arc::new(EvalConfig::default());
        let mut text = FieldType::from(FieldTypeTp::VarString);
        text.set_flen(-1);
        text.set_collate(-63);
        text.set_charset("binary".into());
        for (source, native) in [(FieldTypeTp::Float, true), (FieldTypeTp::Double, false)] {
            let field = FieldType::from(source);
            let cast = call(
                ScalarFuncSig::CastRealAsString,
                text.clone(),
                vec![column(0, field.clone())],
            );
            assert_eq!(
                requires_native_typed_value(&[cast], &[field], &config),
                native,
                "{source:?}"
            );
        }
    }

    #[test]
    fn declared_not_null_sum_over_a_nullable_column_stays_native() {
        // Go 455ad14a declares COUNT(*) + 1 NOT NULL because COUNT is NOT NULL
        // (typeInfer4Count). The shared binding takes each column's
        // nullability from its declaration and refuses a NOT NULL result it
        // cannot prove: the same PlusInt over a nullable column stays native.
        use tidb_query_datatype::FieldTypeFlag;

        let config = Arc::new(EvalConfig::default());
        let go = |width, flags: FieldTypeFlag| {
            let mut field = FieldType::from(FieldTypeTp::LongLong);
            field.set_flen(width);
            field.set_flag((flags | FieldTypeFlag::BINARY).bits());
            field.set_collate(-63);
            field.set_charset("binary".into());
            field
        };
        let mut one = Expr::default();
        one.set_tp(ExprType::Int64);
        one.mut_val().write_i64(1).unwrap();
        one.set_field_type(go(1, FieldTypeFlag::NOT_NULL));
        for (source, binds) in [
            (FieldTypeFlag::NOT_NULL, true),
            (FieldTypeFlag::empty(), false),
        ] {
            let source = go(21, source);
            let plus = call(
                ScalarFuncSig::PlusInt,
                go(20, FieldTypeFlag::NOT_NULL),
                vec![column(0, source.clone()), one.clone()],
            );
            let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
            let bound = super::BoundInputs::new(
                &[plus],
                &[source.clone()],
                config.clone(),
                &settings,
                "plus-not-null",
                false,
            )
            .unwrap();
            assert_eq!(bound.is_some(), binds, "{:?}", source.get_flag());
        }
    }

    #[test]
    fn paged_predicate_binds_only_the_physical_operand() {
        let mut config = EvalConfig::default();
        config.paging_size = Some(128);
        let mut bigint = FieldType::from(FieldTypeTp::LongLong);
        bigint.set_flen(20);
        let plus = call(
            ScalarFuncSig::PlusInt,
            bigint.clone(),
            vec![column(0, bigint.clone()), column(0, bigint.clone())],
        );
        let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
        let inputs = super::BoundInputs::new(
            &[plus],
            &[bigint],
            Arc::new(config),
            &settings,
            "paging-order",
            true,
        )
        .unwrap()
        .unwrap();
        // BP carries the traversal separately. The predicate still reports
        // overflow, but it reads one column without a synthetic row ordinal.
        assert!(inputs.bound[0].may_report());
        assert_eq!(inputs.slots(), &[0]);
    }

    /// TK-1: the bindings of one request share the context the first one
    /// validated; the request builds one.
    #[test]
    fn bindings_of_one_request_share_its_statement_context() {
        let config = Arc::new(EvalConfig::default());
        let mut bigint = FieldType::from(FieldTypeTp::LongLong);
        bigint.set_flen(20);
        let plus = call(
            ScalarFuncSig::PlusInt,
            bigint.clone(),
            vec![column(0, bigint.clone()), column(1, bigint.clone())],
        );
        let native = [bigint.clone(), bigint];
        let statement = crate::tiforth_resolved::RequestStatement::new(
            crate::tiforth_resolved::statement_settings(&config).unwrap(),
        );
        crate::tiforth_construction_test::take();
        for _ in 0..2 {
            super::BoundInputs::bind(
                std::slice::from_ref(&plus),
                &native,
                config.clone(),
                &statement,
                "one-context",
                false,
            )
            .unwrap()
            .into_option()
            .unwrap();
        }
        assert_eq!(crate::tiforth_construction_test::take().contexts, 1);
    }

    /// The stages of a segment share one column list in the order of first
    /// use: ascending offsets within one expression, no column twice, and no
    /// column moved by a later stage or left behind by a refused one.
    #[test]
    fn stages_append_only_the_columns_they_use_first() {
        use super::{Binding, InputColumns, Role, Scope};

        let config = Arc::new(EvalConfig::default());
        let mut bigint = FieldType::from(FieldTypeTp::LongLong);
        bigint.set_flen(20);
        let native = vec![bigint.clone(); 4];
        let plus = |left, right| {
            call(
                ScalarFuncSig::PlusInt,
                bigint.clone(),
                vec![column(left, bigint.clone()), column(right, bigint.clone())],
            )
        };
        let statement = crate::tiforth_resolved::RequestStatement::new(
            crate::tiforth_resolved::statement_settings(&config).unwrap(),
        );
        // The child of these executors moved slots 3, 2, 1 and 0 to 0..4.
        let scope = Scope {
            native: &native,
            aliases: Some(&[3, 2, 1, 0]),
            upstream: None,
            config: &config,
            statement: &statement,
            id: "first-use",
        };
        let mut inputs = InputColumns::default();
        let mut slots = |exprs: &[Expr]| {
            let bound = inputs.bind(exprs, &scope, Role::Output).unwrap();
            let slots: Vec<_> = inputs.columns.iter().map(|c| c.slot).collect();
            (matches!(bound, Binding::Bound(_)), slots)
        };
        assert_eq!(slots(&[plus(2, 0)]), (true, vec![3, 1]));
        let refused = call(
            ScalarFuncSig::Uuid,
            bigint.clone(),
            vec![column(3, bigint.clone())],
        );
        assert_eq!(slots(&[refused]), (false, vec![3, 1]));
        assert_eq!(
            slots(&[plus(0, 1), column(2, bigint.clone())]),
            (true, vec![3, 1, 2])
        );
    }

    #[test]
    fn resolve_reference_from_child_and_omitted_string_collation_from_go() {
        let mut name = FieldType::from(FieldTypeTp::VarString);
        name.set_flen(32);
        let mut id = FieldType::from(FieldTypeTp::LongLong);
        id.set_flen(20);
        let child = [id.clone(), name.clone()];
        let hint = FieldType::from(FieldTypeTp::Long);
        let config = Arc::new(EvalConfig::default());
        let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
        let mut literal = Expr::default();
        literal.set_tp(ExprType::String);
        literal.set_field_type(name.clone());
        literal.set_val(b"2".to_vec());
        let cast = call(ScalarFuncSig::CastStringAsInt, id.clone(), vec![literal]);
        let exprs = [column(0, hint.clone()), column(1, hint), cast];
        let bound =
            super::BoundInputs::new(&exprs, &child, config, &settings, "placeholder", false)
                .unwrap()
                .unwrap();
        assert_eq!(bound.inputs.columns[0].declared, field_type(&id).unwrap());
        name.set_collate(46);
        assert_eq!(bound.inputs.columns[1].declared, field_type(&name).unwrap());
        name.set_collate(-46);
        assert_ne!(bound.inputs.columns[1].declared, field_type(&name).unwrap());
        name.set_collate(-9999);
        assert!(field_type(&name).is_err());
    }

    #[test]
    fn temporal_field_precision_matches_tikv() {
        use FieldTypeTp::{Date, DateTime, Duration, Timestamp};

        let config = Arc::new(EvalConfig::default());
        for native in [Date, DateTime, Timestamp, Duration] {
            for (decimal, expected_fsp) in [
                (-1, Some(0)),
                (0, Some(0)),
                (6, Some(6)),
                (-2, None),
                (7, None),
            ] {
                let mut field = FieldType::from(native);
                field.set_decimal(decimal);
                let encoded = field.write_to_bytes().unwrap();
                let decoded: FieldType = protobuf::parse_from_bytes(&encoded).unwrap();
                assert_eq!(decoded.get_decimal(), decimal);
                let logical = field_type(&decoded);
                let mut valid = decoded.clone();
                valid.set_decimal(0);
                let mut offset = Vec::new();
                offset.write_i64(0).unwrap();
                let mut column = Expr::default();
                column.set_tp(ExprType::ColumnRef);
                column.set_val(offset);
                column.set_field_type(decoded.clone());
                assert_eq!(
                    requires_native_typed_value(
                        std::slice::from_ref(&column),
                        std::slice::from_ref(&valid),
                        &config,
                    ),
                    expected_fsp.is_none(),
                    "{native:?} expression decimal={decimal}"
                );
                column.set_field_type(valid);
                assert_eq!(
                    requires_native_typed_value(&[column], &[decoded], &config),
                    expected_fsp.is_none(),
                    "{native:?} source decimal={decimal}"
                );
                let Some(fsp) = expected_fsp else {
                    assert!(logical.is_err(), "{native:?} decimal={decimal}");
                    continue;
                };
                let expected = match native {
                    Date => SqlKind::Date,
                    DateTime => SqlKind::DateTime { fsp },
                    Timestamp => SqlKind::Timestamp { fsp },
                    Duration => SqlKind::Duration { fsp },
                    _ => unreachable!(),
                };
                assert_eq!(logical.unwrap().kind, expected, "decimal={decimal}");
            }
        }
    }
}

/// A decoded native civil value as TiForth's civil cell: the import of a
/// native column, and the scan's decode (`tiforth_scan`).
pub(crate) fn civil_time(mut time: Time, context: &mut EvalContext) -> Result<DateTimeValue> {
    // A native IF may return a DATETIME(0) value under a DATETIME(6)
    // declaration. Keep the original cell tag before packing session time:
    // the native decoder has already converted TIMESTAMP from UTC.
    let fsp = time.fsp();
    let kind = match time.get_time_type() {
        TimeType::Date => SqlKind::Date,
        TimeType::DateTime => SqlKind::DateTime { fsp },
        TimeType::Timestamp => {
            time.set_time_type(TimeType::DateTime)?;
            SqlKind::Timestamp { fsp }
        }
    };
    DateTimeValue::from_cell(time.to_packed_u64(context)?, kind).map_err(diagnostic)
}

fn typed_literal(expr: &Expr, context: &mut EvalContext) -> Result<BoundExpression> {
    let field = expr.get_field_type();
    let ty = field_type(field)?;
    let mut v = expr.get_val();
    let scalar = match expr.get_tp() {
        ExprType::Float32 | ExprType::Float64 => {
            // TiKV decodes either protobuf tag as Real. Go FLOAT literals
            // were widened on the wire. Keep native execution if a caller
            // labels a value FLOAT that would change when narrowed.
            let value = v.read_f64().map_err(diagnostic)?;
            match ty.kind {
                SqlKind::Float32 if value.is_nan() => Scalar::TypedNull(ty),
                SqlKind::Float32 if f64::from(value as f32) == value => Scalar::F32(value as f32),
                SqlKind::Float64 => Scalar::F64((!value.is_nan()).then_some(value)),
                _ => return Err(diagnostic("real literal does not fit its declaration")),
            }
        }
        ExprType::MysqlTime => {
            let packed = v.read_u64().map_err(diagnostic)?;
            let time = Time::from_packed_u64(
                context,
                packed,
                field.as_accessor().tp().try_into()?,
                field.get_decimal() as i8,
            )?;
            let time = civil_time(time, context)?;
            match ty.kind {
                SqlKind::Date => Scalar::Date(time),
                SqlKind::DateTime { .. } => Scalar::DateTime(Some(time)),
                SqlKind::Timestamp { .. } => Scalar::Timestamp(time),
                _ => {
                    return Err(diagnostic(
                        "temporal literal lacks a date or timestamp declaration",
                    ));
                }
            }
        }
        ExprType::MysqlDuration => {
            let SqlKind::Duration { fsp } = ty.kind else {
                return Err(diagnostic("duration literal lacks a TIME declaration"));
            };
            let duration = Duration::from_nanos(v.read_i64().map_err(diagnostic)?, MAX_FSP)?;
            Scalar::Duration {
                nanoseconds: duration.to_nanos(),
                fsp: fsp as u8,
            }
        }
        ExprType::TiDbVectorFloat32 => {
            let encoded = v;
            v.read_vector_float32_ref().map_err(diagnostic)?;
            let consumed = &encoded[..encoded.len() - v.len()];
            let lanes = consumed
                .get(std::mem::size_of::<u32>()..)
                .unwrap_or_default();
            let values = lanes
                .chunks_exact(std::mem::size_of::<f32>())
                .map(|lane| f32::from_le_bytes(lane.try_into().expect("f32 width")))
                .collect::<Vec<_>>();
            Scalar::OwnedVectorFloat32(values.into())
        }
        _ => return Err(diagnostic("unexpected typed literal")),
    };
    BoundExpression::literal(ty, scalar).map_err(|error| diagnostic(format!("{error:?}")))
}

/// Carry the first decisive binding refusal through to executor construction.
/// No refusal is counted as a successful native open here.
pub(crate) enum Binding<T> {
    Bound(T),
    Native(Cow<'static, str>),
}

impl<T> Binding<T> {
    #[cfg(test)]
    pub(crate) fn into_option(self) -> Option<T> {
        match self {
            Self::Bound(value) => Some(value),
            Self::Native(_) => None,
        }
    }
}

enum LowerError {
    CatalogDeclined(Cow<'static, str>),
    Invalid(Error),
}

impl From<Error> for LowerError {
    fn from(error: Error) -> Self {
        Self::Invalid(error)
    }
}

type LowerResult<T> = std::result::Result<T, LowerError>;

struct Lowering<'a> {
    scope: &'a Scope<'a>,
    context: EvalContext,
}

/// Bind one resolved expression with the shared tree walk; a Selection
/// condition (`predicate`) also takes the SQL truth rule.
fn lower(
    expr: &Expr,
    input: LogicalSchema<'_>,
    columns: &[InputColumn],
    predicate: bool,
    lowering: &mut Lowering<'_>,
) -> LowerResult<BoundExpression> {
    call_declarations(expr)?;
    let id = lowering.scope.id;
    let statement = lowering.scope.statement.settings();
    if let Some(sig) = unrenderable_call(expr) {
        attempt(id);
        record_reason(id, || format!("TiKV cannot render the failures of {sig}"));
        return Err(LowerError::CatalogDeclined("K14".into()));
    }
    let mut tree = Resolved {
        input,
        columns,
        lowering,
    };
    // TiKV offers no session services in a coprocessor batch.
    let services = SessionCapabilities::default();
    let bound = if predicate {
        host_binding().bind_predicate(&mut tree, expr, services, statement)
    } else {
        host_binding().bind_tree(&mut tree, expr, services, statement)
    };
    bound.map_err(|error| match error {
        // `on_decline` recorded the reason: the plan stays native.
        TreeError::Declined(Decline::Catalog(RegistryError::Unregistered(name))) => {
            LowerError::CatalogDeclined(format!("unregistered:{name}").into())
        }
        TreeError::Declined(_) => LowerError::CatalogDeclined("K15".into()),
        TreeError::Host(error) => LowerError::Invalid(error),
        // The bound call did not take its operands, or the predicate has no
        // SQL truth.
        TreeError::Expression(error) => diagnostic(format!("{error:?}")).into(),
    })
}

/// Each call's declared result, in preorder, before any operand binds: a
/// declaration TiForth cannot produce is the request's error. A leaf checks
/// its declaration as it converts.
fn call_declarations(expr: &Expr) -> Result<()> {
    if expr.get_tp() == ExprType::ScalarFunc {
        result_type(expr.get_field_type())?;
    }
    expr.get_children().iter().try_for_each(call_declarations)
}

/// One resolved expression as the shared walk reads it: columns and literals
/// are TiKV's leaves, and each call binds as the plan states it.
struct Resolved<'a, 'schema> {
    input: LogicalSchema<'a>,
    columns: &'a [InputColumn],
    lowering: &'a mut Lowering<'schema>,
}

impl<'a, 'schema: 'a> HostTree for Resolved<'a, 'schema> {
    type Node = &'a Expr;
    type Error = Error;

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
        wire(input_field(expr, self.lowering.scope.native))
    }

    fn metadata(&self, expr: &'a Expr) -> CallMetadata<'_> {
        CallMetadata::Raw(expr.get_val())
    }

    fn leaf(&mut self, expr: &'a Expr) -> Result<BoundExpression> {
        leaf(
            expr,
            self.input,
            self.columns,
            self.lowering.scope,
            &mut self.lowering.context,
        )
    }

    fn constant_value(&self, expr: &'a Expr) -> Option<ConstantValue> {
        let mut value = expr.get_val();
        match expr.get_tp() {
            ExprType::Int64 => value.read_i64().ok().map(ConstantValue::Int64),
            ExprType::Uint64 => value.read_u64().ok().map(ConstantValue::Uint64),
            // The wire carries a FLOAT as its 8-byte double.
            ExprType::Float32 => value
                .read_f64()
                .ok()
                .map(|v| ConstantValue::Float32(v as f32)),
            ExprType::Float64 => value.read_f64().ok().map(ConstantValue::Float64),
            ExprType::MysqlDecimal => value
                .read_decimal()
                .ok()
                .map(|decimal| ConstantValue::Decimal(Arc::new(decimal))),
            ExprType::Null => Some(ConstantValue::Null),
            _ => None,
        }
    }

    fn on_attempt(&mut self, _: &'a Expr) {
        #[cfg(test)]
        crate::tiforth_construction_test::catalog_call();
        attempt(self.lowering.scope.id);
    }

    fn on_decline(&mut self, _: &'a Expr, decline: &Decline) {
        record_decline(self.lowering.scope.id, decline);
    }

    #[cfg(all(test, feature = "testexport"))]
    fn on_bound(&mut self, node: &'a Expr, bound: &NodeBinding) -> Result<()> {
        if let Some(observer) = crate::tiforth_projection_test::lookup(self.lowering.scope.id) {
            let mut trace = observer.lock().unwrap();
            trace.resolved_calls.push(node.get_sig());
            let arguments = bound.call.argument_types().iter();
            trace.resolved_arguments.push((
                node.get_sig(),
                arguments
                    .map(|argument| match argument.sql_type.kind {
                        SqlKind::Signed {
                            original_bits: 64, ..
                        } => "Int64".to_owned(),
                        SqlKind::Unsigned {
                            original_bits: 64, ..
                        } => "UInt64".to_owned(),
                        SqlKind::Boolean => "Boolean".to_owned(),
                        kind => format!("{kind:?}"),
                    })
                    .collect(),
            ));
        }
        Ok(())
    }
}

/// A column or literal of a resolved expression.
fn leaf(
    expr: &Expr,
    input: LogicalSchema<'_>,
    columns: &[InputColumn],
    scope: &Scope<'_>,
    context: &mut EvalContext,
) -> Result<BoundExpression> {
    let ty = field_type(input_field(expr, scope.native))?;
    let mut v = expr.get_val();
    match expr.get_tp() {
        ExprType::ColumnRef => {
            let slot = column_offset(expr)
                .and_then(|slot| scope.physical(slot))
                .and_then(|slot| position(columns, slot, ty))
                .ok_or_else(|| diagnostic("unknown resolved column slot"))?;
            BoundExpression::column(slot, input).map_err(|e| diagnostic(format!("{e:?}")))
        }
        ExprType::String | ExprType::Bytes => {
            BoundExpression::owned_bytes_literal(ty, Some(v.to_vec()))
                .map_err(|e| diagnostic(format!("{e:?}")))
        }
        ExprType::Int64 => BoundExpression::literal(
            ty,
            Scalar::I64(Some(
                v.read_i64().map_err(|e| diagnostic(format!("{e:?}")))?,
            )),
        )
        .map_err(|e| diagnostic(format!("{e:?}"))),
        ExprType::Uint64 => BoundExpression::literal(
            ty,
            Scalar::U64(Some(
                v.read_u64().map_err(|e| diagnostic(format!("{e:?}")))?,
            )),
        )
        .map_err(|e| diagnostic(format!("{e:?}"))),
        ExprType::Float32
        | ExprType::Float64
        | ExprType::MysqlTime
        | ExprType::MysqlDuration
        | ExprType::TiDbVectorFloat32 => typed_literal(expr, context),
        ExprType::MysqlDecimal => {
            let decimal = go_decimal_constant(v.read_decimal().map_err(diagnostic)?, expr)
                .ok_or_else(|| diagnostic("DECIMAL literal cannot reach its declared scale"))?;
            let SqlKind::Decimal { precision, scale } = ty.kind else {
                return Err(diagnostic("DECIMAL literal lacks a DECIMAL declaration"));
            };
            let value = match column_values::fitted_coefficient(&decimal, precision, scale) {
                Some(coefficient) => Scalar::Decimal { coefficient, scale },
                None => Scalar::DecimalIntermediate(column_values::working_decimal(&decimal)?),
            };
            BoundExpression::literal(ty, value).map_err(|e| diagnostic(format!("{e:?}")))
        }
        ExprType::MysqlJson => {
            let encoded = v;
            crate::tiforth_scan::read_json(&mut v)
                .ok_or_else(|| diagnostic("malformed JSON literal"))?;
            // The native compiler consumes a single value from the wire payload.
            let value = &encoded[..encoded.len() - v.len()];
            BoundExpression::owned_json_literal(ty, value.to_vec())
                .map_err(|e| diagnostic(format!("{e:?}")))
        }
        ExprType::Null => {
            let value = match ty.kind {
                SqlKind::Signed { .. } => Scalar::I64(None),
                SqlKind::Unsigned { .. } => Scalar::U64(None),
                SqlKind::Binary(_) => Scalar::Bytes(None),
                SqlKind::DateTime { .. } => Scalar::DateTime(None),
                SqlKind::Float64 => Scalar::F64(None),
                SqlKind::Decimal { .. }
                | SqlKind::Json(_)
                | SqlKind::Float32
                | SqlKind::Date
                | SqlKind::Timestamp { .. }
                | SqlKind::Duration { .. }
                | SqlKind::VectorFloat32 { .. } => Scalar::TypedNull(ty),
                _ => return Err(diagnostic("unrepresentable null")),
            };
            BoundExpression::literal(ty, value).map_err(|e| diagnostic(format!("{e:?}")))
        }
        other => Err(diagnostic(format!("unrepresentable literal {other:?}"))),
    }
}

/// Each bound input can outlive many pages. A clean input needs no
/// warning buffer, even when the statement allows many warnings.
pub(crate) fn input_context(cfg: Arc<EvalConfig>) -> EvalContext {
    EvalContext {
        warnings: cfg.empty_warnings(),
        cfg,
    }
}

fn drain_warnings(from: &mut EvalWarnings, to: &mut EvalWarnings) {
    if from.warning_cnt == 0 {
        return;
    }
    to.merge(from);
    // merge leaves the source count intact, and can leave details too
    // when the destination is full. Never report this page twice.
    from.warning_cnt = 0;
    from.warnings.clear();
}

#[test]
fn input_warnings_allocate_on_demand_and_drain_once_per_page() {
    for limit in [0, 1, 3, 8] {
        let mut cfg = EvalConfig::default();
        cfg.set_max_warning_cnt(limit);
        let cfg = Arc::new(cfg);
        let mut input = input_context(cfg.clone());
        let mut result = cfg.empty_warnings();
        let mut native = EvalContext::new(cfg.clone());
        let mut expected = cfg.new_eval_warnings();
        for _ in 0..3 {
            drain_warnings(&mut input.warnings, &mut result);
            assert_eq!(input.warnings.warnings.capacity(), 0);
            assert_eq!(result.warnings.capacity(), 0);
        }
        for page in [["1x", "x"], ["bad", "again"]] {
            for value in page {
                for ctx in [&mut input, &mut native] {
                    ctx.warnings
                        .append_warning(CodecError::truncated_wrong_val("INTEGER", value));
                }
            }
            expected.merge(&mut native.take_warnings());
            drain_warnings(&mut input.warnings, &mut result);
            assert_eq!(input.warnings.warning_cnt, 0);
            assert!(input.warnings.warnings.is_empty());
            drain_warnings(&mut input.warnings, &mut result);
            assert_eq!(result.warning_cnt, expected.warning_cnt);
            assert_eq!(result.warnings, expected.warnings);
            if limit == 0 {
                assert_eq!(input.warnings.warnings.capacity(), 0);
                assert_eq!(result.warnings.capacity(), 0);
            }
        }
    }
}

/// The SQL conditions the programs of a fragment report for one source page.
pub(crate) struct Conditions {
    warnings: EvalWarnings,
    error: Option<CodecError>,
}

impl Conditions {
    pub(crate) fn new(config: &EvalConfig) -> Self {
        Self {
            warnings: config.empty_warnings(),
            error: None,
        }
    }

    pub(crate) fn take_error(&mut self) -> Option<Error> {
        self.error.take().map(Into::into)
    }

    pub(crate) fn take_warnings(&mut self, warnings: &mut EvalWarnings) {
        drain_warnings(&mut self.warnings, warnings);
    }

    fn report(&mut self, level: ConditionLevel, error: CodecError) {
        match level {
            ConditionLevel::Warning => self.warnings.append_warning(error),
            ConditionLevel::Error => self.error = Some(error),
        }
    }
}

/// Take one condition a program reports into `conditions`. `observe` returns
/// the trace of the executor whose stage reports it.
pub(crate) fn report(
    conditions: &Mutex<Conditions>,
    level: ConditionLevel,
    report: RenderedCondition<'_>,
    #[cfg(feature = "testexport")] observer: Option<&crate::tiforth_projection_test::Observer>,
) -> std::result::Result<(), KernelError> {
    let error = render(report).ok_or(KernelError::TypeMismatch)?;
    #[cfg(feature = "testexport")]
    if let Some(watch) = observer {
        if let Some((message, code)) = error.evaluation_message() {
            let state = std::str::from_utf8(&report.template.sqlstate)
                .map_err(|_| KernelError::TypeMismatch)?;
            static SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let order = SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            watch.lock().unwrap().sql_conditions.push((
                order,
                format!("{level:?}"),
                code,
                state.to_owned(),
                message.to_owned(),
                report.byte_args.iter().map(|arg| arg.to_vec()).collect(),
            ));
        }
    }
    conditions.lock().unwrap().report(level, error);
    Ok(())
}

fn render(report: RenderedCondition<'_>) -> Option<CodecError> {
    if tiforth_functions::scalar::decimal_overflow().with_rendered(|overflow| report == overflow) {
        return Some(CodecError::overflow("", ""));
    }
    // The string cast family reports character lengths. A DATETIME(6)
    // can take 26 characters, beyond the width of decimal integer text.
    if report.template.mysql_code == 1406 {
        let [field, len] = report.template.signed_args;
        if report.template.template_id != 1406
            || report.template.sqlstate != *b"22001"
            || !report.byte_args.is_empty()
            || !(0..len).contains(&field)
        {
            return None;
        }
        return Some(CodecError::tiforth_sql_condition(
            1406,
            format!("Data Too Long, field len {field}, data len {len}").into_bytes(),
        ));
    }
    // CONCAT over max_allowed_packet: 1301 with Go's text, a warning or the
    // statement's error (#refine:#76).
    if let Some(overflow) = tiforth_functions::scalar::AllowedPacketOverflow::from_report(report) {
        return Some(CodecError::tiforth_sql_condition(
            i32::from(report.template.mysql_code),
            overflow.message(),
        ));
    }
    let message = if let Some(integer) = IntegerCondition::from_report(report) {
        match integer {
            IntegerCondition::Truncated(bytes) => [
                b"Truncated incorrect INTEGER value: '".as_slice(),
                bytes,
                b"'",
            ]
            .concat(),
            IntegerCondition::OutOfRange { unsigned, prefix } => {
                let tp = if unsigned {
                    b"BIGINT UNSIGNED".as_slice()
                } else {
                    b"BIGINT".as_slice()
                };
                [tp, b" value is out of range in '", prefix, b"'"].concat()
            }
            IntegerCondition::SignedComplement => {
                b"Cast to signed converted positive out-of-range integer to its negative complement"
                    .to_vec()
            }
        }
    } else if let Some(numeric) = tiforth_functions::cast::NumericCondition::from_report(report) {
        numeric.message()
    } else {
        match CharsetCondition::from_report(report)? {
            CharsetCondition::CannotConvert { value, from, to } => [
                b"Cannot convert string '".as_slice(),
                value,
                b"' from ",
                from,
                b" to ",
                to,
            ]
            .concat(),
            CharsetCondition::InvalidCharacter { charset, hex } => [
                b"Invalid ".as_slice(),
                charset,
                b" character string: '",
                hex,
                b"'",
            ]
            .concat(),
        }
    };
    Some(CodecError::tiforth_sql_condition(
        i32::from(report.template.mysql_code),
        message,
    ))
}

/// Reads the columns of a scan page as the Arrow arrays a program binds.
pub(crate) struct SourceColumns {
    /// The declaration of each scan slot.
    pub(crate) native: Arc<[FieldType]>,
    pub(crate) context: EvalContext,
}

impl SourceColumns {
    pub(crate) fn new(native: Arc<[FieldType]>, config: Arc<EvalConfig>) -> Self {
        Self {
            native,
            context: input_context(config),
        }
    }

    pub(crate) fn take_warnings(&mut self, warnings: &mut EvalWarnings) {
        drain_warnings(&mut self.context.warnings, warnings);
    }

    /// Convert `slot` in a page the scan staged, for its `active` rows. The
    /// rows here are still in the source's physical domain.
    pub(crate) fn activate(
        &mut self,
        slot: usize,
        active: &[usize],
        direct: Option<&mut crate::tiforth_direct::DirectPage>,
    ) -> Result<()> {
        if let Some(page) = direct {
            page.activate(slot, active, &mut self.context)?;
        }
        Ok(())
    }

    /// The `rows` of `slot` alone, when a page the scan staged can decode
    /// them without the rows between them.
    pub(crate) fn select(
        &mut self,
        slot: usize,
        arrow: &Field,
        rows: &[usize],
        direct: Option<&mut crate::tiforth_direct::DirectPage>,
    ) -> Result<Option<ArrayRef>> {
        match direct {
            Some(page) => page.select(slot, rows, arrow.data_type(), &mut self.context),
            None => Ok(None),
        }
    }

    /// The `rows` of scan slot `slot`, laid out as `arrow` declares.
    pub(crate) fn array(
        &mut self,
        slot: usize,
        arrow: &Field,
        column: &mut LazyBatchColumn,
        rows: &[usize],
        memory: &HostMemory,
        direct: Option<&crate::tiforth_direct::DirectPage>,
    ) -> Result<ArrayRef> {
        let field = &self.native[slot];
        // Decoded by the scan (`tiforth_scan`).
        if let Some(page) = direct.filter(|page| page.has(slot)) {
            return page.read(slot, rows, arrow.data_type(), memory);
        }
        let json = JsonEncoding::from_arrow_field(arrow).map_err(diagnostic)?;
        if arrow.data_type() == &DataType::Binary && json.is_none() {
            return BinaryInput::new(field, self.context.cfg.clone()).read(column, rows, memory);
        }
        if let Some(storage) = IntegerStorage::from_data_type(arrow.data_type()) {
            return Ok(tiforth_types::with_integer_storage!(storage, T => {
                integer_input::<T>(column, rows, memory)
            })?);
        }
        column.ensure_decoded(&mut self.context, field, LogicalRows::from_slice(rows))?;
        let LazyBatchColumn::Decoded(native) = column else {
            return Err(diagnostic("expected decoded input"));
        };
        if json.is_some() {
            let VectorValue::Json(values) = native else {
                return Err(diagnostic("unexpected BinaryJSON input"));
            };
            return Ok(column_values::read_binary(
                rows,
                arrow.is_nullable(),
                memory,
                |row| values.get(row).map(Into::into),
            )?);
        }
        if DecimalIntermediateLayout::from_arrow_field(arrow)
            .map_err(diagnostic)?
            .is_some_and(|(layout, _)| layout == DecimalIntermediateLayout::Words)
        {
            let VectorValue::Decimal(values) = native else {
                return Err(diagnostic("unexpected working DECIMAL input"));
            };
            return Ok(column_values::read_decimal_intermediate(
                values,
                rows,
                arrow.is_nullable(),
                memory,
            )?);
        }
        if matches!(
            arrow.data_type(),
            DataType::Decimal128(..) | DataType::Decimal256(..)
        ) {
            let VectorValue::Decimal(values) = native else {
                return Err(diagnostic("unexpected DECIMAL input"));
            };
            return Ok(column_values::read_decimal(values, rows, arrow, memory)?);
        }
        if let DataType::List(item) = arrow.data_type() {
            let VectorValue::VectorFloat32(values) = native else {
                return Err(diagnostic("unexpected VectorFloat32 input"));
            };
            return Ok(column_values::read_vector(
                item,
                rows,
                arrow.is_nullable(),
                memory,
                |row| values.get(row),
            )?);
        }
        if arrow.data_type() == &DataType::Float32 {
            let VectorValue::Real(native) = native else {
                return Err(diagnostic("unexpected FLOAT input"));
            };
            return Ok(column_values::read_float32(
                native,
                rows,
                arrow.is_nullable(),
                memory,
            )?);
        }
        let mut values = ScalarLayout::<u64>::try_new(rows.len(), 0)
            .and_then(|l| l.try_allocate(memory, INPUT))
            .map_err(|e| diagnostic(format!("{e:?}")))?;
        let mut validity = arrow
            .is_nullable()
            .then(|| {
                BitmapLayout::try_new(rows.len(), 0).and_then(|l| l.try_allocate(memory, VALID))
            })
            .transpose()
            .map_err(|e| diagnostic(format!("{e:?}")))?;
        let mut status = matches!(arrow.data_type(), DataType::Struct(_))
            .then(|| {
                ScalarLayout::<u8>::try_new(rows.len(), 0)
                    .and_then(|l| l.try_allocate(memory, INPUT))
            })
            .transpose()
            .map_err(|e| diagnostic(format!("{e:?}")))?;
        for (index, (&row, dest)) in rows
            .iter()
            .zip(values.as_mut_bytes().chunks_exact_mut(8))
            .enumerate()
        {
            let value = match &*native {
                VectorValue::Real(v) => v.get_option_ref(row).map(|v| v.into_inner().to_bits()),
                VectorValue::Duration(v) => v.get_option_ref(row).map(|v| v.to_nanos() as u64),
                VectorValue::DateTime(v) => {
                    if let Some(time) = v.get_option_ref(row) {
                        let dt = civil_time(*time, &mut self.context)?;
                        status.as_mut().unwrap().as_mut_bytes()[index] = dt.arrow_status();
                        Some(dt.packed())
                    } else {
                        None
                    }
                }
                _ => return Err(diagnostic("unexpected decoded native input type")),
            };
            if let Some(v) = value {
                dest.copy_from_slice(&v.to_ne_bytes());
                if let Some(map) = &mut validity {
                    map.as_mut_bytes()[index / 8] |= 1 << (index % 8);
                }
            } else if validity.is_none() {
                // A stored NULL under a NOT NULL declaration keeps its
                // validity bit; the stage that reads it relaxes its field.
                let mut map = BitmapLayout::try_new(rows.len(), 0)
                    .and_then(|l| l.try_allocate(memory, VALID))
                    .map_err(|e| diagnostic(format!("{e:?}")))?;
                set_prefix(map.as_mut_bytes(), index);
                validity = Some(map);
            }
        }
        let nulls = validity.map(|map| NullBuffer::new(map.freeze()));
        let data = values.freeze();
        let array: ArrayRef = match arrow.data_type() {
            DataType::Float64 => Arc::new(Float64Array::new(data.into_inner().into(), nulls)),
            DataType::Duration(arrow_schema::TimeUnit::Nanosecond) => Arc::new(
                DurationNanosecondArray::new(data.into_inner().into(), nulls),
            ),
            DataType::Struct(fields) => Arc::new(StructArray::new(
                fields.clone(),
                vec![
                    Arc::new(UInt64Array::new(data, None)),
                    Arc::new(UInt8Array::new(status.unwrap().freeze(), None)),
                ],
                nulls,
            )),
            other => {
                return Err(diagnostic(format!(
                    "unexpected source Arrow type {other:?}"
                )));
            }
        };
        Ok(array)
    }
}

const INPUT: SiteId = SiteId::host(0x4b02);
const VALID: SiteId = SiteId::host(0x4b03);
/// Conversion: TiKV's decoded 64-bit integer words (`VectorValue::Int`)
/// stored at a narrower declared width (TINYINT through INT, signed or
/// unsigned) for a typed Projection or Selection input.
const NARROWED_INPUT: SiteId = SiteId::host(0x4b0a);

/// An integer input at its declared storage. A raw column is decoded straight
/// into that width; the column stays raw for the native consumers.
fn integer_input<T: IntegerWord>(
    column: &LazyBatchColumn,
    rows: &[usize],
    memory: &HostMemory,
) -> Result<ArrayRef> {
    // Words TiKV has already decoded to 64 bits are narrowed for a smaller
    // declaration: a width conversion, metered at its own site.
    let site = match column {
        LazyBatchColumn::Decoded(_) if !T::STORAGE.is_wide() => NARROWED_INPUT,
        _ => INPUT,
    };
    let mut values = ScalarLayout::<T::Native>::try_new(rows.len(), 0)
        .and_then(|l| l.try_allocate(memory, site))
        .map_err(|e| diagnostic(format!("{e:?}")))?;
    // Both nullable and NOT NULL inputs may contain physical NULLs.
    // Allocate their bitmap only when the first one appears.
    let mut validity: Option<tiforth_memory::AdmittedBitmap> = None;
    for (index, (&row, dest)) in rows.iter().zip(values.as_mut_slice()).enumerate() {
        let value = match column {
            LazyBatchColumn::Raw(raw) => decode_int_datum(&raw[row])?,
            LazyBatchColumn::Decoded(VectorValue::Int(v)) => v.get_option_ref(row).copied(),
            _ => return Err(diagnostic("unexpected decoded native input type")),
        };
        if let Some(v) = value {
            // A declared-width value keeps the low bits of TiKV's word.
            *dest = T::store(v);
            if let Some(map) = &mut validity {
                map.as_mut_bytes()[index / 8] |= 1 << (index % 8);
            }
        } else if validity.is_none() {
            // A stored NULL under a NOT NULL declaration keeps its
            // validity bit; the stage that reads it relaxes its field.
            let mut map = BitmapLayout::try_new(rows.len(), 0)
                .and_then(|l| l.try_allocate(memory, VALID))
                .map_err(|e| diagnostic(format!("{e:?}")))?;
            set_prefix(map.as_mut_bytes(), index);
            validity = Some(map);
        }
    }
    let nulls = validity.map(|map| NullBuffer::new(map.freeze()));
    Ok(Arc::new(PrimitiveArray::<T>::new(values.freeze(), nulls)))
}

/// The child column each reference in `expr` reads, with the type it is
/// declared as, in the order of first use.
fn referenced(
    expr: &Expr,
    native: &[FieldType],
    columns: &mut SmallVec<[(usize, SqlType); 4]>,
) -> Result<()> {
    if expr.get_tp() == ExprType::ColumnRef {
        let slot = column_offset(expr).ok_or_else(|| diagnostic("invalid input column offset"))?;
        let declared = (slot, field_type(input_field(expr, native))?);
        if !columns.contains(&declared) {
            columns.push(declared);
        }
    }
    for child in expr.get_children() {
        referenced(child, native, columns)?;
    }
    Ok(())
}

/// What the expressions of one executor are bound against.
pub(crate) struct Scope<'a> {
    /// The declared columns of the child executor.
    pub(crate) native: &'a [FieldType],
    /// The slot of the segment's page each child column is, when a
    /// Projection of plain columns moved them.
    pub(crate) aliases: Option<&'a [usize]>,
    /// The fields a preceding Projection of the fragment bound for its
    /// outputs, when the segment reads them.
    pub(crate) upstream: Option<&'a [FieldRef]>,
    pub(crate) config: &'a Arc<EvalConfig>,
    pub(crate) statement: &'a RequestStatement,
    pub(crate) id: &'a str,
}

impl Scope<'_> {
    fn physical(&self, slot: usize) -> Option<usize> {
        match self.aliases {
            Some(aliases) => aliases.get(slot).copied(),
            None => Some(slot),
        }
    }
}

/// What the values of an expression are for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    /// A Selection's condition.
    Predicate,
    /// A Projection's output.
    Output,
    /// An input of an aggregate or a TopN.
    Input,
}

/// A slot of the segment's page as one declaration reads it.
pub(crate) struct InputColumn {
    pub(crate) slot: usize,
    declared: SqlType,
    /// The upstream Projection bound a BOOLEAN for this BIGINT slot.
    boolean: bool,
}

fn position(columns: &[InputColumn], slot: usize, declared: SqlType) -> Option<usize> {
    columns
        .iter()
        .position(|column| column.slot == slot && column.declared == declared)
}

/// The columns of one segment: the executors that read the same page, from
/// the scan, a Projection or a breaker to the next one. Its stages share one
/// list, in the order they first use the columns, so a stage never moves the
/// columns an earlier one bound. Input names mean nothing to TiForth and stay
/// empty.
#[derive(Default)]
pub(crate) struct InputColumns {
    pub(crate) columns: Vec<InputColumn>,
    fields: Vec<LogicalField<'static>>,
    layouts: Vec<PhysicalLayout>,
    pub(crate) arrow: Vec<FieldRef>,
}

impl InputColumns {
    pub(crate) fn len(&self) -> usize {
        self.columns.len()
    }

    /// Drop the columns bound after the first `len`.
    pub(crate) fn truncate(&mut self, len: usize) {
        self.columns.truncate(len);
        self.fields.truncate(len);
        self.layouts.truncate(len);
        self.arrow.truncate(len);
    }

    pub(crate) fn logical(&self) -> Result<LogicalSchema<'_>> {
        LogicalSchema::new(&self.fields)
            .and_then(|schema| schema.with_layouts(&self.layouts))
            .map_err(diagnostic)
    }

    /// Add the columns `expr` is the first to use. Native RPN visits the
    /// expressions in declaration order; only the columns within one
    /// expression are read by ascending offset.
    fn reference(&mut self, expr: &Expr, scope: &Scope<'_>) -> Result<()> {
        let mut columns = SmallVec::new();
        referenced(expr, scope.native, &mut columns)?;
        columns.sort_by_key(|(slot, _)| *slot);
        for (slot, declared) in columns {
            self.import(slot, declared, scope)?;
        }
        Ok(())
    }

    fn import(&mut self, offset: usize, declared: SqlType, scope: &Scope<'_>) -> Result<()> {
        let (Some(native), Some(slot)) = (scope.native.get(offset), scope.physical(offset)) else {
            return Err(diagnostic("unknown source slot"));
        };
        if position(&self.columns, slot, declared).is_some() {
            return Ok(());
        }
        let mut field = LogicalField {
            id: self.len() as u64,
            name: "",
            sql_type: declared,
            nullable: wire(native).declared_nullable(),
        };
        let mut boolean = false;
        if let Some(upstream) = scope.upstream {
            let bound = upstream
                .get(offset)
                .ok_or_else(|| diagnostic("unknown upstream slot"))?;
            if let Some(imported) = upstream_import(offset, (declared, field.nullable), bound)? {
                field.sql_type = imported;
                boolean = true;
            }
            field.nullable = bound.is_nullable();
        }
        let layout = column_layout(field.sql_type);
        self.arrow
            .push(Arc::new(layout.arrow_field(field).map_err(diagnostic)?));
        self.fields.push(field);
        self.layouts.push(layout);
        self.columns.push(InputColumn {
            slot,
            declared,
            boolean,
        });
        Ok(())
    }

    /// Bind the expressions of one stage. Every refusal runs in its order,
    /// and a refusal leaves the columns as they were.
    pub(crate) fn bind(
        &mut self,
        exprs: &[Expr],
        scope: &Scope<'_>,
        role: Role,
    ) -> Result<Binding<Vec<BoundExpression>>> {
        let before = self.len();
        let bound = self.bind_stage(exprs, scope, role);
        if !matches!(bound, Ok(Binding::Bound(_))) {
            self.truncate(before);
        }
        bound
    }

    fn bind_stage(
        &mut self,
        exprs: &[Expr],
        scope: &Scope<'_>,
        role: Role,
    ) -> Result<Binding<Vec<BoundExpression>>> {
        if let Some(decline) = uncarried(exprs, scope.native) {
            record_decline(scope.id, &decline);
            return Ok(Binding::Native("K11".into()));
        }
        scope.statement.context()?;
        for expr in exprs {
            self.reference(expr, scope)?;
        }
        let boolean: SmallVec<[usize; 4]> = self
            .columns
            .iter()
            .filter(|column| column.boolean)
            .map(|column| column.slot)
            .collect();
        let exprs = cast_boolean_arguments(exprs, &boolean, role == Role::Input);
        let schema = self.logical()?;
        let mut lowering = Lowering {
            scope,
            context: input_context(scope.config.clone()),
        };
        let bound = exprs
            .iter()
            .map(|expr| {
                let predicate = role == Role::Predicate;
                lower(expr, schema, &self.columns, predicate, &mut lowering)
            })
            .collect::<LowerResult<Vec<_>>>();
        let bound = match bound {
            Ok(bound) => bound,
            Err(LowerError::CatalogDeclined(reason)) => return Ok(Binding::Native(reason)),
            Err(LowerError::Invalid(error)) => return Err(error),
        };
        if lowering.context.warnings.warning_cnt != 0 {
            return Err(diagnostic("literal decoding requires native diagnostics"));
        }
        Ok(Binding::Bound(bound))
    }
}

/// A TiKV executor's FieldType describes the SQL result. It does not
/// guarantee the native working scale or any of its nine words.
fn column_layout(ty: SqlType) -> PhysicalLayout {
    if matches!(ty.kind, SqlKind::Decimal { .. }) {
        PhysicalLayout::DecimalIntermediate(DecimalIntermediateLayout::Words)
    } else {
        PhysicalLayout::Default
    }
}

/// The declared columns of the Projection `desc`, whose outputs are `bound`.
/// Only the last Projection's columns cross the writer boundary. Inspect the
/// actual child field for a column reference and the bound layout for every
/// result, including branch expressions.
pub(crate) fn projection_fields(
    desc: &Projection,
    native: &[FieldType],
    bound: &[BoundExpression],
    id: &str,
) -> Result<Binding<Vec<FieldType>>> {
    let result = desc
        .get_exprs()
        .iter()
        .map(|e| {
            if e.get_tp() == ExprType::ColumnRef {
                return column_offset(e)
                    .and_then(|slot| native.get(slot))
                    .cloned()
                    .ok_or_else(|| diagnostic("unknown native output slot"));
            }
            Ok(e.get_field_type().clone())
        })
        .collect::<Result<Vec<_>>>()?;
    for (field, expression) in result.iter().zip(bound) {
        if let Err(decline) =
            host_binding().check_output(&wire(field), expression.physical_layout())
        {
            record_reason(id, || decline.to_string());
            return Ok(Binding::Native("K11".into()));
        }
    }
    attempt(id);
    Ok(Binding::Bound(result))
}

fn unsigned_json_cast(expr: &Expr) -> bool {
    expr.get_sig() == ScalarFuncSig::CastJsonAsInt
        && expr.get_field_type().as_accessor().is_unsigned()
}

/// Use the native compiler when a typed operand needs the host's value
/// semantics.
pub(crate) fn requires_native_typed_value(
    expressions: &[Expr],
    native: &[FieldType],
    config: &Arc<EvalConfig>,
) -> bool {
    let mut context = input_context(Arc::clone(config));
    needs_native_values(expressions, native, &mut context) || context.warnings.warning_cnt != 0
}

fn needs_native_values(
    expressions: &[Expr],
    native: &[FieldType],
    context: &mut EvalContext,
) -> bool {
    expressions.iter().any(|expr| {
        if invalid_temporal_precision(expr.get_field_type()) {
            return true;
        }
        // Go castRealAsString formats a FLOAT argument as float32 and a DOUBLE
        // argument as float64. TiForth binds castrealasstring only to
        // CastDoubleAsBytes, so a FLOAT argument would fail to bind. Choose
        // the native path before delegating; DOUBLE stays delegated. See
        // docs/mysql-field-mapping.md#input-real-and-decimal-attributes.
        if expr.get_tp() == ExprType::ScalarFunc
            && expr.get_sig() == ScalarFuncSig::CastRealAsString
            && expr
                .get_children()
                .first()
                .is_some_and(|arg| arg.get_field_type().as_accessor().tp() == FieldTypeTp::Float)
        {
            return true;
        }
        // Go rewrites the values it produces for a FLOAT or DOUBLE (M,D), an
        // UNSIGNED FLOAT or DOUBLE and a DECIMAL UNSIGNED result. TiForth's
        // carrier does not record those rules, so such a result stays native.
        if expr.get_tp() == ExprType::ScalarFunc
            && field_type(expr.get_field_type()).is_ok()
            && result_type(expr.get_field_type()).is_err()
        {
            return true;
        }
        // The runner propagates resolved-binding errors. Leave malformed
        // literals, values that would change on conversion, and native
        // decoder diagnostics on the native route before binding.
        if matches!(
            expr.get_tp(),
            ExprType::Float32
                | ExprType::Float64
                | ExprType::MysqlTime
                | ExprType::MysqlDuration
                | ExprType::TiDbVectorFloat32
        ) {
            return typed_literal(expr, context).is_err();
        }
        // A DECIMAL literal that cannot be carried to its declared scale
        // (`go_decimal_constant`) stays native.
        if expr.get_tp() == ExprType::MysqlDecimal {
            return expr
                .get_val()
                .read_decimal()
                .is_ok_and(|decimal| go_decimal_constant(decimal, expr).is_none());
        }
        if expr.get_tp() == ExprType::ColumnRef {
            return column_offset(expr)
                .and_then(|slot| native.get(slot))
                .is_some_and(invalid_temporal_precision);
        }
        // A DECIMAL call binds only where its kernel reads the operands'
        // layouts (`WireOperand::layout`); the shared binding declines it
        // otherwise.
        (expr.get_tp() == ExprType::ScalarFunc && unsigned_json_cast(expr))
            || needs_native_values(expr.get_children(), native, context)
    })
}

/// The value Go evaluates for a DECIMAL literal. Go's `Constant.adjustDecimal`
/// (pkg/expression/constant.go, 455ad14a) rounds a value with fewer fractional
/// digits than the constant's declared scale up to that scale each time the
/// constant is evaluated; a larger scale is kept. Go sends the literal at its
/// own scale (`convertDecimal` keeps the wire value), and its coprocessor
/// evaluator pads it the same way, so `1` declared DECIMAL(4,1) is `1.0`.
/// TiKV's native evaluator reads the wire scale; that difference is recorded,
/// not followed (#refine:#231). `None` is a padded value past 65 digits, which
/// stays native.
fn go_decimal_constant(decimal: Decimal, expr: &Expr) -> Option<Decimal> {
    let declared = expr.get_field_type().as_accessor().decimal();
    if declared <= isize::from(decimal.frac_cnt()) {
        return Some(decimal);
    }
    column_values::padded(&decimal, u8::try_from(declared).ok()?)
}

/// A temporal precision that the shared rules or TiKV's DATE reader reject.
fn invalid_temporal_precision(f: &FieldType) -> bool {
    use FieldTypeTp::{Date, DateTime, Duration, Timestamp};
    matches!(f.as_accessor().tp(), Date | DateTime | Timestamp | Duration) && field_type(f).is_err()
}

/// How a fragment stage imports a slot the preceding Projection bound as
/// `bound`, when the slot's FieldType declares `declared`. `Ok(None)`: as
/// declared. `Ok(Some(BOOLEAN))`: a BOOLEAN result in a BIGINT slot, read as
/// BOOLEAN. An Int64 word under a BIGINT UNSIGNED declaration is
/// reinterpreted as read (`column` in `tiforth_stream/linear/pipes.rs`).
/// Every other difference is a bind error.
fn upstream_import(
    slot: usize,
    declared: (SqlType, bool),
    bound: &FieldRef,
) -> Result<Option<SqlType>> {
    let field = LogicalField {
        id: 0,
        name: "",
        sql_type: declared.0,
        nullable: declared.1,
    };
    let expected = column_layout(declared.0)
        .arrow_field(field)
        .map_err(diagnostic)?;
    Ok(match (bound.data_type(), expected.data_type()) {
        (actual, expected_type)
            if actual == expected_type && bound.metadata() == expected.metadata() =>
        {
            None
        }
        (DataType::Boolean, DataType::Int64 | DataType::UInt64) => {
            Some(SqlType::new(SqlKind::Boolean).map_err(diagnostic)?)
        }
        (DataType::Int64, DataType::UInt64) => None,
        (actual, expected_type) => {
            return Err(diagnostic(format!(
                "slot {slot} is bound {actual:?} upstream but declared {expected_type:?}"
            )));
        }
    })
}

/// Wrap each read of a BOOLEAN upstream slot that is a call's argument in
/// an explicit `CastIntAsInt` to the reading column's declaration, so the
/// call takes the BIGINT (or BIGINT UNSIGNED) it was planned with. A slot
/// forwarded as an output stays BOOLEAN; the fragment root writes it as 0/1.
/// An input of a breaker (`inputs`) is an argument itself.
fn cast_boolean_arguments<'e>(exprs: &'e [Expr], slots: &[usize], inputs: bool) -> Cow<'e, [Expr]> {
    fn reads(expr: &Expr, slots: &[usize]) -> bool {
        column_offset(expr).is_some_and(|slot| slots.contains(&slot))
    }
    fn cast(column: &Expr) -> Expr {
        let mut cast = Expr::default();
        cast.set_tp(ExprType::ScalarFunc);
        cast.set_sig(ScalarFuncSig::CastIntAsInt);
        cast.set_field_type(column.get_field_type().clone());
        cast.set_children(vec![column.clone()].into());
        cast
    }
    fn wrap(expr: &Expr, slots: &[usize]) -> Option<Expr> {
        if expr.get_tp() != ExprType::ScalarFunc {
            return None;
        }
        let mut changed = false;
        let children: Vec<_> = expr
            .get_children()
            .iter()
            .map(|child| {
                if reads(child, slots) {
                    changed = true;
                    cast(child)
                } else if let Some(rewritten) = wrap(child, slots) {
                    changed = true;
                    rewritten
                } else {
                    child.clone()
                }
            })
            .collect();
        changed.then(|| {
            let mut rewritten = expr.clone();
            rewritten.set_children(children.into());
            rewritten
        })
    }
    if slots.is_empty() {
        return Cow::Borrowed(exprs);
    }
    let rewritten: Vec<_> = exprs
        .iter()
        .map(|expr| {
            if inputs && reads(expr, slots) {
                Some(cast(expr))
            } else {
                wrap(expr, slots)
            }
        })
        .collect();
    if rewritten.iter().all(Option::is_none) {
        return Cow::Borrowed(exprs);
    }
    Cow::Owned(
        exprs
            .iter()
            .zip(rewritten)
            .map(|(expr, rewritten)| rewritten.unwrap_or_else(|| expr.clone()))
            .collect(),
    )
}

/// One stage bound over a scan, as the tests inspect it.
#[cfg(test)]
pub(crate) struct BoundInputs {
    pub(crate) bound: Vec<BoundExpression>,
    pub(crate) inputs: InputColumns,
    pub(crate) source: SourceColumns,
}

#[cfg(test)]
impl BoundInputs {
    pub(crate) fn new(
        exprs: &[Expr],
        native: &[FieldType],
        config: Arc<EvalConfig>,
        settings: &StatementSettings,
        id: &str,
        predicate: bool,
    ) -> Result<Option<Self>> {
        let statement = RequestStatement::new(settings.clone());
        Self::bind(exprs, native, config, &statement, id, predicate).map(Binding::into_option)
    }

    pub(crate) fn bind(
        exprs: &[Expr],
        native: &[FieldType],
        config: Arc<EvalConfig>,
        statement: &RequestStatement,
        id: &str,
        predicate: bool,
    ) -> Result<Binding<Self>> {
        let mut inputs = InputColumns::default();
        let scope = Scope {
            native,
            aliases: None,
            upstream: None,
            config: &config,
            statement,
            id,
        };
        let role = if predicate {
            Role::Predicate
        } else {
            Role::Output
        };
        Ok(match inputs.bind(exprs, &scope, role)? {
            Binding::Bound(bound) => Binding::Bound(Self {
                bound,
                inputs,
                source: SourceColumns::new(native.into(), config),
            }),
            Binding::Native(reason) => Binding::Native(reason),
        })
    }

    pub(crate) fn slots(&self) -> Vec<usize> {
        self.inputs.columns.iter().map(|c| c.slot).collect()
    }

    /// Every column of `rows`, each one activated right before it is read.
    pub(crate) fn arrays(
        &mut self,
        columns: &mut tidb_query_datatype::codec::batch::LazyBatchColumnVec,
        rows: &[usize],
        memory: &HostMemory,
        mut direct: Option<&mut crate::tiforth_direct::DirectPage>,
    ) -> Result<Vec<ArrayRef>> {
        self.inputs
            .columns
            .iter()
            .zip(&self.inputs.arrow)
            .map(|(column, arrow)| {
                let slot = column.slot;
                self.source.activate(slot, rows, direct.as_deref_mut())?;
                self.source.array(
                    slot,
                    arrow,
                    &mut columns[slot],
                    rows,
                    memory,
                    direct.as_deref(),
                )
            })
            .collect()
    }
}

/// Every SQL condition TiForth reports, hand-collected from its non-test
/// sources at #refine:#76 (tiforth 7c13d4eb): render must translate each one
/// a bindable call can report, or the reporter fails the whole request with
/// TypeMismatch. The list is not derived from declarations, so it can miss a
/// new condition; making it complete is the bind-time check by code that
/// follows S3-2.
#[cfg(test)]
mod render_codes {
    use tiforth_collation::charset::CharsetCondition;
    use tiforth_functions::{
        cast::{IntegerCondition, cast_hybrid_number_as_signed, unsigned_overflow},
        scalar::{AllowedPacketOverflow, decimal_overflow},
    };
    use tiforth_types::statement::{RenderedCondition, SqlCondition};

    use super::render;

    fn literal(
        code: u16,
        state: &[u8; 5],
        template_id: u32,
        signed: i64,
        byte_args: &'static [&'static [u8]],
    ) -> RenderedCondition<'static> {
        RenderedCondition::new(
            SqlCondition {
                mysql_code: code,
                sqlstate: *state,
                template_id,
                signed_args: [signed, 0],
            },
            byte_args,
        )
    }

    fn rendered(report: RenderedCondition<'_>) -> Option<(i32, String)> {
        render(report).and_then(|error| {
            error
                .evaluation_message()
                .map(|(message, code)| (code, message.to_owned()))
        })
    }

    #[test]
    fn string_width_renders_only_well_formed_reports() {
        let mut report = literal(1406, b"22001", 1406, 1, &[]);
        for (field, len) in [(1, 2), (0, 1), (19, 20), (20, 21), (21, 26), (23, 26)] {
            report.template.signed_args = [field, len];
            assert_eq!(
                rendered(report),
                Some((
                    1406,
                    format!("Data Too Long, field len {field}, data len {len}")
                ))
            );
        }
        for args in [[0, 0], [-1, 2], [2, 2], [5, 2]] {
            report.template.signed_args = args;
            assert!(render(report).is_none());
        }
        for mut other in [
            literal(1406, b"HY000", 1406, 1, &[]),
            literal(1406, b"22001", 1292, 1, &[]),
            literal(1406, b"22001", 1406, 1, &[b"stale"]),
        ] {
            other.template.signed_args[1] = 2;
            assert!(render(other).is_none());
        }
    }

    #[test]
    fn every_reported_condition_renders() {
        // (source, report, expected code)
        let cases: Vec<(&str, Option<(i32, String)>, i32)> = vec![
            (
                "1292 INTEGER (cast.rs:46)",
                IntegerCondition::Truncated(b"1a")
                    .report_with(|condition| condition.with_rendered(rendered)),
                1292,
            ),
            (
                "1690 BIGINT prefix (cast.rs:46, integer_operations.rs:154)",
                IntegerCondition::OutOfRange {
                    unsigned: false,
                    prefix: b"+",
                }
                .report_with(|condition| condition.with_rendered(rendered)),
                1690,
            ),
            (
                "1690 BIGINT UNSIGNED prefix",
                IntegerCondition::OutOfRange {
                    unsigned: true,
                    prefix: b"*",
                }
                .report_with(|condition| condition.with_rendered(rendered)),
                1690,
            ),
            (
                "8030 signed complement (cast.rs:180)",
                IntegerCondition::SignedComplement
                    .report_with(|condition| condition.with_rendered(rendered)),
                8030,
            ),
            (
                "1292 DOUBLE (real.rs:234)",
                rendered(literal(1292, b"22007", 0x1292_0003, 0, &[b"DOUBLE", b"1x"])),
                1292,
            ),
            (
                "1292 FLOAT (json_cast.rs:43)",
                rendered(literal(1292, b"22007", 0x1292_0003, 0, &[b"FLOAT", b"1x"])),
                1292,
            ),
            (
                "1292 BINARY (real.rs:324)",
                rendered(literal(1292, b"22007", 0x1292_0003, 0, &[b"BINARY", b"1x"])),
                1292,
            ),
            (
                "1292 DECIMAL (signed_cast.rs:125)",
                rendered(literal(
                    1292,
                    b"22007",
                    0x1292_0003,
                    0,
                    &[b"DECIMAL", b"1.5"],
                )),
                1292,
            ),
            (
                "1292 time rounding (temporal.rs:144)",
                rendered(literal(
                    1292,
                    b"22007",
                    0x1292_0002,
                    0,
                    &[b"time", b"20240101"],
                )),
                1292,
            ),
            (
                "1690 double overflow (real.rs:67)",
                cast_hybrid_number_as_signed(u64::MAX)
                    .unwrap_err()
                    .with_rendered(rendered),
                1690,
            ),
            (
                "1690 unsigned overflow (numeric_condition.rs:15)",
                unsigned_overflow(u64::MAX).with_rendered(rendered),
                1690,
            ),
            (
                "1690 bare overflow (signed_cast.rs:132)",
                rendered(literal(1690, b"22003", 0x1690_0005, 0, &[])),
                1690,
            ),
            (
                "1690 decimal overflow (decimal.rs:210)",
                decimal_overflow().with_rendered(rendered),
                1690,
            ),
            (
                "1300 invalid character (charset.rs:289)",
                CharsetCondition::InvalidCharacter {
                    charset: b"gbk",
                    hex: b"80",
                }
                .report_with(|condition| condition.with_rendered(rendered)),
                1300,
            ),
            (
                "3854 cannot convert (charset.rs:289)",
                CharsetCondition::CannotConvert {
                    value: b"\\x80",
                    from: b"binary",
                    to: b"gbk",
                }
                .report_with(|condition| condition.with_rendered(rendered)),
                3854,
            ),
            (
                "1301 allowed packet (concat.rs:175)",
                rendered(literal(1301, b"HY000", 1301, 1024, &[b"concat"])),
                1301,
            ),
        ];
        for (source, rendered, code) in cases {
            let (actual, message) = rendered.unwrap_or_else(|| panic!("{source}: not rendered"));
            assert_eq!(actual, code, "{source}: {message}");
        }
        assert_eq!(
            rendered(literal(1301, b"HY000", 1301, 1024, &[b"concat"]))
                .unwrap()
                .1,
            String::from_utf8(
                AllowedPacketOverflow {
                    function: b"concat",
                    limit: 1024
                }
                .message()
            )
            .unwrap()
        );
    }

    /// Known gaps, not translated: JSON_UNQUOTE's 3140 (json_unquote.rs:217)
    /// has no decoder, and a host-supplied external call diagnostic
    /// (session.rs:24) cannot occur here because the coprocessor offers no
    /// session service. A request whose JSON_UNQUOTE reports 3140 fails with
    /// TypeMismatch until the bind-time check by code declines it.
    #[test]
    fn known_gaps_stay_visible() {
        assert!(
            render(literal(
                3140,
                b"22032",
                3140,
                0,
                &[b"The document root must not be followed by other values."],
            ))
            .is_none()
        );
    }
}

/// The integer pages a segment reads from TiKV's columns.
#[cfg(test)]
mod integer_inputs {
    use arrow_array::{Array, Int32Array, Int64Array, UInt32Array};
    use tidb_query_datatype::codec::datum::{Datum, DatumEncoder};
    use tikv_util::memory::MemoryQuota;

    use super::*;

    fn input(
        mut column: LazyBatchColumn,
        rows: &[usize],
        field: &Field,
        memory: &HostMemory,
    ) -> ArrayRef {
        let native = match field.data_type() {
            DataType::Int64 => FieldTypeTp::LongLong,
            _ => FieldTypeTp::Long,
        };
        let mut reader = SourceColumns::new([native.into()].into(), Arc::default());
        reader
            .array(0, field, &mut column, rows, memory, None)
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
