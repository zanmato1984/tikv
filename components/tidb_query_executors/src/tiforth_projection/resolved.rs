// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Lower already-resolved tipb expressions to TiForth. Result fields are the
//! host's wire declarations and each column refers to the actual child slot.
use std::{
    fmt,
    sync::{Arc, Mutex},
};

use arrow_array::{ArrayRef, DurationNanosecondArray, Float64Array, PrimitiveArray, StructArray, UInt8Array, UInt64Array};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Schema};
use codec::prelude::NumberDecoder;
use tidb_query_common::{Result, error::Error};
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeTp,
    codec::{
        batch::{LazyBatchColumn, LazyBatchColumnVec},
        data_type::{ChunkRef, LogicalRows, VectorValue},
        datum_codec::decode_int_datum,
        mysql::{
            DecimalDecoder, Duration, MAX_FSP, Time, TimeType, VectorFloat32Decoder, check_fsp,
            json::JsonDecoder,
        },
    },
    expr::{Error as CodecError, EvalConfig, EvalContext, EvalWarnings},
};
use tiforth_collation::charset::CharsetCondition;
use tiforth_expression::{BoundExpression, OutputEffectOrder};
use tiforth_functions::{
    cast::IntegerCondition,
    scalar::{ConditionLevel, KernelError, Scalar},
    statement::{StatementContext, StatementSettings},
};
use tiforth_host_binding::{CallMetadata, Decline, WireCall, WireOperand};
use tiforth_memory::{BitmapLayout, HostMemory, ScalarLayout, SiteId};
use tiforth_operator::{
    expression_program::ExpressionConfig, projection::Projection as ProjectionOperator,
};
use tiforth_types::{
    DateTimeValue, DecimalIntermediateLayout, IntegerStorage, IntegerWord, LogicalField,
    LogicalSchema, PhysicalLayout, SqlKind, SqlType,
    binary_json::JsonEncoding,
    mysql::{FieldMetadata, FieldPurpose},
    statement::ReportedCondition,
};
use tikv_util::memory::MemoryQuota;
use tipb::{Expr, ExprType, FieldType, Projection, ScalarFuncSig};

use super::{BoundPipe, Plan, binary::BinaryInput, column_values, diagnostic};
use crate::{
    tiforth_field::{TIKV_CARRIERS, wire},
    tiforth_resolved::{
        attempt, bind_call, binding_error, decline_catalog_call, host_binding, operand_node,
        record_decline, record_reason, statement_settings,
    },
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

/// The first declaration, in the expressions or the scan columns they read,
/// that TiKV's data path does not carry.
fn uncarried(exprs: &[Expr], native: &[FieldType]) -> Option<Decline> {
    let mut pending: Vec<&Expr> = exprs.iter().collect();
    while let Some(expr) = pending.pop() {
        if let Err(decline) = TIKV_CARRIERS.check(&wire(expr.get_field_type())) {
            return Some(decline);
        }
        if expr.get_tp() == ExprType::ColumnRef {
            let source = expr
                .get_val()
                .read_i64()
                .ok()
                .and_then(|slot| usize::try_from(slot).ok())
                .and_then(|slot| native.get(slot));
            if let Some(Err(decline)) = source.map(|f| TIKV_CARRIERS.check(&wire(f))) {
                return Some(decline);
            }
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

/// A scalar function produces its values; a column or literal supplies them.
fn declared_type(expr: &Expr) -> Result<SqlType> {
    if expr.get_tp() == ExprType::ScalarFunc {
        result_type(expr.get_field_type())
    } else {
        field_type(expr.get_field_type())
    }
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
            let produced = call(ScalarFuncSig::CastIntAsReal, field.clone(), vec![column(0, bigint.clone())]);
            assert!(requires_native_typed_value(&[produced], &[bigint], &config));
        }
    }

    #[test]
    fn float_argument_to_cast_real_as_string_is_native_before_binding() {
        // Go formats castRealAsString by the source type; TiForth binds only
        // CastDoubleAsBytes. See docs/mysql-field-mapping.md#input-real-and-decimal-attributes.
        let config = Arc::new(EvalConfig::default());
        let mut text = FieldType::from(FieldTypeTp::VarString);
        text.set_flen(-1);
        text.set_collate(-63);
        text.set_charset("binary".into());
        for (source, native) in [(FieldTypeTp::Float, true), (FieldTypeTp::Double, false)] {
            let field = FieldType::from(source);
            let cast = call(ScalarFuncSig::CastRealAsString, text.clone(), vec![column(0, field.clone())]);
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
        for (source, binds) in [(FieldTypeFlag::NOT_NULL, true), (FieldTypeFlag::empty(), false)] {
            let source = go(21, source);
            let plus = call(
                ScalarFuncSig::PlusInt,
                go(20, FieldTypeFlag::NOT_NULL),
                vec![column(0, source.clone()), one.clone()],
            );
            let bound = super::BoundInputs::new(&[plus], &[source.clone()], config.clone(), "plus-not-null", false)
                .unwrap();
            assert_eq!(bound.is_some(), binds, "{:?}", source.get_flag());
        }
    }

    #[test]
    fn paged_selection_keeps_ordered_reads_and_warning_offset_limits() {
        let mut config = EvalConfig::default();
        config.paging_size = Some(128);
        let mut bigint = FieldType::from(FieldTypeTp::LongLong);
        bigint.set_flen(20);
        let plus = call(
            ScalarFuncSig::PlusInt,
            bigint.clone(),
            vec![column(0, bigint.clone()), column(0, bigint.clone())],
        );
        let mut input = super::BoundInputs::new(
            &[plus],
            &[bigint],
            Arc::new(config),
            "paging-order",
            true,
        )
        .unwrap()
        .unwrap();
        let mut upstream_reports = true;
        input.typed.follow_input(&mut upstream_reports);
        assert_eq!(input.typed.child_demand(1024), 1);

        let mut text = FieldType::from(FieldTypeTp::VarString);
        let width = i32::MAX / 4 / 64;
        text.set_flen(width);
        assert!(super::warning_batch_input_fits(&text));
        text.set_flen(width + 1);
        assert!(!super::warning_batch_input_fits(&text));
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

fn go_storage_arithmetic(sig: ScalarFuncSig) -> Option<(&'static str, &'static str)> {
    match sig {
        ScalarFuncSig::PlusInt => Some(("+", "builtinarithmeticplusintsig")),
        ScalarFuncSig::MultiplyReal => Some(("*", "builtinarithmeticmultiplyrealsig")),
        _ => None,
    }
}

fn go_storage_real(value: impl fmt::Display + fmt::LowerExp) -> String {
    // Go formats real operands with shortest-round-trip %v.
    let scientific = format!("{value:e}");
    if let Some((mantissa, exponent)) = scientific.split_once('e') {
        let exponent: i32 = exponent.parse().expect("finite real exponent");
        if !(-4..6).contains(&exponent) {
            return format!("{mantissa}e{exponent:+03}");
        }
    }
    match scientific.as_str() {
        "inf" => "+Inf".into(),
        "-inf" => "-Inf".into(),
        _ => value.to_string(),
    }
}

fn go_storage_operand(expr: &Expr) -> Option<String> {
    let mut value = expr.get_val();
    match expr.get_tp() {
        // Go PBToExpr sets Column.Index for evaluation. Column.StringWithCtx
        // prints the zero UniqueID left by deserialization.
        ExprType::ColumnRef => Some("Column#0".into()),
        ExprType::Int64 => Some(value.read_i64().ok()?.to_string()),
        ExprType::Uint64 => Some(value.read_u64().ok()?.to_string()),
        ExprType::Float32 => Some(go_storage_real(value.read_f64().ok()? as f32)),
        ExprType::Float64 => Some(go_storage_real(value.read_f64().ok()?)),
        ExprType::ScalarFunc => {
            let (_, name) = go_storage_arithmetic(expr.get_sig())?;
            let [left, right] = expr.get_children() else {
                return None;
            };
            Some(format!(
                "sig_*expression.{name}({}, {})",
                go_storage_operand(left)?,
                go_storage_operand(right)?
            ))
        }
        _ => None,
    }
}

fn civil_time(mut time: Time, field: &FieldType, context: &mut EvalContext) -> Result<DateTimeValue> {
    // The native decoder has already converted a TIMESTAMP from storage
    // UTC to session time. Retag the copy to retain it when packing.
    if time.get_time_type() == TimeType::Timestamp {
        time.set_time_type(TimeType::DateTime)?;
    }
    let packed = time.to_packed_u64(context)?;
    DateTimeValue::from_packed(packed, field.get_decimal().max(0) as u8).map_err(diagnostic)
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
            let time = civil_time(time, field, context)?;
            match ty.kind {
                SqlKind::Date => Scalar::Date(time),
                SqlKind::DateTime { .. } => Scalar::DateTime(Some(time)),
                SqlKind::Timestamp { .. } => Scalar::Timestamp(time),
                _ => return Err(diagnostic("temporal literal lacks a date or timestamp declaration")),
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
            let lanes = consumed.get(std::mem::size_of::<u32>()..).unwrap_or_default();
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

enum LowerError {
    CatalogDeclined,
    Invalid(Error),
}

impl From<Error> for LowerError {
    fn from(error: Error) -> Self {
        Self::Invalid(error)
    }
}

type LowerResult<T> = std::result::Result<T, LowerError>;

const WORKING_DECIMAL: PhysicalLayout =
    PhysicalLayout::DecimalIntermediate(DecimalIntermediateLayout::Words);

struct Lowering {
    context: EvalContext,
    working_multiply: bool,
    working_decimal_call: bool,
}

fn prefers_native_working_decimal(sig: ScalarFuncSig) -> bool {
    matches!(
        sig,
        ScalarFuncSig::EqDecimal
            | ScalarFuncSig::NeDecimal
            | ScalarFuncSig::LtDecimal
            | ScalarFuncSig::LeDecimal
            | ScalarFuncSig::GtDecimal
            | ScalarFuncSig::GeDecimal
            | ScalarFuncSig::NullEqDecimal
            | ScalarFuncSig::IfDecimal
            | ScalarFuncSig::CaseWhenDecimal
            | ScalarFuncSig::IfNullDecimal
            | ScalarFuncSig::CoalesceDecimal
    )
}

fn lower(
    expr: &Expr,
    input: LogicalSchema<'_>,
    columns: &[(usize, SqlType)],
    id: &str,
    parent: Option<&str>,
    statement: &StatementSettings,
    lowering: &mut Lowering,
) -> LowerResult<BoundExpression> {
    let field = expr.get_field_type();
    let ty = declared_type(expr)?;
    let mut v = expr.get_val();
    let lowered = match expr.get_tp() {
        ExprType::ColumnRef => {
            let slot = usize::try_from(v.read_i64().map_err(|e| diagnostic(format!("{e:?}")))?)
                .map_err(|e| diagnostic(format!("{e:?}")))?;
            let slot = columns
                .iter()
                .position(|(physical, declared)| *physical == slot && *declared == ty)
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
        ExprType::Float32 | ExprType::Float64 | ExprType::MysqlTime | ExprType::MysqlDuration
        | ExprType::TiDbVectorFloat32 => typed_literal(expr, &mut lowering.context),
        ExprType::MysqlDecimal => {
            let decimal = v.read_decimal().map_err(diagnostic)?;
            let SqlKind::Decimal { precision, scale } = ty.kind else {
                return Err(diagnostic("DECIMAL literal lacks a DECIMAL declaration").into());
            };
            let value = match column_values::fitted_coefficient(&decimal, precision, scale) {
                Some(coefficient) => Scalar::Decimal { coefficient, scale },
                None => Scalar::DecimalIntermediate(column_values::working_decimal(&decimal)?),
            };
            BoundExpression::literal(ty, value)
                .map_err(|e| diagnostic(format!("{e:?}")))
        }
        ExprType::MysqlJson => {
            let encoded = v;
            v.read_json_ref().map_err(diagnostic)?;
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
                SqlKind::Decimal { .. } | SqlKind::Json(_) | SqlKind::Float32 | SqlKind::Date
                | SqlKind::Timestamp { .. } | SqlKind::Duration { .. }
                | SqlKind::VectorFloat32 { .. } => Scalar::TypedNull(ty),
                _ => return Err(diagnostic("unrepresentable null").into()),
            };
            BoundExpression::literal(ty, value).map_err(|e| diagnostic(format!("{e:?}")))
        }
        ExprType::ScalarFunc => {
            let sig = format!("{:?}", expr.get_sig());
            let children: Vec<_> = expr
                .get_children()
                .iter()
                .map(|c| {
                    lower(c, input, columns, id, Some(sig.as_str()), statement, lowering)
                })
                .collect::<LowerResult<_>>()?;
            // The plan's facts for the shared binding, which derives every
            // TiForth option from them and checks the declared result.
            let child_sigs: Vec<_> = expr
                .get_children()
                .iter()
                .map(|c| format!("{:?}", c.get_sig()))
                .collect();
            let operands: Vec<_> = expr
                .get_children()
                .iter()
                .zip(&children)
                .zip(&child_sigs)
                .map(|((child, bound), child_sig)| WireOperand {
                    bound: bound.result_type(),
                    layout: bound.physical_layout(),
                    declared: wire(child.get_field_type()),
                    node: operand_node(child, child_sig),
                })
                .collect();
            let call = WireCall {
                sig: &sig,
                result: wire(field),
                arguments: &operands,
                metadata: CallMetadata::Raw(expr.get_val()),
                // A pushed-down plan does not carry the explicit-cast policy.
                explicit_cast_policy: None,
                parent,
            };
            attempt(id);
            let mut fun = match bind_call(&call, statement) {
                Ok(fun) => fun,
                Err(error) if decline_catalog_call(id, &error) => return Err(LowerError::CatalogDeclined),
                Err(error) => return Err(binding_error(id, error).into()),
            };
            lowering.working_multiply |= expr.get_sig() == ScalarFuncSig::MultiplyDecimal
                && fun.result_layout() == WORKING_DECIMAL;
            lowering.working_decimal_call |= prefers_native_working_decimal(expr.get_sig())
                && children.iter().any(|child| child.physical_layout() == WORKING_DECIMAL);
            if let (Some((operator, _)), [left, right]) =
                (go_storage_arithmetic(expr.get_sig()), expr.get_children())
            {
                if let (Some(left), Some(right)) =
                    (go_storage_operand(left), go_storage_operand(right))
                {
                    fun = fun
                        .with_arithmetic_diagnostic_expression(Arc::from(format!("({left} {operator} {right})")))
                        .map_err(|e| diagnostic(format!("{e:?}")))?;
                }
            }
            BoundExpression::from_bound_call(fun, children)
                .map_err(|e| diagnostic(format!("{e:?}")))
        }
        other => Err(diagnostic(format!("unrepresentable literal {other:?}"))),
    };
    Ok(lowered?)
}

struct Conditions {
    warnings: EvalWarnings,
    batch_warnings: bool,
    error: Option<CodecError>,
}

fn render(report: ReportedCondition<'_>) -> Option<CodecError> {
    if report == tiforth_functions::scalar::decimal_overflow() {
        return Some(CodecError::overflow("", ""));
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

pub(crate) const SELECTION_BATCH_ROWS: usize = 64;
/// A scan-rooted Selection that proves it can emit only warnings.
pub(crate) struct WarningBatchSource(Arc<Mutex<Conditions>>);

pub(crate) struct TypedInputs {
    /// The request's statement snapshot by the shared conversion.
    statement: Arc<StatementContext>,
    may_report: bool,
    warnings_only: bool,
    ordered_with_child: bool,
    slots: Vec<usize>,
    native: Vec<FieldType>,
    context: EvalContext,
    conditions: Arc<Mutex<Conditions>>,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

impl TypedInputs {
    /// Preserve row order across two live condition producers. A pure stage
    /// between them forwards its parent's bounded native request.
    pub(crate) fn follow_input(&mut self, upstream_reports: &mut bool) {
        self.ordered_with_child = self.may_report && *upstream_reports;
        *upstream_reports |= self.may_report;
    }

    pub(crate) fn warning_batch_source(&self) -> Option<WarningBatchSource> {
        self.warnings_only.then(|| WarningBatchSource(self.conditions.clone()))
    }

    /// Read a block once both stages prove they only emit warnings. Each
    /// stage keeps its own order, so Selection still precedes Projection on
    /// the same row without collecting per-row markers.
    pub(crate) fn allow_warning_batches_with(&self, selection: WarningBatchSource) {
        if self.warnings_only {
            selection.0.lock().unwrap().batch_warnings = true;
            self.conditions.lock().unwrap().batch_warnings = true;
        }
    }

    pub(crate) fn batches_warnings(&self) -> bool {
        self.conditions.lock().unwrap().batch_warnings
    }

    pub(crate) fn child_demand(&self, requested: usize) -> usize {
        // Reads that can fail still preserve their delivery boundary.
        if self.ordered_with_child && !self.batches_warnings() {
            requested.min(1)
        } else {
            requested
        }
    }

    pub(crate) fn take_error(&self) -> Option<Error> {
        self.conditions.lock().unwrap().error.take().map(Into::into)
    }
    pub(crate) fn take_warnings(&self, warnings: &mut EvalWarnings) {
        let mut conditions = self.conditions.lock().unwrap();
        warnings.merge(&mut conditions.warnings);
        // EvalWarnings::merge appends values but leaves the source counter
        // intact (including when the destination has no detail slots left).
        // Hand off this page's diagnostics exactly once.
        conditions.warnings.warning_cnt = 0;
        conditions.warnings.warnings.clear();
    }

    /// What each input slot needs from the scan: an integer storage read
    /// straight from the row format, or `None` for the native column.
    pub(crate) fn direct_needs(&self, schema: &Schema) -> Vec<(usize, Option<IntegerStorage>)> {
        self.slots
            .iter()
            .enumerate()
            .map(|(i, &slot)| (slot, IntegerStorage::from_data_type(schema.field(i).data_type())))
            .collect()
    }

    /// Lazy decoding replaces every unrequested physical value with NULL.
    /// Decode the union of the predicate pages before the first page reads
    /// a lazy column. Integers read raw datums without changing the column.
    pub(crate) fn decode_selection_batch(
        &mut self,
        columns: &mut LazyBatchColumnVec,
        rows: &[usize],
        schema: &Schema,
    ) -> Result<()> {
        for (i, field) in self.native.iter().enumerate() {
            if IntegerStorage::from_data_type(schema.field(i).data_type()).is_none() {
                columns[self.slots[i]].ensure_decoded(
                    &mut self.context,
                    field,
                    LogicalRows::from_slice(rows),
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn arrays(
        &mut self,
        columns: &mut LazyBatchColumnVec,
        rows: &[usize],
        schema: &Schema,
        memory: &HostMemory,
        direct: Option<&crate::tiforth_direct::DirectPage>,
    ) -> Result<Vec<ArrayRef>> {
        let mut arrays = Vec::with_capacity(self.native.len());
        for (i, field) in self.native.iter().enumerate() {
            let arrow = schema.field(i);
            if let Some(array) = direct.and_then(|page| page.column(self.slots[i])) {
                arrays.push(crate::tiforth_direct::read(array, rows, arrow.data_type(), memory)?);
                continue;
            }
            let column = &mut columns[self.slots[i]];
            let json = JsonEncoding::from_arrow_field(arrow).map_err(diagnostic)?;
            if arrow.data_type() == &DataType::Binary && json.is_none() {
                arrays.push(
                    BinaryInput::new(field.clone(), self.context.cfg.clone())
                        .read(column, rows, memory)?,
                );
                continue;
            }
            if let Some(storage) = IntegerStorage::from_data_type(arrow.data_type()) {
                arrays.push(tiforth_types::with_integer_storage!(storage, T => {
                    integer_input::<T>(column, rows, arrow.is_nullable(), memory)
                })?);
                continue;
            }
            column.ensure_decoded(&mut self.context, field, LogicalRows::from_slice(rows))?;
            let LazyBatchColumn::Decoded(native) = column else {
                return Err(diagnostic("expected decoded input"));
            };
            if json.is_some() {
                let VectorValue::Json(values) = native else {
                    return Err(diagnostic("unexpected BinaryJSON input"));
                };
                arrays.push(column_values::read_binary(
                    rows,
                    arrow.is_nullable(),
                    memory,
                    |row| values.get(row).map(Into::into),
                )?);
                continue;
            }
            if DecimalIntermediateLayout::from_arrow_field(arrow)
                .map_err(diagnostic)?
                .is_some_and(|(layout, _)| layout == DecimalIntermediateLayout::Words)
            {
                let VectorValue::Decimal(values) = native else {
                    return Err(diagnostic("unexpected working DECIMAL input"));
                };
                arrays.push(column_values::read_decimal_intermediate(
                    values,
                    rows,
                    arrow.is_nullable(),
                    memory,
                )?);
                continue;
            }
            if matches!(
                arrow.data_type(),
                DataType::Decimal128(..) | DataType::Decimal256(..)
            ) {
                let VectorValue::Decimal(values) = native else {
                    return Err(diagnostic("unexpected DECIMAL input"));
                };
                arrays.push(column_values::read_decimal(values, rows, arrow, memory)?);
                continue;
            }
            if let DataType::List(item) = arrow.data_type() {
                let VectorValue::VectorFloat32(values) = native else {
                    return Err(diagnostic("unexpected VectorFloat32 input"));
                };
                arrays.push(column_values::read_vector(
                    item, rows, arrow.is_nullable(), memory, |row| values.get(row),
                )?);
                continue;
            }
            if arrow.data_type() == &DataType::Float32 {
                let VectorValue::Real(native) = native else {
                    return Err(diagnostic("unexpected FLOAT input"));
                };
                arrays.push(column_values::read_float32(native, rows, arrow.is_nullable(), memory)?);
                continue;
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
                            let dt = civil_time(*time, field, &mut self.context)?;
                            status.as_mut().unwrap().as_mut_bytes()[index] = dt.status_code();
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
                    // validity bit; see tiforth_bigint::observed_schema.
                    let mut map = BitmapLayout::try_new(rows.len(), 0)
                        .and_then(|l| l.try_allocate(memory, VALID))
                        .map_err(|e| diagnostic(format!("{e:?}")))?;
                    for earlier in 0..index {
                        map.as_mut_bytes()[earlier / 8] |= 1 << (earlier % 8);
                    }
                    validity = Some(map);
                }
            }
            let nulls = validity.map(|map| NullBuffer::new(map.freeze()));
            let data = values.freeze();
            let array: ArrayRef = match arrow.data_type() {
                DataType::Float64 => Arc::new(Float64Array::new(data.into_inner().into(), nulls)),
                DataType::Duration(arrow_schema::TimeUnit::Nanosecond) => {
                    Arc::new(DurationNanosecondArray::new(data.into_inner().into(), nulls))
                },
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
            arrays.push(array);
        }
        Ok(arrays)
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
    nullable: bool,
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
    let mut validity = nullable
        .then(|| {
            BitmapLayout::try_new(rows.len(), 0).and_then(|l| l.try_allocate(memory, VALID))
        })
        .transpose()
        .map_err(|e| diagnostic(format!("{e:?}")))?;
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
            // validity bit; see tiforth_bigint::observed_schema.
            let mut map = BitmapLayout::try_new(rows.len(), 0)
                .and_then(|l| l.try_allocate(memory, VALID))
                .map_err(|e| diagnostic(format!("{e:?}")))?;
            for earlier in 0..index {
                map.as_mut_bytes()[earlier / 8] |= 1 << (earlier % 8);
            }
            validity = Some(map);
        }
    }
    let nulls = validity.map(|map| NullBuffer::new(map.freeze()));
    Ok(Arc::new(PrimitiveArray::<T>::new(values.freeze(), nulls)))
}

fn referenced(expr: &Expr, columns: &mut Vec<(usize, SqlType)>) -> Result<()> {
    if expr.get_tp() == ExprType::ColumnRef {
        let slot =
            usize::try_from(expr.get_val().read_i64().map_err(diagnostic)?).map_err(diagnostic)?;
        let declared = (slot, field_type(expr.get_field_type())?);
        if !columns.contains(&declared) {
            columns.push(declared);
        }
    }
    for child in expr.get_children() {
        referenced(child, columns)?;
    }
    Ok(())
}

fn warning_batch_input_fits(field: &FieldType) -> bool {
    match field.as_accessor().tp() {
        FieldTypeTp::LongLong => true,
        FieldTypeTp::VarChar | FieldTypeTp::VarString | FieldTypeTp::String => {
            // Every supported charset uses at most four bytes per declared
            // character. Binary offsets cover the sum for this input page.
            const MAX_CHAR_WIDTH: usize = i32::MAX as usize / 4 / SELECTION_BATCH_ROWS;
            usize::try_from(field.get_flen())
                .is_ok_and(|width| (1..=MAX_CHAR_WIDTH).contains(&width))
        }
        _ => false,
    }
}

fn unary_warning_templates_supported(expr: &Expr) -> bool {
    // The real-to-integer kernel can report a different 1690 template from
    // the integer and charset conditions accepted by this adapter.
    (expr.get_tp() != ExprType::ScalarFunc || expr.get_sig() != ScalarFuncSig::CastRealAsInt)
        && expr
            .get_children()
            .iter()
            .all(unary_warning_templates_supported)
}

pub(crate) struct BoundInputs {
    pub(crate) typed: TypedInputs,
    pub(crate) arrow: Arc<Schema>,
    pub(crate) bound: Vec<BoundExpression>,
    pub(crate) logical: Vec<(String, SqlType, bool)>,
    layouts: Box<[PhysicalLayout]>,
}

fn unsigned_json_cast(expr: &Expr) -> bool {
    expr.get_sig() == ScalarFuncSig::CastJsonAsInt
        && expr.get_field_type().as_accessor().is_unsigned()
}

/// Use the native compiler when a typed operand needs the host's value semantics.
pub(crate) fn requires_native_typed_value(
    expressions: &[Expr],
    native: &[FieldType],
    config: &Arc<EvalConfig>,
) -> bool {
    let mut context = EvalContext::new(Arc::clone(config));
    needs_native_values(expressions, native, &mut context) || context.warnings.warning_cnt != 0
}

fn needs_native_values(expressions: &[Expr], native: &[FieldType], context: &mut EvalContext) -> bool {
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
            ExprType::Float32 | ExprType::Float64 | ExprType::MysqlTime | ExprType::MysqlDuration
                | ExprType::TiDbVectorFloat32
        ) {
            return typed_literal(expr, context).is_err();
        }
        if expr.get_tp() == ExprType::ColumnRef {
            return expr
                .get_val()
                .read_i64()
                .ok()
                .and_then(|slot| usize::try_from(slot).ok())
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

/// A temporal precision that the shared rules or TiKV's DATE reader reject.
fn invalid_temporal_precision(f: &FieldType) -> bool {
    use FieldTypeTp::{Date, DateTime, Duration, Timestamp};
    matches!(f.as_accessor().tp(), Date | DateTime | Timestamp | Duration) && field_type(f).is_err()
}

impl BoundInputs {
    pub(crate) fn new(
        exprs: &[Expr],
        native: &[FieldType],
        config: Arc<EvalConfig>,
        id: &str,
        anchor: bool,
    ) -> Result<Option<Self>> {
        // A declaration TiKV does not carry or a statement value TiForth
        // cannot represent keeps the plan native.
        if let Some(decline) = uncarried(exprs, native) {
            record_decline(id, &decline);
            return Ok(None);
        }
        let statement = match statement_settings(&config).and_then(|settings| {
            StatementContext::try_from(settings)
                .map_err(|_| Decline::Statement("statement settings"))
        }) {
            Ok(context) => Arc::new(context),
            Err(decline) => {
                record_decline(id, &decline);
                return Ok(None);
            }
        };
        let mut columns = Vec::new();
        for expr in exprs {
            referenced(expr, &mut columns)?;
        }
        columns.sort_by_key(|(slot, _)| *slot);
        let slots: Vec<_> = columns.iter().map(|(slot, _)| *slot).collect();
        let fields: Vec<_> = slots
            .iter()
            .map(|&slot| {
                native
                    .get(slot)
                    .cloned()
                    .ok_or_else(|| diagnostic("unknown source slot"))
            })
            .collect::<Result<_>>()?;
        let mut logical: Vec<_> = columns.iter().zip(&fields).enumerate().map(|(i, ((slot, declared), field))| {
            let stored = field_type(field)?;
            // A SQL-bound expression may use a legacy collation declaration on
            // the same byte column a newer TableReader encodes with a negative
            // collation ID. Preserve the expression's exact registry identity
            // while decoding the physical value with the actual child type.
            let same_byte_column = matches!((stored.kind, declared.kind),
                (SqlKind::Binary(a), SqlKind::Binary(b)) if a.charset_id == b.charset_id && a.collation_id == b.collation_id);
            if stored != *declared && !same_byte_column {
                return Err(diagnostic("column reference and scan types disagree"));
            }
            Ok((format!("col_{slot}_{i}"), *declared, wire(field).declared_nullable()))
        }).collect::<Result<_>>()?;
        if anchor {
            // Only the row positions of the source slice cross this boundary.
            let ty = SqlType::new(SqlKind::Signed {
                original_bits: 64,
                display_width: None,
            })
            .map_err(diagnostic)?;
            logical.push(("source_row".into(), ty, false));
        }
        let lf = Self::fields(&logical);
        // A TiKV executor's FieldType describes the SQL result. It does not
        // guarantee the native working scale or any of its nine words.
        let layouts = lf
            .iter()
            .map(|field| {
                if matches!(field.sql_type.kind, SqlKind::Decimal { .. }) {
                    PhysicalLayout::DecimalIntermediate(DecimalIntermediateLayout::Words)
                } else {
                    PhysicalLayout::Default
                }
            })
            .collect::<Box<[_]>>();
        let schema = LogicalSchema::new(&lf)
            .and_then(|schema| schema.with_layouts(&layouts))
            .map_err(diagnostic)?;
        let mut lowering = Lowering {
            context: EvalContext::new(Arc::clone(&config)),
            working_multiply: false,
            working_decimal_call: false,
        };
        let bound = exprs
            .iter()
            .map(|e| -> LowerResult<_> {
                // Native TiKV separates scalar JSON truth from vector JSON
                // truth. The common predicate has only one truth contract.
                if anchor && matches!(declared_type(e)?.kind, SqlKind::Json(_)) {
                    attempt(id);
                    return Err(diagnostic(
                        "bare JSON predicates have distinct native scalar and vector truth rules",
                    ).into());
                }
                let bound =
                    lower(e, schema, &columns, id, None, statement.settings(), &mut lowering)?;
                if anchor {
                    Ok(tiforth_operator::selection::bind_truth(bound)
                        .map_err(|error| diagnostic(format!("{error:?}")))?)
                } else {
                    Ok(bound)
                }
            })
            .collect::<LowerResult<Vec<_>>>();
        let bound = match bound {
            Ok(bound) => bound,
            Err(LowerError::CatalogDeclined) => return Ok(None),
            Err(LowerError::Invalid(error)) => return Err(error),
        };
        if lowering.context.warnings.warning_cnt != 0 {
            return Err(diagnostic("literal decoding requires native diagnostics"));
        }
        // The Working multiplication must preserve the Go producer's digit
        // counts through every input, including a fitted intermediate.
        // Until this contract is supported, keep the whole operator native.
        if lowering.working_multiply {
            record_decline(id, &Decline::Unsupported("DECIMAL multiplication with a Working result"));
            return Ok(None);
        }
        // Native evaluation is faster for these calls, but must not expose
        // diagnostics from a skipped operand anywhere in the fallback unit.
        if lowering.working_decimal_call
            && !bound.iter().any(BoundExpression::may_report_from_skipped_operand)
            && !(anchor && bound.iter().skip(1).any(BoundExpression::may_report))
        {
            record_decline(id, &Decline::Unsupported("DECIMAL working-word comparison or branch"));
            return Ok(None);
        }
        let arrow = (0..lf.len())
            .map(|index| schema.arrow_field(index).map_err(diagnostic))
            .collect::<Result<Vec<_>>>()?;
        let conditions = Arc::new(Mutex::new(Conditions {
            warnings: config.new_eval_warnings(),
            batch_warnings: false,
            error: None,
        }));
        let may_report = bound.iter().any(BoundExpression::may_report);
        let warnings_only = if may_report
            && (!anchor || bound.len() == 1)
            && fields.iter().all(warning_batch_input_fits)
            && exprs.iter().all(unary_warning_templates_supported)
        {
            let flags = statement.settings().flags;
            bound.iter().all(|expr| expr.warning_bound_per_row(flags).is_some())
        } else {
            false
        };
        let typed = TypedInputs {
            statement,
            may_report,
            warnings_only,
            ordered_with_child: false,
            slots,
            native: fields,
            context: lowering.context,
            conditions,
            #[cfg(feature = "testexport")]
            observer: crate::tiforth_projection_test::lookup(id),
        };
        Ok(Some(Self {
            typed,
            arrow: Arc::new(Schema::new(arrow)),
            bound,
            logical,
            layouts,
        }))
    }

    pub(crate) fn fields(logical: &[(String, SqlType, bool)]) -> Vec<LogicalField<'_>> {
        logical
            .iter()
            .enumerate()
            .map(|(i, (name, sql_type, nullable))| LogicalField {
                id: i as u64,
                name,
                sql_type: *sql_type,
                nullable: *nullable,
            })
            .collect()
    }

    pub(crate) fn logical_schema<'a>(
        &'a self,
        fields: &'a [LogicalField<'a>],
    ) -> Result<LogicalSchema<'a>> {
        LogicalSchema::new(fields)
            .and_then(|schema| schema.with_layouts(&self.layouts))
            .map_err(diagnostic)
    }

    /// The statement snapshot the program evaluates under.
    pub(crate) fn statement(&self) -> Arc<StatementContext> {
        self.typed.statement.clone()
    }
    pub(crate) fn reporter(
        &self,
    ) -> impl Fn(
        usize,
        ConditionLevel,
        ReportedCondition<'_>,
    ) -> std::result::Result<(), KernelError>
    + Send
    + Sync
    + 'static {
        let conditions = self.typed.conditions.clone();
        #[cfg(feature = "testexport")]
        let observer = self.typed.observer.clone();
        move |_, level, report| {
            let error = render(report).ok_or(KernelError::TypeMismatch)?;
            #[cfg(feature = "testexport")]
            if let Some(watch) = &observer {
                if let Some((message, code)) = error.evaluation_message() {
                    let state = std::str::from_utf8(&report.template.sqlstate)
                        .map_err(|_| KernelError::TypeMismatch)?;
                    static SEQUENCE: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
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
            let mut observed = conditions.lock().unwrap();
            match level {
                ConditionLevel::Warning => observed.warnings.append_warning(error),
                ConditionLevel::Error => observed.error = Some(error),
            }
            Ok(())
        }
    }
}

impl Plan {
    #[cfg(test)]
    pub(crate) fn bind_resolved(
        desc: &Projection,
        native: &[FieldType],
        quota: Arc<MemoryQuota>,
        config: Arc<EvalConfig>,
        id: &str,
    ) -> Result<Self> {
        Self::try_bind_resolved(desc, native, quota, config, id)?
            .ok_or_else(|| diagnostic("catalog declined the projection"))
    }

    pub(crate) fn try_bind_resolved(
        desc: &Projection,
        native: &[FieldType],
        quota: Arc<MemoryQuota>,
        config: Arc<EvalConfig>,
        id: &str,
    ) -> Result<Option<Self>> {
        let Some(inputs) = BoundInputs::new(desc.get_exprs(), native, config, id, false)? else {
            return Ok(None);
        };
        let lf = BoundInputs::fields(&inputs.logical);
        let schema = inputs.logical_schema(&lf)?;
        let outputs: Vec<_> = inputs
            .bound
            .iter()
            .enumerate()
            .map(|(i, b)| (format!("out_{i}"), b.clone()))
            .collect();
        let result = desc
            .get_exprs()
            .iter()
            .map(|e| {
                if e.get_tp() == ExprType::ColumnRef {
                    let slot = e.get_val().read_i64().map_err(diagnostic)?;
                    let index = usize::try_from(slot).map_err(diagnostic)?;
                    return native
                        .get(index)
                        .cloned()
                        .ok_or_else(|| diagnostic("unknown native output slot"));
                }
                Ok(e.get_field_type().clone())
            })
            .collect::<Result<Vec<_>>>()?;
        // Only the final projection columns cross the writer boundary.
        // Inspect the actual child field for a column reference and the
        // bound layout for every result, including branch expressions.
        for (field, expression) in result.iter().zip(&inputs.bound) {
            if let Err(decline) =
                host_binding().check_output(&wire(field), expression.physical_layout())
            {
                record_reason(id, || decline.to_string());
                return Ok(None);
            }
        }
        let memory = crate::tiforth_memory::host_memory(quota);
        attempt(id);
        let pipe = ProjectionOperator::build_bound(&outputs, schema, memory.clone(), 0)
            .map_err(diagnostic)?
            .with_output_effect_order(OutputEffectOrder::RowMajor)
            .with_config(
                ExpressionConfig::default()
                    .context(inputs.statement())
                    .diagnostics(inputs.reporter()),
            )
            .map_err(diagnostic)?;
        Ok(Some(Self {
            input: inputs.arrow,
            slots: inputs.typed.slots.clone(),
            result,
            binary: None,
            dual_binary: None,
            typed: Some(inputs.typed),
            pipe: BoundPipe::Projection(pipe),
            memory,
        }))
    }
}
