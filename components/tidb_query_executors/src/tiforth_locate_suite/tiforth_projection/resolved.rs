// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Lower already-resolved tipb expressions to TiForth. Result fields are the
//! host's wire declarations and each column refers to the actual child slot.
use std::sync::{Arc, Mutex};

use arrow_array::{Array, ArrayRef, DurationNanosecondArray, Float32Array, Float64Array, Int64Array, StructArray, UInt8Array, UInt64Array};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Schema};
use codec::prelude::NumberDecoder;
use itertools::Itertools;
use tidb_query_common::{Result, error::Error};
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeFlag, FieldTypeTp,
    codec::{
        batch::{LazyBatchColumn, LazyBatchColumnVec},
        data_type::{ChunkRef, LogicalRows, VectorValue},
        mysql::{
            DecimalDecoder, Duration, MAX_FSP, Time, TimeType, VectorFloat32Decoder, check_fsp,
            json::JsonDecoder,
        },
    },
    expr::{Error as CodecError, EvalConfig, EvalContext, EvalWarnings, Flag},
};
use tiforth_arrow_buffers::{BitmapLayout, ScalarLayout};
use tiforth_collation::{Collation, CollationMode};
use tiforth_expression::{
    BoundExpression, CallOptions, Conditional, OutputEffectOrder, ResultType, Scalar,
};
use tiforth_functions::{CharsetCondition, ConditionLevel, IntegerCondition, KernelError};
use tiforth_memory::{HostMemory, SiteId};
use tiforth_operator::catalog::{Projection as ProjectionOperator, UnsupportedOperator};
use tiforth_semantic_context::{
    KnownSourceFlags, RawSourceFlags, ReportedCondition, SourceErrorGroup, SourceErrorLevel,
};
use tiforth_types::{
    ByteSemantics, DateTimeValue, DecimalIntermediateLayout, JsonEncoding, LogicalField,
    LogicalSchema, PhysicalLayout, SqlKind, SqlType,
    mysql::{FieldMetadata, FieldPurpose, WireFieldType},
};
use tikv_util::memory::MemoryQuota;
use tipb::{Expr, ExprType, FieldType, Projection, ScalarFuncSig};

use super::{BoundPipe, Plan, binary::BinaryInput, column_values, diagnostic};
use crate::tiforth_resolved::{attempt, bind, binding_error, operator_error};

fn semantics(f: &FieldType) -> Result<ByteSemantics> {
    let collate = f.get_collate();
    let mode = if collate < 0 {
        CollationMode::New
    } else {
        CollationMode::Legacy
    };
    Collation::semantics(collate.unsigned_abs(), mode)
        .ok_or_else(|| diagnostic(format!("unknown collation {collate}")))
}

/// TiDB's declaration in the form every host passes to the shared mapping.
fn wire_field(f: &FieldType) -> WireFieldType {
    WireFieldType {
        code: f.get_tp(),
        flags: f.get_flag(),
        flen: f.get_flen(),
        decimal: f.get_decimal(),
        elems: f.get_elems().len(),
        array: f.get_array(),
    }
}

/// Apply the shared wire field rules to a declaration this reader decodes.
fn field_metadata(f: &FieldType, purpose: FieldPurpose) -> Result<FieldMetadata> {
    use FieldTypeTp::*;
    let native_code = f.as_accessor().tp();
    // Reader capabilities: the codes these typed inputs and literals decode.
    let bytes = match native_code {
        Tiny | Short | Int24 | Long | LongLong | Float | Double | NewDecimal | Json | Date | DateTime
        | Timestamp | Duration | TiDbVectorFloat32 => None,
        VarChar | VarString | String | TinyBlob | Blob | MediumBlob | LongBlob => Some(semantics(f)?),
        other => return Err(diagnostic(format!("unrepresentable source field {other:?}"))),
    };
    // The shared rules ignore a DATE precision, as Go does. TiKV's native
    // Time decoder still validates it with check_fsp, so keep that limit.
    if native_code == Date {
        let fsp = i8::try_from(f.get_decimal()).map_err(diagnostic)?;
        check_fsp(fsp).map_err(|error| diagnostic(format!("{error:?}")))?;
    }
    wire_field(f)
        .field_metadata(bytes, purpose)
        .map_err(|error| diagnostic(format!("{error:?}")))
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

fn go_storage_operand(expr: &Expr) -> Option<String> {
    let mut value = expr.get_val();
    match expr.get_tp() {
        // Go PBToExpr sets Column.Index for evaluation. Column.StringWithCtx
        // prints the zero UniqueID left by deserialization.
        ExprType::ColumnRef => Some("Column#0".into()),
        ExprType::Int64 => Some(value.read_i64().ok()?.to_string()),
        ExprType::Uint64 => Some(value.read_u64().ok()?.to_string()),
        ExprType::ScalarFunc if expr.get_sig() == ScalarFuncSig::PlusInt => {
            let [left, right] = expr.get_children() else {
                return None;
            };
            Some(format!(
                "sig_*expression.builtinarithmeticplusintsig({}, {})",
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

fn lower(
    expr: &Expr,
    input: LogicalSchema<'_>,
    columns: &[(usize, SqlType)],
    id: &str,
    string_cast_argument: bool,
    context: &mut EvalContext,
) -> Result<BoundExpression> {
    let field = expr.get_field_type();
    let ty = declared_type(expr)?;
    let mut v = expr.get_val();
    match expr.get_tp() {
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
        | ExprType::TiDbVectorFloat32 => typed_literal(expr, context),
        ExprType::MysqlDecimal => {
            let decimal = v.read_decimal().map_err(diagnostic)?;
            let SqlKind::Decimal { precision, scale } = ty.kind else {
                return Err(diagnostic("DECIMAL literal lacks a DECIMAL declaration"));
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
                _ => return Err(diagnostic("unrepresentable null")),
            };
            BoundExpression::literal(ty, value).map_err(|e| diagnostic(format!("{e:?}")))
        }
        ExprType::ScalarFunc => {
            if unsigned_json_cast(expr) {
                return Err(diagnostic(
                    "unsigned JSON integer CAST requires the native compiler",
                ));
            }
            let string_cast = expr.get_sig() == ScalarFuncSig::CastStringAsString;
            let mut children: Vec<_> = expr
                .get_children()
                .iter()
                .map(|c| lower(c, input, columns, id, string_cast, context))
                .collect::<Result<_>>()?;
            use ScalarFuncSig::*;
            if matches!(expr.get_sig(), IfDecimal | CaseWhenDecimal) {
                let kind = match expr.get_sig() {
                    IfDecimal => Conditional::If,
                    _ => Conditional::CaseWhen,
                };
                if kind == Conditional::CaseWhen && children.len() % 2 == 0 {
                    children.push(
                        BoundExpression::literal(ty, Scalar::TypedNull(ty))
                            .map_err(|error| diagnostic(format!("{error:?}")))?,
                    );
                }
                let last = children.len().saturating_sub(1);
                let mut nullable = false;
                for (index, child) in children.iter_mut().enumerate() {
                    if index < last && index % 2 == 0 {
                        *child = tiforth_operator::selection::bind_truth(child.clone())
                            .map_err(|error| diagnostic(format!("{error:?}")))?;
                    } else {
                        nullable |= child.result_type().nullable;
                    }
                }
                return BoundExpression::conditional(
                    kind,
                    children,
                    ResultType { sql_type: ty, nullable },
                ).map_err(|error| diagnostic(format!("{error:?}")));
            }
            let args: Vec<_> = children.iter().map(BoundExpression::result_type).collect();
            // Both declarations already passed the shared wire field rules.
            let width = |f: &FieldType| {
                field_metadata(f, FieldPurpose::InputColumn).ok().and_then(|field| field.length)
            };
            let options = match expr.get_sig() {
                MultiplyDecimal => CallOptions::DecimalResult(ty),
                Hour | Month => CallOptions::TemporalOperandErrorsPropagate,
                Locate2Args | Locate3Args | Locate2ArgsUtf8 | Locate3ArgsUtf8 => {
                    CallOptions::Collation(semantics(field)?)
                }
                CastStringAsInt | CastRealAsInt => {
                    let meta: tipb::InUnionMetadata =
                        protobuf::parse_from_bytes(v).map_err(|e| diagnostic(format!("{e:?}")))?;
                    CallOptions::IntegerCast {
                        result: ty,
                        in_union: meta.get_in_union(),
                    }
                }
                CastStringAsString | CastIntAsString | CastRealAsString | CastTimeAsString => {
                    CallOptions::BytesCast {
                        result: ty,
                        source_width: expr
                            .get_children()
                            .first()
                            .and_then(|c| width(c.get_field_type())),
                        target_width: width(field),
                        pad_to_width: field.as_accessor().tp() == FieldTypeTp::String
                            && field.get_charset() == "binary",
                    }
                }
                FromBinary if string_cast_argument && v.is_empty() => {
                    // Pinned Go can serialize the same enclosing CAST with either
                    // decode policy. The catalog must refuse the missing policy.
                    CallOptions::MissingCharsetConversionPolicy
                }
                FromBinary | ToBinary => {
                    // The pinned coprocessor defines no conversion-policy metadata:
                    // both byte conversion signatures use the strict native call.
                    if !v.is_empty() {
                        return Err(diagnostic("unrecognized conversion metadata"));
                    }
                    let declared = if expr.get_sig() == FromBinary {
                        field
                    } else {
                        expr.get_children()
                            .first()
                            .ok_or_else(|| diagnostic("missing ToBinary source"))?
                            .get_field_type()
                    };
                    let storage_charset_id = if declared.get_charset().is_empty() {
                        semantics(declared)?.charset_id
                    } else {
                        tiforth_functions::Charset::from_name(declared.get_charset())
                            .ok_or_else(|| diagnostic("unknown declared storage character set"))?
                            .id()
                    };
                    // Go serializes the function's evaluation collation here. ToBinary
                    // produces a binary value even when that collation is utf8mb4_bin.
                    let result = if expr.get_sig() == ToBinary && field.get_charset() == "binary" {
                        let binary = tiforth_functions::Charset::Binary.id() as i32;
                        let mut value_type = field.clone();
                        value_type.set_collate(if field.get_collate() < 0 {
                            -binary
                        } else {
                            binary
                        });
                        result_type(&value_type)?
                    } else {
                        ty
                    };
                    CallOptions::CharsetConversion {
                        storage_charset_id,
                        result,
                        invalid_as_warning: false,
                    }
                }
                _ => CallOptions::None,
            };
            attempt(id);
            let mut fun = bind(&format!("{:?}", expr.get_sig()), &args, options)
                .map_err(|error| binding_error(id, error))?;
            if let (PlusInt, [left, right]) = (expr.get_sig(), expr.get_children()) {
                if let (Some(left), Some(right)) =
                    (go_storage_operand(left), go_storage_operand(right))
                {
                    fun = fun
                        .with_arithmetic_diagnostic_expression(Arc::from(format!("({left} + {right})")))
                        .map_err(|e| diagnostic(format!("{e:?}")))?;
                }
            }
            BoundExpression::from_bound_call(fun, children)
                .map_err(|e| diagnostic(format!("{e:?}")))
        }
        other => Err(diagnostic(format!("unrepresentable literal {other:?}"))),
    }
}

struct Conditions {
    warnings: EvalWarnings,
    // Present only while publishing one fully drained unary response. One
    // position per retained detail, in the stage reporter's row order.
    warning_rows: Option<Vec<usize>>,
    error: Option<CodecError>,
}

fn warning_details(conditions: &mut Conditions) -> impl Iterator<Item = (usize, tipb::Error)> + '_ {
    let rows = conditions.warning_rows.as_mut().unwrap();
    debug_assert_eq!(rows.len(), conditions.warnings.warnings.len());
    rows.drain(..).zip(conditions.warnings.warnings.drain(..))
}

fn render(report: ReportedCondition<'_>) -> Option<CodecError> {
    if report == tiforth_functions::decimal_overflow() {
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
    } else if let Some(numeric) = tiforth_expression::NumericCondition::from_report(report) {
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

fn flags(config: &EvalConfig) -> Result<KnownSourceFlags> {
    let mut levels = [SourceErrorLevel::Error as u8; 7];
    let truncate = if config.flag.contains(Flag::IGNORE_TRUNCATE) {
        SourceErrorLevel::Ignore
    } else if config.flag.contains(Flag::TRUNCATE_AS_WARNING) {
        SourceErrorLevel::Warn
    } else {
        SourceErrorLevel::Error
    };
    levels[SourceErrorGroup::Truncate as usize] = truncate as u8;
    let raw = config.flag.bits();
    KnownSourceFlags::try_from_raw(RawSourceFlags {
        sql_mode_raw: config.sql_mode.bits(),
        sql_mode_known: config.sql_mode.bits(),
        conversion_flags_raw: (raw & 3) as u16,
        pushdown_flags_raw: Some(raw),
        error_levels_raw: levels,
    })
    .map_err(|e| diagnostic(format!("statement flags {e:?}")))
}

pub(crate) const SELECTION_BATCH_ROWS: usize = 64;
const MAX_WARNING_MARKERS: usize = 256;

#[derive(Clone)]
pub(crate) struct WarningSource {
    conditions: Arc<Mutex<Conditions>>,
    per_row: usize,
}

pub(crate) struct UnaryWarningOrder {
    selection: WarningSource,
    projection: WarningSource,
}

impl UnaryWarningOrder {
    pub(crate) fn enable(&self) {
        for source in [&self.selection, &self.projection] {
            source.conditions.lock().unwrap().warning_rows = Some(Vec::new());
        }
    }
}

pub(crate) struct TypedInputs {
    may_report: bool,
    warnings_per_row: Option<usize>,
    ordered_with_child: bool,
    selection_warnings: Option<WarningSource>,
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

    pub(crate) fn warning_source(&self) -> Option<WarningSource> {
        Some(WarningSource {
            conditions: self.conditions.clone(),
            per_row: self.warnings_per_row?,
        })
    }

    pub(crate) fn order_unary_warnings(
        &mut self,
        selection: WarningSource,
    ) -> Option<UnaryWarningOrder> {
        let projection = self.warning_source()?;
        let max_markers = selection
            .per_row
            .checked_add(projection.per_row)?
            .checked_mul(SELECTION_BATCH_ROWS)?;
        if max_markers > MAX_WARNING_MARKERS {
            return None;
        }
        self.selection_warnings = Some(selection.clone());
        Some(UnaryWarningOrder {
            selection,
            projection,
        })
    }

    pub(crate) fn tracks_warning_rows(&self) -> bool {
        self.conditions.lock().unwrap().warning_rows.is_some()
    }

    pub(crate) fn child_demand(&self, requested: usize) -> usize {
        if self.ordered_with_child
            && (self.selection_warnings.is_none()
                || self.conditions.lock().unwrap().warning_rows.is_none())
        {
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
        if conditions.warning_rows.is_some() {
            // The root projection will merge both stages' capped lists.
            return;
        }
        warnings.merge(&mut conditions.warnings);
        // EvalWarnings::merge appends values but leaves the source counter
        // intact (including when the destination has no detail slots left).
        // Hand off this page's diagnostics exactly once.
        conditions.warnings.warning_cnt = 0;
        conditions.warnings.warnings.clear();
    }

    pub(crate) fn take_projection_warnings(
        &self,
        survivors: &[usize],
        warnings: &mut EvalWarnings,
    ) {
        let Some(selection) = &self.selection_warnings else {
            self.take_warnings(warnings);
            return;
        };
        let mut projection = self.conditions.lock().unwrap();
        if projection.warning_rows.is_none() {
            drop(projection);
            self.take_warnings(warnings);
            return;
        }
        let mut selection = selection.conditions.lock().unwrap();
        // For this scan-rooted pair the native logical indices start as
        // 0..n. Selection retains exactly the physical indices of survivors;
        // projection reports offsets into that compact, ordered subset.
        let count = std::mem::take(&mut selection.warnings.warning_cnt)
            + std::mem::take(&mut projection.warnings.warning_cnt);
        let selection_rows = warning_details(&mut selection);
        let projection_rows =
            warning_details(&mut projection).map(|(row, detail)| (survivors[row], detail));
        // Both stage lists are row-ordered and contain their first K details.
        // No detail later than K in either list can enter the combined first K.
        // On the same row, the selection precedes the projection.
        let ordered = selection_rows.merge_by(projection_rows, |a, b| a.0 <= b.0);
        warnings.merge_ordered(count, ordered.map(|(_, detail)| detail));
    }

    pub(crate) fn arrays(
        &mut self,
        columns: &mut LazyBatchColumnVec,
        rows: &[usize],
        schema: &Schema,
        memory: &HostMemory,
    ) -> Result<Vec<ArrayRef>> {
        const INPUT: SiteId = SiteId {
            version: 1,
            site: 0x4b02,
        };
        const VALID: SiteId = SiteId {
            version: 1,
            site: 0x4b03,
        };
        let mut arrays = Vec::with_capacity(self.native.len());
        for (i, field) in self.native.iter().enumerate() {
            let arrow = schema.field(i);
            let column = &mut columns[self.slots[i]];
            let json = JsonEncoding::from_arrow_field(arrow).map_err(diagnostic)?;
            if arrow.data_type() == &DataType::Binary && json.is_none() {
                arrays.push(
                    BinaryInput::new(field.clone(), self.context.cfg.clone())
                        .read(column, rows, memory)?,
                );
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
                    VectorValue::Int(v) => v.get_option_ref(row).map(|v| *v as u64),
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
                    // validity bit; see observed_schema.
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
                DataType::UInt64 => Arc::new(UInt64Array::new(data, nulls)),
                DataType::Int64 => Arc::new(Int64Array::new(data.into_inner().into(), nulls)),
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

/// The Arrow schema of an input page built from `arrays`. TiKV storage can
/// hold a NULL under a NOT NULL declaration. The page relaxes only the fields
/// that hold one, so TiForth binds the physical validity, and the host applies
/// the declaration to the rows it receives with `check_declared_at`
/// (docs/requirements.md#declared-not-null-at-host-receipt).
pub(crate) fn observed_schema(declared: &Arc<Schema>, arrays: &[ArrayRef]) -> Arc<Schema> {
    let relax = |(field, array): (&Arc<arrow_schema::Field>, &ArrayRef)| {
        !field.is_nullable() && array.null_count() != 0
    };
    if !declared.fields().iter().zip(arrays).any(relax) {
        return declared.clone();
    }
    let fields: Vec<_> = declared
        .fields()
        .iter()
        .zip(arrays)
        .map(|(field, array)| {
            if relax((field, array)) {
                Arc::new(field.as_ref().clone().with_nullable(true))
            } else {
                field.clone()
            }
        })
        .collect();
    Arc::new(Schema::new_with_metadata(fields, declared.metadata().clone()))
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
    fn is_decimal(expr: &Expr) -> bool {
        expr.get_field_type().as_accessor().tp() == FieldTypeTp::NewDecimal
    }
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
        let children = expr.get_children();
        let working_child = |child: &Expr| {
            is_decimal(child)
                && matches!(
                    child.get_tp(),
                    ExprType::ColumnRef | ExprType::MysqlDecimal | ExprType::ScalarFunc
                )
        };
        (expr.get_tp() == ExprType::ScalarFunc
            && (unsigned_json_cast(expr)
                || ((is_decimal(expr) || children.iter().any(working_child))
                    && !supported_decimal_call(expr))))
            || needs_native_values(children, native, context)
    })
}

/// A temporal precision that the shared rules or TiKV's DATE reader reject.
fn invalid_temporal_precision(f: &FieldType) -> bool {
    use FieldTypeTp::{Date, DateTime, Duration, Timestamp};
    matches!(f.as_accessor().tp(), Date | DateTime | Timestamp | Duration) && field_type(f).is_err()
}

fn supported_decimal_call(expr: &Expr) -> bool {
    use ScalarFuncSig::*;
    match expr.get_sig() {
        UnaryNotDecimal | DecimalIsTrue | DecimalIsTrueWithNull | DecimalIsFalse
        | DecimalIsFalseWithNull | EqDecimal | NeDecimal | LtDecimal | LeDecimal
        | GtDecimal | GeDecimal | NullEqDecimal => true,
        MultiplyDecimal => true,
        IfDecimal | CaseWhenDecimal => {
            let children = expr.get_children();
            let expected = result_type(expr.get_field_type()).ok();
            let last = children.len().saturating_sub(1);
            expected.is_some() && children.iter().enumerate().all(|(i, child)| {
                (i < last && i % 2 == 0) || declared_type(child).ok() == expected
            })
        }
        _ => false,
    }
}

impl BoundInputs {
    pub(crate) fn new(
        exprs: &[Expr],
        native: &[FieldType],
        config: Arc<EvalConfig>,
        id: &str,
        anchor: bool,
    ) -> Result<Self> {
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
            Ok((format!("col_{slot}_{i}"), *declared, wire_field(field).declared_nullable()))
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
        let schema = LogicalSchema::new(&lf, [0; 32])
            .and_then(|schema| schema.with_layouts(&layouts))
            .map_err(diagnostic)?;
        let mut context = EvalContext::new(Arc::clone(&config));
        let bound: Vec<_> = exprs
            .iter()
            .map(|e| {
                // Native TiKV separates scalar JSON truth from vector JSON
                // truth. The common predicate has only one truth contract.
                if anchor && matches!(declared_type(e)?.kind, SqlKind::Json(_)) {
                    attempt(id);
                    return Err(diagnostic(
                        "bare JSON predicates have distinct native scalar and vector truth rules",
                    ));
                }
                let bound = lower(e, schema, &columns, id, false, &mut context)?;
                if anchor {
                    tiforth_operator::selection::bind_truth(bound)
                        .map_err(|error| diagnostic(format!("{error:?}")))
                } else {
                    Ok(bound)
                }
            })
            .collect::<Result<_>>()?;
        if context.warnings.warning_cnt != 0 {
            return Err(diagnostic("literal decoding requires native diagnostics"));
        }
        let arrow = (0..lf.len())
            .map(|index| schema.arrow_field(index).map_err(diagnostic))
            .collect::<Result<Vec<_>>>()?;
        let conditions = Arc::new(Mutex::new(Conditions {
            warnings: config.new_eval_warnings(),
            warning_rows: None,
            error: None,
        }));
        let may_report = bound.iter().any(BoundExpression::may_report);
        let warnings_per_row = if may_report
            && (!anchor || bound.len() == 1)
            && fields.iter().all(warning_batch_input_fits)
            && exprs.iter().all(unary_warning_templates_supported)
        {
            let flags = flags(&config)?;
            bound.iter().try_fold(0usize, |total, expr| {
                total.checked_add(expr.warning_bound_per_row(flags)?)
            })
        } else {
            None
        };
        let typed = TypedInputs {
            may_report,
            warnings_per_row,
            ordered_with_child: false,
            selection_warnings: None,
            slots,
            native: fields,
            context,
            conditions,
            #[cfg(feature = "testexport")]
            observer: crate::tiforth_projection_test::lookup(id),
        };
        Ok(Self {
            typed,
            arrow: Arc::new(Schema::new(arrow)),
            bound,
            logical,
            layouts,
        })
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
        LogicalSchema::new(fields, [0; 32])
            .and_then(|schema| schema.with_layouts(&self.layouts))
            .map_err(diagnostic)
    }

    pub(crate) fn policy(&self) -> Result<KnownSourceFlags> {
        flags(&self.typed.context.cfg)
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
        move |row, level, report| {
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
                ConditionLevel::Warning => {
                    let before = observed.warnings.warnings.len();
                    observed.warnings.append_warning(error);
                    if observed.warnings.warnings.len() > before {
                        if let Some(rows) = &mut observed.warning_rows {
                            rows.push(row);
                        }
                    }
                }
                ConditionLevel::Error => observed.error = Some(error),
            }
            Ok(())
        }
    }
}

impl Plan {
    pub(crate) fn bind_resolved(
        desc: &Projection,
        native: &[FieldType],
        quota: Arc<MemoryQuota>,
        config: Arc<EvalConfig>,
        id: &str,
    ) -> Result<Self> {
        let inputs = BoundInputs::new(desc.get_exprs(), native, config, id, false)?;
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
        let memory = crate::tiforth_memory::host_memory(quota);
        attempt(id);
        let pipe = ProjectionOperator::build_bound(&outputs, schema, memory.clone(), 0)
            .map_err(|e| {
                e.unsupported()
                    .map_or_else(|| diagnostic(e), |e| operator_error(id, e))
            })?
            .with_output_effect_order(OutputEffectOrder::RowMajor)
            .with_statement(inputs.policy()?, inputs.reporter());
        Ok(Self {
            input: inputs.arrow,
            slots: inputs.typed.slots.clone(),
            result,
            binary: None,
            dual_binary: None,
            typed: Some(inputs.typed),
            pipe: BoundPipe::Projection(pipe),
            memory,
        })
    }
}
