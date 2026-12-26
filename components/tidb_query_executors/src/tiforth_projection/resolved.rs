// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Lower already-resolved tipb expressions to TiForth. Result fields are the
//! host's wire declarations and each column refers to the actual child slot.
use std::{borrow::Cow, sync::Arc};

use arrow_array::{
    ArrayRef, DurationNanosecondArray, Float64Array, NullArray, PrimitiveArray, StructArray,
    UInt8Array, UInt64Array,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, FieldRef, Schema, SchemaRef};
use codec::prelude::NumberDecoder;
use smallvec::SmallVec;
use tidb_query_common::{Result, error::Error};
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeTp,
    codec::{
        batch::LazyBatchColumn,
        data_type::{ChunkRef, ChunkedVecSized, Int, LogicalRows, VectorValue},
        datum_codec::decode_int_datum,
        mysql::{DecimalDecoder, MAX_FSP, Time, TimeType},
    },
    expr::{Error as CodecError, EvalConfig, EvalContext, EvalWarnings},
};
use tiforth_collation::charset::CharsetCondition;
use tiforth_expression::BoundExpression;
#[cfg(test)]
use tiforth_functions::statement::StatementSettings;
use tiforth_functions::{
    cast::IntegerCondition,
    scalar::{BIGINT, ConditionLevel, KernelError, RegistryError, SessionCapabilities},
};
#[cfg(all(test, feature = "testexport"))]
use tiforth_host_binding::NodeBinding;
use tiforth_host_binding::{
    CallMetadata, Constant, ConstantValue, Decline, HostTree, NodeKind, ScalarSig, TreeError,
    WireField,
};
use tiforth_memory::{BitmapLayout, HostMemory, ScalarLayout, SiteId};
use tiforth_operator::partition_keys::PartitionKey;
use tiforth_types::{
    DateTimeValue, DecimalIntermediateLayout, IntegerStorage, IntegerWord, LogicalField,
    LogicalSchema, PhysicalLayout, RecordBatchLayout, SqlKind, SqlType, binary_json::JsonEncoding,
    statement::RenderedCondition,
};
use tikv_util::buffer_vec::BufferVec;
#[cfg(test)]
use tipb::ScalarFuncSig;
use tipb::{Expr, ExprType, FieldType, Projection};

use super::{
    binary::BinaryInput,
    column_values::{self, VARIABLE_INPUT},
    diagnostic,
    numbered::{self, Numbered},
};
use crate::{
    tiforth_field::{TIKV_CARRIERS, column_offset, reads_number, wire},
    tiforth_resolved::{
        RequestStatement, attempt, host_binding, node_kind, record_decline, record_reason,
        unrenderable_call,
    },
    tiforth_scan::set_prefix,
};

/// The SQL type of a column, a constant or a result. A declaration that no Go
/// plan holds fails the request.
pub(crate) fn field_type(f: &FieldType) -> Result<SqlType> {
    let declared = wire(f);
    TIKV_CARRIERS
        .check(&declared)
        .and_then(|()| declared.sql_type())
        .map_err(|decline| {
            let (length, decimal) = (f.get_flen(), f.get_decimal());
            diagnostic(format!("{decline} (length {length}, decimal {decimal})"))
        })
}

/// ColumnRef is an offset. Both TiKV RPN ret_field_type and Go PBToExpr
/// read its type from the child schema, even if a producer attached a
/// placeholder type (e.g. Long on the name column of an index lookup).
/// Preserve an existing expression's collation mode when its ID matches
/// the scan column: a TableReader can carry the other framework sign. The
/// flag that reads an ENUM or a SET as its number belongs to the reference.
fn input_field<'a>(expr: &'a Expr, native: &'a [FieldType]) -> &'a FieldType {
    let hint = expr.get_field_type();
    if expr.get_tp() != ExprType::ColumnRef {
        return hint;
    }
    let Some(field) = column_offset(expr).and_then(|slot| native.get(slot)) else {
        // referenced() reports malformed offsets and out-of-range slots.
        return hint;
    };
    if hint.get_tp() == field.get_tp() && reads_number(hint) {
        return hint;
    }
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

#[cfg(test)]
mod tests {
    use codec::prelude::NumberEncoder;
    use protobuf::Message;

    use super::{
        Arc, EvalConfig, Expr, ExprType, FieldType, FieldTypeTp, ScalarFuncSig, SqlKind, field_type,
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

    /// One output over `native`, as a Projection binds it.
    fn bind(
        expr: Expr,
        native: &[FieldType],
    ) -> tidb_query_common::Result<Option<super::BoundInputs>> {
        let config = Arc::new(EvalConfig::default());
        let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
        super::BoundInputs::new(&[expr], native, config, &settings, "one-output", false)
    }

    // FLOAT(7,2), DOUBLE UNSIGNED and DECIMAL(10,2) UNSIGNED, as TiDB sends them.
    #[test]
    fn a_result_binds_at_every_real_and_decimal_declaration() {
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
        let mut bigint = FieldType::from(FieldTypeTp::LongLong);
        bigint.set_flen(20);
        for (sig, field) in [
            (ScalarFuncSig::CastIntAsReal, float),
            (ScalarFuncSig::CastIntAsReal, double),
            (ScalarFuncSig::CastIntAsDecimal, decimal),
        ] {
            let stored = [field.clone()];
            assert!(bind(column(0, field.clone()), &stored).unwrap().is_some());
            let produced = call(sig, field.clone(), vec![column(0, bigint.clone())]);
            let bound = bind(produced, std::slice::from_ref(&bigint)).unwrap();
            assert!(bound.is_some(), "{field:?}");
        }
    }

    #[test]
    fn a_real_of_either_width_casts_to_a_string() {
        let mut text = FieldType::from(FieldTypeTp::VarString);
        text.set_flen(-1);
        text.set_collate(-63);
        text.set_charset("binary".into());
        for source in [FieldTypeTp::Float, FieldTypeTp::Double] {
            let field = FieldType::from(source);
            let cast = call(
                ScalarFuncSig::CastRealAsString,
                text.clone(),
                vec![column(0, field.clone())],
            );
            assert!(bind(cast, &[field]).unwrap().is_some(), "{source:?}");
        }
    }

    /// Go computes the year of a TIME from the current date in the session
    /// zone (`Duration.ConvertToYear`). No other TIME cast needs them.
    #[test]
    fn a_time_casts_to_a_year_by_the_clock_and_the_zone() {
        let time = FieldType::from(FieldTypeTp::Duration);
        for (target, zoned) in [(FieldTypeTp::Year, true), (FieldTypeTp::LongLong, false)] {
            let mut target = FieldType::from(target);
            target.set_flen(if zoned { 4 } else { 20 });
            let cast = call(
                ScalarFuncSig::CastDurationAsInt,
                target,
                vec![column(0, time.clone())],
            );
            let mut executor = tipb::Executor::default();
            executor.set_tp(tipb::ExecType::TypeProjection);
            executor.mut_projection().mut_exprs().push(cast.clone());
            assert_eq!(crate::tiforth_resolved::needs_time_zone(&executor), zoned);
            assert!(bind(cast, std::slice::from_ref(&time)).unwrap().is_some());
        }
    }

    /// A reference that Go marks to read an ENUM as its number, next to one
    /// that reads the value: two columns of the same slot.
    #[test]
    fn an_enum_reads_as_its_value_and_as_its_number() {
        use tidb_query_datatype::FieldTypeFlag;
        let mut value = FieldType::from(FieldTypeTp::Enum);
        value.set_elems(vec!["b".to_owned(), "a".to_owned()].into());
        let mut number = value.clone();
        number.set_flag(FieldTypeFlag::ENUM_SET_AS_INT.bits());
        let mut bigint = FieldType::from(FieldTypeTp::LongLong);
        bigint.set_flen(20);
        let cast = call(
            ScalarFuncSig::CastIntAsInt,
            bigint,
            vec![column(0, number.clone())],
        );
        let config = Arc::new(EvalConfig::default());
        let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
        let bound = super::BoundInputs::new(
            &[column(0, value.clone()), cast],
            std::slice::from_ref(&value),
            config,
            &settings,
            "enum-as-number",
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(bound.slots(), [0, 0]);
        let declared: Vec<_> = bound
            .inputs
            .columns
            .iter()
            .map(|column| column.declared.kind)
            .collect();
        assert!(
            matches!(declared[..], [SqlKind::Enum(_), SqlKind::EnumOrdinal(_)]),
            "{declared:?}"
        );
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
            page: None,
            projected: false,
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

    /// Go declares a precision of 0 to 6, or -1 for the default. A DATE has
    /// none, and Go ignores what the field says.
    #[test]
    fn a_temporal_precision_past_six_fails_the_request() {
        use FieldTypeTp::{Date, DateTime, Duration, Timestamp};

        for native in [Date, DateTime, Timestamp, Duration] {
            for (decimal, fsp) in [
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
                let expected = match (native, fsp) {
                    (Date, _) => Some(SqlKind::Date),
                    (_, None) => None,
                    (DateTime, Some(fsp)) => Some(SqlKind::DateTime { fsp }),
                    (Timestamp, Some(fsp)) => Some(SqlKind::Timestamp { fsp }),
                    (_, Some(fsp)) => Some(SqlKind::Duration { fsp }),
                };
                let logical = field_type(&decoded).ok().map(|ty| ty.kind);
                assert_eq!(logical, expected, "{native:?} decimal={decimal}");
                let bound = bind(column(0, decoded.clone()), &[decoded]);
                assert_eq!(bound.is_ok(), expected.is_some(), "{native:?} {decimal}");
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

/// What a stage binds: an expression of the plan, or a column of the child as
/// it is, by its offset.
#[derive(Clone, Copy)]
pub(crate) enum Operand<'a> {
    Expr(&'a Expr),
    Column(usize),
}

impl<'a> From<&'a Expr> for Operand<'a> {
    fn from(expr: &'a Expr) -> Self {
        Self::Expr(expr)
    }
}

impl<'a> From<&'a Cow<'_, Expr>> for Operand<'a> {
    fn from(expr: &'a Cow<'_, Expr>) -> Self {
        Self::Expr(expr)
    }
}

impl<'a> Operand<'a> {
    /// The offset of the child column that this is.
    fn column(self) -> Option<usize> {
        match self {
            Self::Expr(expr) => column_offset(expr),
            Self::Column(offset) => Some(offset),
        }
    }

    fn field(self, native: &'a [FieldType]) -> &'a FieldType {
        match self {
            Self::Expr(expr) => input_field(expr, native),
            Self::Column(offset) => &native[offset],
        }
    }

    fn children(self) -> &'a [Expr] {
        match self {
            Self::Expr(expr) => expr.get_children(),
            Self::Column(_) => &[],
        }
    }
}

/// Bind one resolved expression with the shared tree walk; a Selection
/// condition also takes the SQL truth rule.
fn lower(
    operand: Operand<'_>,
    input: LogicalSchema<'_>,
    columns: &[InputColumn],
    role: Role,
    scope: &Scope<'_>,
) -> LowerResult<BoundExpression> {
    let id = scope.id;
    let statement = scope.statement.settings();
    if let Operand::Expr(expr) = operand {
        call_declarations(expr)?;
        if let Some(sig) = unrenderable_call(expr) {
            attempt(id);
            record_reason(id, || format!("TiKV cannot render the failures of {sig}"));
            return Err(LowerError::CatalogDeclined("K14".into()));
        }
    }
    let mut tree = Resolved {
        input,
        columns,
        scope,
    };
    let root = match role {
        // A breaker takes its inputs as a call takes its arguments.
        Role::Input => tree.argument(operand),
        Role::Predicate | Role::Output => Node::from(operand),
    };
    // TiKV offers no session services in a coprocessor batch.
    let services = SessionCapabilities::default();
    let bound = if role == Role::Predicate {
        host_binding().bind_predicate(&mut tree, root, services, statement)
    } else {
        host_binding().bind_tree(&mut tree, root, services, statement)
    };
    bound.map_err(|error| match error {
        // `on_decline` recorded the reason: the plan stays native.
        TreeError::Declined(Decline::Catalog(RegistryError::Unregistered(name))) => {
            LowerError::CatalogDeclined(format!("unregistered:{name}").into())
        }
        // A declaration that no Go plan holds.
        TreeError::Declined(
            decline @ (Decline::FieldType(_)
            | Decline::Carrier(_)
            | Decline::Collation(_)
            | Decline::Charset),
        ) => diagnostic(decline).into(),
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
        field_type(expr.get_field_type())?;
    }
    expr.get_children().iter().try_for_each(call_declarations)
}

/// One resolved expression as the shared walk reads it: columns and literals
/// are TiKV's leaves, and each call binds as the plan states it.
struct Resolved<'a> {
    input: LogicalSchema<'a>,
    columns: &'a [InputColumn],
    scope: &'a Scope<'a>,
}

/// One node of the walk.
#[derive(Clone, Copy)]
struct Node<'a> {
    operand: Operand<'a>,
    /// The `CastIntAsInt` around the column `operand`: see
    /// [`Resolved::argument`].
    cast: bool,
}

impl<'a> From<Operand<'a>> for Node<'a> {
    fn from(operand: Operand<'a>) -> Self {
        Self {
            operand,
            cast: false,
        }
    }
}

impl<'a> Resolved<'a> {
    /// `operand` as an argument of a call. A slot that the upstream Projection
    /// bound as a BOOLEAN is read through a cast to the BIGINT (or BIGINT
    /// UNSIGNED) that the plan declares. A slot forwarded as an output stays
    /// BOOLEAN; the fragment root writes it as 0/1.
    fn argument(&self, operand: Operand<'a>) -> Node<'a> {
        let slot = operand
            .column()
            .and_then(|offset| self.scope.physical(offset));
        let boolean = |column: &InputColumn| column.boolean && Some(column.slot) == slot;
        Node {
            operand,
            cast: self.columns.iter().any(boolean),
        }
    }
}

impl<'a> HostTree for Resolved<'a> {
    type Node = Node<'a>;
    type Error = Error;

    fn kind(&self, node: Node<'a>) -> NodeKind {
        match node.operand {
            _ if node.cast => NodeKind::Call(ScalarSig::CAST_INT_AS_INT),
            Operand::Expr(expr) => node_kind(expr),
            Operand::Column(_) => NodeKind::Column,
        }
    }

    fn child_count(&self, node: Node<'a>) -> usize {
        if node.cast {
            1
        } else {
            node.operand.children().len()
        }
    }

    fn child(&self, node: Node<'a>, index: usize) -> Node<'a> {
        if node.cast {
            return node.operand.into();
        }
        self.argument((&node.operand.children()[index]).into())
    }

    fn declared(&self, node: Node<'a>) -> WireField<'_> {
        wire(match node.operand {
            // The type that the reading call was planned with.
            Operand::Expr(expr) if node.cast => expr.get_field_type(),
            operand => operand.field(self.scope.native),
        })
    }

    fn metadata(&self, node: Node<'a>) -> CallMetadata<'_> {
        CallMetadata::Raw(match node.operand {
            Operand::Expr(expr) if !node.cast => expr.get_val(),
            _ => &[],
        })
    }

    fn leaf(&mut self, node: Node<'a>) -> Result<BoundExpression> {
        leaf(node.operand, self.input, self.columns, self.scope)
    }

    fn constant_value(&self, node: Node<'a>) -> Option<ConstantValue> {
        let Operand::Expr(expr) = node.operand else {
            return None;
        };
        constant(expr, self.scope.config)
            .ok()
            .and_then(Constant::diagnostic_value)
    }

    fn on_attempt(&mut self, _: Node<'a>) {
        #[cfg(test)]
        crate::tiforth_construction_test::catalog_call();
        attempt(self.scope.id);
    }

    fn on_decline(&mut self, _: Node<'a>, decline: &Decline) {
        record_decline(self.scope.id, decline);
    }

    #[cfg(all(test, feature = "testexport"))]
    fn on_bound(&mut self, node: Node<'a>, bound: &NodeBinding) -> Result<()> {
        let sig = match node.operand {
            Operand::Expr(expr) if !node.cast => expr.get_sig(),
            _ => ScalarFuncSig::CastIntAsInt,
        };
        if let Some(observer) = crate::tiforth_projection_test::lookup(self.scope.id) {
            let arguments = bound.call.argument_types().iter();
            observer.lock().unwrap().resolved_arguments.push((
                sig,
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

/// A column or a constant of a resolved expression.
fn leaf(
    operand: Operand<'_>,
    input: LogicalSchema<'_>,
    columns: &[InputColumn],
    scope: &Scope<'_>,
) -> Result<BoundExpression> {
    let field = operand.field(scope.native);
    let column = match operand {
        Operand::Expr(expr) if expr.get_tp() != ExprType::ColumnRef => {
            return constant(expr, scope.config)?
                .bind(&wire(field))
                .map_err(diagnostic);
        }
        column => column,
    };
    let ty = field_type(field)?;
    let slot = column
        .column()
        .and_then(|offset| scope.physical(offset))
        .and_then(|slot| position(columns, slot, ty))
        .ok_or_else(|| diagnostic("unknown resolved column slot"))?;
    BoundExpression::column(slot, input).map_err(|e| diagnostic(format!("{e:?}")))
}

/// The datum that Go `encodeDatum` wrote into a constant of the plan. The
/// value under its declaration is the shared binding's (`Constant::bind`).
fn constant<'a>(expr: &'a Expr, config: &Arc<EvalConfig>) -> Result<Constant<'a>> {
    let mut v = expr.get_val();
    Ok(match expr.get_tp() {
        ExprType::Null => Constant::Null,
        ExprType::Int64 => Constant::Int64(v.read_i64().map_err(diagnostic)?),
        ExprType::Uint64 => Constant::Uint64(v.read_u64().map_err(diagnostic)?),
        ExprType::Float32 => Constant::Float32(v.read_f64().map_err(diagnostic)?),
        ExprType::Float64 => Constant::Float64(v.read_f64().map_err(diagnostic)?),
        ExprType::String | ExprType::Bytes => Constant::Bytes(v),
        ExprType::MysqlBit => Constant::Bit(v),
        ExprType::MysqlTime => {
            let packed = v.read_u64().map_err(diagnostic)?;
            let stamp = expr.get_field_type().as_accessor().tp() == FieldTypeTp::Timestamp;
            Constant::Time(if stamp && packed != 0 {
                // Go sends a TIMESTAMP in UTC. TiKV turns one outside of its
                // range into zero with a warning; no Go plan has it.
                let mut context = input_context(config.clone());
                let time =
                    Time::from_packed_u64(&mut context, packed, TimeType::Timestamp, MAX_FSP)?;
                let time = civil_time(time, &mut context)?;
                if context.warnings.warning_cnt != 0 {
                    return Err(diagnostic("a TIMESTAMP constant out of range"));
                }
                time.packed()
            } else {
                packed
            })
        }
        ExprType::MysqlDuration => Constant::Duration(v.read_i64().map_err(diagnostic)?),
        ExprType::MysqlDecimal => {
            let decimal = v.read_decimal().map_err(diagnostic)?;
            Constant::Decimal(column_values::working_decimal(&decimal)?)
        }
        ExprType::MysqlEnum => {
            let number = v.read_u64().map_err(diagnostic)?;
            let member = usize::try_from(number).ok().and_then(|n| n.checked_sub(1));
            let name = member
                .and_then(|member| expr.get_field_type().get_elems().get(member))
                .map_or(&[][..], |name| name.as_bytes());
            Constant::Enum { number, name }
        }
        ExprType::TiDbVectorFloat32 => Constant::Vector(v),
        ExprType::MysqlJson => {
            let encoded = v;
            crate::tiforth_scan::read_json(&mut v)
                .ok_or_else(|| diagnostic("malformed JSON constant"))?;
            // The native compiler consumes a single value from the wire payload.
            Constant::Json(&encoded[..encoded.len() - v.len()])
        }
        other => return Err(diagnostic(format!("unexpected expression type {other:?}"))),
    })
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

    pub(crate) fn report(&mut self, level: ConditionLevel, error: CodecError) {
        match level {
            ConditionLevel::Warning => self.warnings.append_warning(error),
            ConditionLevel::Error => self.error = Some(error),
        }
    }
}

/// TiKV's error for one condition a program reports. `observer` is the trace
/// of the executor whose stage reports it.
pub(crate) fn reported(
    #[cfg(feature = "testexport")] level: ConditionLevel,
    report: RenderedCondition<'_>,
    #[cfg(feature = "testexport")] observer: Option<&crate::tiforth_projection_test::Observer>,
) -> std::result::Result<CodecError, KernelError> {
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
    Ok(error)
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

    /// Decode the `rows` of a native column in place, with holes between them.
    /// An ENUM or a SET stays raw: TiKV has no decoded SET, and its decoder
    /// panics on an ENUM number that Go reads as 0. [`words`] reads both.
    pub(crate) fn decode(
        &mut self,
        slot: usize,
        column: &mut LazyBatchColumn,
        rows: &[usize],
    ) -> Result<()> {
        let field = &self.native[slot];
        if !matches!(
            field.as_accessor().tp(),
            FieldTypeTp::Enum | FieldTypeTp::Set
        ) {
            column.ensure_decoded(&mut self.context, field, LogicalRows::from_slice(rows))?;
        }
        Ok(())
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
        if arrow.data_type() == &DataType::Null {
            return Ok(Arc::new(NullArray::new(rows.len())));
        }
        let json = JsonEncoding::from_arrow_field(arrow).map_err(diagnostic)?;
        if arrow.data_type() == &DataType::Binary && json.is_none() {
            if let Some(numbers) = numbered::result(field, arrow)? {
                let word = words(column, field)?;
                return column_values::read_binary(rows.len(), VARIABLE_INPUT, memory, |index| {
                    Ok(word(rows[index])?.map(|word| numbers.cell(word as u64)))
                });
            }
            return BinaryInput::new(field, self.context.cfg.clone()).read(column, rows, memory);
        }
        if let Some(storage) = IntegerStorage::from_data_type(arrow.data_type()) {
            return Ok(tiforth_types::with_integer_storage!(storage, T => {
                integer_input::<T>(column, field, rows, memory)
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
            return column_values::read_binary(rows.len(), VARIABLE_INPUT, memory, |index| {
                Ok(values.get(rows[index]))
            });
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

/// The 64-bit word of each row of a column that TiKV stores as an integer: an
/// integer type, YEAR, BIT, ENUM or SET. A raw column stays raw for the native
/// consumers.
fn words<'a>(
    column: &'a LazyBatchColumn,
    native: &'a FieldType,
) -> Result<impl Fn(usize) -> Result<Option<i64>> + 'a> {
    enum Stored<'a> {
        Datums(&'a BufferVec),
        Words(&'a ChunkedVecSized<Int>),
    }
    let stored = match column {
        LazyBatchColumn::Raw(datums) => Stored::Datums(datums),
        LazyBatchColumn::Decoded(VectorValue::Int(words)) => Stored::Words(words),
        LazyBatchColumn::Decoded(VectorValue::Enum(values)) => Stored::Words(values.as_vec_int()),
        _ => return Err(diagnostic("unexpected decoded native input type")),
    };
    let numbers = Numbered::of(native);
    Ok(move |row| {
        Ok(match (&stored, numbers) {
            (Stored::Words(words), _) => words.get_option_ref(row).copied(),
            (Stored::Datums(datums), None) => decode_int_datum(&datums[row])?,
            (Stored::Datums(datums), Some(numbers)) => {
                numbers.datum(&datums[row])?.map(|number| number as i64)
            }
        })
    })
}

/// An integer input at its declared storage. A raw column is decoded straight
/// into that width.
fn integer_input<T: IntegerWord>(
    column: &LazyBatchColumn,
    native: &FieldType,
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
    let word = words(column, native)?;
    // Both nullable and NOT NULL inputs may contain physical NULLs.
    // Allocate their bitmap only when the first one appears.
    let mut validity: Option<tiforth_memory::AdmittedBitmap> = None;
    for (index, (&row, dest)) in rows.iter().zip(values.as_mut_slice()).enumerate() {
        if let Some(v) = word(row)? {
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
    expr: Operand<'_>,
    native: &[FieldType],
    columns: &mut SmallVec<[(usize, SqlType); 4]>,
) -> Result<()> {
    if !matches!(expr, Operand::Expr(expr) if expr.get_tp() != ExprType::ColumnRef) {
        let slot = expr
            .column()
            .ok_or_else(|| diagnostic("invalid input column offset"))?;
        let declared = (slot, field_type(expr.field(native))?);
        if !columns.contains(&declared) {
            columns.push(declared);
        }
    }
    for child in expr.children() {
        referenced(child.into(), native, columns)?;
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
    /// The fields of the segment's page, unless it is the scan's.
    pub(crate) page: Option<&'a [FieldRef]>,
    /// A Projection of the fragment made the page, not a breaker.
    pub(crate) projected: bool,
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

/// Columns that programs or a breaker read: their declarations, and the Arrow
/// fields of their arrays.
#[derive(Clone)]
pub(crate) struct BoundColumns {
    pub(crate) layout: Arc<RecordBatchLayout>,
    pub(crate) schema: SchemaRef,
}

impl BoundColumns {
    fn new(
        fields: Vec<LogicalField<'static>>,
        layouts: Vec<PhysicalLayout>,
        arrow: Vec<FieldRef>,
    ) -> Result<Self> {
        let layout = RecordBatchLayout::from_parts(fields, layouts).map_err(diagnostic)?;
        Ok(Self {
            layout: Arc::new(layout),
            schema: Arc::new(Schema::new(arrow)),
        })
    }

    /// The columns at `slots` as the key of a partition.
    pub(crate) fn partition_keys(
        &self,
        slots: impl IntoIterator<Item = usize>,
    ) -> Vec<PartitionKey> {
        let fields = self.layout.logical().fields();
        let key = |slot: usize| PartitionKey {
            slot,
            sql_type: fields[slot].sql_type,
        };
        slots.into_iter().map(key).collect()
    }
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

    fn logical(&self) -> Result<LogicalSchema<'_>> {
        LogicalSchema::new(&self.fields)
            .and_then(|schema| schema.with_layouts(&self.layouts))
            .map_err(diagnostic)
    }

    /// Take the columns for the programs that read them. No stage binds
    /// another one.
    pub(crate) fn finish(&mut self) -> Result<BoundColumns> {
        BoundColumns::new(
            std::mem::take(&mut self.fields),
            std::mem::take(&mut self.layouts),
            std::mem::take(&mut self.arrow),
        )
    }

    /// The columns of a page that holds `outputs`, which were bound over
    /// these columns.
    pub(crate) fn outputs<'a>(
        &self,
        outputs: impl Iterator<Item = &'a BoundExpression>,
    ) -> Result<BoundColumns> {
        let len = outputs.size_hint().0;
        let mut fields = Vec::with_capacity(len);
        let mut layouts = Vec::with_capacity(len);
        let mut arrow = Vec::with_capacity(len);
        for output in outputs {
            let result = output.result_type();
            fields.push(LogicalField {
                id: fields.len() as u64,
                name: "",
                sql_type: result.sql_type,
                nullable: result.nullable,
            });
            layouts.push(output.physical_layout());
            arrow.push(self.output_field(output, result.nullable)?);
        }
        BoundColumns::new(fields, layouts, arrow)
    }

    /// The Arrow field of one such output. A plain column keeps its own.
    pub(crate) fn output_field(
        &self,
        output: &BoundExpression,
        nullable: bool,
    ) -> Result<FieldRef> {
        let column = output.column_index().map(|slot| &self.arrow[slot]);
        if let Some(field) = column.filter(|field| field.is_nullable() == nullable) {
            return Ok(field.clone());
        }
        let field = LogicalField {
            id: 0,
            name: "",
            sql_type: output.result_type().sql_type,
            nullable,
        };
        let field = output.physical_layout().arrow_field(field);
        field.map(Arc::new).map_err(diagnostic)
    }

    /// Add the columns `expr` is the first to use. Native RPN visits the
    /// expressions in declaration order; only the columns within one
    /// expression are read by ascending offset.
    fn reference(&mut self, expr: Operand<'_>, scope: &Scope<'_>) -> Result<()> {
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
        if let Some(page) = scope.page {
            let bound = page
                .get(slot)
                .ok_or_else(|| diagnostic("unknown upstream slot"))?;
            if matches!(declared.kind, SqlKind::Year { .. })
                && bound.data_type() == &DataType::Int64
            {
                // Go evaluates a cast to YEAR as 64 bits (`builtinCastTimeAsIntSig`
                // gives 20240229), and a chunk's YEAR column keeps them.
                field.sql_type = BIGINT;
            } else if scope.projected {
                if let Some(imported) = upstream_import(slot, (declared, field.nullable), bound)? {
                    field.sql_type = imported;
                }
            }
            if scope.projected {
                field.nullable = bound.is_nullable();
            }
        }
        let boolean = field.sql_type.kind == SqlKind::Boolean;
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
    pub(crate) fn bind<'a, E>(
        &mut self,
        exprs: E,
        scope: &Scope<'_>,
        role: Role,
    ) -> Result<Binding<Vec<BoundExpression>>>
    where
        E: IntoIterator,
        E::Item: Into<Operand<'a>>,
        E::IntoIter: Clone,
    {
        let before = self.len();
        let bound = self.bind_stage(exprs.into_iter().map(Into::into), scope, role);
        if !matches!(bound, Ok(Binding::Bound(_))) {
            self.truncate(before);
        }
        bound
    }

    fn bind_stage<'a>(
        &mut self,
        exprs: impl Iterator<Item = Operand<'a>> + Clone,
        scope: &Scope<'_>,
        role: Role,
    ) -> Result<Binding<Vec<BoundExpression>>> {
        scope.statement.context()?;
        for expr in exprs.clone() {
            self.reference(expr, scope)?;
        }
        let schema = self.logical()?;
        let bound = exprs
            .map(|expr| lower(expr, schema, &self.columns, role, scope))
            .collect::<LowerResult<Vec<_>>>();
        match bound {
            Ok(bound) => Ok(Binding::Bound(bound)),
            Err(LowerError::CatalogDeclined(reason)) => Ok(Binding::Native(reason)),
            Err(LowerError::Invalid(error)) => Err(error),
        }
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

/// The layouts of the child's columns that `exprs` are. They are refused as
/// bound columns are, but nothing has to be bound to forward them.
pub(crate) fn moved_layouts(
    exprs: &[Expr],
    native: &[FieldType],
    statement: &RequestStatement,
) -> Result<SmallVec<[PhysicalLayout; 8]>> {
    statement.context()?;
    exprs
        .iter()
        .map(|expr| Ok(column_layout(field_type(input_field(expr, native))?)))
        .collect()
}

/// The declared columns of the Projection `desc`, whose outputs have
/// `layouts`. Only the last Projection's columns cross the writer boundary.
/// Inspect the actual child field for a column reference and the layout of
/// every result, including branch expressions.
pub(crate) fn projection_fields(
    desc: &Projection,
    native: &[FieldType],
    layouts: impl IntoIterator<Item = PhysicalLayout>,
    id: &str,
) -> Result<Vec<FieldType>> {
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
    for (field, layout) in result.iter().zip(layouts) {
        host_binding()
            .check_output(&wire(field), layout)
            .map_err(diagnostic)?;
    }
    attempt(id);
    Ok(result)
}

/// How a fragment stage imports a slot the preceding Projection bound as
/// `bound`, when the slot's FieldType declares `declared`. `Ok(None)`: as
/// declared. `Ok(Some(BOOLEAN))`: a BOOLEAN result in a BIGINT slot, read as
/// BOOLEAN. An Int64 word under a BIGINT UNSIGNED declaration is
/// reinterpreted as read (`column` in `tiforth_stream/linear/pipes.rs`). There
/// a FLOAT column narrows the double computed for it, and an ENUM or a SET
/// cell read as its number gives it. Every other difference is a bind error.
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
        (DataType::Int64, DataType::UInt64) | (DataType::Float64, DataType::Float32) => None,
        (DataType::Binary, _)
            if matches!(
                declared.0.kind,
                SqlKind::EnumOrdinal(_) | SqlKind::SetMask(_)
            ) =>
        {
            None
        }
        (actual, expected_type) => {
            return Err(diagnostic(format!(
                "slot {slot} is bound {actual:?} upstream but declared {expected_type:?}"
            )));
        }
    })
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
            page: None,
            projected: false,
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
