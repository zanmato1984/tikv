// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::sync::OnceLock;

use arrow_schema::ArrowError;
use protobuf::Message;
use tidb_query_common::error::{Error, EvaluateError};
use tidb_query_datatype::expr::EvalConfig;
use tiforth_functions::{
    cast::CivilTimeZone,
    scalar::{BoundCall, RegistryError, SessionCapabilities, UnsupportedCall},
    statement::StatementSettings,
};
use tiforth_host_binding::{
    AggregateMode, ConstantKind, Decline, HostBinding, NodeKind, OperandNode, WireCall,
    WireDagSettings, semantics::HostSemantics, settings_from_dag_in_zone,
};
use tiforth_operator::{UnsupportedOperator, expression_program::ProgramError};
use tipb::{AggFunctionMode, Expr, ExprType};

#[derive(Debug)]
pub(crate) enum LocalBindError {
    /// The shared binding refused the call: the plan stays native.
    Declined(Decline),
    /// TiKV cannot render a failure the call can produce: the plan stays
    /// native.
    Unrenderable(&'static str),
    RequiresWait,
}

/// Calls whose failures TiKV cannot render (#refine:#76, #refine:#88).
/// JSON_UNQUOTE reports 3140 through `render`, which does not know it, and
/// returns `InvalidJsonUnicode` for a lone surrogate escape; both reached the
/// client as a TiForth kernel error instead of a JSON error. Decline until
/// both are rendered.
const UNRENDERABLE: &[&str] = &["JsonUnquoteSig"];

/// TiKV's process-wide binding: the standard catalog, the Go row semantics
/// and the declarations TiKV's data path carries.
pub(crate) fn host_binding() -> &'static HostBinding {
    static BINDING: OnceLock<HostBinding> = OnceLock::new();
    BINDING.get_or_init(|| {
        HostBinding::new(
            HostSemantics::default(),
            crate::tiforth_field::TIKV_CARRIERS,
        )
    })
}

/// Bind a resolved call exactly as the plan states it, under the request's
/// statement snapshot. TiKV offers no session services in a coprocessor
/// batch.
pub(crate) fn bind_call(
    call: &WireCall<'_>,
    statement: &StatementSettings,
) -> Result<BoundCall, LocalBindError> {
    if let Some(sig) = UNRENDERABLE.iter().find(|sig| **sig == call.sig) {
        return Err(LocalBindError::Unrenderable(sig));
    }
    let call = host_binding()
        .bind_call(call, SessionCapabilities::default(), statement)
        .map_err(LocalBindError::Declined)?;
    if call.requirements().may_suspend() {
        return Err(LocalBindError::RequiresWait);
    }
    Ok(call)
}

/// The first call under `expr`, operands first, whose failures TiKV cannot
/// render ([`UNRENDERABLE`]): the shared tree walk binds the expression
/// without [`bind_call`], so the walk's host checks it first.
pub(crate) fn unrenderable_call(expr: &Expr) -> Option<&'static str> {
    if let Some(found) = expr.get_children().iter().find_map(unrenderable_call) {
        return Some(found);
    }
    if expr.get_tp() != ExprType::ScalarFunc {
        return None;
    }
    let sig = format!("{:?}", expr.get_sig());
    UNRENDERABLE
        .iter()
        .copied()
        .find(|unrenderable| *unrenderable == sig)
}

/// What an operand is in the plan, as far as the shared binding reads it.
/// `sig` is the operand's signature name when it is a call.
pub(crate) fn operand_node<'a>(expr: &Expr, sig: &'a str) -> OperandNode<'a> {
    match expr.get_tp() {
        ExprType::ColumnRef => OperandNode::Column,
        ExprType::ScalarFunc => OperandNode::Call(sig),
        // Go serializes a KindBinaryLiteral constant as MysqlBit.
        ExprType::MysqlBit => OperandNode::Constant(ConstantKind::BinaryLiteral),
        _ => OperandNode::Constant(ConstantKind::Other),
    }
}

/// What a node is in the plan, as the shared tree walk
/// ([`tiforth_host_binding::HostTree`]) reads it.
pub(crate) fn node_kind(expr: &Expr) -> NodeKind<'static> {
    match expr.get_tp() {
        ExprType::ColumnRef => NodeKind::Column,
        ExprType::ScalarFunc => NodeKind::Call(format!("{:?}", expr.get_sig()).into()),
        // Go serializes a KindBinaryLiteral constant as MysqlBit.
        ExprType::MysqlBit => NodeKind::Constant(ConstantKind::BinaryLiteral),
        _ => NodeKind::Constant(ConstantKind::Other),
    }
}

/// The request's one time zone, as TiForth names it: the zone EvalConfig
/// resolved from the DAG once (its time_zone_name, else its offset). The
/// scan's EvalContext converts stored TIMESTAMP values in the same zone, so
/// the session time TiForth receives and the zone it computes in agree by
/// construction. System is chrono's process zone in both, read where it is
/// used, as TiKV's `Tz::Local` does; the TZ variable is not re-read per
/// request. A named zone comes from TiForth's zone database: None when it
/// does not know the name.
pub(crate) fn request_zone(config: &EvalConfig) -> Option<CivilTimeZone> {
    use tidb_query_datatype::codec::mysql::Tz;
    match &config.tz {
        Tz::Name(zone) => CivilTimeZone::named(zone.name()),
        Tz::Offset(offset) => CivilTimeZone::fixed(offset.local_minus_utc()),
        Tz::Local(_) => Some(CivilTimeZone::Local),
    }
}

fn settings_in_zone(
    config: &EvalConfig,
    zone: CivilTimeZone,
) -> Result<StatementSettings, Decline> {
    let dag = WireDagSettings {
        flags: config.request_flags,
        sql_mode: config.request_sql_mode,
        time_zone_name: "",
        time_zone_offset: 0,
        local_time_zone: None,
        div_precision_increment: Some(u32::from(config.div_precision_increment)),
        max_allowed_packet: config.max_allowed_packet,
    };
    settings_from_dag_in_zone(&dag, zone)
}

/// A manually built executor has a resolved EvalConfig and no wire DAG.
pub(crate) fn statement_settings(config: &EvalConfig) -> Result<StatementSettings, Decline> {
    let zone = request_zone(config).ok_or(Decline::Statement("time zone name"))?;
    settings_in_zone(config, zone)
}

/// The settings of a request whose calls read the zone. `name` and `offset`
/// are the DAG's own fields: EvalConfig narrows an offset to 32 bits, which
/// TiForth refuses. The zone itself is `request_zone`.
pub(crate) fn request_settings(
    config: &EvalConfig,
    name: &str,
    offset: i64,
) -> Result<StatementSettings, Decline> {
    if name.is_empty() && i32::try_from(offset).is_err() {
        return Err(Decline::Statement("time zone offset"));
    }
    statement_settings(config)
}

/// The settings of a request no call of which reads the zone. They still
/// carry the request's zone when TiForth can name it.
pub(crate) fn zoneless_settings(config: &EvalConfig) -> Result<StatementSettings, Decline> {
    settings_in_zone(config, request_zone(config).unwrap_or(CivilTimeZone::UTC))
}

/// A nested cast can need civil time even when its output is an integer.
pub(crate) fn needs_time_zone(ed: &tipb::Executor) -> bool {
    fn temporal(expr: &Expr) -> bool {
        matches!(expr.get_field_type().get_tp(), 7 | 10 | 12 | 14 | 17 | 18)
            || expr.get_sig() == tipb::ScalarFuncSig::CastTimeAsInt
            || expr.get_children().iter().any(temporal)
    }
    use tipb::ExecType;
    match ed.get_tp() {
        ExecType::TypeSelection => ed.get_selection().get_conditions().iter().any(temporal),
        ExecType::TypeProjection => ed.get_projection().get_exprs().iter().any(temporal),
        ExecType::TypeTopN => ed
            .get_top_n()
            .get_order_by()
            .iter()
            .any(|by| temporal(by.get_expr())),
        ExecType::TypeAggregation | ExecType::TypeStreamAgg => {
            let agg = ed.get_aggregation();
            agg.get_group_by()
                .iter()
                .chain(agg.get_agg_func())
                .any(temporal)
        }
        _ => false,
    }
}

/// tipb `AggFunctionMode` as the shared aggregate binding names it.
pub(crate) fn aggregate_mode(mode: AggFunctionMode) -> Option<AggregateMode> {
    match mode {
        AggFunctionMode::CompleteMode => Some(AggregateMode::Complete),
        AggFunctionMode::Partial1Mode => Some(AggregateMode::Partial1),
        AggFunctionMode::Partial2Mode => Some(AggregateMode::Partial2),
        AggFunctionMode::FinalMode => Some(AggregateMode::Final),
        _ => None,
    }
}

pub(crate) fn attempt(_id: &str) {
    #[cfg(feature = "testexport")]
    if let Some(observer) = crate::tiforth_projection_test::lookup(_id) {
        observer.lock().unwrap().bind_attempts += 1;
    }
}

fn record_rejection(_id: &str, _code: u16, _state: &'static str, _message: &str) {
    #[cfg(feature = "testexport")]
    if let Some(observer) = crate::tiforth_projection_test::lookup(_id) {
        observer.lock().unwrap().core_rejection = Some((_code, _state, _message.to_owned()));
    }
}

fn condition(id: &str, code: u16, state: &'static str, message: String) -> Error {
    record_rejection(id, code, state, &message);
    let mut response = tipb::SelectResponse::default();
    response.mut_error().set_code(i32::from(code));
    response.mut_error().set_msg(message.clone());
    match response.write_to_bytes() {
        Ok(data) => EvaluateError::SelectResponse {
            code: i32::from(code),
            msg: message,
            data,
        }
        .into(),
        Err(error) => EvaluateError::Other(error.to_string()).into(),
    }
}

pub(crate) fn operator_error(id: &str, e: UnsupportedOperator) -> Error {
    condition(
        id,
        UnsupportedOperator::ERROR_CODE,
        UnsupportedOperator::SQLSTATE,
        e.to_string(),
    )
}

/// A call the shared binding declines leaves the native plan eligible.
/// A call that would wait for session services stays an error.
pub(crate) fn decline_catalog_call(id: &str, error: &LocalBindError) -> bool {
    match error {
        LocalBindError::Declined(decline) => record_decline(id, decline),
        LocalBindError::Unrenderable(sig) => record_reason(id, || unrenderable_message(sig)),
        LocalBindError::RequiresWait => return false,
    }
    true
}

fn unrenderable_message(sig: &str) -> String {
    format!("TiKV cannot render the failures of {sig}")
}

/// Record why the TiForth route was declined for this executor.
pub(crate) fn record_decline(id: &str, decline: &Decline) {
    record_reason(id, || decline_message(decline));
}

pub(crate) fn record_reason(_id: &str, _message: impl FnOnce() -> String) {
    #[cfg(feature = "testexport")]
    if let Some(observer) = crate::tiforth_projection_test::lookup(_id) {
        observer.lock().unwrap().catalog_decline = Some(_message());
    }
}

fn decline_message(decline: &Decline) -> String {
    match decline {
        Decline::Catalog(RegistryError::Unregistered(name)) => {
            format!("TiForth does not support the resolved call {name}")
        }
        decline => decline.to_string(),
    }
}

pub(crate) fn binding_error(id: &str, error: LocalBindError) -> Error {
    let message = match error {
        LocalBindError::RequiresWait => {
            return operator_error(
                id,
                UnsupportedOperator::new(
                    "TiKV expression",
                    "session services in a coprocessor batch",
                ),
            );
        }
        LocalBindError::Declined(decline) => decline_message(&decline),
        LocalBindError::Unrenderable(sig) => unrenderable_message(sig),
    };
    condition(
        id,
        UnsupportedCall::ERROR_CODE,
        UnsupportedCall::SQLSTATE,
        message,
    )
}

/// Both Projection adapters expose a compute diagnostic for a failed
/// expression. Preserve its text at the TiKV boundary (including quota
/// refusals) without treating a native or Arrow failure as a program error.
pub(crate) fn projection_failure(error: ArrowError) -> ArrowError {
    let ArrowError::ExternalError(cause) = &error else {
        return error;
    };
    match cause.downcast_ref::<ProgramError>() {
        Some(ProgramError::MissingInput) => {
            ArrowError::ComputeError("projection needs input".into())
        }
        Some(program) => ArrowError::ComputeError(format!("expression projection: {program:?}")),
        None => error,
    }
}

#[test]
fn projection_quota_denial_keeps_its_diagnostic_without_relabeling_native_errors() {
    use tiforth_expression::ExecutionError;
    use tiforth_memory::MemoryError;

    let denial = ProgramError::Execution(ExecutionError::Memory(MemoryError::Denied));
    assert_eq!(
        projection_failure(denial.into()).to_string(),
        "Compute error: expression projection: Execution(Memory(Denied))"
    );
    let native = Error::from(EvaluateError::DeadlineExceeded);
    let other = projection_failure(ArrowError::ExternalError(Box::new(native)));
    let ArrowError::ExternalError(cause) = other else {
        panic!("expected the native error");
    };
    assert!(cause.is::<Error>());
}

#[cfg(test)]
mod tiforth_time_zone {
    use tiforth_functions::cast::CivilTimeZone;

    use super::*;

    /// The settings of a DAG with this zone name and offset, as the runner
    /// binds them after EvalConfig resolved the zone.
    fn bind(name: &str, offset: i64) -> std::result::Result<StatementSettings, String> {
        let mut config = EvalConfig::default();
        if name.is_empty() {
            config.set_time_zone_by_offset(offset)
        } else {
            config.set_time_zone_by_name(name)
        }
        .map_err(|e| e.to_string())?;
        request_settings(&config, name, offset).map_err(|e| e.to_string())
    }

    #[test]
    fn dag_uses_the_original_offset_and_name_before_narrowing() {
        let ny = CivilTimeZone::named("America/New_York").unwrap();
        assert_eq!(bind("America/New_York", 20_700).unwrap().time_zone, ny);
        assert_eq!(
            bind("", 20_700).unwrap().time_zone,
            CivilTimeZone::fixed(20_700).unwrap()
        );
        // EvalConfig keeps the low 32 bits; TiForth refuses the offset.
        assert!(bind("", (1_i64 << 32) + 3600).is_err());
        assert!(bind("", 86_400).is_err());
        assert!(bind("Not/AZone", 0).is_err());
    }

    #[test]
    fn system_uses_local_rules_and_ignores_the_request_offset() {
        for name in ["System", "system", "SYSTEM"] {
            let mut config = EvalConfig::default();
            config.set_time_zone_by_name(name).unwrap();
            let zone = request_settings(&config, name, 20_700).unwrap().time_zone;
            // chrono's process zone, as TiKV's Tz::Local: not a zone read
            // from TZ when the request binds.
            assert_eq!(zone, CivilTimeZone::Local);
            assert_eq!(zone, statement_settings(&config).unwrap().time_zone);
            assert_eq!(zone, zoneless_settings(&config).unwrap().time_zone);
        }
    }

    #[test]
    fn zoneless_settings_keep_the_request_zone() {
        let mut config = EvalConfig::default();
        config.set_time_zone_by_name("Asia/Shanghai").unwrap();
        assert_eq!(
            zoneless_settings(&config).unwrap().time_zone,
            CivilTimeZone::named("Asia/Shanghai").unwrap()
        );
        config.set_time_zone_by_offset(-3600).unwrap();
        assert_eq!(
            zoneless_settings(&config).unwrap().time_zone,
            CivilTimeZone::fixed(-3600).unwrap()
        );
    }

    #[test]
    fn configured_executors_use_the_same_rules_without_a_raw_dag() {
        let mut config = EvalConfig::default();
        config.set_time_zone_by_name("America/New_York").unwrap();
        assert_eq!(
            statement_settings(&config).unwrap().time_zone,
            CivilTimeZone::named("America/New_York").unwrap()
        );
        config.set_time_zone_by_offset(20_700).unwrap();
        assert_eq!(
            statement_settings(&config).unwrap().time_zone,
            CivilTimeZone::fixed(20_700).unwrap()
        );
    }
}
