// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::{
    cell::OnceCell,
    sync::{Arc, OnceLock},
};

use arrow_schema::ArrowError;
use protobuf::Message;
use tidb_query_common::error::{Error, EvaluateError};
use tidb_query_datatype::expr::EvalConfig;
use tiforth_functions::{
    cast::CivilTimeZone,
    scalar::{BoundCall, RegistryError, SessionCapabilities, UnsupportedCall},
    statement::{StatementContext, StatementSettings},
};
use tiforth_host_binding::{
    AggregateMode, ConstantKind, Decline, HostBinding, NodeKind, ScalarSig, WireCall,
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
fn unrenderable(sig: ScalarSig) -> Option<&'static str> {
    match sig {
        ScalarSig::JSON_UNQUOTE_SIG => Some("JsonUnquoteSig"),
        _ => None,
    }
}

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
    if let Some(sig) = unrenderable(call.sig) {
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
/// render ([`unrenderable`]): the shared tree walk binds the expression
/// without [`bind_call`], so the walk's host checks it first.
pub(crate) fn unrenderable_call(expr: &Expr) -> Option<&'static str> {
    if let Some(found) = expr.get_children().iter().find_map(unrenderable_call) {
        return Some(found);
    }
    if expr.get_tp() != ExprType::ScalarFunc {
        return None;
    }
    unrenderable(scalar_sig(expr))
}

pub(crate) fn scalar_sig(expr: &Expr) -> ScalarSig {
    ScalarSig::from_raw(expr.get_sig() as i32)
}

/// What a node is in the plan, as the shared tree walk
/// ([`tiforth_host_binding::HostTree`]) reads it.
pub(crate) fn node_kind(expr: &Expr) -> NodeKind {
    match expr.get_tp() {
        ExprType::ColumnRef => NodeKind::Column,
        ExprType::ScalarFunc => NodeKind::Call(scalar_sig(expr)),
        // Go serializes a KindBinaryLiteral constant as MysqlBit.
        ExprType::MysqlBit => NodeKind::Constant(ConstantKind::BinaryLiteral),
        _ => NodeKind::Constant(ConstantKind::Other),
    }
}

/// The request's one time zone, exactly as TiForth holds it, or why it
/// cannot. The zone is the one EvalConfig resolved from the DAG once (its
/// time_zone_name, else its offset), which the scan's EvalContext converts
/// stored TIMESTAMP values in, so the session time TiForth receives and the
/// zone it computes in agree by construction:
///
/// - a named zone by that name, from TiForth's zone database;
/// - an offset-only DAG as the same fixed offset. When `dag` (the DAG's own
///   name and offset) is given, the offset is the DAG's: EvalConfig narrows it
///   to 32 bits, and TiForth does not read the narrowed one;
/// - System as chrono's process zone (CivilTimeZone::Local), as TiKV's
///   `Tz::Local` reads it; the TZ variable is not re-read per request.
///
/// Nothing else stands in for a zone TiForth cannot hold: a name TiForth's
/// zone database does not know is not replaced by the DAG's offset (that is
/// the zone's offset when TiDB sent the request, not at each value), nor by
/// UTC. The caller fails the request when the plan reads the zone.
pub(crate) fn request_zone(
    config: &EvalConfig,
    dag: Option<(&str, i64)>,
) -> Result<CivilTimeZone, Decline> {
    use tidb_query_datatype::codec::mysql::Tz;
    if let Some(("", offset)) = dag {
        if i32::try_from(offset).is_err() {
            return Err(Decline::Statement("time zone offset"));
        }
    }
    match &config.tz {
        Tz::Name(zone) => {
            CivilTimeZone::named(zone.name()).ok_or(Decline::Statement("time zone name"))
        }
        Tz::Offset(offset) => CivilTimeZone::fixed(offset.local_minus_utc())
            .ok_or(Decline::Statement("time zone offset")),
        Tz::Local(_) => Ok(CivilTimeZone::Local),
    }
}

/// The request's statement settings in a zone `request_zone` resolved.
pub(crate) fn settings_in_zone(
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

/// The request's statement settings and, once a binder first needs it, the
/// one validated context every program of the request shares. It lives on
/// the stack of the request's executor tree build and in the programs it
/// binds; nothing outlives the request.
pub(crate) struct RequestStatement {
    settings: StatementSettings,
    context: OnceCell<std::result::Result<Arc<StatementContext>, String>>,
}

impl RequestStatement {
    pub(crate) fn new(settings: StatementSettings) -> Self {
        Self {
            settings,
            context: OnceCell::new(),
        }
    }

    pub(crate) fn settings(&self) -> &StatementSettings {
        &self.settings
    }

    /// The request's context, validated the first time a binder asks. Later
    /// binders share it, or repeat the error the first one met: the
    /// settings are the same, so a per-binder context would fail the same
    /// way at the same step.
    pub(crate) fn context(&self) -> tidb_query_common::Result<Arc<StatementContext>> {
        #[cfg(test)]
        if crate::tiforth_construction_test::legacy() {
            crate::tiforth_construction_test::context();
            return StatementContext::try_from(self.settings.clone())
                .map(Arc::new)
                .map_err(|error| crate::tiforth_projection::diagnostic(format!("{error:?}")));
        }
        self.context
            .get_or_init(|| {
                #[cfg(test)]
                crate::tiforth_construction_test::context();
                StatementContext::try_from(self.settings.clone())
                    .map(Arc::new)
                    .map_err(|error| format!("{error:?}"))
            })
            .clone()
            .map_err(crate::tiforth_projection::diagnostic)
    }
}

/// A manually built executor has a resolved EvalConfig and no wire DAG.
pub(crate) fn statement_settings(config: &EvalConfig) -> Result<StatementSettings, Decline> {
    settings_in_zone(config, request_zone(config, None)?)
}

/// Whether the fragment reads or writes TIMESTAMP values, or reads the
/// zone otherwise: a scan column, or a call, key or result that is civil
/// time. A nested cast can need civil time even when its output is an
/// integer.
pub(crate) fn needs_time_zone(ed: &tipb::Executor) -> bool {
    fn temporal(expr: &Expr) -> bool {
        matches!(expr.get_field_type().get_tp(), 7 | 10 | 12 | 14 | 17 | 18)
            || expr.get_sig() == tipb::ScalarFuncSig::CastTimeAsInt
            || expr.get_children().iter().any(temporal)
    }
    use tipb::ExecType;
    let timestamp = |columns: &[tipb::ColumnInfo]| columns.iter().any(|c| c.get_tp() == 7);
    match ed.get_tp() {
        ExecType::TypeTableScan => timestamp(ed.get_tbl_scan().get_columns()),
        ExecType::TypeIndexScan => timestamp(ed.get_idx_scan().get_columns()),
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
mod wire_tests {
    use tipb::ScalarFuncSig;

    use super::*;

    fn parsed(bytes: &[u8]) -> Expr {
        protobuf::parse_from_bytes(bytes).unwrap()
    }

    #[test]
    fn known_proto2_enums_win_in_either_order_including_zero() {
        let mut unknown = Expr::default();
        unknown.mut_unknown_fields().add_varint(1, (-7_i64) as u64);
        unknown.mut_unknown_fields().add_varint(4, (-9_i64) as u64);
        let unknown = unknown.write_to_bytes().unwrap();
        let mut known = Expr::default();
        for (tp, sig) in [
            (ExprType::Null, ScalarFuncSig::Unspecified),
            (ExprType::ScalarFunc, ScalarFuncSig::Unspecified),
            (ExprType::ScalarFunc, ScalarFuncSig::PlusInt),
        ] {
            known.set_tp(tp);
            known.set_sig(sig);
            let bytes = known.write_to_bytes().unwrap();
            for wire in [[&unknown[..], &bytes[..]], [&bytes[..], &unknown[..]]] {
                let expr = parsed(&wire.concat());
                assert!(expr.has_tp() && expr.has_sig());
                assert_eq!(expr.get_tp(), tp);
                assert_eq!(scalar_sig(&expr).raw(), sig as i32);
            }
        }
        for wire in [&unknown[..], &[][..]] {
            let expr = parsed(wire);
            assert_eq!(expr.get_tp(), ExprType::Null);
            assert_eq!(expr.get_sig(), ScalarFuncSig::Unspecified);
        }
        assert!(protobuf::parse_from_bytes::<Expr>(&[0x20, 0x80]).is_err());
    }

    #[test]
    fn scalar_binding_uses_the_decoded_getter() {
        let mut expr = Expr::default();
        expr.set_tp(ExprType::ScalarFunc);
        expr.mut_unknown_fields().add_varint(4, (-9_i64) as u64);
        let decoded = parsed(&expr.write_to_bytes().unwrap());
        assert_eq!(decoded.get_sig(), ScalarFuncSig::Unspecified);
        assert_eq!(scalar_sig(&decoded).raw(), decoded.get_sig() as i32);

        // A number held only as an unknown field cannot select a function,
        // even if a newer shared catalog recognizes it.
        let mut future = Expr::default();
        future.set_tp(ExprType::ScalarFunc);
        future
            .mut_unknown_fields()
            .add_varint(4, ScalarSig::PLUS_INT.raw() as u64);
        assert_eq!(scalar_sig(&future).raw(), 0);
    }
}

#[cfg(test)]
mod tiforth_time_zone {
    use tiforth_functions::cast::CivilTimeZone;

    use super::*;

    /// The zone of a DAG with this zone name and offset, as the runner
    /// resolves it after EvalConfig did, for a fragment that reads it.
    fn bind(name: &str, offset: i64) -> std::result::Result<CivilTimeZone, String> {
        let mut config = EvalConfig::default();
        if name.is_empty() {
            config.set_time_zone_by_offset(offset)
        } else {
            config.set_time_zone_by_name(name)
        }
        .map_err(|e| e.to_string())?;
        let zone = request_zone(&config, Some((name, offset))).map_err(|e| e.to_string())?;
        assert_eq!(settings_in_zone(&config, zone).unwrap().time_zone, zone);
        Ok(zone)
    }

    #[test]
    fn a_named_zone_is_that_zone() {
        let ny = CivilTimeZone::named("America/New_York").unwrap();
        // TiDB sends the zone's offset when it sent the request; the name
        // keeps the rules of every value's own instant.
        assert_eq!(bind("America/New_York", -14_400), Ok(ny));
        assert_eq!(bind("America/New_York", (1_i64 << 32) + 3600), Ok(ny));
        assert_eq!(
            bind("Asia/Kathmandu", 0),
            Ok(CivilTimeZone::named("Asia/Kathmandu").unwrap())
        );
        // A name neither database knows fails the request natively.
        assert!(bind("Not/AZone", 0).is_err());
    }

    #[test]
    fn an_offset_only_zone_is_that_fixed_offset() {
        for offset in [0, 20_700, -3600, 86_399, -86_399] {
            assert_eq!(
                bind("", offset),
                Ok(CivilTimeZone::fixed(offset as i32).unwrap())
            );
        }
        // An offset no zone has fails the request natively.
        assert!(bind("", 86_400).is_err());
    }

    #[test]
    fn an_unrepresentable_zone_is_refused_not_replaced() {
        // EvalConfig keeps the low 32 bits of the DAG's offset (+01:00
        // here); TiForth holds neither that nor any stand-in.
        let wrapped = (1_i64 << 32) + 3600;
        let refused = Decline::Statement("time zone offset").to_string();
        assert_eq!(bind("", wrapped), Err(refused.clone()));
        assert_eq!(bind("", -(1_i64 << 32) - 3600), Err(refused));
        // A fragment that reads no zone has no DAG offset to hold: the
        // zone native evaluates in is still the one TiForth carries.
        let mut config = EvalConfig::default();
        config.set_time_zone_by_offset(wrapped).unwrap();
        assert_eq!(
            statement_settings(&config).unwrap().time_zone,
            CivilTimeZone::fixed(3600).unwrap()
        );
        // A name TiKV's zone database still has and TiForth's newer one
        // dropped (tzdata 2020b) is refused, never replaced by the DAG's
        // offset or UTC.
        assert_eq!(
            bind("US/Pacific-New", -25_200),
            Err(Decline::Statement("time zone name").to_string())
        );
        config.set_time_zone_by_name("US/Pacific-New").unwrap();
        assert!(statement_settings(&config).is_err());
    }

    #[test]
    fn system_uses_local_rules_and_ignores_the_request_offset() {
        for name in ["System", "system", "SYSTEM"] {
            // chrono's process zone, as TiKV's Tz::Local: not a zone read
            // from TZ when the request binds.
            assert_eq!(bind(name, 20_700), Ok(CivilTimeZone::Local));
            let mut config = EvalConfig::default();
            config.set_time_zone_by_name(name).unwrap();
            assert_eq!(
                statement_settings(&config).unwrap().time_zone,
                CivilTimeZone::Local
            );
        }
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
