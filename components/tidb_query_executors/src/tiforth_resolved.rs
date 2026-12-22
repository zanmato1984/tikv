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
/// UTC. The caller keeps the fragment native.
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

/// A manually built executor has a resolved EvalConfig and no wire DAG.
pub(crate) fn statement_settings(config: &EvalConfig) -> Result<StatementSettings, Decline> {
    settings_in_zone(config, request_zone(config, None)?)
}

/// A number the pinned TiKV proto2 decoder rejected. This is a refusal
/// reason only. Even a newer TiForth catalog must never dispatch on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnknownId {
    Scalar(i32),
    ExprType(i32),
}

impl std::fmt::Display for UnknownId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Scalar(raw) => write!(f, "unknown_scalar:{raw}"),
            Self::ExprType(raw) => write!(f, "unknown_expr_type:{raw}"),
        }
    }
}

fn unknown_id(expr: &Expr) -> Option<UnknownId> {
    // Native TiKV reads get_tp/get_sig. A known value (even explicit zero)
    // wins in either wire order: proto2 stores unrecognized varints apart
    // from the decoded enum, rather than overwriting it. An absent field
    // without such a varint keeps its native default. A sig matters only
    // on ScalarFunc. Field numbers refer to tipb Expr, not the enum values.
    let raw = |field| {
        let values = expr.get_unknown_fields().get(field)?;
        values.varint.last().map(|&value| value as i32)
    };
    if !expr.has_tp() {
        return raw(1).map(UnknownId::ExprType);
    }
    if expr.get_tp() == ExprType::ScalarFunc && !expr.has_sig() {
        return raw(4).map(UnknownId::Scalar);
    }
    None
}

/// Use the request's existing time-zone walk for wire validation. Only a
/// rejected executor needs an entry. The slot is its summary index, even
/// if the request omits executor IDs or uses one for several operators.
pub(crate) fn inspect_wire(executors: &[tipb::Executor]) -> (bool, Vec<(usize, UnknownId)>) {
    use tipb::ExecType;
    fn visit(expr: &Expr, temporal: &mut bool) -> Option<UnknownId> {
        *temporal |= matches!(expr.get_field_type().get_tp(), 7 | 10 | 12 | 14 | 17 | 18)
            || expr.get_sig() == tipb::ScalarFuncSig::CastTimeAsInt;
        unknown_id(expr).or_else(|| {
            expr.get_children()
                .iter()
                .find_map(|child| visit(child, temporal))
        })
    }
    let timestamp = |columns: &[tipb::ColumnInfo]| columns.iter().any(|c| c.get_tp() == 7);
    let mut temporal = false;
    let mut refused = Vec::new();
    for (slot, ed) in executors.iter().enumerate() {
        temporal |= match ed.get_tp() {
            ExecType::TypeTableScan => timestamp(ed.get_tbl_scan().get_columns()),
            ExecType::TypeIndexScan => timestamp(ed.get_idx_scan().get_columns()),
            _ => false,
        };
        let mut inspect = |expr: &Expr| visit(expr, &mut temporal);
        let unknown = match ed.get_tp() {
            ExecType::TypeSelection => ed.get_selection().get_conditions().iter().find_map(inspect),
            ExecType::TypeProjection => ed.get_projection().get_exprs().iter().find_map(inspect),
            ExecType::TypeTopN => ed
                .get_top_n()
                .get_order_by()
                .iter()
                .find_map(|by| inspect(by.get_expr())),
            ExecType::TypeAggregation | ExecType::TypeStreamAgg => {
                let agg = ed.get_aggregation();
                agg.get_group_by()
                    .iter()
                    .chain(agg.get_agg_func())
                    .find_map(inspect)
            }
            _ => None,
        };
        if let Some(id) = unknown {
            refused.push((slot, id));
        }
    }
    (temporal, refused)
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
                assert_eq!(unknown_id(&expr), None);
            }
        }
        assert_eq!(unknown_id(&parsed(&unknown)), Some(UnknownId::ExprType(-7)));
        assert_eq!(unknown_id(&parsed(&[])), None);
        assert!(protobuf::parse_from_bytes::<Expr>(&[0x20, 0x80]).is_err());
    }

    #[test]
    fn unknown_signature_only_matters_on_calls_and_cannot_select_an_implementation() {
        let mut expr = Expr::default();
        expr.set_tp(ExprType::ScalarFunc);
        assert_eq!(unknown_id(&expr), None);
        expr.mut_unknown_fields().add_varint(4, (-9_i64) as u64);
        let decoded = parsed(&expr.write_to_bytes().unwrap());
        assert_eq!(unknown_id(&decoded), Some(UnknownId::Scalar(-9)));
        assert_eq!(decoded.get_sig(), ScalarFuncSig::Unspecified);
        assert_eq!(UnknownId::Scalar(-9).to_string(), "unknown_scalar:-9");
        expr.set_tp(ExprType::Null);
        assert_eq!(unknown_id(&parsed(&expr.write_to_bytes().unwrap())), None);

        // Model a newer core which knows a number this decoder stored
        // only in unknown_fields. It must remain a refusal.
        let mut future = Expr::default();
        future.set_tp(ExprType::ScalarFunc);
        let known_to_core = ScalarSig::PLUS_INT.raw();
        future
            .mut_unknown_fields()
            .add_varint(4, known_to_core as u64);
        assert_eq!(unknown_id(&future), Some(UnknownId::Scalar(known_to_core)));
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
