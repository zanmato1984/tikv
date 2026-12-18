// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::sync::OnceLock;

use arrow_schema::ArrowError;
use protobuf::Message;
use tidb_query_common::error::{Error, EvaluateError};
use tidb_query_datatype::expr::EvalConfig;
use tiforth_functions::{
    scalar::{BoundCall, RegistryError, SessionCapabilities, UnsupportedCall},
    statement::StatementSettings,
};
use tiforth_host_binding::{
    AggregateMode, ConstantKind, Decline, HostBinding, OperandNode, WireCall, WireDagSettings,
    semantics::HostSemantics, settings_from_dag,
};
use tiforth_operator::{UnsupportedOperator, expression_program::ProgramError};
use tipb::{AggFunctionMode, Expr, ExprType};

#[derive(Debug)]
pub(crate) enum LocalBindError {
    /// The shared binding refused the call: the plan stays native.
    Declined(Decline),
    RequiresWait,
}

/// TiKV's process-wide binding: the standard catalog, the Go row semantics
/// and the declarations TiKV's data path carries.
pub(crate) fn host_binding() -> &'static HostBinding {
    static BINDING: OnceLock<HostBinding> = OnceLock::new();
    BINDING.get_or_init(|| {
        HostBinding::new(HostSemantics::default(), crate::tiforth_field::TIKV_CARRIERS)
    })
}

/// Bind a resolved call exactly as the plan states it, under the request's
/// statement snapshot. TiKV offers no session services in a coprocessor
/// batch.
pub(crate) fn bind_call(
    call: &WireCall<'_>,
    statement: &StatementSettings,
) -> Result<BoundCall, LocalBindError> {
    let call = host_binding()
        .bind_call(call, SessionCapabilities::default(), statement)
        .map_err(LocalBindError::Declined)?;
    if call.requirements().may_suspend() {
        return Err(LocalBindError::RequiresWait);
    }
    Ok(call)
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

/// The request's statement values by the shared pushed-down conversion
/// (`EvalConfig` keeps the request's raw flags and SQL mode).
///
/// TEMPORARY: the time zone is always UTC, whatever the request states
/// (`config.tz`, including the coprocessor's `System` zone). Before the shared
/// binding, no request time zone reached TiForth: TiKV decodes TIMESTAMP
/// into session time natively and every TiForth aggregate bound with
/// `CivilTimeZone::UTC`. This migration keeps that behavior; the time-zone
/// task after #refine:#69 replaces it with the request's zone.
pub(crate) fn statement_settings(config: &EvalConfig) -> Result<StatementSettings, Decline> {
    settings_from_dag(&WireDagSettings {
        flags: config.request_flags,
        sql_mode: config.request_sql_mode,
        time_zone_name: "",
        time_zone_offset: 0,
        local_time_zone: None,
        div_precision_increment: Some(u32::from(config.div_precision_increment)),
        max_allowed_packet: config.max_allowed_packet,
    })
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
    let LocalBindError::Declined(decline) = error else {
        return false;
    };
    record_decline(id, decline);
    true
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
        Some(ProgramError::MissingInput) => ArrowError::ComputeError("projection needs input".into()),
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
