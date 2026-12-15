// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::sync::OnceLock;

use arrow_schema::ArrowError;
use protobuf::Message;
use tidb_query_common::error::{Error, EvaluateError};
use tiforth_functions::scalar::{
    BindingRequest, BoundCall, CallOptions, FunctionRegistry, RegistryError, ResultType,
    SessionCapabilities, UnsupportedCall,
};
use tiforth_operator::{UnsupportedOperator, expression_program::ProgramError};
use tiforth_types::SqlType;
use tipb::ScalarFuncSig;

#[derive(Debug)]
pub(crate) enum LocalBindError {
    Registry(RegistryError),
    RequiresWait,
}

pub(crate) fn bind(
    resolved_name: &str,
    arguments: &[ResultType],
    options: CallOptions,
) -> Result<BoundCall, LocalBindError> {
    static REGISTRY: OnceLock<FunctionRegistry> = OnceLock::new();
    let call = REGISTRY
        .get_or_init(FunctionRegistry::new)
        .bind(
            BindingRequest {
                resolved_name,
                arguments,
                result: None,
                options,
                host_declaration: None,
            },
            SessionCapabilities::default(),
        )
        .map_err(LocalBindError::Registry)?;
    if call.requirements().may_suspend() {
        return Err(LocalBindError::RequiresWait);
    }
    Ok(call)
}

/// The options of a call that needs nothing from the host but its result
/// type. CASE WHEN, IF, IFNULL and COALESCE take the result type the plan
/// chose; TiForth binds them by ID, converts their conditions to Boolean,
/// supplies CASE's missing ELSE and infers the result's nullability. Every
/// other such call takes no options.
pub(crate) fn result_options(signature: ScalarFuncSig, result: SqlType) -> CallOptions {
    use ScalarFuncSig::*;
    match signature {
        IfInt | IfReal | IfDecimal | IfString | IfTime | IfDuration | IfJson | CaseWhenInt
        | CaseWhenReal | CaseWhenDecimal | CaseWhenString | CaseWhenTime | CaseWhenDuration
        | CaseWhenJson | IfNullInt | IfNullReal | IfNullDecimal | IfNullString | IfNullTime
        | IfNullDuration | IfNullJson | CoalesceInt | CoalesceReal | CoalesceDecimal
        | CoalesceString | CoalesceTime | CoalesceDuration | CoalesceJson => {
            CallOptions::ArmResult(result)
        }
        _ => CallOptions::None,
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

/// A resolved call that the TiForth catalog cannot bind leaves the native plan
/// eligible. Missing host services and invalid adapter state stay errors.
pub(crate) fn decline_catalog_call(_id: &str, error: &LocalBindError) -> bool {
    let LocalBindError::Registry(registry_error) = error else {
        return false;
    };
    if !matches!(
        registry_error,
        RegistryError::Unregistered(_) | RegistryError::NoMatchingOverload(_) | RegistryError::Standard(_)
    ) {
        return false;
    }
    #[cfg(feature = "testexport")]
    if let Some(observer) = crate::tiforth_projection_test::lookup(_id) {
        observer.lock().unwrap().catalog_decline = Some(registry_message(registry_error));
    }
    true
}

fn registry_message(error: &RegistryError) -> String {
    match error {
        RegistryError::Unregistered(name) => format!("TiForth does not support the resolved call {name}"),
        error => error.to_string(),
    }
}

pub(crate) fn binding_error(id: &str, error: LocalBindError) -> Error {
    let message = match error {
        LocalBindError::RequiresWait
        | LocalBindError::Registry(RegistryError::MissingServices(_)) => {
            return operator_error(
                id,
                UnsupportedOperator::new(
                    "TiKV expression",
                    "session services in a coprocessor batch",
                ),
            );
        }
        LocalBindError::Registry(error) => registry_message(&error),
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
