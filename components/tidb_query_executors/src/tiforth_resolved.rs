// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::sync::OnceLock;

use protobuf::Message;
use tidb_query_common::error::{Error, EvaluateError};
use tiforth_expression::UnsupportedCall;
use tiforth_functions::{
    BindingRequest, BoundCall, CallOptions, FunctionRegistry, RegistryError, ResultType,
    SessionCapabilities,
};
use tiforth_operator::catalog::UnsupportedOperator;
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

fn condition(_id: &str, code: u16, _state: &'static str, message: String) -> Error {
    #[cfg(feature = "testexport")]
    if let Some(observer) = crate::tiforth_projection_test::lookup(_id) {
        observer.lock().unwrap().core_rejection = Some((code, _state, message.clone()));
    }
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
        LocalBindError::Registry(RegistryError::Unregistered(name)) => {
            format!("TiForth does not support the resolved call {name}")
        }
        LocalBindError::Registry(other) => other.to_string(),
    };
    condition(
        id,
        UnsupportedCall::ERROR_CODE,
        UnsupportedCall::SQLSTATE,
        message,
    )
}
