// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! A TiForth fragment run by the thread that polls its request. It asks for
//! a scan page by returning, so it parks nothing and wakes nobody.
use broken_pipeline::{PipelineTypes, SharedPipeOp};
use tidb_query_common::{Result, error::Error};
use tidb_query_datatype::expr::Error as EvaluationError;
use tiforth_functions::diagnostic::{message, terminal};
use tiforth_memory::HostMemory;
use tiforth_operator::{
    Batch,
    aggregate::AggregateError,
    batch_rows::{Page, materialize},
    expression_program::ProgramError,
    ordering::OrderingError,
};
use tiforth_pipeline::push::{Breaker, PushError, PushRun, Turn};

use crate::{tiforth_budget::Budget, tiforth_resolved::expression_failure};

pub(crate) fn diagnostic(error: impl std::fmt::Display) -> Error {
    other_err!("TiForth blocking executor: {}", error)
}

#[derive(Debug)]
pub(crate) enum RunError {
    Stream(arrow_schema::ArrowError),
    Operator(AggregateError),
    Expression(ProgramError),
    Ordering(OrderingError),
    /// An operator output broke the BP protocol
    /// (`PipelineTypes::protocol_error`).
    ProtocolViolation(String),
    /// The run itself failed, not an operator.
    Run(PushError),
    Deadline(tikv_util::deadline::DeadlineError),
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stream(error) => error.fmt(f),
            Self::Deadline(error) => error.fmt(f),
            Self::Operator(error) => error.fmt(f),
            Self::Expression(error) => error.fmt(f),
            Self::Ordering(error) => error.fmt(f),
            Self::ProtocolViolation(message) => {
                write!(f, "operator protocol violation: {message}")
            }
            Self::Run(error) => error.fmt(f),
        }
    }
}

impl From<arrow_schema::ArrowError> for RunError {
    fn from(error: arrow_schema::ArrowError) -> Self {
        Self::Stream(error)
    }
}

impl From<ProgramError> for RunError {
    fn from(error: ProgramError) -> Self {
        Self::Expression(error)
    }
}

impl From<PushError> for RunError {
    fn from(error: PushError) -> Self {
        Self::Run(error)
    }
}

impl From<OrderingError> for RunError {
    fn from(error: OrderingError) -> Self {
        Self::Ordering(error)
    }
}

impl From<AggregateError> for RunError {
    fn from(error: AggregateError) -> Self {
        Self::Operator(error)
    }
}

pub(crate) struct Types;
impl PipelineTypes for Types {
    type Batch = Batch;
    type Error = RunError;
    type Context = ();

    fn protocol_error(message: &str) -> Option<RunError> {
        Some(RunError::ProtocolViolation(message.to_owned()))
    }
}

pub(crate) enum Step {
    /// The run needs the next scan page, or the end of the scan.
    Input,
    /// A dense page of the result, or its end.
    Output(Option<Page>),
}

pub(crate) struct Run {
    run: PushRun<Types>,
    budget: Budget,
    memory: HostMemory,
}

impl Run {
    pub(crate) fn new(
        name: &'static str,
        tasks: usize,
        breakers: Vec<Breaker<Types>>,
        suffix: Vec<SharedPipeOp<Types>>,
        budget: Budget,
        memory: HostMemory,
    ) -> Self {
        Self {
            run: PushRun::new(name, (), tasks, breakers, suffix),
            budget,
            memory,
        }
    }

    /// Hand over the page the last step asked for. The next step reads it.
    /// `last` ends the input, with or without a page.
    pub(crate) fn supply(&mut self, page: Option<Batch>, last: bool) -> Result<()> {
        self.run.push(page, last).map_err(failure)
    }

    /// Whether the last page of the result is out, except for rows that the
    /// steps behind the breaker hold.
    pub(crate) fn result_ended(&self) -> bool {
        self.run.result_ended()
    }

    /// Run until the scan or the result is due. The deadline is checked
    /// before every BP step, and between two steps the worker can go to
    /// another request.
    pub(crate) async fn next(&mut self) -> Result<Step> {
        loop {
            return match self.turn().map_err(failure)? {
                Turn::Yielded => {
                    self.budget.give_way().await;
                    continue;
                }
                Turn::NeedsInput => Ok(Step::Input),
                Turn::Output(page) => materialize(&page, &self.memory)
                    .map(|page| Step::Output(Some(page)))
                    .map_err(diagnostic),
                Turn::Finished => Ok(Step::Output(None)),
                // No operator here starts work outside the run.
                Turn::Waiting => Err(failure(PushError::Stuck.into())),
            };
        }
    }

    fn turn(&mut self) -> std::result::Result<Turn, RunError> {
        let budget = &self.budget;
        self.run
            .turn(|| budget.proceed().map_err(RunError::Deadline))
    }
}

/// The coprocessor error of a run that failed. The condition or the host
/// error behind it, if there is one, takes its place.
pub(crate) fn failure(error: RunError) -> Error {
    match error {
        RunError::Stream(error) => expression_failure(error),
        RunError::Expression(error) => expression_failure(error.into()),
        RunError::Deadline(error) => error.into(),
        RunError::Ordering(error) => other_err!("TiForth TopN: {}", error),
        // The error with which the client's statement ends, Go's text and code.
        RunError::Operator(error) => terminal(&error, |report| {
            let code = i32::from(report.template.mysql_code);
            Some(EvaluationError::tiforth_sql_condition(code, message(report)?).into())
        })
        .flatten()
        .unwrap_or_else(|| diagnostic(error)),
        error => diagnostic(error),
    }
}
