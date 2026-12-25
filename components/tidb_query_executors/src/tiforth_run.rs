// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! A TiForth fragment run by the thread that polls its request. It asks for
//! a scan page by returning, so it parks nothing and wakes nobody.
use broken_pipeline::SharedPipeOp;
use tidb_query_common::{Result, error::Error};
use tiforth_functions::aggregate::DistinctCountError;
use tiforth_memory::HostMemory;
use tiforth_operator::{
    Batch,
    aggregate::AggregateError,
    batch_rows::{Page, materialize},
};
use tiforth_pipeline::push::{Breaker, PushRun, Turn};

use super::{
    Budget, diagnostic,
    product::{Error as RunError, Types},
};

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

    /// Run until the scan or the result is due. The deadline is checked
    /// before every BP step, and between two steps the worker can go to
    /// another request.
    pub(crate) async fn next(&mut self) -> Result<Step> {
        loop {
            self.budget.checkpoint().await?;
            return match self.turn().map_err(failure)? {
                Turn::Yielded => continue,
                Turn::NeedsInput => Ok(Step::Input),
                Turn::Output(page) => materialize(&page, &self.memory)
                    .map(|page| Step::Output(Some(page)))
                    .map_err(diagnostic),
                Turn::Finished => Ok(Step::Output(None)),
            };
        }
    }

    pub(super) fn turn(&mut self) -> std::result::Result<Turn, RunError> {
        let budget = &self.budget;
        self.run.turn(|| {
            budget.check().map_err(RunError::Deadline)?;
            Ok(budget.in_slice())
        })
    }
}

/// The coprocessor error of a run that failed. The condition or the host
/// error behind it, if there is one, takes its place.
pub(crate) fn failure(error: RunError) -> Error {
    let expression = |error| {
        crate::tiforth_projection::diagnostic(crate::tiforth_resolved::projection_failure(error))
    };
    match error {
        RunError::Stream(error) => expression(error),
        RunError::Expression(error) => expression(error.into()),
        RunError::Deadline(error) => error.into(),
        RunError::Ordering(error) => other_err!("TiForth TopN: {}", error),
        RunError::Operator(AggregateError::Distinct(DistinctCountError::BadNumber)) => {
            tidb_query_datatype::expr::Error::tiforth_sql_condition(8029, b"Bad Number".to_vec())
                .into()
        }
        error => diagnostic(error),
    }
}
