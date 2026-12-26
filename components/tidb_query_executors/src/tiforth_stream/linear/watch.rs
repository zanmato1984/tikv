// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! What tests observe of a running fragment. The stages run one after
//! another on the thread that polls the request.
#[cfg(test)]
use arrow_array::{cast::AsArray, types::Int64Type};

use super::*;
use crate::tiforth_projection_test::Observer;

/// What a stage does for the executor observed.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Role {
    Condition {
        first: bool,
        last: bool,
    },
    Projection,
    Limit,
    /// The input parts of a grouped aggregate.
    Keys,
    Arguments,
}

pub(crate) struct Watch {
    stages: Vec<Option<(Observer, Role)>>,
    running: AtomicUsize,
    task: AtomicUsize,
}

impl Watch {
    pub(super) fn new(stages: Vec<Option<(Observer, Role)>>) -> Self {
        Self {
            stages,
            running: AtomicUsize::new(0),
            task: AtomicUsize::new(0),
        }
    }

    fn at(&self, stage: usize) -> Option<&(Observer, Role)> {
        self.stages.get(stage)?.as_ref()
    }

    fn running(&self) -> Option<&(Observer, Role)> {
        self.at(self.running.load(Ordering::Relaxed))
    }

    pub(super) fn run(&self, stage: usize) {
        self.running.store(stage, Ordering::Relaxed);
    }

    /// A pipe whose first stage is `stage` takes a page on `task`, or goes on
    /// with the last one.
    pub(super) fn pipe(&self, stage: usize, task: usize, input: &Option<Batch>) {
        self.run(stage);
        self.task.store(task, Ordering::Relaxed);
        if let (None, Some((observer, _))) = (input, self.at(stage)) {
            observer.lock().unwrap().continuations += 1;
        }
    }

    /// The trace of the executor whose stage reports a condition.
    pub(super) fn observer(&self) -> Option<&Observer> {
        self.running().map(|(observer, _)| observer)
    }

    /// The running stage failed: reading its input, or evaluating it.
    pub(super) fn fail(&self) {
        if let Some(observer) = self.observer() {
            observer.lock().unwrap().failure.get_or_insert("own");
        }
    }

    pub(super) fn enter(&self, stage: usize, rows: usize) {
        self.run(stage);
        let Some((observer, role)) = self.at(stage) else {
            return;
        };
        let mut trace = observer.lock().unwrap();
        match role {
            Role::Condition { first: true, .. } | Role::Limit => {
                let last = trace.source_terminal;
                trace.source_pages.push((rows, last, Vec::new()));
                trace.pipe_inputs += usize::from(*role != Role::Limit);
            }
            Role::Keys => trace.grouped_inputs.push(("keys", rows)),
            Role::Arguments => trace.grouped_inputs.push(("arguments", rows)),
            Role::Condition { .. } | Role::Projection => {}
        }
    }

    pub(super) fn leave(&self, stage: usize, rows: usize) {
        let Some((observer, role)) = self.at(stage) else {
            return;
        };
        let mut trace = observer.lock().unwrap();
        let (first, last) = match role {
            Role::Condition { first, last } => (*first, *last),
            Role::Limit => (false, true),
            _ => return,
        };
        let page = trace.source_pages.last_mut().expect("input of this output");
        if last && rows > 0 {
            page.2.push(rows);
        }
        if first && !last {
            let input = page.0;
            trace.ordered_inputs.push((input, rows));
        }
    }

    /// The running stage read `columns`, declared as `fields`, for the rows of
    /// `batch`.
    pub(super) fn read(&self, batch: &Batch, fields: &[FieldRef], columns: &[ArrayRef]) {
        let Some((observer, role)) = self.running() else {
            return;
        };
        // A stored NULL relaxes a NOT NULL field.
        let schema = || {
            let relaxed = fields.iter().zip(columns).map(|(field, column)| {
                if column.null_count() == 0 || field.is_nullable() {
                    field.clone()
                } else {
                    Arc::new(field.as_ref().clone().with_nullable(true))
                }
            });
            Arc::new(Schema::new(relaxed.collect::<Vec<_>>()))
        };
        let mut trace = observer.lock().unwrap();
        #[cfg(test)]
        trace
            .stage_inputs
            .push(columns.iter().map(Arc::downgrade).collect());
        match role {
            Role::Condition { first: true, .. } => {
                let task = self.task.load(Ordering::Relaxed);
                trace.input_layouts.push((task, schema()));
                #[cfg(test)]
                if let RecordBatchRows::Gather(visits) = batch.rows() {
                    trace
                        .gathers
                        .push((batch.page().num_rows(), visits.values().to_vec()));
                }
            }
            Role::Projection if trace.projection_input.is_none() => {
                let bytes = columns
                    .iter()
                    .map(|column| column.get_buffer_memory_size())
                    .sum();
                trace.projection_input = Some((schema(), batch.len(), bytes));
                #[cfg(test)]
                {
                    trace.projection_values = columns
                        .iter()
                        .filter_map(|column| column.as_primitive_opt::<Int64Type>()?.iter().next())
                        .collect();
                }
            }
            _ => {}
        }
    }

    /// The Projection of `stage` hands on `output`.
    pub(super) fn project(&self, stage: usize, output: &Batch) {
        if let Some((observer, Role::Projection)) = self.at(stage) {
            let mut trace = observer.lock().unwrap();
            let last = trace.source_terminal;
            trace.observe_projection(output.page(), output.len(), last);
        }
    }
}
