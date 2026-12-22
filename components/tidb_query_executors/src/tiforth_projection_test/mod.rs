// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! In-process observations on one physical DAG executor id. The registration
//! supplies no schema, rows, or routing choices to the executor.
pub mod native_selections;

use std::{
    collections::HashMap,
    sync::{Arc, LazyLock, Mutex, Weak},
};

use arrow_schema::DataType;
use tipb::FieldType;

#[derive(Default, Debug)]
pub struct Trace {
    pub native: usize,
    pub(crate) source_terminal: bool,
    pub bind_attempts: usize,
    /// Calls to TiForth Projection inside a HashAgg, before evaluation.
    pub grouped_inputs: Vec<(&'static str, usize)>,
    pub count_bind_attempts: usize,
    pub count_native: usize,
    pub count_key_rows: Vec<Vec<[Option<i64>; 2]>>,
    pub sql_conditions: Vec<(u64, String, i32, String, String, Vec<Vec<u8>>)>,
    pub core_rejection: Option<(u16, &'static str, String)>,
    pub catalog_decline: Option<String>,
    pub opens: Vec<String>,
    #[cfg(test)]
    pub(crate) stream: Option<crate::tiforth_stream::probe::Watch>,
    #[cfg(test)]
    pub(crate) stage_inputs: Vec<Vec<Weak<dyn arrow_array::Array>>>,
    #[cfg(test)]
    pub(crate) gathers: Vec<(usize, Vec<u32>)>,
    #[cfg(test)]
    pub(crate) resolved_calls: Vec<tipb::ScalarFuncSig>,
    pub selection_fragments: Vec<(usize, usize, Vec<String>)>,
    pub ordered_inputs: Vec<(usize, usize)>,
    #[cfg(test)]
    pub(crate) ordered_task_bindings: Vec<(usize, usize, usize, usize)>,
    pub pages: Vec<(usize, bool)>,
    pub finishes: usize,
    pub child_demands: Vec<usize>,
    pub source_pages: Vec<(usize, bool, Vec<usize>)>,
    pub pipe_inputs: usize,
    pub continuations: usize,
    /// The BP task and Arrow schema of each page Selection receives. A page
    /// that stores a NULL under a NOT NULL declaration carries a relaxed field.
    pub input_layouts: Vec<(usize, arrow_schema::SchemaRef)>,
    pub resumes: usize,
    pub arrow_types: Vec<DataType>,
    pub arrow_nullable: Vec<bool>,
    pub shared_columns: Vec<(usize, usize)>,
    pub encoded_schema: Vec<FieldType>,
    pub locate_binds: usize,
    pub locate_calls: Vec<(String, usize, Vec<usize>, usize)>,
    /// The Arrow schema, rows and buffer bytes of the first input page the
    /// TiForth Projection imports.
    pub projection_input: Option<(arrow_schema::SchemaRef, usize, usize)>,
}
impl Trace {
    pub(crate) fn observe_projection(
        &mut self,
        page: &arrow_array::RecordBatch,
        visits: usize,
        last: bool,
    ) {
        self.pages.push((visits, last));
        if self.arrow_types.is_empty() {
            self.arrow_types = page
                .columns()
                .iter()
                .map(|col| col.data_type().clone())
                .collect();
            self.arrow_nullable = page
                .schema()
                .fields()
                .iter()
                .map(|f| f.is_nullable())
                .collect();
            self.shared_columns = (0..page.num_columns())
                .flat_map(|i| {
                    (i + 1..page.num_columns()).filter_map(move |j| {
                        Arc::ptr_eq(page.column(i), page.column(j)).then_some((i, j))
                    })
                })
                .collect();
        }
    }
}

pub type Observer = Arc<Mutex<Trace>>;
type Watches = HashMap<String, Weak<Mutex<Trace>>>;
static WATCHES: LazyLock<Mutex<Watches>> = LazyLock::new(Mutex::default);

pub struct Observation {
    id: String,
    pub trace: Observer,
}

pub fn observe(id: &str) -> Observation {
    let trace = Arc::new(Mutex::new(Trace::default()));
    let prior = WATCHES
        .lock()
        .unwrap()
        .insert(id.into(), Arc::downgrade(&trace));
    assert!(prior.is_none());
    Observation {
        id: id.into(),
        trace,
    }
}

pub(crate) fn lookup(id: &str) -> Option<Observer> {
    WATCHES.lock().unwrap().get(id).and_then(Weak::upgrade)
}

impl Drop for Observation {
    fn drop(&mut self) {
        WATCHES.lock().unwrap().remove(&self.id);
    }
}

use arrow_schema::ArrowError;
use broken_pipeline::{OpOutput, PipeOperator, SharedPipeOp, TaskContext};
use tiforth_operator::{Batch, TiForthTypes};

struct ObservedSelection(SharedPipeOp<TiForthTypes>, Observer);
impl PipeOperator<TiForthTypes> for ObservedSelection {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn pipe(
        &self,
        ctx: &TaskContext<TiForthTypes>,
        task: usize,
        input: Option<Batch>,
    ) -> Result<OpOutput<Batch>, ArrowError> {
        {
            let mut trace = self.1.lock().unwrap();
            if let Some(page) = &input {
                trace.pipe_inputs += 1;
                trace.input_layouts.push((task, page.schema()));
            } else {
                trace.continuations += 1;
            }
        }
        self.0.pipe(ctx, task, input)
    }
}
pub(crate) fn trace_selection(
    pipe: SharedPipeOp<TiForthTypes>,
    observer: Option<Observer>,
) -> SharedPipeOp<TiForthTypes> {
    match observer {
        Some(watch) => Arc::new(ObservedSelection(pipe, watch)),
        None => pipe,
    }
}
