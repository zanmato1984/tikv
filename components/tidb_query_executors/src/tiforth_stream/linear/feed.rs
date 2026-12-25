// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The stream below a breaker runs in the breaker's input channel.
//! A source park acknowledges that no pipe can ask for this page again.
use tikv_util::time::Instant;

use super::*;
use crate::{
    runner::routes::Routes,
    tiforth_count::product::{Error as ProductError, Types},
};

/// The final input to a bound key or argument program. A Selection
/// hands over its survivor positions, a Projection its own Arrow page.
pub(crate) struct InputView(View);

impl InputView {
    pub(crate) fn read(
        &self,
        batch: &Batch,
        memory: &HostMemory,
    ) -> std::result::Result<Page, ProductError> {
        let view = &self.0;
        if let Some(handle) = &view.source {
            let mut guard = handle.lock().unwrap();
            let source = guard.as_mut().expect("blocking input in flight");
            return source.survivors(view, batch).map_err(|e| {
                source.failure = Some(e);
                ProductError::Protocol("failed to read blocking input")
            });
        }
        let Read::One(input) = view.read(batch, false).map_err(ProductError::Stream)? else {
            return Err(ProductError::Protocol("projected batch has no scan parts"));
        };
        tiforth_operator::batch_rows::materialize(&input, memory).map_err(ProductError::Stream)
    }
}

impl SourceBatch {
    // Columns already used by a predicate share their buffers. For a
    // later column, activate and decode only the surviving visits.
    fn survivors(&mut self, view: &View, batch: &Batch) -> Result<Page> {
        let mut visits = HostVec::new(self.memory.clone(), SiteId::host(0x4b04), 0);
        let active = active_rows(
            &self.physical,
            &self.ready,
            &view.slots,
            batch.rows(),
            &mut visits,
        )?;
        let mut columns = Vec::with_capacity(view.slots.len());
        for &i in &view.slots {
            if let Some(ready) = &self.ready[i] {
                columns.push(
                    tiforth_operator::batch_rows::take_rows(ready, batch.rows(), &self.memory)
                        .map_err(diagnostic)?,
                );
            } else {
                let slot = self.inputs.slots[i];
                #[cfg(any(test, feature = "testexport"))]
                let _interval = self.input_page.interval(!active.is_empty());
                self.inputs.activate(slot, active, self.direct.as_mut())?;
                let values = self.inputs.array(
                    i,
                    &mut self.columns,
                    active,
                    &self.fields,
                    &self.memory,
                    self.direct.as_ref(),
                )?;
                if matches!(batch.rows(), RecordBatchRows::All) {
                    self.ready[i] = Some(values.clone());
                }
                columns.push(values);
            }
        }
        page(&view.fields, columns, batch.len()).map_err(diagnostic)
    }
}

impl Builder {
    pub(crate) fn input_view(&mut self, fields: Arc<Schema>, slots: &[usize]) -> InputView {
        InputView(self.view(fields, slots.to_vec()))
    }

    pub(crate) fn input_tasks(&self) -> NonZeroUsize {
        self.tasks
    }

    pub(crate) fn into_feed(
        self,
        root: usize,
        routes: &Routes,
        before: &mut Vec<SharedPipeOp<Types>>,
    ) -> Feed {
        for node in &self.nodes {
            routes.stream(node.summary.get_output_index(), node.tp, root);
        }
        let mut stages = result::adapt(self.stages, &self.nodes, None);
        stages.append(before);
        *before = stages;
        Feed {
            source: self.source,
            imports: Some(self.imports),
            nodes: self.nodes,
            limits: self.limits,
            scan_limit: self.scan_limit,
            memory: self.memory,
            fields: Arc::new(Schema::new(self.layouts)),
            start: None,
        }
    }
}

pub(crate) struct Feed {
    source: Source,
    fields: Arc<Schema>,
    memory: HostMemory,
    imports: Option<SourceColumns>,
    nodes: Vec<Node>,
    limits: Vec<Arc<Limit>>,
    scan_limit: Option<Arc<Limit>>,
    start: Option<Instant>,
}

impl Feed {
    pub(crate) fn in_flight(&self) -> bool {
        self.start.is_some()
    }
    pub(crate) fn direct_needs(&self) -> Vec<crate::tiforth_direct::Need> {
        self.imports
            .as_ref()
            .expect("before scan")
            .direct_needs(&self.fields)
    }

    pub(crate) fn satisfied(&self) -> bool {
        self.limits.iter().any(|limit| limit.remaining_input() == 0)
    }

    pub(crate) fn demand(&self, rows: usize) -> usize {
        self.scan_limit
            .as_ref()
            .map_or(rows, |limit| rows.min(limit.remaining_input() as usize))
    }

    pub(crate) fn place(
        &mut self,
        input: BatchExecuteResult,
        direct: Option<DirectPage>,
        #[cfg(any(test, feature = "testexport"))]
        boundary: &crate::runner::routes::boundary::Boundary,
    ) -> Result<Option<Batch>> {
        let mut batch = None;
        let rows = input.logical_rows;
        let (physical, visits) = native_rows(&rows, &self.memory)?;
        if !rows.is_empty() {
            let empty =
                page(&Arc::new(Schema::empty()), vec![], physical.len()).map_err(diagnostic)?;
            batch = Some(Batch::new(empty, visits).map_err(|e| diagnostic(format!("{e:?}")))?);
        }
        let physical = match physical {
            std::borrow::Cow::Borrowed(_) => rows,
            std::borrow::Cow::Owned(p) => p,
        };
        let inputs = self
            .imports
            .take()
            .ok_or_else(|| diagnostic("blocking input replaced before consumption"))?;
        *self.source.lock().unwrap() = Some(SourceBatch {
            #[cfg(any(test, feature = "testexport"))]
            input_page: boundary.input(),
            inputs,
            memory: self.memory.clone(),
            fields: self.fields.clone(),
            physical,
            columns: input.physical_columns,
            direct,
            ready: vec![None; self.fields.fields().len()],
            receipts: None,
            delivered: None,
            failure: None,
        });
        for node in &mut self.nodes {
            self.start.get_or_insert(node.summary.on_start_iterate());
            #[cfg(feature = "testexport")]
            if let Some(watch) = &node.observer {
                watch.lock().unwrap().source_terminal =
                    !matches!(input.is_drained, Ok(BatchExecIsDrain::Remain));
            }
        }
        Ok(batch)
    }

    pub(crate) fn finish(&mut self, warnings: &mut EvalWarnings) -> Result<usize> {
        let Some(start) = self.start.take() else {
            return Ok(0);
        };
        let mut loaded = self
            .source
            .lock()
            .unwrap()
            .take()
            .expect("blocking input in flight");
        loaded.inputs.take_warnings(warnings);
        self.imports = Some(loaded.inputs);
        let mut failure = loaded.failure;
        let mut rows = 0;
        for node in &mut self.nodes {
            rows = node.produced.swap(0, Ordering::Relaxed);
            node.summary.on_finish_iterate(start, rows);
            for typed in &node.typed {
                typed.take_warnings(warnings);
                if let Some(err) = typed.take_error() {
                    failure.get_or_insert(err);
                }
            }
        }
        failure.map_or(Ok(rows), Err)
    }

    pub(crate) fn collect(&mut self, dest: &mut ExecuteStats) {
        for node in &mut self.nodes {
            node.summary.collect(&mut dest.summary_per_executor);
        }
    }
}
