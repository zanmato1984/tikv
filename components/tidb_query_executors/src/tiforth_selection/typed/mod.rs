// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Bind general typed predicates through the catalog and return survivor
//! positions in the original TiKV physical columns. One or two integer
//! comparisons bind on the integer route (`super::Plan`) first.
//!
//! Survivors are handed back one compacted page per evaluated page only when
//! TiForth evaluates the page's whole mask (`with_predicate_major_batch`).
//! Row-ordered evaluation (a predicate that requires invocation services)
//! still hands off one contiguous run at a time, and compacting never
//! evaluates rows beyond the page TiKV presented: under a parent LIMIT the
//! scan still stops at the native batch boundary.
mod unary_warning_input;

use std::{num::NonZeroUsize, sync::Arc};

use arrow_array::{Array, Int64Array, RecordBatch};
use arrow_schema::Schema;
use async_trait::async_trait;
use broken_pipeline::{SharedPipeOp, traits::arrow::ArrowTypes};
use tidb_query_common::{
    Result,
    error::Error,
    metrics::{ExecutorName, record_executor_work},
    storage::IntervalRange,
};
use tidb_query_datatype::expr::{EvalConfig, EvalContext};
use tiforth_memory::HostMemory;
use tiforth_operator::{
    expression_program::ExpressionConfig,
    selection::{SelectionPipe, SelectionPlan},
};
#[cfg(test)]
use tikv_util::memory::MemoryQuota;
use tipb::{FieldType, Selection};

use crate::tiforth_projection::resolved::Binding;
use crate::{interface::*, tiforth_stream::Fragment};

pub(crate) struct Plan {
    pub(crate) typed: crate::tiforth_projection::resolved::TypedInputs,
    input: Arc<Schema>,
    memory: HostMemory,
    /// Compiled once; each build opens a pipe with the request's tasks.
    plan: Arc<SelectionPlan>,
    expression: ExpressionConfig,
    /// Two or more predicates may report: read 64-row pages.
    reporting_pages: bool,
}

impl Plan {
    #[cfg(test)]
    pub(crate) fn bind_resolved(
        desc: &Selection,
        native: &[FieldType],
        quota: Arc<MemoryQuota>,
        config: Arc<EvalConfig>,
        id: &str,
    ) -> Result<Self> {
        let settings = crate::tiforth_resolved::statement_settings(&config).unwrap();
        Self::try_bind_resolved(desc, native, quota, config, &settings, id)?
            .ok_or_else(|| diagnostic("catalog declined the selection"))
    }

    #[cfg(test)]
    pub(crate) fn try_bind_resolved(
        desc: &Selection,
        native: &[FieldType],
        quota: Arc<MemoryQuota>,
        config: Arc<EvalConfig>,
        settings: &tiforth_functions::statement::StatementSettings,
        id: &str,
    ) -> Result<Option<Self>> {
        Self::bind_for_runner(desc, native, quota, config, settings, id).map(Binding::into_option)
    }

    pub(crate) fn bind_for_runner(
        desc: &Selection,
        native: &[FieldType],
        quota: impl Into<crate::tiforth_memory::OperatorMemory>,
        config: Arc<EvalConfig>,
        settings: &tiforth_functions::statement::StatementSettings,
        id: &str,
    ) -> Result<Binding<Self>> {
        use crate::tiforth_projection::resolved::BoundInputs;
        let inputs = match BoundInputs::bind(desc.get_conditions(), native, config, settings, id, true)? {
            Binding::Bound(inputs) => inputs,
            Binding::Native(reason) => return Ok(Binding::Native(reason)),
        };
        let fields = BoundInputs::fields(&inputs.logical);
        let logical = inputs.logical_schema(&fields)?;
        crate::tiforth_resolved::attempt(id);
        let memory = quota.into().host();
        // A page can relax a NOT NULL field that stores a NULL. Selection then
        // binds that page's physical validity.
        // A local program uses no invocation services, so it runs on any
        // number of tasks.
        let plan = SelectionPlan::compile_local(&inputs.bound, logical).map_err(diagnostic)?;
        let expression = ExpressionConfig::default()
            .context(inputs.statement())
            .diagnostics(inputs.reporter());
        // Each predicate is evaluated over a page before the next. With at
        // most one that may report, its conditions and its first error keep
        // row order on any page, so a page is the runner batch. Two or more
        // that may report keep 64-row pages: the page decides how their
        // conditions interleave across rows and which error comes first.
        let reporting_pages = inputs.reporting_expressions() > 1;
        Ok(Binding::Bound(Self {
            input: inputs.arrow,
            typed: inputs.typed,
            memory,
            plan,
            expression,
            reporting_pages,
        }))
    }

    pub(crate) fn build<Src: BatchExecutor>(
        self,
        src: Src,
        config: Arc<EvalConfig>,
        _id: &str,
        tasks: NonZeroUsize,
    ) -> Result<SelectionExec<Src>> {
        // Native BatchSelectionExecutor evaluates each condition over the
        // page's surviving rows before the next one. Without this, a
        // predicate that may report runs row by row (row-ordered handoff).
        // Native Selection also keeps a page's survivors together, so hand
        // off one compacted page per evaluated mask rather than one slice
        // per run. Row-ordered evaluation still hands off one run at a time.
        let pipe = SelectionPipe::from_bound(self.plan, self.memory.clone(), tasks.get())
            .with_predicate_major_batch()
            .with_compacted_survivors()
            .with_config(self.expression)
            .map_err(diagnostic)?;
        let pipe: SharedPipeOp<ArrowTypes> = Arc::new(pipe);
        #[cfg(feature = "testexport")]
        let observer = crate::tiforth_projection_test::lookup(_id);
        #[cfg(feature = "testexport")]
        let pipe = crate::tiforth_projection_test::trace_selection(pipe, observer.clone());
        #[cfg(feature = "testexport")]
        let operator_name = pipe.name().to_owned();
        let fragment = Fragment::new(pipe, tasks).map_err(diagnostic)?;
        #[cfg(feature = "testexport")]
        if let Some(watch) = &observer {
            watch.lock().unwrap().opens.push(operator_name);
        }
        Ok(SelectionExec {
            src,
            typed: self.typed,
            input: self.input,
            memory: self.memory,
            fragment,
            context: EvalContext::new(config),
            scan_pages: unary_warning_input::ScanPages::default(),
            direct: Default::default(),
            reporting_pages: self.reporting_pages,
            page_bytes: super::PAGE_BYTES,
            #[cfg(feature = "testexport")]
            observer,
        })
    }
}

pub(crate) struct SelectionExec<Src> {
    src: Src,
    typed: crate::tiforth_projection::resolved::TypedInputs,
    input: Arc<Schema>,
    memory: HostMemory,
    fragment: Fragment,
    context: EvalContext,
    scan_pages: unary_warning_input::ScanPages,
    /// The integer columns the scan decodes for this chain.
    direct: crate::tiforth_direct::DirectIntegers,
    /// Two or more predicates may report: read 64-row pages, as before.
    /// Otherwise a page is the runner batch, split by Arrow Binary bytes,
    /// unless a NOT NULL input stores a NULL in it.
    reporting_pages: bool,
    /// The most Arrow Binary bytes one predicate page may hold.
    page_bytes: usize,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

impl<Src> SelectionExec<Src> {
    /// Split pages at fewer bytes, to exercise the split with small values.
    #[cfg(test)]
    pub(crate) fn with_page_bytes(mut self, page_bytes: usize) -> Self {
        self.page_bytes = page_bytes;
        self
    }

    /// What each input slot needs from the scan (see `tiforth_direct`).
    pub(crate) fn direct_needs(&self) -> Vec<(usize, Option<tiforth_types::IntegerStorage>)> {
        self.typed.direct_needs(&self.input)
    }

    pub(crate) fn read_direct(mut self, direct: crate::tiforth_direct::DirectIntegers) -> Self {
        self.direct = direct;
        self
    }
}

fn diagnostic(e: impl std::fmt::Display) -> Error {
    other_err!("TiForth Selection: {}", e)
}

impl<Src: BatchExecutor> SelectionExec<Src> {
    fn input_page(
        &mut self,
        child: &mut BatchExecuteResult,
        direct: Option<&crate::tiforth_direct::DirectPage>,
    ) -> Result<RecordBatch> {
        let rows = &child.logical_rows;
        let mut arrays = self.typed.arrays(
            &mut child.physical_columns,
            rows,
            &self.input,
            &self.memory,
            direct,
        )?;
        // Each row carries its logical position, so a survivor maps back to
        // TiKV's row index whether TiForth hands it off as a slice of this
        // page or gathered into a compacted page.
        let mut anchor = tiforth_memory::ScalarLayout::<i64>::try_new(rows.len(), 0)
            .and_then(|l| l.try_allocate(&self.memory, tiforth_memory::SiteId::host(0x4b04)))
            .map_err(diagnostic)?;
        for (position, out) in anchor.as_mut_bytes().chunks_exact_mut(8).enumerate() {
            out.copy_from_slice(&i64::try_from(position).map_err(diagnostic)?.to_ne_bytes());
        }
        arrays.push(Arc::new(Int64Array::new(anchor.freeze(), None)));
        let schema = crate::tiforth_bigint::observed_schema(&self.input, &arrays);
        RecordBatch::try_new(schema, arrays).map_err(diagnostic)
    }

    fn select_batch(
        &mut self,
        child: &mut BatchExecuteResult,
        direct: Option<&crate::tiforth_direct::DirectPage>,
    ) -> Result<()> {
        // The 64-row pages of before; bytes never end them early.
        let before = super::page_ends(
            &child.logical_rows,
            super::DIAGNOSTIC_PAGE_ROWS,
            super::PAGE_BYTES,
            |_| 0,
        );
        let ends = if self.reporting_pages {
            before
        } else {
            let batch = self.typed.page_ends(
                &child.physical_columns,
                &child.logical_rows,
                &self.input,
                self.page_bytes,
            );
            // Where the pages differ, a NOT NULL input that stores a NULL
            // keeps those of before (`DIAGNOSTIC_PAGE_ROWS`).
            if batch != before
                && self.typed.stores_declared_null(
                    &child.physical_columns,
                    &child.logical_rows,
                    &self.input,
                    direct,
                )
            {
                before
            } else {
                batch
            }
        };
        if ends.len() > 1 {
            self.typed.decode_selection_batch(
                &mut child.physical_columns,
                &child.logical_rows,
                &self.input,
            )?;
        }
        super::select_pages(child, &ends, |child, eof| self.select(child, direct, eof))
    }

    fn select(
        &mut self,
        child: &mut BatchExecuteResult,
        direct: Option<&crate::tiforth_direct::DirectPage>,
        eof: bool,
    ) -> Result<()> {
        let n = child.logical_rows.len();
        let input = if n == 0 {
            None
        } else {
            // Native work units for this exact shape: three RPN nodes and two column
            // references.
            record_executor_work(ExecutorName::batch_selection, (n as u64).saturating_mul(5));
            Some(Arc::new(self.input_page(child, direct)?))
        };
        let anchor_slot = self.input.fields().len() - 1;
        let pushed = self.fragment.push(input, eof);
        self.typed
            .take_warnings_at(&child.logical_rows, &mut child.warnings);
        if let Some(error) = self.typed.take_error() {
            return Err(error);
        }
        let output = pushed.map_err(diagnostic)?;
        #[cfg(feature = "testexport")]
        if let Some(watch) = &self.observer {
            let mut trace = watch.lock().unwrap();
            trace
                .source_pages
                .push((n, eof, output.pages.iter().map(|b| b.num_rows()).collect()));
            trace.finishes += usize::from(output.finished);
            trace.resumes += usize::from(output.resumed);
        }
        // SelectionPipe hands off survivors in input order, either as slices
        // of this input or gathered into one page. Map their anchors onto
        // TiKV's existing row indices, preserving non-identity order and
        // duplicate physical indices from the child.
        let mut written = 0;
        let mut next = 0;
        for run in output.pages {
            if n == 0 {
                return Err(diagnostic("survivor without an input"));
            }
            // The surviving rows must honour every NOT NULL declaration of
            // the columns handed to TiForth. A NULL in a filtered row is
            // allowed (docs/requirements.md#declared-not-null-at-host-receipt).
            tiforth_types::check_declared_at(&self.input, &run, 0..run.num_rows())
                .map_err(|code| diagnostic(format!("{code:?}")))?;
            let anchors = run
                .column(anchor_slot)
                .as_any()
                .downcast_ref::<Int64Array>()
                .filter(|col| col.null_count() == 0)
                .ok_or_else(|| diagnostic("invalid survivor anchor in selection output"))?;
            for &anchor in anchors.values() {
                // Strictly increasing positions keep each source at or after
                // its destination, so compacting in place reads no row twice.
                let position = usize::try_from(anchor)
                    .ok()
                    .filter(|&position| position >= next && position < n)
                    .ok_or_else(|| diagnostic("survivor outside or before the logical rows"))?;
                child.logical_rows[written] = child.logical_rows[position];
                written += 1;
                next = position + 1;
            }
        }
        child.logical_rows.truncate(written);
        Ok(())
    }
}

#[async_trait]
impl<Src: BatchExecutor> BatchExecutor for SelectionExec<Src> {
    type StorageStats = Src::StorageStats;

    fn schema(&self) -> &[FieldType] {
        self.src.schema()
    }
    fn intermediate_schema(&self, index: usize) -> Result<&[FieldType]> {
        self.src.intermediate_schema(index)
    }
    fn consume_and_fill_intermediate_results(
        &mut self,
        results: &mut [Vec<BatchExecuteResult>],
    ) -> Result<()> {
        self.src.consume_and_fill_intermediate_results(results)
    }
    async fn next_batch(&mut self, scan_rows: usize) -> BatchExecuteResult {
        // Read the runner's batch as native Selection does (32 rows growing
        // to 1024, paged or not); select_batch evaluates it in bounded pages.
        let (mut child, page) = if let Some(pending) = self.scan_pages.next(&self.context.cfg) {
            pending
        } else {
            let demand = self.typed.child_demand(scan_rows);
            let demand = self.scan_pages.demand(demand);
            #[cfg(feature = "testexport")]
            if let Some(watch) = &self.observer {
                watch.lock().unwrap().child_demands.push(demand);
            }
            let batch = self.src.next_batch(demand).await;
            let page = self.direct.take(batch.physical_columns.rows_len());
            match page {
                Ok(page) if demand > 1 && self.typed.batches_warnings() => {
                    let paired = self.typed.reports_by_row();
                    self.scan_pages
                        .admit(batch, page, self.src.schema(), &self.context.cfg, paired)
                }
                Ok(page) => (batch, page),
                Err(e) => {
                    let mut batch = batch;
                    batch.is_drained = batch.is_drained.and(Err(e));
                    batch.logical_rows.clear();
                    return batch;
                }
            }
        };
        let selected = self.select_batch(&mut child, page.as_ref());
        self.typed.hold_rows(self.scan_pages.holds_rows());
        self.direct.put(page);
        if let Err(e) = selected {
            child.is_drained = child.is_drained.and(Err(e));
            child.logical_rows.clear();
        } else {
            child.warnings.merge(&mut self.context.warnings);
        }
        child
    }
    fn collect_exec_stats(&mut self, dest: &mut ExecuteStats) {
        self.src.collect_exec_stats(dest)
    }
    fn collect_storage_stats(&mut self, dest: &mut Self::StorageStats) {
        self.src.collect_storage_stats(dest)
    }
    fn peek_scanned_rows_sum(&self) -> usize {
        self.src.peek_scanned_rows_sum()
    }
    fn peek_scanned_bytes_sum(&self) -> usize {
        self.src.peek_scanned_bytes_sum()
    }
    fn take_scanned_range(&mut self) -> IntervalRange {
        self.src.take_scanned_range()
    }
    fn can_be_cached(&self) -> bool {
        self.src.can_be_cached()
    }
}

#[cfg(test)]
mod tests;
