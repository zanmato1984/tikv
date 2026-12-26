// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The executor of a fragment without a breaker: each scan page gives the
//! host one batch.
use super::*;
use crate::{tiforth_grouped::append, tiforth_projection::output_columns, tiforth_run::failure};

pub(crate) struct Stream<Src> {
    #[cfg(any(test, feature = "testexport"))]
    boundary: crate::runner::routes::boundary::Boundary,
    src: Src,
    fields: Arc<[FieldType]>,
    /// What a Projection's pages are declared to hold. Without one the host
    /// gets rows of the scan page.
    declared: Option<SchemaRef>,
    /// The slots of the scan page it gets, if not all of them in order.
    aliases: Option<Vec<usize>>,
    direct: DirectColumns,
    memory: HostMemory,
    fragment: Fragment,
    stages: Stages,
    root: bool,
    arrow: Option<ArrowOutput>,
}

/// What the host gets of one scan page.
#[derive(Default)]
struct Delivered {
    rows: Vec<usize>,
    /// The columns of a Projection, for a native parent.
    columns: Option<LazyBatchColumnVec>,
}

impl<Src: BatchExecutor> Stream<Src> {
    pub(super) fn new(
        src: Src,
        compiled: Compiled,
        fields: Arc<[FieldType]>,
        declared: Option<SchemaRef>,
        aliases: Option<Vec<usize>>,
        direct: DirectColumns,
        _routes: &Routes,
    ) -> Self {
        Self {
            #[cfg(any(test, feature = "testexport"))]
            boundary: _routes.boundary(compiled.root),
            src,
            fields,
            aliases: aliases.filter(|_| declared.is_none()),
            declared,
            direct,
            memory: compiled.memory,
            fragment: Fragment::new(compiled.suffix, compiled.tasks),
            stages: compiled.stages,
            root: false,
            arrow: None,
        }
    }

    fn emit(&mut self, batch: Batch, output: &mut Delivered) -> Result<()> {
        let rows = &mut output.rows;
        let Some(declared) = &self.declared else {
            let source = self.stages.shared.source();
            source.check_receipt(batch.rows(), self.aliases.as_deref())?;
            rows.extend(source.positions(batch.rows()));
            return Ok(());
        };
        let page = batch.page().whole().map_err(diagnostic)?;
        let delivered = (0..batch.len()).map(|at| index(batch.rows(), at));
        tiforth_types::check_declared_at(declared, page, delivered)
            .map_err(|e| diagnostic(format!("{e:?}")))?;
        rows.extend(rows.len()..rows.len() + batch.len());
        if let Some(arrow) = &mut self.arrow {
            return arrow.push_selected(batch);
        }
        #[cfg(any(test, feature = "testexport"))]
        let _export = self.boundary.export(1);
        // Only a native consumer needs a dense TiKV column here.
        let page =
            tiforth_operator::batch_rows::materialize(&batch, &self.memory).map_err(diagnostic)?;
        let mut part = output_columns(&page, &self.fields)?;
        match &mut output.columns {
            None => output.columns = Some(part),
            Some(columns) => append(columns, &mut part),
        }
        Ok(())
    }

    /// Run the pipes over the scan page; `last` ends the scan. Returns the
    /// SQL error that follows the rows of `output`. Any other error replaces
    /// them.
    fn feed(&mut self, last: bool, output: &mut Delivered) -> Result<Option<Error>> {
        loop {
            let (part, more) = self.stages.next_part()?;
            let end = last && !more;
            let delivery = self.fragment.feed(part, end);
            let condition = self.stages.shared.take_condition();
            if let Some(error) = self.stages.shared.take_failure() {
                return Err(error);
            }
            for page in delivery.pages {
                self.emit(page, output)?;
            }
            if let Some(error) = condition.or_else(|| delivery.error.map(failure)) {
                return Ok(Some(error));
            }
            if self.stages.satisfied() {
                if !end {
                    let rest = self.fragment.feed(None, true);
                    if let Some(error) = rest.error {
                        return Err(failure(error));
                    }
                    if !rest.pages.is_empty() {
                        return Err(diagnostic("unexpected output after satisfied LIMIT"));
                    }
                }
                return Ok(None);
            }
            if !more {
                return Ok(None);
            }
        }
    }

    /// The source's physical batch is the unit of paging and statistics,
    /// including when the scan had to divide a variable-width column.
    fn run(&mut self, child: &mut BatchExecuteResult) -> Result<()> {
        // A LIMIT above a non-scan must pull its child even at zero.
        // It then drops the child's failure with its entire row set
        // (limit_executor.rs, next_batch, ordinary LIMIT branch).
        let discard = self.stages.satisfied();
        let last = !matches!(child.is_drained, Ok(BatchExecIsDrain::Remain));
        let direct = self.direct.take(child.physical_columns.rows_len())?;
        if self.declared.is_some() && self.root {
            self.arrow = Some(ArrowOutput::new(WriteBack::Projection));
        }
        self.stages.place(
            child,
            direct,
            #[cfg(any(test, feature = "testexport"))]
            &self.boundary,
        )?;
        let mut output = Delivered::default();
        let mut result = self.feed(last, &mut output);
        if self.root && self.declared.is_none() && matches!(result, Ok(None)) {
            let completed = self.stages.shared.source().complete(&output.rows);
            result = completed.map(|()| None);
        }
        let (columns, mut direct) = self.stages.release();
        if self.declared.is_none() {
            child.physical_columns = columns;
        }
        #[cfg(feature = "testexport")]
        self.observe(&result, child.is_drained.is_err(), last);
        let failed = match result {
            Err(_) | Ok(Some(_)) if discard => {
                child.is_drained = Ok(BatchExecIsDrain::Drain);
                self.arrow = None;
                return Ok(());
            }
            result => result?,
        };
        if let Some(error) = failed {
            child.is_drained = Err(error);
        } else if self.stages.satisfied() {
            // A native child can return an error after this valid
            // prefix. Satisfying LIMIT makes that error unreachable.
            child.is_drained = Ok(BatchExecIsDrain::Drain);
        }
        if let Some(offsets) = &self.aliases {
            if let Some(page) = direct.as_mut() {
                page.aliases(offsets);
            }
            if !self.root && child.physical_columns.columns_len() > 0 {
                let source = &mut child.physical_columns;
                let columns = offsets
                    .iter()
                    .map(|&slot| {
                        std::mem::replace(&mut source[slot], LazyBatchColumn::raw_with_capacity(0))
                    })
                    .collect();
                child.physical_columns =
                    LazyBatchColumnVec::with_columns_and_extra_common_handle_keys(
                        columns,
                        source.take_extra_common_handle_keys(),
                    );
            }
        }
        let mut rows = output.rows;
        if self.declared.is_some() {
            child.physical_columns = output.columns.unwrap_or_else(LazyBatchColumnVec::empty);
        } else if !self.root {
            self.direct.put(direct);
        } else if let Some(page) = direct {
            self.arrow = Some(page.output(&rows)?);
            child.physical_columns = LazyBatchColumnVec::empty();
            rows = (0..rows.len()).collect();
        }
        child.logical_rows = rows;
        Ok(())
    }

    /// Every stage of the fragment ends together, as a native executor that
    /// returns its last batch. An error is no such end: the child's, which
    /// ends the input too, the scan's, the pipes' or that of a NOT NULL
    /// receipt.
    #[cfg(feature = "testexport")]
    fn observe(&self, result: &Result<Option<Error>>, child_failed: bool, last: bool) {
        let ended = last || self.stages.satisfied();
        for (_, watch) in self.stages.watches() {
            let mut trace = watch.lock().unwrap();
            // The child below the fragment (the scan) returned the
            // error, so no stage's own work did.
            if child_failed {
                trace.failure.get_or_insert("input");
            }
            trace.finishes += usize::from(ended && !child_failed && matches!(result, Ok(None)));
        }
    }
}

#[async_trait]
impl<Src: BatchExecutor> BatchExecutor for Stream<Src> {
    type StorageStats = Src::StorageStats;

    fn schema(&self) -> &[FieldType] {
        &self.fields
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
        self.arrow = None;
        self.stages.begin();
        let mut result = match self.stages.demand(scan_rows) {
            None => BatchExecuteResult {
                physical_columns: LazyBatchColumnVec::empty(),
                logical_rows: Vec::new(),
                warnings: EvalWarnings::default(),
                is_drained: Ok(BatchExecIsDrain::Drain),
            },
            Some(demand) => {
                #[cfg(feature = "testexport")]
                for (_, watch) in self.stages.watches() {
                    watch.lock().unwrap().child_demands.push(demand);
                }
                let mut child = self.src.next_batch(demand).await;
                if let Err(error) = self.run(&mut child) {
                    child.is_drained = child.is_drained.and(Err(error));
                    child.logical_rows.clear();
                    self.arrow = None;
                }
                child
            }
        };
        self.stages
            .finish(0, &mut result.warnings, &mut result.is_drained);
        if result.is_drained.is_err() && self.root {
            // The external coprocessor response drops failed request data.
            // A native parent, in contrast, receives the rows and failure.
            self.arrow = None;
            result.logical_rows.clear();
        }
        result
    }

    fn collect_exec_stats(&mut self, dest: &mut ExecuteStats) {
        self.stages.collect(dest);
        self.src.collect_exec_stats(dest);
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

    fn route_arrow_output(&mut self) -> bool {
        self.root = self.declared.is_some() || self.direct.route_root();
        self.root
    }

    fn take_arrow_output(&mut self) -> Option<ArrowOutput> {
        #[cfg(any(test, feature = "testexport"))]
        if let Some(output) = &mut self.arrow {
            output.boundary = self.boundary.clone();
        }
        self.arrow.take()
    }
}
