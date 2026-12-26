// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The DAG nodes of a fragment, as the executor that runs it reports them.
use tikv_util::time::Instant;

use super::*;

/// One DAG executor of the fragment.
pub(super) struct Node {
    pub(super) tp: ExecType,
    pub(super) summary: ExecSummaryCollectorEnabled,
    /// The stage whose rows are those it returns.
    pub(super) stage: usize,
    /// The breakers below it.
    pub(super) depth: usize,
    pub(super) breaker: bool,
    #[cfg(feature = "testexport")]
    pub(super) observer: Option<Observer>,
}

impl Node {
    pub(super) fn slot(&self) -> usize {
        self.summary.get_output_index()
    }

    #[cfg(feature = "testexport")]
    pub(super) fn name(&self) -> &'static str {
        match self.tp {
            ExecType::TypeSelection => "selection",
            ExecType::TypeProjection => "projection",
            _ => "limit",
        }
    }
}

/// The stages around the first breaker.
#[derive(Clone, Copy, Default)]
pub(super) struct Head {
    /// Its input: the last stage that reads the scan page.
    pub(super) fed: usize,
    /// Its result.
    pub(super) emitted: usize,
}

pub(crate) struct Stages {
    pub(super) shared: Arc<Shared>,
    nodes: Vec<Node>,
    limits: Vec<(usize, Arc<Limit>)>,
    scan_limit: Option<Arc<Limit>>,
    depth: usize,
    empty: bool,
    /// The breaker whose rows the executor hands to the host itself.
    uncounted: Option<usize>,
    head: Head,
    /// When this `next_batch` began, and when it took a scan page.
    started: Option<Instant>,
    placed: Option<Instant>,
    /// The pipes can still read the scan page.
    in_flight: bool,
}

impl Stages {
    pub(super) fn new(
        shared: Arc<Shared>,
        nodes: Vec<Node>,
        limits: Vec<(usize, Arc<Limit>)>,
        scan_limit: Option<Arc<Limit>>,
        depth: usize,
        empty: bool,
        uncounted: Option<usize>,
        head: Head,
    ) -> Self {
        Self {
            shared,
            nodes,
            limits,
            scan_limit,
            depth,
            empty,
            uncounted,
            head,
            started: None,
            placed: None,
            in_flight: false,
        }
    }

    /// The nodes below a breaker return a batch for each scan page, the
    /// others one for each `next_batch`.
    fn per_page(depth: usize, node: &Node) -> bool {
        depth > 0 && node.depth == 0 && !node.breaker
    }

    /// A `next_batch` of the last node begins.
    pub(crate) fn begin(&mut self) {
        for node in &mut self.nodes {
            if !Self::per_page(self.depth, node) {
                self.started = Some(node.summary.on_start_iterate());
            }
        }
    }

    /// How many rows to ask the scan for, or `None` once a LIMIT right above
    /// it has them all.
    pub(crate) fn demand(&self, rows: usize) -> Option<usize> {
        let Some(limit) = &self.scan_limit else {
            return Some(rows);
        };
        let demand = limit.remaining_input().min(rows as u64) as usize;
        (demand > 0).then_some(demand)
    }

    /// Take over the scan page of `child`. [`Self::next_part`] hands it to
    /// the pipes.
    pub(crate) fn place(
        &mut self,
        child: &mut BatchExecuteResult,
        direct: Option<DirectPage>,
        #[cfg(any(test, feature = "testexport"))]
        boundary: &crate::runner::routes::boundary::Boundary,
    ) -> Result<()> {
        for node in &mut self.nodes {
            if Self::per_page(self.depth, node) {
                self.placed = Some(node.summary.on_start_iterate());
            }
        }
        #[cfg(feature = "testexport")]
        for (_, watch) in self.watches().filter(|(node, _)| node.depth == 0) {
            watch.lock().unwrap().source_terminal =
                !matches!(child.is_drained, Ok(BatchExecIsDrain::Remain));
        }
        self.in_flight = true;
        self.shared.set_rows(0, child.logical_rows.len());
        self.shared.source().place(
            child,
            direct,
            #[cfg(any(test, feature = "testexport"))]
            boundary,
        )
    }

    /// See [`Source::next_part`].
    pub(crate) fn next_part(&self) -> Result<(Option<Batch>, bool)> {
        self.shared.source().next_part()
    }

    /// End the scan page: its native columns and those the scan staged.
    pub(super) fn release(&mut self) -> (LazyBatchColumnVec, Option<DirectPage>) {
        self.in_flight = false;
        self.shared.source().release()
    }

    /// The pipes are done with the scan page. Returns the rows of it that
    /// reached the first breaker.
    pub(crate) fn finish_page(&mut self, warnings: &mut EvalWarnings) -> Result<usize> {
        let error = self.shared.settle(warnings);
        self.release();
        if let Some(start) = self.placed.take() {
            for node in &mut self.nodes {
                if Self::per_page(self.depth, node) {
                    let rows = self.shared.rows(node.stage);
                    node.summary.on_finish_iterate(start, rows);
                }
            }
        }
        error.map_or_else(|| Ok(self.shared.rows(self.head.fed)), Err)
    }

    /// The `next_batch` returns `rows` rows with `status`. What a node behind
    /// a breaker reports or fails with is the fragment's.
    pub(crate) fn finish(
        &mut self,
        rows: usize,
        warnings: &mut EvalWarnings,
        status: &mut Result<BatchExecIsDrain>,
    ) -> usize {
        if self.in_flight {
            if let Err(error) = self.finish_page(warnings) {
                *status = Err(error);
            }
        }
        if let Some(error) = self.shared.settle(warnings) {
            *status = Err(error);
        } else if self.satisfied() && status.is_ok() {
            *status = Ok(BatchExecIsDrain::Drain);
        }
        let rows = if status.is_err() { 0 } else { rows };
        self.finish_batch(rows);
        #[cfg(feature = "testexport")]
        for (node, watch) in self.watches().filter(|(node, _)| node.depth > 0) {
            // A node that is not the last to stop returned its last batch
            // when its LIMIT was satisfied.
            let done = if node.depth == self.depth {
                matches!(status, Ok(BatchExecIsDrain::Drain))
            } else {
                self.satisfied_at(node.depth)
            };
            watch.lock().unwrap().finishes += usize::from(done && !node.breaker);
        }
        rows
    }

    /// Count the batch that `next_batch` returns to the host with `rows`
    /// rows.
    fn finish_batch(&mut self, rows: usize) {
        if let Some(stage) = self.uncounted {
            self.shared.set_rows(stage, rows);
        }
        if let Some(start) = self.started.take() {
            for node in &mut self.nodes {
                if !Self::per_page(self.depth, node) {
                    let rows = self.shared.rows(node.stage);
                    node.summary.on_finish_iterate(start, rows);
                }
            }
        }
        self.shared.reset_rows();
    }

    fn satisfied_at(&self, depth: usize) -> bool {
        self.limits
            .iter()
            .any(|(at, limit)| *at == depth && limit.remaining_input() == 0)
    }

    /// The nodes above the last breaker return no more rows.
    pub(crate) fn satisfied(&self) -> bool {
        self.satisfied_at(self.depth)
    }

    /// The first breaker needs no more input.
    pub(crate) fn fed(&self) -> bool {
        self.satisfied_at(0)
    }

    /// A LIMIT behind the first breaker is satisfied: a breaker can hold rows
    /// that nothing asked for.
    pub(crate) fn stopped_early(&self) -> bool {
        self.limits
            .iter()
            .any(|(depth, limit)| *depth > 0 && limit.remaining_input() == 0)
    }

    /// Nothing can come out of the fragment: do not read the scan.
    pub(crate) fn empty(&self) -> bool {
        self.empty || self.satisfied()
    }

    /// The rows the first breaker handed to the pipes behind it in this
    /// `next_batch`, unless the host takes them as they are.
    pub(crate) fn emitted(&self) -> Option<usize> {
        (self.uncounted != Some(self.head.emitted)).then(|| self.shared.rows(self.head.emitted))
    }

    pub(crate) fn collect(&mut self, dest: &mut ExecuteStats) {
        for node in &mut self.nodes {
            node.summary.collect(&mut dest.summary_per_executor);
        }
    }

    /// The trace of the first breaker.
    #[cfg(feature = "testexport")]
    pub(crate) fn breaker(&self) -> Option<&Observer> {
        let node = self.nodes.iter().find(|node| node.breaker)?;
        node.observer.as_ref()
    }

    #[cfg(feature = "testexport")]
    pub(super) fn watches(&self) -> impl Iterator<Item = (&Node, &Observer)> {
        self.nodes
            .iter()
            .filter_map(|node| Some((node, node.observer.as_ref()?)))
    }
}
