// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The scan page a fragment reads, and what the stages of the fragment share
//! with the executor that runs them.
//!
//! The pipes carry only which rows of the page are left. A stage asks for the
//! columns it is the first to use, so a column is converted once, for the
//! rows the earlier stages kept.
use std::ops::Range;

use arrow_schema::SchemaRef;
use tiforth_memory::HostVec;
use tiforth_operator::{
    batch_rows::take_rows,
    row_program::{ColumnRead, RowHost},
};
use tiforth_types::ErrorCode;

use super::*;
use crate::tiforth_projection::resolved::Conditions;

/// Positions of selected rows in a scan page.
const ROWS: SiteId = SiteId::host(0x4b04);

/// Row `at` of the traversal `rows`.
pub(super) fn index(rows: &RecordBatchRows, at: usize) -> usize {
    match rows {
        RecordBatchRows::All => at,
        RecordBatchRows::Slice { offset, .. } => offset + at,
        RecordBatchRows::Gather(ids) => ids.value(at) as usize,
    }
}

/// A batch of a native operator can visit its physical rows in any order,
/// and more than once. Read each row once, in physical order, and keep the
/// traversal apart.
fn native_rows(logical: Vec<usize>, memory: &HostMemory) -> Result<(Vec<usize>, RecordBatchRows)> {
    if logical.windows(2).all(|pair| pair[0] < pair[1]) {
        return Ok((logical, RecordBatchRows::All));
    }
    let mut physical = logical.clone();
    physical.sort_unstable();
    physical.dedup();
    let mut positions = ScalarLayout::<u32>::try_new(logical.len(), 0)
        .and_then(|layout| layout.try_allocate(memory, ROWS))
        .map_err(diagnostic)?;
    for (visit, position) in logical.iter().zip(positions.as_mut_slice()) {
        let index = physical
            .binary_search(visit)
            .expect("member of reference set");
        *position = u32::try_from(index).map_err(diagnostic)?;
    }
    let indices = arrow_array::UInt32Array::new(positions.freeze(), None);
    Ok((physical, RecordBatchRows::Gather(indices)))
}

/// The scan page in flight.
pub(crate) struct Source {
    reader: SourceColumns,
    /// The scan slot and the Arrow field of each column the stages read.
    slots: Vec<usize>,
    fields: SchemaRef,
    memory: HostMemory,
    /// The pipes get pages without columns.
    empty: SchemaRef,

    /// The physical rows of the page the fragment reads, ascending.
    physical: Vec<usize>,
    /// The order the child visits them in.
    visits: RecordBatchRows,
    columns: LazyBatchColumnVec,
    direct: Option<DirectPage>,
    /// What the pipes work on: all of `physical`, unless the scan divided the
    /// page at Arrow's i32 offsets.
    part: Range<usize>,
    /// The columns converted for this part.
    ready: Vec<Option<ArrayRef>>,
    /// The host's own error, which a pipe cannot carry.
    failure: Option<Error>,
    #[cfg(any(test, feature = "testexport"))]
    input_page: Option<crate::runner::routes::boundary::InputPage>,
}

impl Source {
    pub(super) fn new(
        reader: SourceColumns,
        slots: Vec<usize>,
        fields: SchemaRef,
        memory: HostMemory,
    ) -> Self {
        Self {
            reader,
            ready: vec![None; slots.len()],
            slots,
            fields,
            memory,
            empty: Arc::new(Schema::empty()),
            physical: Vec::new(),
            visits: RecordBatchRows::All,
            columns: LazyBatchColumnVec::empty(),
            direct: None,
            part: 0..0,
            failure: None,
            #[cfg(any(test, feature = "testexport"))]
            input_page: None,
        }
    }

    /// Take over the page of `child`; [`Self::next_part`] hands it out.
    pub(crate) fn place(
        &mut self,
        child: &mut BatchExecuteResult,
        direct: Option<DirectPage>,
        #[cfg(any(test, feature = "testexport"))]
        boundary: &crate::runner::routes::boundary::Boundary,
    ) -> Result<()> {
        #[cfg(any(test, feature = "testexport"))]
        {
            self.input_page = Some(boundary.input());
        }
        let logical = std::mem::take(&mut child.logical_rows);
        (self.physical, self.visits) = native_rows(logical, &self.memory)?;
        self.columns = std::mem::replace(&mut child.physical_columns, LazyBatchColumnVec::empty());
        self.direct = direct;
        self.part = 0..0;
        if self.divided().is_some() && !matches!(self.visits, RecordBatchRows::All) {
            return Err(diagnostic("a divided scan page is not in scan order"));
        }
        Ok(())
    }

    fn divided(&self) -> Option<&DirectPage> {
        self.direct.as_ref().filter(|page| page.split())
    }

    /// The rows the pipes work on next, as a page without columns, and
    /// whether more of the scan page follows. The columns of the rows before
    /// are dropped.
    pub(crate) fn next_part(&mut self) -> Result<(Option<Batch>, bool)> {
        self.ready.fill(None);
        let start = self.part.end;
        let len = self.physical.len();
        if start == len {
            return Ok((None, false));
        }
        let end = self.divided().map_or(len, |page| {
            let end = page.part_end(self.physical[start]);
            self.physical.partition_point(|&row| row < end)
        });
        self.part = start..end;
        let options = RecordBatchOptions::new().with_row_count(Some(end - start));
        let page = RecordBatch::try_new_with_options(self.empty.clone(), Vec::new(), &options)
            .map_err(diagnostic)?;
        let visits = std::mem::take(&mut self.visits);
        let batch = Batch::new(Arc::new(page), visits).map_err(|e| diagnostic(format!("{e:?}")))?;
        Ok((Some(batch), end < len))
    }

    /// Append `columns` of the part to `into`: the selected `rows` alone, or
    /// a value for every row, of which only the selected ones mean anything.
    fn read(
        &mut self,
        rows: &RecordBatchRows,
        columns: Range<usize>,
        selected_only: bool,
        into: &mut Vec<ArrayRef>,
    ) -> Result<()> {
        let Self {
            reader,
            slots,
            fields,
            memory,
            physical,
            columns: native,
            direct,
            part,
            ready,
            #[cfg(any(test, feature = "testexport"))]
            input_page,
            ..
        } = self;
        let all = matches!(rows, RecordBatchRows::All);
        let part = &physical[part.clone()];
        let len = rows.len(part.len());
        let mut gathered = HostVec::new(memory.clone(), ROWS, 0);
        let active: &[usize] = if columns.clone().all(|column| ready[column].is_some()) {
            &[]
        } else if let RecordBatchRows::Gather(_) = rows {
            gathered.try_reserve(len).map_err(diagnostic)?;
            for at in 0..len {
                gathered
                    .try_push(part[index(rows, at)])
                    .map_err(diagnostic)?;
            }
            &gathered
        } else if len == 0 {
            &[]
        } else {
            &part[index(rows, 0)..][..len]
        };
        for column in columns {
            if let Some(array) = &ready[column] {
                into.push(if selected_only {
                    take_rows(array, rows, memory).map_err(diagnostic)?
                } else {
                    array.clone()
                });
                continue;
            }
            let slot = slots[column];
            #[cfg(any(test, feature = "testexport"))]
            let _interval = input_page
                .as_mut()
                .and_then(|page| page.interval(!active.is_empty()));
            if selected_only && !all {
                let field = fields.field(column);
                if let Some(array) = reader.select(slot, field, active, direct.as_mut())? {
                    into.push(array);
                    continue;
                }
            }
            reader.activate(slot, active, direct.as_mut())?;
            let page = direct.as_ref();
            let mut native = &mut native[slot];
            let mut copy;
            if !page.is_some_and(|page| page.has(slot)) {
                // Decoding a native column gives up the rows it leaves out.
                // On a divided page the parts that follow still read theirs.
                if native.is_raw() && page.is_some_and(DirectPage::split) {
                    copy = native.clone();
                    native = &mut copy;
                }
                if !(all || selected_only) {
                    reader.decode(slot, native, active)?;
                }
            }
            let array = reader.array(
                slot,
                fields.field(column),
                native,
                if selected_only { active } else { part },
                memory,
                page,
            )?;
            if all || !selected_only {
                ready[column] = Some(array.clone());
            }
            into.push(array);
        }
        Ok(())
    }

    /// The physical rows `rows` of the current part.
    pub(super) fn positions<'a>(
        &'a self,
        rows: &'a RecordBatchRows,
    ) -> impl ExactSizeIterator<Item = usize> + 'a {
        let part = &self.physical[self.part.clone()];
        (0..rows.len(part.len())).map(move |at| part[index(rows, at)])
    }

    /// The host receives `rows` of the current part as the scan returned
    /// them, without the slots `delivered` leaves out. A stored NULL under a
    /// NOT NULL declaration is an error here and nowhere earlier
    /// (requirements.md, "Declared NOT NULL at the host-receipt boundary").
    pub(super) fn check_receipt(
        &self,
        rows: &RecordBatchRows,
        delivered: Option<&[usize]>,
    ) -> Result<()> {
        for ((array, field), slot) in self.ready.iter().zip(self.fields.fields()).zip(&self.slots) {
            let Some(array) = array else { continue };
            if field.is_nullable()
                || array.null_count() == 0
                || delivered.is_some_and(|delivered| !delivered.contains(slot))
            {
                continue;
            }
            let mut positions = (0..rows.len(array.len())).map(|at| index(rows, at));
            if positions.any(|row| array.is_null(row)) {
                return Err(diagnostic(format!("{:?}", ErrorCode::NullabilityViolation)));
            }
        }
        Ok(())
    }

    /// Decode what no stage read of the physical `rows` the host receives: a
    /// LIMIT with ties lets a page pass without its keys.
    pub(super) fn complete(&mut self, rows: &[usize]) -> Result<()> {
        for &slot in &self.slots {
            self.reader.activate(slot, rows, self.direct.as_mut())?;
        }
        Ok(())
    }

    /// End the page: its native columns and the columns the scan staged.
    pub(super) fn release(&mut self) -> (LazyBatchColumnVec, Option<DirectPage>) {
        self.ready.fill(None);
        self.physical.clear();
        self.part = 0..0;
        #[cfg(any(test, feature = "testexport"))]
        {
            self.input_page = None;
        }
        let columns = std::mem::replace(&mut self.columns, LazyBatchColumnVec::empty());
        (columns, self.direct.take())
    }
}

/// Work the coprocessor charges a request for, per row that reaches a stage.
#[derive(Clone, Copy)]
pub(crate) struct Charge {
    pub(crate) name: ExecutorName,
    pub(crate) per_row: u64,
    /// Once the stage is done, not before it: a row that fails in it costs
    /// nothing.
    pub(crate) after: bool,
}

/// What the pipes of a fragment share with the executor that runs them.
///
/// The rows are counted by stage. Stage 0 is the scan page. Each condition,
/// Projection, LIMIT and breaker hands its rows on as the stage it was given
/// when it was bound, and so does each part of a breaker's input.
pub(crate) struct Shared {
    source: Mutex<Source>,
    conditions: Mutex<Conditions>,
    /// The rows each stage handed on in this `next_batch`.
    rows: Box<[AtomicUsize]>,
    charges: Box<[Option<Charge>]>,
    #[cfg(feature = "testexport")]
    pub(super) watch: super::watch::Watch,
}

impl Shared {
    pub(super) fn new(
        source: Source,
        conditions: Conditions,
        charges: Vec<Option<Charge>>,
        #[cfg(feature = "testexport")] watch: super::watch::Watch,
    ) -> Self {
        Self {
            source: Mutex::new(source),
            conditions: Mutex::new(conditions),
            rows: charges.iter().map(|_| AtomicUsize::new(0)).collect(),
            charges: charges.into(),
            #[cfg(feature = "testexport")]
            watch,
        }
    }

    pub(crate) fn source(&self) -> std::sync::MutexGuard<'_, Source> {
        self.source.lock().unwrap()
    }

    pub(super) fn conditions(&self) -> &Mutex<Conditions> {
        &self.conditions
    }

    /// `rows` rows reach `stage`.
    pub(super) fn enter(&self, stage: usize, rows: usize) {
        #[cfg(feature = "testexport")]
        self.watch.enter(stage, rows);
        self.charge(stage, rows, false);
    }

    /// `stage` hands on `rows` rows.
    pub(super) fn leave(&self, stage: usize, rows: usize) {
        self.charge(stage, rows, true);
        self.rows[stage].fetch_add(rows, Ordering::Relaxed);
        #[cfg(feature = "testexport")]
        self.watch.leave(stage, rows);
    }

    fn charge(&self, stage: usize, rows: usize, after: bool) {
        if let Some(charge) = self.charges[stage].filter(|charge| charge.after == after) {
            record_executor_work(charge.name, charge.per_row.saturating_mul(rows as u64));
        }
    }

    /// The rows `stage` handed on in this `next_batch`.
    pub(crate) fn rows(&self, stage: usize) -> usize {
        self.rows[stage].load(Ordering::Relaxed)
    }

    /// Count `rows` for a stage that is no pipe's.
    pub(super) fn set_rows(&self, stage: usize, rows: usize) {
        self.rows[stage].store(rows, Ordering::Relaxed);
    }

    pub(super) fn reset_rows(&self) {
        for rows in &self.rows {
            rows.store(0, Ordering::Relaxed);
        }
    }

    /// Append `columns` of the scan page to `into`; see [`Source::read`]. The
    /// executor replaces the error by the host's own.
    pub(super) fn read(
        &self,
        batch: &Batch,
        columns: Range<usize>,
        selected_only: bool,
        into: &mut Vec<ArrayRef>,
    ) -> std::result::Result<(), ArrowError> {
        let mut source = self.source();
        source
            .read(batch.rows(), columns, selected_only, into)
            .map_err(|error| {
                source.failure = Some(error);
                invalid("failed to import source column")
            })
    }

    /// Move the warnings reported so far to `warnings`: those of reading the
    /// scan page come first.
    pub(super) fn take_warnings(&self, warnings: &mut EvalWarnings) {
        self.source().reader.take_warnings(warnings);
        self.conditions.lock().unwrap().take_warnings(warnings);
    }

    /// The error of reading the scan page, which a pipe cannot carry.
    pub(super) fn take_failure(&self) -> Option<Error> {
        self.source().failure.take()
    }

    /// The SQL error behind the one a pipe returned.
    pub(super) fn take_condition(&self) -> Option<Error> {
        self.conditions.lock().unwrap().take_error()
    }

    /// Like [`Self::take_warnings`], and take the error that ended the
    /// fragment, if it was the host's own or an SQL error.
    pub(super) fn settle(&self, warnings: &mut EvalWarnings) -> Option<Error> {
        self.take_warnings(warnings);
        let condition = self.take_condition();
        self.take_failure().or(condition)
    }
}

/// The host of one program, whose stages are `first` and those after it.
pub(super) struct Host {
    pub(super) shared: Arc<Shared>,
    pub(super) first: usize,
}

impl RowHost for Host {
    fn read(&self, read: ColumnRead<'_>) -> std::result::Result<(), ArrowError> {
        let ColumnRead {
            batch,
            columns,
            selected_only,
            into,
        } = read;
        #[cfg(feature = "testexport")]
        let (before, fields) = (
            into.len(),
            self.shared.source().fields.fields()[columns.clone()].to_vec(),
        );
        self.shared.read(batch, columns, selected_only, into)?;
        #[cfg(feature = "testexport")]
        self.shared.watch.read(batch, &fields, &into[before..]);
        Ok(())
    }

    fn before(&self, stage: usize, rows: usize) {
        self.shared.enter(self.first + stage, rows);
    }

    fn after(&self, stage: usize, rows: usize) {
        self.shared.leave(self.first + stage, rows);
    }

    #[cfg(feature = "testexport")]
    fn raises(&self, stage: usize) {
        self.shared.watch.run(self.first + stage);
    }
}
