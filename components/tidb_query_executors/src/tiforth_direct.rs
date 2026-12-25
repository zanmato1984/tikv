// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Scan columns a TiForth chain reads as Arrow.
//!
//! When every executor that reads a column of a TableScan or IndexScan is a
//! TiForth stage, no native code reads that column. The stages of such a
//! chain are TiForth Selections, then a TiForth Projection, grouped COUNT,
//! HashAgg or TopN that replaces their columns; or the Selections reach the
//! DAG root, where the response encoder reads the page (`tiforth_wire`).
//! The scan then decodes each column the stages read into the Arrow layout
//! they bind (`tiforth_scan`), and keeps an empty native entry. A column the
//! encoder outputs but no Selection reads is staged, not decoded: the
//! encoder copies its stored cells as native copies a raw column.
//!
//! One page is in flight at a time. The scan publishes the page's columns
//! when its `next_batch` returns; each TiForth stage takes them right after
//! its child returns, and a Selection puts them back for its parent.
use std::sync::{Arc, Mutex, OnceLock};

use arrow_array::{Array, ArrayRef, BinaryArray, RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, Field, FieldRef, Schema};
use smallvec::SmallVec;
use tidb_query_common::Result;
use tiforth_memory::HostMemory;
use tiforth_types::IntegerStorage;

#[cfg(any(test, feature = "testexport"))]
use crate::runner::RouteCapture;
use crate::{
    tiforth_scan::{ScanSink, ScanTarget, Staged},
    tiforth_wire::{ArrowOutput, ArrowPage, StoredCells, WriteBack},
};

/// What the chain claims, by scan slot, bound once before the first page.
pub(crate) struct Claims {
    pub(crate) targets: Vec<Option<ScanTarget>>,
    /// The chain of Selections ends at the DAG root: the root hands the
    /// page to the response encoder.
    pub(crate) root: bool,
}

#[derive(Default)]
struct Shared {
    claims: OnceLock<Arc<Claims>>,
    /// The claims of a chain of Selections that reaches the DAG root. They
    /// take effect when the root accepts to hand its pages to the response
    /// encoder (`route_root`); a root that does not leaves every column
    /// native.
    root: Mutex<Option<Claims>>,
    page: Mutex<Option<DirectPage>>,
}

/// The handle shared by the scan's sink and the TiForth stages of one chain.
#[derive(Clone, Default)]
pub(crate) struct DirectColumns(Arc<Shared>);

impl DirectColumns {
    /// Claims scan columns. Called once, after the chain is built and before
    /// its first page; a chain that never calls it claims nothing.
    pub fn enable(&self, claims: Claims) {
        let _ = self.0.claims.set(Arc::new(claims));
    }

    /// The claims, when any slot is claimed.
    pub(crate) fn claims(&self) -> Option<&Arc<Claims>> {
        self.0
            .claims
            .get()
            .filter(|claims| claims.targets.iter().any(Option::is_some))
    }

    pub fn is_enabled(&self) -> bool {
        self.claims().is_some()
    }

    /// Whether the root of this chain hands the scan's page to the response
    /// encoder.
    pub fn at_root(&self) -> bool {
        self.claims().is_some_and(|claims| claims.root)
    }

    /// The root Selection of the chain hands the scan's pages to the
    /// response encoder: claim the columns the chain and the encoder read.
    /// Returns whether it does.
    pub fn route_root(&self) -> bool {
        if let Some(claims) = self.0.root.lock().unwrap().take() {
            self.enable(claims);
        }
        self.at_root()
    }

    /// The sink the scan stages into, metering at `memory`; the conversion
    /// of each page is recorded at `capture`.
    pub fn sink(
        &self,
        memory: HostMemory,
        #[cfg(any(test, feature = "testexport"))] capture: Option<RouteCapture>,
    ) -> ScanSink {
        ScanSink::new(
            self.clone(),
            memory,
            #[cfg(any(test, feature = "testexport"))]
            capture,
        )
    }

    /// The scan publishes a page.
    pub(crate) fn publish(&self, page: DirectPage) {
        *self.0.page.lock().unwrap() = Some(page);
    }

    /// The columns of the page the child just returned with `rows` physical
    /// rows, or `None` when nothing is claimed.
    pub fn take(&self, rows: usize) -> Result<Option<DirectPage>> {
        let page = self.0.page.lock().unwrap().take();
        match page {
            Some(page) if page.rows != rows => Err(other_err!(
                "TiForth scan input: page of {} rows for {} physical rows",
                page.rows,
                rows
            )),
            Some(page) => Ok(Some(page)),
            None if self.is_enabled() => {
                Err(other_err!("TiForth scan input: no page for a claimed scan"))
            }
            None => Ok(None),
        }
    }

    /// Hands the page on to the parent stage.
    pub fn put(&self, page: Option<DirectPage>) {
        *self.0.page.lock().unwrap() = page;
    }
}

/// One Arrow page of a scan page: rows `start..start + len`.
#[derive(Clone)]
pub(crate) struct Part {
    pub(crate) start: usize,
    pub(crate) len: usize,
    /// The decoded column of each claimed slot, by scan slot.
    pub(crate) columns: Vec<Option<ArrayRef>>,
}

/// The claimed columns of one scan page. A variable-width column whose
/// bytes can overflow Arrow's i32 offsets divides the page, for all of its
/// columns, into several Arrow pages (`parts`) over consecutive rows. The
/// scan divides it once, from the cells it staged.
pub(crate) struct DirectPage {
    pub(crate) demand: Option<crate::tiforth_scan::Demand>,
    rows: usize,
    /// The scan page's row of row 0 (a slice of the page).
    base: usize,
    parts: SmallVec<[Part; 1]>,
    /// The stored cells of each slot only the response encoder reads.
    stored: Arc<[Option<Arc<Staged>>]>,
    /// For a string column, each row's native datum flag.
    classes: Arc<[Option<Arc<[u8]>>]>,
    claims: Arc<Claims>,
}

impl DirectPage {
    pub(crate) fn new(
        rows: usize,
        parts: impl Into<SmallVec<[Part; 1]>>,
        stored: Arc<[Option<Arc<Staged>>]>,
        classes: Arc<[Option<Arc<[u8]>>]>,
        claims: Arc<Claims>,
    ) -> Self {
        Self {
            demand: None,
            rows,
            base: 0,
            parts: parts.into(),
            stored,
            classes,
            claims,
        }
    }

    pub(crate) fn aliases(&mut self, offsets: &[usize]) {
        for part in &mut self.parts {
            part.columns = offsets.iter().map(|&i| part.columns[i].take()).collect();
        }
        self.stored = offsets.iter().map(|&i| self.stored[i].clone()).collect();
        self.classes = offsets.iter().map(|&i| self.classes[i].clone()).collect();
        self.claims = Arc::new(Claims {
            root: self.claims.root,
            targets: offsets
                .iter()
                .map(|&i| self.claims.targets[i].clone())
                .collect(),
        });
        if let Some(demand) = &mut self.demand {
            demand.aliases(offsets);
        }
    }

    /// Decode the column of `slot` for the `active` rows, in each Arrow page
    /// that holds some of them and has not decoded it yet.
    pub(crate) fn activate(
        &mut self,
        slot: usize,
        active: &[usize],
        ctx: &mut tidb_query_datatype::expr::EvalContext,
    ) -> Result<()> {
        let Some(demand) = &mut self.demand else {
            return Ok(());
        };
        for part in &mut self.parts {
            let range = part.start..part.start + part.len;
            let mut rows = active.iter().copied().filter(|row| range.contains(row));
            let mut rows = rows.by_ref().peekable();
            if part.columns[slot].is_some() || rows.peek().is_none() {
                continue;
            }
            let Some(column) = demand.activate(slot, rows, (part.start, part.len), ctx)? else {
                return Ok(());
            };
            if let Some(classes) = column.classes {
                let decoded = &mut Arc::make_mut(&mut self.classes)[slot];
                *decoded = Some(match decoded.take() {
                    None => classes,
                    Some(before) => {
                        let (_, classes) = classes.split_at(part.start);
                        before.iter().chain(classes).copied().collect()
                    }
                });
            }
            for (start, array) in column.parts {
                debug_assert_eq!((part.start, part.len), (start, array.len()));
                part.columns[slot] = Some(array);
            }
        }
        Ok(())
    }

    /// The column of `slot` with `rows` alone, for a reader that takes no
    /// other row of it. Only a proper subset of one Arrow page, ascending, is
    /// decoded so. `None` otherwise, and for a column already decoded: the
    /// reader then uses [`Self::activate`] and [`Self::read`].
    pub(crate) fn select(
        &mut self,
        slot: usize,
        rows: &[usize],
        data_type: &DataType,
        ctx: &mut tidb_query_datatype::expr::EvalContext,
    ) -> Result<Option<ArrayRef>> {
        let (Some(&first), Some(&last)) = (rows.first(), rows.last()) else {
            return Ok(None);
        };
        let subset = self.part_of(first).is_some_and(|part| {
            last < part.start + part.len
                && rows.len() < part.len
                && matches!(part.columns.get(slot), Some(None))
        });
        if !subset || rows.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Ok(None);
        }
        match &mut self.demand {
            Some(demand) => demand.select(slot, rows, data_type, ctx),
            None => Ok(None),
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Whether `slot` is decoded for the rows activated: a reader takes it
    /// from this page.
    pub fn has(&self, slot: usize) -> bool {
        self.parts
            .iter()
            .any(|part| matches!(part.columns.get(slot), Some(Some(_))))
    }

    /// The decoded column of `slot`, when the page is one Arrow page.
    #[cfg(test)]
    pub fn column(&self, slot: usize) -> Option<&ArrayRef> {
        match self.parts.as_slice() {
            [part] => part.columns.get(slot)?.as_ref(),
            _ => None,
        }
    }

    pub(crate) fn split(&self) -> bool {
        self.parts.len() > 1
    }

    /// The row after the Arrow page that holds `row`.
    pub(crate) fn part_end(&self, row: usize) -> usize {
        self.part_of(row)
            .map_or(self.rows, |part| part.start + part.len)
    }

    /// The Arrow pages, as (first row, rows).
    #[cfg(test)]
    pub fn ranges(&self) -> Vec<(usize, usize)> {
        self.parts
            .iter()
            .map(|part| (part.start, part.len))
            .collect()
    }

    fn part_of(&self, row: usize) -> Option<&Part> {
        let index = self
            .parts
            .partition_point(|part| part.start <= row)
            .checked_sub(1)?;
        let part = &self.parts[index];
        (row < part.start + part.len).then_some(part)
    }

    /// The flag of the datum native's raw column would hold at `row` of a
    /// decoded VARCHAR, VARBINARY or CHAR slot.
    pub fn class(&self, slot: usize, row: usize) -> Option<u8> {
        let classes = self.classes.get(slot)?.as_ref()?;
        classes.get(self.base + row).copied()
    }

    /// The bytes of row `row` of a decoded Binary slot.
    pub fn value_len(&self, slot: usize, row: usize) -> Option<usize> {
        let part = self.part_of(row)?;
        let column = part.columns.get(slot)?.as_ref()?;
        let bytes = column.as_any().downcast_ref::<BinaryArray>()?;
        Some(bytes.value_length(row - part.start) as usize)
    }

    /// The stored cells of a slot only the encoder reads, and the row of
    /// row 0 among them.
    pub fn stored(&self, slot: usize) -> Option<(&Staged, usize)> {
        let stored = self.stored.get(slot)?.as_ref()?;
        Some((stored.as_ref(), self.base))
    }

    /// Rows `rows` of slot `slot` as `data_type`. The decoded array itself
    /// when the reader takes every row of a one-part page in order;
    /// otherwise a metered gather.
    pub fn read(
        &self,
        slot: usize,
        rows: &[usize],
        data_type: &DataType,
        memory: &HostMemory,
    ) -> Result<ArrayRef> {
        if let Some(&first) = rows.first() {
            if let Some(part) = self.part_of(first) {
                if first + rows.len() <= part.start + part.len
                    && rows.iter().enumerate().all(|(i, &row)| row == first + i)
                {
                    if let Some(array) = part.columns[slot]
                        .as_ref()
                        .filter(|a| a.data_type() == data_type)
                    {
                        if first == part.start && rows.len() == part.len {
                            return Ok(array.clone());
                        }
                        return Ok(array.slice(first - part.start, rows.len()));
                    }
                }
            }
        }
        let parts = self
            .parts
            .iter()
            .filter_map(|part| Some((part.start, part.columns.get(slot)?.as_ref()?)))
            .collect::<SmallVec<[(usize, &ArrayRef); 1]>>();
        if let [(_, array)] = parts.as_slice() {
            let identity =
                rows.len() == array.len() && rows.iter().enumerate().all(|(i, &row)| i == row);
            if identity && array.data_type() == data_type {
                return Ok((*array).clone());
            }
        }
        crate::tiforth_scan::gather(&parts, rows, data_type, memory)
    }

    /// The page of the single physical row `row` (zero-copy slices).
    pub fn row(&self, row: usize) -> DirectPage {
        self.row_range(row, 1)
    }

    /// The page of physical rows `offset..offset + len` (zero-copy slices).
    pub fn row_range(&self, offset: usize, len: usize) -> DirectPage {
        let end = offset + len;
        let mut parts: SmallVec<[Part; 1]> = self
            .parts
            .iter()
            .filter_map(|part| {
                let from = part.start.max(offset);
                let to = (part.start + part.len).min(end);
                (from < to).then(|| Part {
                    start: from - offset,
                    len: to - from,
                    columns: part
                        .columns
                        .iter()
                        .map(|c| c.as_ref().map(|c| c.slice(from - part.start, to - from)))
                        .collect(),
                })
            })
            .collect();
        if parts.is_empty() {
            parts.push(Part {
                start: 0,
                len: 0,
                columns: self.parts[0]
                    .columns
                    .iter()
                    .map(|c| c.as_ref().map(|c| c.slice(0, 0)))
                    .collect(),
            });
        }
        DirectPage {
            demand: None,
            rows: len,
            base: self.base + offset,
            parts,
            stored: self.stored.clone(),
            classes: self.classes.clone(),
            claims: self.claims.clone(),
        }
    }

    /// The response of a Selection at the DAG root: `rows`, the physical
    /// rows it keeps, of every decoded slot, and the stored cells of the
    /// slots only the encoder reads. One Arrow page per run of rows inside
    /// one part.
    pub fn output(&self, rows: &[usize]) -> Result<ArrowOutput> {
        let targets = &self.claims.targets;
        let decoded: Vec<usize> = (0..targets.len())
            .filter(|&slot| {
                targets[slot]
                    .as_ref()
                    .is_some_and(|target| target.decode.is_some())
            })
            .collect();
        let mut permutation = vec![usize::MAX; targets.len()];
        let mut fields: Vec<FieldRef> = Vec::with_capacity(decoded.len());
        for (column, &slot) in decoded.iter().enumerate() {
            permutation[slot] = column;
            let field = &targets[slot]
                .as_ref()
                .unwrap()
                .decode
                .as_ref()
                .unwrap()
                .field;
            // The encoder reads no nullability: a stored NULL can sit under
            // a NOT NULL declaration.
            fields.push(Arc::new(Field::clone(field).with_nullable(true)));
        }
        let schema = Arc::new(Schema::new(fields));
        let mut output = ArrowOutput::new(WriteBack::Scan).permuted(permutation.into());
        let mut next = 0;
        while next < rows.len() {
            let part = self
                .part_of(rows[next])
                .ok_or_else(|| other_err!("TiForth scan input: row outside the page"))?;
            let mut selected = Vec::new();
            while next < rows.len() && (part.start..part.start + part.len).contains(&rows[next]) {
                selected.push((rows[next] - part.start) as u32);
                next += 1;
            }
            let columns = decoded
                .iter()
                .map(|&slot| part.columns[slot].clone())
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| other_err!("TiForth scan input: column not decoded"))?;
            let options = RecordBatchOptions::new().with_row_count(Some(part.len));
            let batch = RecordBatch::try_new_with_options(schema.clone(), columns, &options)
                .map_err(|e| other_err!("TiForth scan input: {}", e))?;
            let all = selected.len() == part.len
                && selected
                    .iter()
                    .enumerate()
                    .all(|(index, &row)| index == row as usize);
            output.pages.push(ArrowPage {
                batch: Arc::new(batch),
                rows: (!all).then(|| selected.into()),
                stored: Some(StoredCells {
                    first: self.base + part.start,
                    slots: self.stored.clone(),
                }),
            });
        }
        Ok(output)
    }
}

/// What a reader needs of a scan slot: the Arrow field it binds, or `None`
/// for the native column.
pub(crate) type Need = (usize, Option<FieldRef>);

/// What each TiForth stage of a chain needs from the scan, collected while
/// the runner builds the chain from the scan upwards.
pub(crate) struct DirectChain {
    handle: DirectColumns,
    needs: Vec<(usize, Option<FieldRef>, Reader)>,
    state: ChainState,
    /// The TiForth Selections passed so far.
    selections: usize,
    aliases: Option<Vec<usize>>,
}

#[derive(Clone, Copy, PartialEq)]
enum Reader {
    Selection,
    /// A Projection, HashAgg or TopN replacing the scan's columns.
    Stage,
    /// A grouped COUNT key: any integer storage, read as its 64-bit word.
    Count,
}

#[derive(PartialEq)]
enum ChainState {
    /// Only TiForth Selections (and LIMITs) so far: the scan's columns pass
    /// through.
    Passing,
    /// A TiForth stage replaced the scan's columns.
    Replaced,
    /// A native reader of the scan's columns: nothing is claimed.
    Broken,
}

/// Two readers bind one Arrow array.
fn same_layout(a: &Field, b: &Field) -> bool {
    a.data_type() == b.data_type() && a.metadata() == b.metadata()
}

impl DirectChain {
    pub fn new(handle: DirectColumns) -> Self {
        Self {
            handle,
            needs: Vec::new(),
            state: ChainState::Passing,
            selections: 0,
            aliases: None,
        }
    }

    pub(crate) fn aliases(&mut self, offsets: &[usize]) {
        self.aliases = Some(offsets.iter().map(|&slot| self.scan_slot(slot)).collect());
    }

    fn scan_slot(&self, slot: usize) -> usize {
        self.aliases.as_ref().map_or(slot, |slots| slots[slot])
    }

    /// A TiForth Selection keeping its input columns. `None` needs mean it
    /// reads them natively.
    pub fn pass(&mut self, needs: Option<Vec<Need>>) -> Option<DirectColumns> {
        match (needs, &self.state) {
            (Some(needs), ChainState::Passing) => {
                for (slot, field) in needs {
                    self.needs
                        .push((self.scan_slot(slot), field, Reader::Selection));
                }
                self.selections += 1;
                Some(self.handle.clone())
            }
            (None, ChainState::Passing) => {
                self.state = ChainState::Broken;
                None
            }
            // Above the replacing stage, or after a native reader.
            _ => None,
        }
    }

    /// A TiForth stage replacing its input columns; `count` for the grouped
    /// COUNT key.
    pub fn replace(&mut self, needs: Vec<Need>, count: bool) -> Option<DirectColumns> {
        match self.state {
            ChainState::Passing => {}
            // A later stage reads the replacing stage's output.
            ChainState::Replaced | ChainState::Broken => return None,
        }
        let reader = if count { Reader::Count } else { Reader::Stage };
        for (slot, field) in needs {
            self.needs.push((self.scan_slot(slot), field, reader));
        }
        self.state = ChainState::Replaced;
        Some(self.handle.clone())
    }

    /// Any other stage. Below the replacing stage it reads the scan's
    /// columns natively, except a Limit, which only shortens the logical
    /// rows. Above it, it reads the replacing stage's output.
    pub fn other(&mut self, limit: bool) {
        if self.state == ChainState::Passing && !limit {
            self.state = ChainState::Broken;
        }
    }

    /// Claims the scan columns the stages read, each at the one Arrow
    /// layout all its readers bind. `root` is the response's output offsets
    /// when the runner encodes the root's batches: a chain of Selections
    /// that reaches the root then hands its page to the encoder, which needs
    /// every output slot.
    pub fn finish(self, scan: &[tipb::FieldType], root: Option<&[u32]>) {
        let outputs: Vec<usize> = match self.state {
            ChainState::Broken => return,
            ChainState::Replaced => Vec::new(),
            ChainState::Passing => match root {
                Some(offsets) if self.selections > 0 => offsets
                    .iter()
                    .map(|&offset| self.scan_slot(offset as usize))
                    .collect(),
                _ => return,
            },
        };
        let mut targets: Vec<Option<ScanTarget>> = vec![None; scan.len()];
        for (slot, native) in scan.iter().enumerate() {
            let needs: Vec<_> = self.needs.iter().filter(|n| n.0 == slot).collect();
            if needs.is_empty() {
                // Only the encoder reads it.
                if outputs.contains(&slot) {
                    targets[slot] = ScanTarget::stored(native);
                }
                continue;
            }
            // A reader takes the native column.
            if needs.iter().any(|n| n.1.is_none()) {
                continue;
            }
            let mut layouts = needs
                .iter()
                .filter(|n| n.2 != Reader::Count)
                .filter_map(|n| n.1.as_ref());
            let field = match layouts.next() {
                // Read only as a COUNT key: decode the 64-bit word.
                None => Arc::new(Field::new("key", DataType::Int64, true)),
                Some(first) if layouts.all(|f| same_layout(f, first)) => first.clone(),
                Some(_) => continue,
            };
            let count = needs.iter().any(|n| n.2 == Reader::Count);
            if count && IntegerStorage::from_data_type(field.data_type()).is_none() {
                continue;
            }
            targets[slot] = ScanTarget::decode(native, field);
        }
        if outputs
            .iter()
            .any(|&slot| targets.get(slot).is_none_or(Option::is_none))
        {
            // The encoder reads every output slot from the page.
            return;
        }
        if self.state == ChainState::Passing {
            *self.handle.0.root.lock().unwrap() = Some(Claims {
                targets,
                root: true,
            });
        } else {
            self.handle.enable(Claims {
                targets,
                root: false,
            });
        }
    }
}
