// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Scan columns a TiForth chain reads as Arrow.
//!
//! When every executor that reads a column of a TableScan or IndexScan is a
//! TiForth stage, no native code reads that column. The stages of such a
//! chain are TiForth Selections, then a TiForth Projection, grouped COUNT,
//! HashAgg or TopN that replaces their columns. The scan then decodes each
//! column the stages read into the Arrow layout they bind (`tiforth_scan`),
//! and keeps an empty native entry.
//!
//! One page is in flight at a time. The scan publishes the page's columns
//! when its `next_batch` returns; each TiForth stage takes them right after
//! its child returns, and a Selection puts them back for its parent.
use std::sync::{Arc, Mutex, OnceLock};

use arrow_array::{Array, ArrayRef, BinaryArray};
use arrow_schema::{DataType, Field, FieldRef};
use smallvec::SmallVec;
use tidb_query_common::Result;
use tiforth_memory::HostMemory;
use tiforth_types::IntegerStorage;

use crate::{
    runner::RouteCapture,
    tiforth_scan::{ScanSink, ScanTarget, Staged},
};

/// What the chain claims, by scan slot, bound once before the first page.
pub(crate) struct Claims {
    pub(crate) targets: Vec<Option<ScanTarget>>,
}

#[derive(Default)]
struct Shared {
    claims: OnceLock<Arc<Claims>>,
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

    /// The sink the scan stages into, metering at `memory`; the conversion
    /// of each page is recorded at `capture`.
    pub fn sink(&self, memory: HostMemory, capture: Option<RouteCapture>) -> ScanSink {
        ScanSink::new(self.clone(), memory, capture)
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
/// bytes overflow Arrow's i32 offsets splits the page into several Arrow
/// pages (`parts`) over consecutive rows.
#[derive(Clone)]
pub(crate) struct DirectPage {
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
        parts: Vec<Part>,
        stored: Arc<[Option<Arc<Staged>>]>,
        classes: Arc<[Option<Arc<[u8]>>]>,
        claims: Arc<Claims>,
    ) -> Self {
        Self {
            rows,
            base: 0,
            parts: parts.into(),
            stored,
            classes,
            claims,
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Whether `slot` is decoded: a reader takes it from this page.
    pub fn has(&self, slot: usize) -> bool {
        self.parts
            .first()
            .is_some_and(|part| matches!(part.columns.get(slot), Some(Some(_))))
    }

    /// The decoded column of `slot`, when the page is one Arrow page.
    #[cfg(test)]
    pub fn column(&self, slot: usize) -> Option<&ArrayRef> {
        match self.parts.as_slice() {
            [part] => part.columns.get(slot)?.as_ref(),
            _ => None,
        }
    }

    /// The Arrow pages, as (first row, rows).
    pub fn ranges(&self) -> Vec<(usize, usize)> {
        self.parts.iter().map(|part| (part.start, part.len)).collect()
    }

    fn part_of(&self, row: usize) -> Option<&Part> {
        let index = self
            .parts
            .partition_point(|part| part.start <= row)
            .checked_sub(1)?;
        let part = &self.parts[index];
        (row < part.start + part.len).then_some(part)
    }

    /// Whether row `row` of a decoded slot is not NULL.
    pub fn is_valid(&self, slot: usize, row: usize) -> bool {
        self.part_of(row)
            .and_then(|part| part.columns.get(slot)?.as_ref().map(|c| (part.start, c)))
            .is_some_and(|(start, column)| column.is_valid(row - start))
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
        let parts = self
            .parts
            .iter()
            .map(|part| match part.columns.get(slot) {
                Some(Some(column)) => Ok((part.start, column)),
                _ => Err(other_err!(
                    "TiForth scan input: column {} is not decoded",
                    slot
                )),
            })
            .collect::<Result<SmallVec<[(usize, &ArrayRef); 1]>>>()?;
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
            rows: len,
            base: self.base + offset,
            parts,
            stored: self.stored.clone(),
            classes: self.classes.clone(),
            claims: self.claims.clone(),
        }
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
        }
    }

    /// A TiForth Selection keeping its input columns. `None` needs mean it
    /// reads them natively.
    pub fn pass(&mut self, needs: Option<Vec<Need>>) -> Option<DirectColumns> {
        match (needs, &self.state) {
            (Some(needs), ChainState::Passing) => {
                self.needs.extend(
                    needs
                        .into_iter()
                        .map(|(slot, field)| (slot, field, Reader::Selection)),
                );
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
        self.needs
            .extend(needs.into_iter().map(|(slot, field)| (slot, field, reader)));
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
    /// layout all its readers bind.
    pub fn finish(self, scan: &[tipb::FieldType]) {
        if self.state != ChainState::Replaced {
            return;
        }
        let mut targets: Vec<Option<ScanTarget>> = vec![None; scan.len()];
        for (slot, native) in scan.iter().enumerate() {
            let needs: Vec<_> = self.needs.iter().filter(|n| n.0 == slot).collect();
            // Unread, or a reader takes the native column.
            if needs.is_empty() || needs.iter().any(|n| n.1.is_none()) {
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
        self.handle.enable(Claims { targets });
    }
}
