// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Integer columns a TiForth pipeline reads straight from the row format.
//!
//! When every executor above a linear TableScan is a TiForth stage that
//! replaces its input columns (TiForth Selections, then a TiForth Projection
//! or grouped COUNT), no native code reads the scan's integer columns. The
//! scan then decodes each such column into an Arrow buffer of its handoff
//! storage (the declared width, or the 64-bit COUNT key word): a row v2
//! payload of 1, 2, 4 or 8 bytes, a v1 datum, a default value, the integer
//! handle or a system column, with no 64-bit datum in between. The native
//! column keeps an empty raw entry.
//!
//! One page is in flight at a time. The scan publishes the page's columns
//! when its `next_batch` returns; each TiForth stage takes them right after
//! its child returns, and a Selection puts them back for its parent.
use std::{
    cell::{Cell, OnceCell},
    sync::{Arc, Mutex, OnceLock},
};

use arrow_array::{Array, ArrayRef, PrimitiveArray};
use arrow_buffer::NullBuffer;
use arrow_schema::DataType;
use tidb_query_common::Result;
use tiforth_memory::{
    AdmittedBitmap, AdmittedScalars, BitmapLayout, HostMemory, ScalarLayout, SiteId,
};
use tiforth_types::{IntegerStorage, IntegerWord};

use crate::table_scan_executor::IntegerSink;

/// The values of an integer column decoded by the scan from the row format.
pub(crate) const DIRECT_VALUES: SiteId = SiteId::host(0x4b0b);
/// Their validity, created at the first NULL of a page.
pub(crate) const DIRECT_VALIDITY: SiteId = SiteId::host(0x4b0c);
/// A survivor gather of a decoded column for a stage reading a subset of the
/// page's rows (after a TiForth Selection).
pub(crate) const DIRECT_GATHER: SiteId = SiteId::host(0x4b0d);
/// The validity of such a gather.
pub(crate) const DIRECT_GATHER_VALIDITY: SiteId = SiteId::host(0x4b0e);

#[derive(Default)]
struct Shared {
    /// The handoff storage of each claimed scan column, set once before the
    /// first page.
    targets: OnceLock<Vec<Option<IntegerStorage>>>,
    page: Mutex<Option<DirectPage>>,
}

/// The handle shared by the scan's sink and the TiForth stages of one chain.
#[derive(Clone, Default)]
pub(crate) struct DirectIntegers(Arc<Shared>);

impl DirectIntegers {
    /// Claims the scan columns with a storage. Called once, after the chain
    /// is built and before its first page; a chain that never calls it
    /// claims nothing.
    pub fn enable(&self, targets: Vec<Option<IntegerStorage>>) {
        let _ = self.0.targets.set(targets);
    }

    pub fn is_enabled(&self) -> bool {
        self.0
            .targets
            .get()
            .is_some_and(|t| t.iter().any(Option::is_some))
    }

    /// The sink the scan decodes into, metering at `memory`.
    pub fn sink(&self, memory: HostMemory) -> DirectSink {
        DirectSink {
            shared: self.0.clone(),
            memory,
            targets: OnceCell::new(),
            capacity: Cell::new(0),
            columns: Vec::new(),
        }
    }

    /// The columns of the page the child just returned with `rows` physical
    /// rows, or `None` when nothing is claimed.
    pub fn take(&self, rows: usize) -> Result<Option<DirectPage>> {
        let page = self.0.page.lock().unwrap().take();
        match page {
            Some(page) if page.rows != rows => Err(other_err!(
                "TiForth direct integer input: page of {} rows for {} physical rows",
                page.rows,
                rows
            )),
            Some(page) => Ok(Some(page)),
            None if self.is_enabled() => Err(other_err!(
                "TiForth direct integer input: no page for a claimed scan"
            )),
            None => Ok(None),
        }
    }

    /// Hands the page on to the parent stage.
    pub fn put(&self, page: Option<DirectPage>) {
        *self.0.page.lock().unwrap() = page;
    }
}

/// The claimed columns of one scan page, by scan column index.
#[derive(Clone)]
pub(crate) struct DirectPage {
    rows: usize,
    columns: Vec<Option<ArrayRef>>,
}

impl DirectPage {
    pub fn column(&self, slot: usize) -> Option<&ArrayRef> {
        self.columns.get(slot).and_then(Option::as_ref)
    }

    /// The page of the single physical row `row` (zero-copy slices).
    pub fn row(&self, row: usize) -> DirectPage {
        self.row_range(row, 1)
    }

    /// The page of physical rows `offset..offset + len` (zero-copy slices).
    pub fn row_range(&self, offset: usize, len: usize) -> DirectPage {
        DirectPage {
            rows: len,
            columns: self
                .columns
                .iter()
                .map(|c| c.as_ref().map(|a| a.slice(offset, len)))
                .collect(),
        }
    }
}

/// Reads a claimed column at `rows` of its page as `data_type`. The page
/// itself is handed over when the stage reads every row in order; otherwise
/// the survivors are gathered into a metered buffer.
pub(crate) fn read(
    array: &ArrayRef,
    rows: &[usize],
    data_type: &DataType,
    memory: &HostMemory,
) -> Result<ArrayRef> {
    let storage = IntegerStorage::from_data_type(data_type).ok_or_else(|| {
        other_err!(
            "TiForth direct integer input: {:?} is not an integer",
            data_type
        )
    })?;
    let identity = rows.len() == array.len() && rows.iter().enumerate().all(|(i, &r)| i == r);
    if identity && array.data_type() == data_type {
        return Ok(array.clone());
    }
    let source = IntegerStorage::from_data_type(array.data_type())
        .ok_or_else(|| other_err!("TiForth direct integer input: unexpected column type"))?;
    tiforth_types::with_integer_storage!(source, S => {
        let source = array
            .as_any()
            .downcast_ref::<PrimitiveArray<S>>()
            .ok_or_else(|| other_err!("TiForth direct integer input: unexpected column array"))?;
        tiforth_types::with_integer_storage!(storage, T => {
            gather::<S, T>(source, rows, memory)
        })
    })
}

fn gather<S: IntegerWord, T: IntegerWord>(
    source: &PrimitiveArray<S>,
    rows: &[usize],
    memory: &HostMemory,
) -> Result<ArrayRef> {
    let mut values = ScalarLayout::<T::Native>::try_new(rows.len(), 0)
        .and_then(|l| l.try_allocate(memory, DIRECT_GATHER))
        .map_err(|e| other_err!("TiForth direct integer input: {:?}", e))?;
    let mut validity: Option<AdmittedBitmap> = None;
    let words = source.values();
    for (i, (&row, dest)) in rows.iter().zip(values.as_mut_slice()).enumerate() {
        if row >= source.len() {
            return Err(other_err!(
                "TiForth direct integer input: row {} outside page",
                row
            ));
        }
        if source.is_valid(row) {
            *dest = T::store(S::word(words[row]));
            if let Some(map) = &mut validity {
                map.as_mut_bytes()[i / 8] |= 1 << (i % 8);
            }
        } else if validity.is_none() {
            let map = BitmapLayout::try_new(rows.len(), 0)
                .and_then(|l| l.try_allocate(memory, DIRECT_GATHER_VALIDITY))
                .map_err(|e| other_err!("TiForth direct integer input: {:?}", e))?;
            set_prefix(validity.insert(map).as_mut_bytes(), i);
        }
    }
    let validity = validity.map(|v| NullBuffer::new(v.freeze()));
    Ok(Arc::new(PrimitiveArray::<T>::new(
        values.freeze(),
        validity,
    )))
}

/// Marks rows `0..valid` valid in a fresh bitmap.
fn set_prefix(bitmap: &mut [u8], valid: usize) {
    let (prefix, tail) = bitmap.split_at_mut(valid / 8);
    prefix.fill(0xff);
    if !valid.is_multiple_of(8) {
        tail[0] = (1u8 << (valid % 8)) - 1;
    }
}

/// One claimed column of the page being scanned.
trait Column: Send {
    fn push(&mut self, word: Option<i64>, memory: &HostMemory) -> Result<()>;
    fn finish(self: Box<Self>, rows: usize) -> ArrayRef;
}

struct Builder<T: IntegerWord> {
    capacity: usize,
    len: usize,
    values: AdmittedScalars<T::Native>,
    validity: Option<AdmittedBitmap>,
}

impl<T: IntegerWord> Column for Builder<T> {
    #[inline]
    fn push(&mut self, word: Option<i64>, memory: &HostMemory) -> Result<()> {
        let i = self.len;
        if i == self.capacity {
            return Err(other_err!("TiForth direct integer input: page overflow"));
        }
        match word {
            Some(word) => {
                self.values.as_mut_slice()[i] = T::store(word);
                if let Some(map) = &mut self.validity {
                    map.as_mut_bytes()[i / 8] |= 1 << (i % 8);
                }
            }
            None if self.validity.is_none() => {
                let map = BitmapLayout::try_new(self.capacity, 0)
                    .and_then(|l| l.try_allocate(memory, DIRECT_VALIDITY))
                    .map_err(|e| other_err!("TiForth direct integer input: {:?}", e))?;
                set_prefix(self.validity.insert(map).as_mut_bytes(), i);
            }
            None => {}
        }
        self.len += 1;
        Ok(())
    }

    fn finish(self: Box<Self>, rows: usize) -> ArrayRef {
        let rows = rows.min(self.len);
        let values = self.values.freeze().slice(0, rows);
        let validity = self
            .validity
            .map(|v| NullBuffer::new(v.freeze().slice(0, rows)));
        Arc::new(PrimitiveArray::<T>::new(values, validity))
    }
}

/// The scan side: decodes claimed columns into metered buffers.
pub(crate) struct DirectSink {
    shared: Arc<Shared>,
    memory: HostMemory,
    /// The claimed storages, read from `shared` at the first page.
    targets: OnceCell<Vec<Option<IntegerStorage>>>,
    capacity: Cell<usize>,
    columns: Vec<Option<Box<dyn Column>>>,
}

impl DirectSink {
    fn targets(&self) -> &[Option<IntegerStorage>] {
        self.targets
            .get_or_init(|| self.shared.targets.get().cloned().unwrap_or_default())
    }
}

impl IntegerSink for DirectSink {
    #[inline]
    fn claims(&self, index: usize) -> bool {
        self.targets
            .get()
            .is_some_and(|t| matches!(t.get(index), Some(Some(_))))
    }

    fn prepare(&self, capacity: usize) {
        let _ = self.targets();
        self.capacity.set(capacity);
    }

    #[inline]
    fn push_word(&mut self, index: usize, word: Option<i64>) -> Result<()> {
        if self.columns.len() <= index {
            self.columns.resize_with(index + 1, || None);
        }
        if self.columns[index].is_none() {
            let storage = self
                .targets
                .get()
                .and_then(|t| t.get(index).copied().flatten())
                .ok_or_else(|| {
                    other_err!("TiForth direct integer input: column {} not claimed", index)
                })?;
            let capacity = self.capacity.get();
            let column: Box<dyn Column> = tiforth_types::with_integer_storage!(storage, T => {
                let values = ScalarLayout::<<T as arrow_array::ArrowPrimitiveType>::Native>::try_new(capacity, 0)
                    .and_then(|l| l.try_allocate(&self.memory, DIRECT_VALUES))
                    .map_err(|e| other_err!("TiForth direct integer input: {:?}", e))?;
                Box::new(Builder::<T> { capacity, len: 0, values, validity: None })
            });
            self.columns[index] = Some(column);
        }
        self.columns[index]
            .as_mut()
            .unwrap()
            .push(word, &self.memory)
    }

    fn publish(&mut self, rows: usize) {
        let Some(targets) = self.targets.get() else {
            return;
        };
        if !targets.iter().any(Option::is_some) {
            return;
        }
        let mut columns: Vec<Option<ArrayRef>> = std::mem::take(&mut self.columns)
            .into_iter()
            .map(|c| c.map(|c| c.finish(rows)))
            .collect();
        columns.resize_with(targets.len(), || None);
        // A claimed column without a pushed row on an empty page.
        for (column, target) in columns.iter_mut().zip(targets) {
            if column.is_none() && target.is_some() && rows == 0 {
                *column = Some(arrow_array::new_empty_array(&target.unwrap().data_type()));
            }
        }
        *self.shared.page.lock().unwrap() = Some(DirectPage { rows, columns });
    }
}

/// What each TiForth stage of a chain needs from the scan, collected while
/// the runner builds the chain from the scan upwards.
pub(crate) struct DirectChain {
    handle: DirectIntegers,
    /// (scan slot, storage, read by COUNT): `None` keeps the native column.
    needs: Vec<(usize, Option<IntegerStorage>, bool)>,
    state: ChainState,
}

#[derive(PartialEq)]
enum ChainState {
    /// Only TiForth Selections so far: the scan's columns pass through.
    Passing,
    /// A TiForth Projection or grouped COUNT replaced the scan's columns.
    Replaced,
    /// A native reader of the scan's columns: nothing is claimed.
    Broken,
}

impl DirectChain {
    pub fn new(handle: DirectIntegers) -> Self {
        Self {
            handle,
            needs: Vec::new(),
            state: ChainState::Passing,
        }
    }

    /// A TiForth Selection keeping its input columns. `None` needs mean it
    /// reads them natively.
    pub fn pass(
        &mut self,
        needs: Option<Vec<(usize, Option<IntegerStorage>)>>,
    ) -> Option<DirectIntegers> {
        match (needs, &self.state) {
            (Some(needs), ChainState::Passing) => {
                self.needs
                    .extend(needs.into_iter().map(|(s, t)| (s, t, false)));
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
    pub fn replace(
        &mut self,
        needs: Vec<(usize, Option<IntegerStorage>)>,
        count: bool,
    ) -> Option<DirectIntegers> {
        match self.state {
            ChainState::Passing => {}
            // A later stage reads the replacing stage's output.
            ChainState::Replaced | ChainState::Broken => return None,
        }
        self.needs
            .extend(needs.into_iter().map(|(s, t)| (s, t, count)));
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

    /// Claims the scan columns every stage reads at one integer storage.
    pub fn finish(self, scan: &[tipb::FieldType]) {
        if self.state != ChainState::Replaced {
            return;
        }
        let mut targets: Vec<Option<IntegerStorage>> = vec![None; scan.len()];
        for (slot, field) in scan.iter().enumerate() {
            let needs: Vec<_> = self.needs.iter().filter(|n| n.0 == slot).collect();
            if needs.is_empty() || !is_integer_word(field) {
                continue;
            }
            if needs.iter().any(|n| n.1.is_none()) {
                continue;
            }
            let mut stages = needs.iter().filter(|n| !n.2).map(|n| n.1.unwrap());
            targets[slot] = match stages.next() {
                // Read only as a COUNT key: decode the 64-bit word.
                None => Some(IntegerStorage::Int64),
                Some(first) if stages.all(|s| s == first) => Some(first),
                Some(_) => None,
            };
        }
        self.handle.enable(targets);
    }
}

/// A field the scan stores as an integer word (`decode_v2_int_word`).
fn is_integer_word(field: &tipb::FieldType) -> bool {
    use tidb_query_datatype::{FieldTypeAccessor, FieldTypeTp};
    matches!(
        field.as_accessor().tp(),
        FieldTypeTp::Tiny
            | FieldTypeTp::Short
            | FieldTypeTp::Int24
            | FieldTypeTp::Long
            | FieldTypeTp::LongLong
            | FieldTypeTp::Year
            | FieldTypeTp::Enum
    )
}
