// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

use std::sync::{Arc, Mutex};

use arrow_array::{Array, Int64Array};
use broken_pipeline::{OpOutput, SharedResumer, SinkOperator, TaskContext, traits::arrow::Batch};
use super::product::{Error as HashAggError, Types as HashAggTypes};
use tidb_query_datatype::codec::{
    batch::{LazyBatchColumn, LazyBatchColumnVec},
    data_type::{ChunkedVec, ChunkedVecSized, VectorValue},
};
#[cfg(feature = "testexport")]
use tikv_util::memory::MemoryQuota;

use super::PAGE_ROWS;

/// Copy while the current native caller still has room. Each actual bounded
/// BP page is released before BP may allocate its next page. A full native
/// result parks exactly one real BP continuation, including when the budget
/// ends in the middle of a page.
pub(super) struct Output {
    state: Mutex<State>,
    #[cfg(feature = "testexport")]
    quota: Arc<MemoryQuota>,
}

#[derive(Default)]
struct State {
    limit: usize,
    columns: Option<[ChunkedVecSized<i64>; 2]>,
    parked: Option<Parked>,
    #[cfg(test)]
    counts: [usize; 3],
}

struct Parked {
    remainder: Option<(Batch, usize)>,
    waiter: SharedResumer,
}

pub(super) enum Handoff {
    Full,
    Resume(SharedResumer),
    Pending,
}

impl State {
    fn len(&self) -> usize {
        self.columns.as_ref().map_or(0, |cols| cols[0].len())
    }

    fn copy(&mut self, page: &Batch, offset: usize) -> Result<usize, HashAggError> {
        let end = offset + (page.num_rows() - offset).min(self.limit - self.len());
        let array = |i| {
            page.column(i)
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or(HashAggError::Protocol("invalid COUNT result type"))
        };
        let values = [array(1)?, array(0)?];
        let columns = self.columns.get_or_insert_with(|| {
            [0, 1].map(|_| ChunkedVecSized::with_capacity(PAGE_ROWS.min(self.limit)))
        });
        for (column, values) in columns.iter_mut().zip(values) {
            if values.null_count() == 0 {
                column.extend_valid_from_slice(&values.values()[offset..end]);
            } else {
                super::product::append_nullable_keys(column, values, offset, end);
            }
        }
        Ok(end)
    }
}

impl Output {
    pub(super) fn new(#[cfg(feature = "testexport")] quota: Arc<MemoryQuota>) -> Self {
        Self {
            state: Mutex::new(State::default()),
            #[cfg(feature = "testexport")]
            quota,
        }
    }

    pub(super) fn begin(&self, limit: usize) {
        let mut state = self.state.lock().unwrap();
        debug_assert!(state.columns.is_none());
        state.limit = limit.max(1);
    }

    /// First poll the producer so a terminal error precedes any buffered
    /// remainder. On a live producer, copy from that one page up to demand.
    pub(super) fn after_poll(&self) -> Result<Handoff, HashAggError> {
        let mut state = self.state.lock().unwrap();
        if state.len() == state.limit {
            return Ok(Handoff::Full);
        }
        let Some(mut parked) = state.parked.take() else {
            return Ok(Handoff::Pending);
        };
        if let Some((page, offset)) = parked.remainder.take() {
            let next = state.copy(&page, offset)?;
            if next < page.num_rows() {
                parked.remainder = Some((page, next));
            }
            if state.len() == state.limit {
                state.parked = Some(parked);
                return Ok(Handoff::Full);
            }
        }
        #[cfg(test)]
        {
            state.counts[2] += 1;
        }
        Ok(Handoff::Resume(parked.waiter))
    }

    pub(super) fn take_columns(&self) -> LazyBatchColumnVec {
        match self.state.lock().unwrap().columns.take() {
            None => LazyBatchColumnVec::empty(),
            Some(columns) => columns
                .into_iter()
                .map(|col| LazyBatchColumn::Decoded(VectorValue::Int(col)))
                .collect::<Vec<_>>()
                .into(),
        }
    }

    pub(super) fn close(&self) {
        self.state.lock().unwrap().parked.take();
    }

    #[cfg(test)]
    pub(super) fn counts(&self) -> [usize; 3] {
        self.state.lock().unwrap().counts
    }
}

impl SinkOperator<HashAggTypes> for Output {
    fn name(&self) -> &str {
        "TiKV bounded grouped COUNT output"
    }

    fn sink(
        &self,
        ctx: &TaskContext<HashAggTypes>,
        _: usize,
        page: Option<Batch>,
    ) -> Result<OpOutput<Batch>, HashAggError> {
        let Some(page) = page else {
            return Ok(OpOutput::PipeSinkNeedsMore);
        };
        let mut state = self.state.lock().unwrap();
        if state.parked.is_some() || state.len() == state.limit {
            return Err(HashAggError::Protocol(
                "COUNT output exceeded native demand",
            ));
        }
        #[cfg(test)]
        {
            state.counts[0] += 1;
        }
        let copied = state.copy(&page, 0)?;
        #[cfg(feature = "testexport")]
        if let Some(array) = page.column(1).as_any().downcast_ref::<Int64Array>() {
            crate::tiforth_count_test::capture(&self.quota, array);
        }
        if state.len() < state.limit {
            return Ok(OpOutput::PipeSinkNeedsMore);
        }
        let waiter = ctx.make_resumer()?;
        #[cfg(test)]
        {
            state.counts[1] += 1;
        }
        state.parked = Some(Parked {
            remainder: (copied < page.num_rows()).then_some((page, copied)),
            waiter: Arc::clone(&waiter),
        });
        Ok(OpOutput::Blocked(waiter))
    }
}
