// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Preserve the strict path when a fetched scan page cannot be safely batched.
use codec::prelude::NumberDecoder;
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeFlag, FieldTypeTp,
    codec::{
        batch::{LazyBatchColumn, LazyBatchColumnVec},
        data_type::{ChunkRef, VectorValue},
        datum,
    },
    expr::EvalConfig,
};
use tipb::FieldType;

use crate::{
    interface::{BatchExecIsDrain, BatchExecuteResult},
    tiforth_direct::DirectPage,
};

#[derive(Default)]
pub(super) struct ScanPages {
    single_rows: bool,
    pending: Option<Box<BatchExecuteResult>>,
    /// The scan-decoded integer columns of the pending page.
    direct: Option<DirectPage>,
}

impl ScanPages {
    pub(super) fn demand(&self, rows: usize) -> usize {
        if self.single_rows { rows.min(1) } else { rows }
    }

    /// Whether rows of the last fetched batch are still pending.
    pub(super) fn holds_rows(&self) -> bool {
        self.pending.is_some()
    }

    pub(super) fn admit(
        &mut self,
        mut batch: BatchExecuteResult,
        direct: Option<DirectPage>,
        schema: &[FieldType],
        config: &EvalConfig,
        paged_pair: bool,
    ) -> (BatchExecuteResult, Option<DirectPage>) {
        // A pending row would be skipped if a paged runner resumed from
        // the scan's end key before consuming the rest of this batch. A
        // paged pair's Projection takes every pending row in the same call.
        debug_assert!(paged_pair || config.paging_size.is_none() && config.max_keys_read.is_none());
        if batch.logical_rows.is_empty()
            || batch.is_drained.is_ok() && page_fits(&batch, direct.as_ref(), schema)
        {
            return (batch, direct);
        }
        // Keep the original fetched data and advance only when the calling
        // projection asks again. Any earlier per-row decode error will then
        // be returned before an error reading a later row in this scan page.
        // A paged pair keeps reading the runner's batches, as native does.
        self.single_rows |= !paged_pair;
        batch.logical_rows.reverse();
        self.pending = Some(Box::new(batch));
        self.direct = direct;
        self.next(config).expect("a pending scan page")
    }

    pub(super) fn next(
        &mut self,
        config: &EvalConfig,
    ) -> Option<(BatchExecuteResult, Option<DirectPage>)> {
        let pending = self.pending.as_mut()?;
        let Some(row) = pending.logical_rows.pop() else {
            let terminal = self.pending.take().unwrap();
            let direct = self.direct.take().map(|page| page.row_range(0, 0));
            return Some((
                BatchExecuteResult {
                    physical_columns: LazyBatchColumnVec::empty(),
                    ..*terminal
                },
                direct,
            ));
        };
        let direct = self.direct.as_ref().map(|page| page.row(row));
        let columns = pending
            .physical_columns
            .as_slice()
            .iter()
            .map(|column| match column {
                LazyBatchColumn::Raw(data) => {
                    let mut single = LazyBatchColumn::raw_with_capacity(1);
                    single.mut_raw().push(&data[row]);
                    single
                }
                // TableScan only creates decoded columns for integer handles and
                // integer system columns. All other fields still carry raw datums.
                LazyBatchColumn::Decoded(VectorValue::Int(data)) => {
                    VectorValue::Int(vec![data.get_option_ref(row).copied()].into()).into()
                }
                _ => unreachable!("unexpected decoded table scan column"),
            })
            .collect::<Vec<_>>();
        let (is_drained, warnings) =
            if pending.logical_rows.is_empty() && pending.is_drained.is_ok() {
                let last = self.pending.take().unwrap();
                self.direct = None;
                (last.is_drained, last.warnings)
            } else {
                (Ok(BatchExecIsDrain::Remain), config.new_eval_warnings())
            };
        Some((
            BatchExecuteResult {
                physical_columns: columns.into(),
                logical_rows: vec![0],
                warnings,
                is_drained,
            },
            direct,
        ))
    }
}

fn page_fits(
    batch: &BatchExecuteResult,
    direct: Option<&DirectPage>,
    schema: &[FieldType],
) -> bool {
    batch
        .physical_columns
        .as_slice()
        .iter()
        .zip(schema)
        .enumerate()
        .all(|(slot, (column, field))| {
            let allow_null = !field.as_accessor().flag().contains(FieldTypeFlag::NOT_NULL);
            let kind = field.as_accessor().tp();
            let rows = &batch.logical_rows;
            if let Some(page) = direct {
                // A column the scan decoded fits exactly when the datum
                // native's raw column would hold does.
                if page.has(slot) {
                    return decoded_fits(page, slot, field, allow_null, rows);
                }
                // A column only the response reads holds its stored cells.
                if let Some((cells, base)) = page.stored(slot) {
                    let mut datum = Vec::new();
                    let mut payload = 0usize;
                    return rows.iter().all(|&row| {
                        datum.clear();
                        cells.write_datum(base + row, field, &mut datum).is_ok()
                            && datum_fits(&datum, field, allow_null, &mut payload)
                    });
                }
            }
            match column {
                LazyBatchColumn::Decoded(VectorValue::Int(values))
                    if kind == FieldTypeTp::LongLong =>
                {
                    allow_null || rows.iter().all(|&row| values.get_option_ref(row).is_some())
                }
                LazyBatchColumn::Raw(raw) => {
                    let mut payload = 0usize;
                    rows.iter()
                        .all(|&row| datum_fits(&raw[row], field, allow_null, &mut payload))
                }
                _ => false,
            }
        })
}

/// Whether one raw datum fits a batched read; `payload` sums the string
/// bytes of the batch.
fn datum_fits(datum: &[u8], field: &FieldType, allow_null: bool, payload: &mut usize) -> bool {
    let kind = field.as_accessor().tp();
    match datum.first().copied() {
        Some(datum::NIL_FLAG) => allow_null && datum.len() == 1,
        Some(datum::INT_FLAG | datum::UINT_FLAG | datum::VAR_INT_FLAG | datum::VAR_UINT_FLAG) => {
            kind == FieldTypeTp::LongLong && int_datum_fits(datum)
        }
        Some(datum::COMPACT_BYTES_FLAG)
            if matches!(
                kind,
                FieldTypeTp::VarChar | FieldTypeTp::VarString | FieldTypeTp::String
            ) =>
        {
            let mut bytes = &datum[1..];
            let Ok(len) = bytes.read_var_i64() else {
                return false;
            };
            if usize::try_from(len).ok() != Some(bytes.len()) {
                return false;
            }
            string_fits(bytes.len(), field, payload)
        }
        _ => false,
    }
}

fn string_fits(len: usize, field: &FieldType, payload: &mut usize) -> bool {
    let Ok(width) = usize::try_from(field.get_flen()) else {
        return false;
    };
    *payload = payload.saturating_add(len);
    len <= width.saturating_mul(4) && *payload <= i32::MAX as usize
}

/// `datum_fits` over a column the scan decoded: an integer handle or system
/// column was a decoded native column, a string keeps each row's native
/// datum flag, and any other datum fits only as NULL.
fn decoded_fits(
    page: &DirectPage,
    slot: usize,
    field: &FieldType,
    allow_null: bool,
    rows: &[usize],
) -> bool {
    match field.as_accessor().tp() {
        FieldTypeTp::LongLong => allow_null || rows.iter().all(|&row| page.is_valid(slot, row)),
        FieldTypeTp::VarChar | FieldTypeTp::VarString | FieldTypeTp::String => {
            let mut payload = 0usize;
            rows.iter().all(|&row| match page.class(slot, row) {
                Some(datum::NIL_FLAG) => allow_null,
                Some(datum::COMPACT_BYTES_FLAG) => page
                    .value_len(slot, row)
                    .is_some_and(|len| string_fits(len, field, &mut payload)),
                _ => false,
            })
        }
        _ => allow_null && rows.iter().all(|&row| !page.is_valid(slot, row)),
    }
}

// TableScan copies a ColumnInfo default as an encoded datum without decoding
// it. Check the payload as well as its tag before relying on typed input.
fn int_datum_fits(raw: &[u8]) -> bool {
    let mut body = &raw[1..];
    match raw[0] {
        datum::INT_FLAG | datum::UINT_FLAG => body.len() == size_of::<i64>(),
        datum::VAR_INT_FLAG => body.read_var_i64().is_ok() && body.is_empty(),
        datum::VAR_UINT_FLAG => body.read_var_u64().is_ok() && body.is_empty(),
        _ => false,
    }
}
