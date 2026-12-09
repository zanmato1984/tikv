// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! Transitional TiKV column codecs around the request's one compiled BP pipe.
mod bind;

use std::sync::Arc;

use arrow_array::{Array, BooleanArray, Int64Array, RecordBatch, UInt64Array};
use arrow_schema::{DataType, Schema};
use async_trait::async_trait;
pub(crate) use bind::Plan;
use broken_pipeline::{PipeOperator, traits::arrow::Batch};
use tidb_query_common::{Result, error::Error, storage::IntervalRange};
use tidb_query_datatype::codec::{
    batch::{LazyBatchColumn, LazyBatchColumnVec},
    data_type::{ChunkedVec, ChunkedVecSized, VectorValue},
};
use tiforth_memory::HostMemory;
use tiforth_operator::catalog::OperatorKind;
use tipb::FieldType;

use crate::{interface::*, tiforth_bigint::input_column, tiforth_stream::Fragment};

fn diagnostic(error: impl std::fmt::Display) -> Error {
    other_err!("TiForth projection: {}", error)
}

impl Plan {
    pub(crate) fn build<Src: BatchExecutor>(
        self,
        src: Src,
        _id: &str,
    ) -> Result<ProjectionExec<Src>> {
        debug_assert_eq!(
            self.pipe.name(),
            OperatorKind::Projection.contract().name
        );
        #[cfg(feature = "testexport")]
        let observer = crate::tiforth_projection_test::lookup(_id);
        #[cfg(feature = "testexport")]
        if let Some(watch) = &observer {
            watch.lock().unwrap().opens.push(self.pipe.name().into());
        }
        Ok(ProjectionExec {
            src,
            input: self.input,
            result: self.result,
            memory: self.memory,
            fragment: Fragment::new(Arc::new(self.pipe)).map_err(diagnostic)?,
            #[cfg(feature = "testexport")]
            observer,
        })
    }
}

pub(crate) struct ProjectionExec<Src> {
    src: Src,
    input: Arc<Schema>,
    result: Vec<FieldType>,
    memory: HostMemory,
    fragment: Fragment,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

fn output_columns(page: &RecordBatch) -> Result<LazyBatchColumnVec> {
    page.columns()
        .iter()
        .map(|column| {
            let mut values = ChunkedVecSized::with_capacity(column.len());
            // TiKV's native result encoder expects SQL Booleans in signed BIGINT slots.
            match column.data_type() {
                DataType::Int64 => {
                    for value in column.as_any().downcast_ref::<Int64Array>().unwrap() {
                        values.push(value);
                    }
                }
                DataType::UInt64 => {
                    for value in column.as_any().downcast_ref::<UInt64Array>().unwrap() {
                        // TiKV's unsigned result encoder interprets the retained bits.
                        values.push(value.map(|n| n as i64));
                    }
                }
                DataType::Boolean => {
                    for value in column.as_any().downcast_ref::<BooleanArray>().unwrap() {
                        values.push(value.map(i64::from));
                    }
                }
                _ => return Err(diagnostic("unexpected projection result type")),
            }
            Ok(LazyBatchColumn::Decoded(VectorValue::Int(values)))
        })
        .collect::<Result<Vec<_>>>()
        .map(Into::into)
}

impl<Src: BatchExecutor> ProjectionExec<Src> {
    fn project(
        &mut self,
        columns: &LazyBatchColumnVec,
        rows: &[usize],
        drained: BatchExecIsDrain,
    ) -> Result<LazyBatchColumnVec> {
        if drained == BatchExecIsDrain::PagingDrain {
            return Err(diagnostic("paged scan in unary projection"));
        }
        let last = drained == BatchExecIsDrain::Drain;
        let input: Option<Batch> = if rows.is_empty() {
            None
        } else {
            let arrays = self
                .input
                .fields()
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    input_column(&columns[i], rows, f, &self.memory, "TiForth projection")
                })
                .collect::<Result<Vec<_>>>()?;
            // A NOT NULL field that stores a NULL is relaxed on this page; the
            // bound Projection rejects such a NULL at its input.
            let schema = crate::tiforth_bigint::observed_schema(&self.input, &arrays);
            Some(Arc::new(
                RecordBatch::try_new(schema, arrays).map_err(diagnostic)?,
            ))
        };
        let mut output = self.fragment.push(input, last).map_err(diagnostic)?;
        if output.pages.len() > 1 {
            return Err(diagnostic("multiple BP outputs for one projection input"));
        }
        let page = output.pages.pop();
        if page.as_ref().map_or(0, |p| p.num_rows()) != rows.len() {
            return Err(diagnostic("BP projection output row count changed"));
        }
        #[cfg(feature = "testexport")]
        if let Some(observer) = &self.observer {
            let mut stats = observer.lock().unwrap();
            if let Some(page) = &page {
                stats.pages.push((page.num_rows(), last));
                if stats.arrow_types.is_empty() {
                    stats.arrow_types = page
                        .columns()
                        .iter()
                        .map(|col| col.data_type().clone())
                        .collect();
                    stats.arrow_nullable = page
                        .schema()
                        .fields()
                        .iter()
                        .map(|f| f.is_nullable())
                        .collect();
                    stats.shared_columns = (0..page.num_columns())
                        .flat_map(|i| {
                            (i + 1..page.num_columns()).filter_map(move |j| {
                                Arc::ptr_eq(page.column(i), page.column(j)).then_some((i, j))
                            })
                        })
                        .collect();
                }
            }
            stats.finishes += usize::from(output.finished);
        }
        match page {
            Some(page) => output_columns(&page),
            None => Ok(LazyBatchColumnVec::empty()),
        }
    }
}

#[async_trait]
impl<Src: BatchExecutor> BatchExecutor for ProjectionExec<Src> {
    type StorageStats = Src::StorageStats;

    fn schema(&self) -> &[FieldType] {
        &self.result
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
        let child = self.src.next_batch(scan_rows.min(32)).await;
        let result = child.is_drained.and_then(|drained| {
            self.project(&child.physical_columns, &child.logical_rows, drained)
                .map(|cols| (cols, drained))
        });
        let (columns, status) = match result {
            Ok((columns, drained)) => (columns, Ok(drained)),
            Err(e) => (LazyBatchColumnVec::empty(), Err(e)),
        };
        BatchExecuteResult {
            logical_rows: (0..columns.rows_len()).collect(),
            physical_columns: columns,
            is_drained: status,
            warnings: child.warnings,
        }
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
