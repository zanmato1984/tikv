// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! A split is local to a physical column. Keep the BP source unit equal
//! to the native batch even when an Arrow offset forces smaller pages.

use tiforth_memory::{AdmittedScalars, HostVec};
use tiforth_pipeline::types::DeferredError;

use super::*;

pub(super) enum Read {
    One(Batch),
    Split(Box<Split>),
}

pub(super) struct Split {
    original: Batch,
    pages: HostVec<(usize, Batch)>,
    base: usize,
    resume: bool,
    selected: Option<AdmittedScalars<u32>>,
    count: usize,
    raise: Option<DeferredError>,
}

pub(super) fn index(rows: &RecordBatchRows, at: usize) -> usize {
    match rows {
        RecordBatchRows::All => at,
        RecordBatchRows::Slice { offset, .. } => offset + at,
        RecordBatchRows::Gather(ids) => ids.value(at) as usize,
    }
}

fn indices(n: usize, memory: &HostMemory) -> Result<AdmittedScalars<u32>> {
    ScalarLayout::<u32>::try_new(n, 0)
        .and_then(|layout| layout.try_allocate(memory, SiteId::host(0x4b04)))
        .map_err(diagnostic)
}

impl Split {
    pub(super) fn new(
        source: &mut SourceBatch,
        view: &View,
        input: &Batch,
        selection: bool,
    ) -> Result<Read> {
        let mut pages = HostVec::new(source.memory.clone(), SiteId::host(0x4b04), 0);
        let mut visit = 0;
        while visit < input.len() {
            let direct = source.direct.as_ref().expect("split scan");
            let ranges = direct.ranges();
            let row = source.physical[index(input.rows(), visit)];
            let part = ranges.partition_point(|&(start, _)| start <= row) - 1;
            let (start, len) = ranges[part];
            let base = source.physical.partition_point(|&r| r < start);
            let end = source.physical.partition_point(|&r| r < start + len);
            let first = visit;
            while visit < input.len() && (base..end).contains(&index(input.rows(), visit)) {
                visit += 1;
            }
            let count = visit - first;
            let rows = if matches!(input.rows(), RecordBatchRows::Gather(_)) {
                let mut ids = indices(count, &source.memory)?;
                for (j, id) in ids.as_mut_slice().iter_mut().enumerate() {
                    *id =
                        u32::try_from(index(input.rows(), first + j) - base).map_err(diagnostic)?;
                }
                RecordBatchRows::Gather(arrow_array::UInt32Array::new(ids.freeze(), None))
            } else {
                RecordBatchRows::Slice {
                    offset: index(input.rows(), first) - base,
                    len: count,
                }
            };
            let arrays = view
                .slots
                .iter()
                .map(|&i| {
                    if let Some(c) = &source.ready[i] {
                        return Ok(c.slice(base, end - base));
                    }
                    direct.read(
                        source.inputs.slots[i],
                        &source.physical[base..end],
                        source.fields.field(i).data_type(),
                        &source.memory,
                    )
                })
                .collect::<Result<_>>()?;
            let part = source.input_page(view, arrays, base, end - base)?;
            let mut batch = Batch::new(part, rows)
                .and_then(|b| {
                    b.with_origin(if selection {
                        Origin::Input
                    } else {
                        Origin::Detached
                    })
                })
                .map_err(|e| diagnostic(format!("{e:?}")))?;
            if visit == input.len() {
                batch = batch.with_deferred_error(input.deferred_error().cloned());
            }
            pages.try_push((base, batch)).map_err(diagnostic)?;
        }
        pages.reverse();
        let selected = selection
            .then(|| indices(input.len(), &source.memory))
            .transpose()?;
        Ok(Read::Split(Box::new(Self {
            original: input.clone(),
            pages,
            base: 0,
            resume: false,
            selected,
            count: 0,
            raise: None,
        })))
    }

    fn finish(&mut self, error: Option<DeferredError>, more: bool) -> Output {
        if self.count == 0 {
            return Ok(OpOutput::PipeSinkNeedsMore);
        }
        let rows = self
            .selected
            .take()
            .expect("split selection")
            .freeze()
            .slice(0, self.count);
        let batch = self
            .original
            .with_rows(RecordBatchRows::Gather(arrow_array::UInt32Array::new(
                rows, None,
            )))
            .and_then(|b| b.with_origin(Origin::Input))
            .map_err(|e| invalid(&format!("{e:?}")))?
            .with_deferred_error(error);
        Ok(if more {
            OpOutput::SourcePipeHasMore(batch)
        } else {
            OpOutput::PipeEven(batch)
        })
    }

    pub(super) fn step(&mut self, stage: &Stage, ctx: &Context, task: usize) -> Output {
        if let Some(error) = self.raise.take() {
            return if error.is_settled() {
                Ok(OpOutput::PipeSinkNeedsMore)
            } else {
                Err(error.take())
            };
        }
        loop {
            let input = if self.resume {
                None
            } else if let Some((base, batch)) = self.pages.pop() {
                self.base = base;
                Some(batch)
            } else {
                return self.finish(self.original.deferred_error().cloned(), false);
            };
            #[cfg(feature = "testexport")]
            if let Some(batch) = &input {
                stage.observe_input(task, batch);
            }
            let output = match stage.pipe.pipe(ctx, task, input) {
                Ok(output) => output,
                Err(e) if self.count > 0 => {
                    let error = DeferredError::new(e);
                    self.raise = Some(error.clone());
                    return self.finish(Some(error), true);
                }
                Err(e) => return Err(e),
            };
            self.resume = matches!(
                output,
                OpOutput::Blocked(_) | OpOutput::SourcePipeHasMore(_)
            );
            let more = self.resume;
            match output {
                OpOutput::PipeSinkNeedsMore => continue,
                OpOutput::PipeEven(batch) | OpOutput::SourcePipeHasMore(batch) => {
                    let Some(selected) = &mut self.selected else {
                        return Ok(if more || !self.pages.is_empty() {
                            OpOutput::SourcePipeHasMore(batch)
                        } else {
                            OpOutput::PipeEven(batch)
                        });
                    };
                    let rows = tiforth_operator::batch_rows::input_rows(&batch, &stage.memory)?
                        .ok_or_else(|| invalid("split Selection lost its input rows"))?;
                    for j in 0..batch.len() {
                        selected.as_mut_slice()[self.count] =
                            u32::try_from(self.base + index(&rows, j))
                                .map_err(|_| invalid("split row overflow"))?;
                        self.count += 1;
                    }
                    if more {
                        // The row handoff suspends after the last successful
                        // prefix to raise its own deferred error.
                        self.pages.truncate(0);
                        return self.finish(batch.deferred_error().cloned(), true);
                    }
                }
                other => return Ok(other),
            }
        }
    }
}
