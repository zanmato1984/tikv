// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The admitted binary LOCATE always has one scan, one project-expressions and
//! one sink. Compile that topology once per task count. Every opening creates
//! its own execution state and expression.
use std::{
    num::NonZeroUsize,
    sync::{Arc, OnceLock},
};

use arrow_schema::ArrowError;
use broken_pipeline::{
    CompileError, PipeOperator, Pipeline, PipelineChannel, PipelineExec, PipelineTypes,
    SinkOperator, SourceOperator, TaskContext, compile,
};
use tiforth_operator::projection::Projection as ProjectionOperator;
use tiforth_pipeline::types::{Batch, Page};

use super::{Delivery, Driver, Input, MAX_TASKS, Output, Sink, context};

pub(crate) enum LocateTypes {}

impl PipelineTypes for LocateTypes {
    type Batch = Batch;
    type Error = ArrowError;
    type Context = Invocation;

    /// As `TiForthTypes`: a protocol violation fails the request.
    fn protocol_error(message: &str) -> Option<ArrowError> {
        Some(ArrowError::InvalidArgumentError(format!(
            "operator protocol violation: {message}"
        )))
    }
}

pub(crate) struct Invocation {
    source: Input,
    expression: ProjectionOperator<LocateTypes>,
    sink: Sink,
}

// The graph owns only these stateless operators. Its callbacks always receive
// the driving request's context, including when the scan wakes a parked task.
struct Operators;

impl SourceOperator<LocateTypes> for Operators {
    fn name(&self) -> &str {
        "TiKV scan"
    }
    fn source(&self, ctx: &TaskContext<LocateTypes>, _: usize) -> Output {
        ctx.context().source.next(ctx)
    }
}

impl PipeOperator<LocateTypes> for Operators {
    fn name(&self) -> &str {
        "projection"
    }
    fn pipe(&self, ctx: &TaskContext<LocateTypes>, task: usize, input: Option<Batch>) -> Output {
        ctx.context().expression.pipe(ctx, task, input)
    }
}

impl SinkOperator<LocateTypes> for Operators {
    fn name(&self) -> &str {
        "TiKV result"
    }
    fn sink(&self, ctx: &TaskContext<LocateTypes>, _: usize, page: Option<Batch>) -> Output {
        ctx.context().sink.accept(page)
    }
}

type Topology = Result<PipelineExec<LocateTypes>, CompileError>;

static TOPOLOGIES: [OnceLock<Topology>; MAX_TASKS] = [const { OnceLock::new() }; MAX_TASKS];

fn topology(tasks: NonZeroUsize) -> Result<&'static PipelineExec<LocateTypes>, ArrowError> {
    let compiled = TOPOLOGIES
        .get(tasks.get() - 1)
        .ok_or_else(|| ArrowError::InvalidArgumentError(format!("{tasks} TiForth tasks")))?
        .get_or_init(|| {
            let ops = Arc::new(Operators);
            compile(
                &Pipeline::new(
                    "TiKV binary LOCATE",
                    vec![PipelineChannel::new(ops.clone(), vec![ops.clone()])],
                    ops,
                ),
                tasks.get(),
            )
        });
    compiled.as_ref().map_err(|e| {
        ArrowError::InvalidArgumentError(format!("BP rejected the TiKV LOCATE topology: {e}"))
    })
}

pub(crate) struct LocateFragment {
    context: TaskContext<LocateTypes>,
    driver: Driver<LocateTypes>,
}

impl LocateFragment {
    pub(crate) fn new(
        expression: ProjectionOperator<LocateTypes>,
        tasks: NonZeroUsize,
    ) -> Result<Self, ArrowError> {
        let topology = topology(tasks)?;
        Ok(Self {
            context: context(Invocation {
                source: Input::default(),
                expression,
                sink: Sink::default(),
            }),
            driver: Driver::new(topology),
        })
    }

    pub(crate) fn push(&mut self, page: Option<Page>, last: bool) -> Result<Delivery, ArrowError> {
        let invocation = self.context.context();
        self.driver.push(
            &self.context,
            &invocation.source,
            &invocation.sink,
            page,
            last,
        )
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{ArrayRef, BinaryArray, Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use tidb_query_datatype::FieldTypeTp;
    use tiforth_collation::{Collation, CollationMode};
    use tiforth_functions::scalar::ResultType;
    use tiforth_host_binding::{CallMetadata, ConstantKind, OperandNode, WireCall, WireOperand};
    use tiforth_memory::HostMemory;
    use tiforth_operator::expression_step::ExpressionSchedule;
    use tiforth_types::{LogicalField, LogicalSchema, SqlKind, SqlType};
    use tikv_util::memory::MemoryQuota;

    use super::*;

    fn open(needle: &[u8], quota: &Arc<MemoryQuota>) -> LocateFragment {
        open_with_schedule(
            needle,
            crate::tiforth_memory::host_memory(quota.clone()),
            ExpressionSchedule::default(),
        )
    }

    fn open_with_schedule(
        needle: &[u8],
        memory: HostMemory,
        schedule: ExpressionSchedule,
    ) -> LocateFragment {
        let collation = Collation::semantics(63, CollationMode::New).unwrap();
        let ty = SqlType::new(SqlKind::Binary(collation)).unwrap();
        let field = [LogicalField {
            id: 7,
            name: "haystack",
            sql_type: ty,
            nullable: false,
        }];
        let schema = LogicalSchema::new(&field).unwrap();
        let arg = ResultType {
            sql_type: ty,
            nullable: false,
        };
        // LOCATE(binary literal, VARBINARY NOT NULL column) under the new
        // collation framework, as TiDB serializes it.
        let mut bytes = tipb::FieldType::default();
        bytes.set_tp(FieldTypeTp::VarString as i32);
        bytes.set_flag(1 | 128); // NOT NULL, BINARY
        bytes.set_collate(-63);
        bytes.set_charset("binary".into());
        let mut result = tipb::FieldType::default();
        result.set_tp(FieldTypeTp::LongLong as i32);
        result.set_collate(-63);
        result.set_charset("binary".into());
        let operands = [
            WireOperand {
                bound: arg,
                layout: Default::default(),
                declared: crate::tiforth_field::wire(&bytes),
                node: OperandNode::Constant(ConstantKind::Other),
            },
            WireOperand {
                bound: arg,
                layout: crate::tiforth_resolved::host_binding()
                    .column_layout(&crate::tiforth_field::wire(&bytes)),
                declared: crate::tiforth_field::wire(&bytes),
                node: OperandNode::Column,
            },
        ];
        let statement = crate::tiforth_resolved::statement_settings(
            &tidb_query_datatype::expr::EvalConfig::default(),
        )
        .unwrap();
        let bound = crate::tiforth_resolved::bind_call(
            &WireCall {
                sig: tiforth_host_binding::ScalarSig::LOCATE2_ARGS,
                result: crate::tiforth_field::wire(&result),
                arguments: &operands,
                metadata: CallMetadata::NONE,
                explicit_cast_policy: None,
                parent: None,
            },
            &statement,
        )
        .unwrap();
        let expression = crate::tiforth_projection::locate_projection(
            bound,
            arg,
            needle.to_vec(),
            schema,
            memory,
            schedule,
            crate::tiforth_field::wire(&result).declared_nullable(),
        )
        .unwrap();
        LocateFragment::new(expression, std::num::NonZeroUsize::MIN).expect("valid LOCATE topology")
    }

    fn input(hay: &[u8]) -> Page {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "haystack",
            DataType::Binary,
            false,
        )]));
        let column = Arc::new(BinaryArray::from_vec(vec![hay])) as ArrayRef;
        Arc::new(RecordBatch::try_new(schema, vec![column]).unwrap())
    }

    fn value(delivery: &Delivery) -> i64 {
        let [batch] = delivery.pages.as_slice() else {
            panic!("expected one BP output");
        };
        batch
            .page()
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0)
    }

    fn haystacks() -> Page {
        let haystacks: Vec<&[u8]> = vec![
            b"ba", b"ab", b"bb", b"abc", b"", b"ab", b"caa", b"zzz", b"ab", b"aba", b"ba",
        ];
        let schema = Arc::new(Schema::new(vec![Field::new(
            "haystack",
            DataType::Binary,
            false,
        )]));
        Arc::new(
            RecordBatch::try_new(schema, vec![Arc::new(BinaryArray::from_vec(haystacks))]).unwrap(),
        )
    }

    fn mini_batches(rows: Option<usize>) -> ExpressionSchedule {
        ExpressionSchedule {
            mini_batch_rows: rows.and_then(std::num::NonZeroUsize::new),
            ..ExpressionSchedule::default()
        }
    }

    // Under default and mini-batched scheduling the whole input page yields one
    // native output page, and every charged byte is returned.
    #[cfg(feature = "testexport")]
    #[test]
    fn prepared_locate_minibatches_keep_one_native_page() {
        let input = haystacks();
        for rows in [None, Some(3)] {
            let quota = Arc::new(MemoryQuota::new(1 << 20));
            let memory = crate::tiforth_memory::host_memory(quota.clone());
            let mut fragment = open_with_schedule(b"a", memory, mini_batches(rows));
            let delivered = fragment.push(Some(input.clone()), true).unwrap();
            let [page] = delivered.pages.as_slice() else {
                panic!("expected exactly one native output page");
            };
            assert_eq!(
                page.page()
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .values()
                    .as_ref(),
                &[2_i64, 1, 0, 1, 0, 1, 2, 0, 1, 1, 2],
            );
            assert!(delivered.finished);
            drop((delivered, fragment));
            assert_eq!(quota.in_use(), 0);
        }
    }

    // Rebinding the LOCATE needle: one bound call serves two requests with
    // different needles on the same column. Each execution reads only its own
    // runtime parameter, under default and mini-batched scheduling, also when
    // the two requests alternate pages.
    #[test]
    fn rebound_locate_needles_keep_their_own_parameter() {
        let input = haystacks();
        let positions = |pages: &[Batch]| -> Vec<i64> {
            pages
                .iter()
                .flat_map(|page| {
                    let values = page
                        .page()
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    values.values().to_vec()
                })
                .collect()
        };
        let a = [2_i64, 1, 0, 1, 0, 1, 2, 0, 1, 1, 2];
        let b = [1_i64, 2, 1, 2, 0, 2, 0, 0, 2, 2, 1];
        for rows in [None, Some(3)] {
            let quota = Arc::new(MemoryQuota::new(1 << 20));
            let memory = || crate::tiforth_memory::host_memory(quota.clone());
            let mut first = open_with_schedule(b"a", memory(), mini_batches(rows));
            let mut second = open_with_schedule(b"b", memory(), mini_batches(rows));
            assert_eq!(
                positions(&first.push(Some(input.clone()), false).unwrap().pages),
                a
            );
            assert_eq!(
                positions(&second.push(Some(input.clone()), false).unwrap().pages),
                b
            );
            assert_eq!(
                positions(&first.push(Some(input.clone()), true).unwrap().pages),
                a
            );
            assert_eq!(
                positions(&second.push(Some(input.clone()), true).unwrap().pages),
                b
            );
            drop((first, second));
            assert_eq!(quota.in_use(), 0);
        }
    }

    #[test]
    fn parked_locate_keeps_its_literal_and_survives_a_sibling_quota_error() {
        let quota_a = Arc::new(MemoryQuota::new(8192));
        let quota_b = Arc::new(MemoryQuota::new(8192));
        let denied = Arc::new(MemoryQuota::new(0));
        let mut a = open(b"a", &quota_a);
        let mut b = open(b"b", &quota_b);
        let first = a.push(Some(input(b"ba")), false).unwrap();
        assert_eq!(value(&first), 2);
        assert!(quota_a.in_use() > 0);
        drop(first);
        assert_eq!(quota_a.in_use(), 0);
        assert!(open(b"z", &denied).push(Some(input(b"z")), true).is_err());
        assert_eq!(denied.in_use(), 0);
        assert_eq!(value(&b.push(Some(input(b"ba")), true).unwrap()), 1);
        assert_eq!(quota_b.in_use(), 0);
        assert!(a.push(None, false).unwrap().pages.is_empty());
        let last = a.push(Some(input(b"ab")), true).unwrap();
        assert_eq!(value(&last), 1);
        #[cfg(feature = "testexport")]
        assert!(last.finished && last.resumed);
        drop(last);
        assert_eq!(quota_a.in_use(), 0);
    }
}
