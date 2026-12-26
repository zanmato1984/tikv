// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The two stored-operand binary LOCATE calls in one native Projection.
use std::sync::Arc;

use arrow_array::ArrayRef;
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use tidb_query_datatype::{FieldTypeAccessor, FieldTypeFlag, FieldTypeTp};
use tiforth_functions::{
    scalar::{BatchResult, BoundCall, CallArg, ResultType},
    statement::StatementSettings,
};
use tiforth_host_binding::{CallMetadata, OperandNode, WireCall, WireOperand};
use tiforth_memory::HostMemory;
use tiforth_operator::{Batch, batch_rows::input_origin};
use tiforth_types::{
    BatchView, LogicalField, LogicalSchema, OccurrenceSelection, RecordBatchLayout, SqlType,
    mysql::FieldPurpose, record_batch_with_source_validity,
};
use tipb::{Expr, ExprType, FieldType, Projection, ScalarFuncSig};

use super::binary::binary_field;
use crate::{
    tiforth_bigint::{column_offset, signed_type},
    tiforth_field::wire,
};

#[cfg(feature = "testexport")]
const SIGNATURES: [&str; 2] = ["Locate2Args", "Locate3Args"];

fn operands(call: &Expr, signature: ScalarFuncSig, count: usize) -> Option<&[Expr]> {
    (call.get_tp() == ExprType::ScalarFunc
        && call.get_sig() == signature
        && call.get_val().is_empty()
        && call.get_children().len() == count)
        .then(|| call.get_children())
}

fn nullable(field: &FieldType) -> bool {
    !field.as_accessor().flag().contains(FieldTypeFlag::NOT_NULL)
}

fn start_type(field: &FieldType) -> Option<SqlType> {
    let info = field.as_accessor();
    // Only a signed MEDIUMINT with a declared width takes this path.
    // Stricter than the entry, which would accept flen -1; kept on purpose.
    if info.tp() != FieldTypeTp::Int24 || info.is_unsigned() || info.flen() < 0 {
        return None;
    }
    crate::tiforth_field::sql_type(field, FieldPurpose::InputColumn).ok()
}

/// Bind one LOCATE call of the pair as the plan states it.
fn bind_locate(
    call: &Expr,
    arguments: &[WireOperand<'_>],
    statement: &StatementSettings,
) -> Option<BoundCall> {
    crate::tiforth_resolved::bind_call(
        &WireCall {
            sig: crate::tiforth_resolved::scalar_sig(call),
            result: wire(call.get_field_type()),
            arguments,
            metadata: CallMetadata::Raw(call.get_val()),
            explicit_cast_policy: None,
            parent: None,
        },
        statement,
    )
    .ok()
}

/// The decision of the LOCATE pair: both calls bound, the outputs and the
/// operands' layout checked. [`Self::build`] builds the projection.
pub(crate) struct DualLocate {
    calls: [BoundCall; 2],
    #[cfg(feature = "testexport")]
    slots: [usize; 3],
    layout: RecordBatchLayout,
    pub(crate) outputs: [FieldType; 2],
}

/// Every refusal of the LOCATE pair. Builds nothing.
pub(crate) fn check_dual_locate(
    desc: &Projection,
    input: &[FieldType],
    statement: &StatementSettings,
) -> Option<DualLocate> {
    if desc.has_child() || !desc.get_rpn_exprs().is_empty() {
        return None;
    }
    let [two, three] = desc.get_exprs() else {
        return None;
    };
    let pair = operands(two, ScalarFuncSig::Locate2Args, 2)?;
    let args = operands(three, ScalarFuncSig::Locate3Args, 3)?;
    if pair != &args[..2] {
        return None;
    }
    let slots = [
        column_offset(&args[0])?,
        column_offset(&args[1])?,
        column_offset(&args[2])?,
    ];
    let native = [
        input.get(slots[0])?,
        input.get(slots[1])?,
        input.get(slots[2])?,
    ];
    let declared = [
        args[0].get_field_type(),
        args[1].get_field_type(),
        args[2].get_field_type(),
    ];
    let binary = binary_field(native[0])?;
    if (0..2).any(|i| {
        binary_field(native[i]) != Some(binary)
            || binary_field(declared[i]) != Some(binary)
            || native[i].get_flen() != declared[i].get_flen()
    }) || (0..3).any(|i| nullable(native[i]) != nullable(declared[i]))
        || slots[0] == slots[1]
    {
        return None;
    }
    let start = start_type(native[2])?;
    if start_type(declared[2])? != start {
        return None;
    }
    let (bytes, _) = binary;
    let types = [bytes, bytes, start];
    let arguments = std::array::from_fn::<_, 3, _>(|i| ResultType {
        sql_type: types[i],
        nullable: nullable(native[i]),
    });
    // The shared binding derives LOCATE's collation from each call's
    // declared evaluation collation; the output gate below requires it to be
    // the haystack's.
    let wire_arguments: [WireOperand<'_>; 3] = std::array::from_fn(|i| WireOperand {
        bound: arguments[i],
        // Each operand is a scan column on TiKV's data path.
        layout: crate::tiforth_resolved::host_binding().column_layout(&wire(native[i])),
        declared: wire(declared[i]),
        node: OperandNode::Column,
    });
    let calls = [
        bind_locate(two, &wire_arguments[..2], statement)?,
        bind_locate(three, &wire_arguments, statement)?,
    ];
    if calls.iter().any(|call| !call.supports_batch()) {
        return None;
    }
    let outputs = [two.get_field_type(), three.get_field_type()];
    for (field, call) in outputs.into_iter().zip(&calls) {
        let (ty, is_nullable) = signed_type(field)?;
        if call.result_type().sql_type != ty
            || call.result_type().nullable != is_nullable
            || field.get_decimal() != 0
            || !field.as_accessor().flag().contains(FieldTypeFlag::BINARY)
            || field.get_charset() != "binary"
            || field.get_collate() != native[0].get_collate()
        {
            return None;
        }
    }
    // The operands' layout; TiForth reads no input name.
    let fields: [LogicalField<'_>; 3] = std::array::from_fn(|i| LogicalField {
        id: slots[i] as u64,
        name: "",
        sql_type: types[i],
        nullable: arguments[i].nullable,
    });
    let layout = RecordBatchLayout::new(LogicalSchema::new(&fields).ok()?);
    Some(DualLocate {
        calls,
        #[cfg(feature = "testexport")]
        slots,
        layout,
        outputs: outputs.map(Clone::clone),
    })
}

impl DualLocate {
    /// The three operands, as the second call names them.
    pub(crate) fn operands(desc: &Projection) -> &[Expr] {
        desc.get_exprs()[1].get_children()
    }

    /// The fields of its result pages.
    pub(crate) fn output_schema(&self) -> SchemaRef {
        let field = |field| Field::new("", DataType::Int64, nullable(field));
        Arc::new(Schema::new(
            self.outputs.iter().map(field).collect::<Vec<_>>(),
        ))
    }

    pub(crate) fn build(
        self,
        output: SchemaRef,
        memory: HostMemory,
        #[cfg(feature = "testexport")] observer: Option<crate::tiforth_projection_test::Observer>,
    ) -> DualProjection {
        #[cfg(feature = "testexport")]
        if let Some(watch) = &observer {
            watch.lock().unwrap().locate_binds += self.calls.len();
        }
        DualProjection {
            calls: self.calls,
            #[cfg(feature = "testexport")]
            slots: self.slots,
            layout: self.layout,
            output,
            memory,
            #[cfg(feature = "testexport")]
            observer,
        }
    }
}

pub(crate) struct DualProjection {
    calls: [BoundCall; 2],
    #[cfg(feature = "testexport")]
    slots: [usize; 3],
    layout: RecordBatchLayout,
    output: SchemaRef,
    memory: HostMemory,
    #[cfg(feature = "testexport")]
    observer: Option<crate::tiforth_projection_test::Observer>,
}

impl DualProjection {
    fn evaluate<'a, const N: usize>(
        &self,
        index: usize,
        input: BatchView<'a>,
        args: [CallArg<'a, 'a>; N],
    ) -> Result<ArrayRef, ArrowError> {
        let call = &self.calls[index];
        #[cfg(feature = "testexport")]
        let actual_slots = self.observer.as_ref().map(|_| {
            args.iter()
                .map(|arg| match arg {
                    CallArg::Column(slot) => self.slots[*slot],
                    _ => unreachable!("dual LOCATE binds stored operands"),
                })
                .collect()
        });
        let (output, stop) = call
            .invoke_batch(
                input,
                args,
                &self.memory,
                0,
                OccurrenceSelection::all(input.len()),
                None,
            )
            .map_err(|e| ArrowError::ComputeError(format!("{e:?}")))?;
        if let Some((_, error)) = stop {
            let error = tiforth_functions::scalar::InvocationError::from(error);
            return Err(ArrowError::ComputeError(format!("{error:?}")));
        }
        let BatchResult::Dense(array) = output else {
            return Err(ArrowError::ComputeError(
                "expected dense binary LOCATE output".into(),
            ));
        };
        #[cfg(feature = "testexport")]
        if let (Some(watch), Some(actual_slots)) = (&self.observer, actual_slots) {
            watch.lock().unwrap().locate_calls.push((
                SIGNATURES[index].to_owned(),
                std::ptr::from_ref(call) as usize,
                actual_slots,
                input.len(),
            ));
        }
        Ok(array)
    }

    /// The results of a page whose columns are the operands.
    pub(crate) fn project(&self, input: &Batch) -> Result<Batch, ArrowError> {
        let origin = input_origin(input, &self.memory)?;
        let columns = self
            .layout
            .with_rows_view(input.page(), input.rows(), |view| {
                let two = self.evaluate(0, view, [CallArg::Column(0), CallArg::Column(1)])?;
                let three = self.evaluate(
                    1,
                    view,
                    [CallArg::Column(0), CallArg::Column(1), CallArg::Column(2)],
                )?;
                Ok::<_, ArrowError>(vec![two, three])
            })
            .map_err(|e| ArrowError::SchemaError(e.to_string()))??;
        let result = record_batch_with_source_validity(&self.output, columns, input.len())?;
        Ok(Batch::all(Arc::new(result))
            .with_origin(origin)
            .map_err(|e| ArrowError::ComputeError(e.to_string()))?
            .with_deferred_error(input.deferred_error().cloned()))
    }
}
