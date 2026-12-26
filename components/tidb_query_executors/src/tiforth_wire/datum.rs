// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! TypeDefault: row-major datums (flag and payload), one per output offset
//! for each selected row of every page in order, as
//! `LazyBatchColumnVec::encode` writes them from decoded columns. A
//! streaming response always takes this form.

use tidb_query_common::Result;
use tidb_query_datatype::{codec::datum_codec::EvaluableDatumEncoder, expr::EvalContext};
use tipb::FieldType;

use super::*;

impl ResponseEncoder {
    /// Append the datums of every selected row. `ctx` is the request's: a
    /// TIMESTAMP leaves as UTC in its time zone (`Time::to_packed_u64`).
    pub(crate) fn encode_default(
        &self,
        output: &ArrowOutput,
        schema: &[FieldType],
        ctx: &mut EvalContext,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        self.check_pages(output)
            .and_then(|()| self.datums(output, schema, ctx, out))
            .map_err(|error| output.precede(error, schema))
    }

    fn datums(
        &self,
        output: &ArrowOutput,
        schema: &[FieldType],
        ctx: &mut EvalContext,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        for page in &output.pages {
            // Bind each slot the offsets read to this page once.
            let mut views: Vec<Option<View<'_>>> = self.columns.iter().map(|_| None).collect();
            for &slot in &self.offsets {
                if views[slot].is_none() {
                    if let Some(column) = &self.columns[slot] {
                        views[slot] = Some(column.view(&page.batch)?);
                    }
                }
            }
            out.reserve(page.len() * self.offsets.len() * 9);
            for row in RowIter::new(page.batch.num_rows(), page.rows()) {
                for &slot in &self.offsets {
                    if let Some(view) = &mut views[slot] {
                        view.datum(row, ctx, out)?;
                        continue;
                    }
                    // A scan slot only the response reads: its stored datum,
                    // as native copies a raw column.
                    let stored = page.stored.as_ref().ok_or_else(|| {
                        other_err!("TiForth response: no stored cells for result slot {}", slot)
                    })?;
                    let cells = stored.slot(slot).ok_or_else(|| {
                        other_err!("TiForth response: no stored cells for result slot {}", slot)
                    })?;
                    cells.write_datum(stored.first + row, &schema[slot], out)?;
                }
            }
        }
        Ok(())
    }
}

impl View<'_> {
    /// One datum as `VectorValue::encode` writes the written-back cell.
    fn datum(&mut self, row: usize, ctx: &mut EvalContext, out: &mut Vec<u8>) -> Result<()> {
        let Some(value) = self.value(row)? else {
            out.write_evaluable_datum_null()?;
            return Ok(());
        };
        match value {
            Value::Int(word) => out.write_evaluable_datum_int(word, self.column.unsigned)?,
            Value::Real(value) => out.write_evaluable_datum_real(value)?,
            Value::Decimal(value) => out.write_evaluable_datum_decimal(&value)?,
            Value::Time(value) => out.write_evaluable_datum_date_time(value, ctx)?,
            Value::Duration(value) => out.write_evaluable_datum_duration(value)?,
            Value::Bytes(value) => out.write_evaluable_datum_bytes(value)?,
            Value::Json(value) => out.write_evaluable_datum_json(value)?,
            // Go decodes these three from an unsigned datum only.
            Value::Number(number) => out.write_evaluable_datum_int(number as i64, true)?,
            Value::Vector(value) => out.write_evaluable_datum_vector_float32(value)?,
        }
        Ok(())
    }
}
