// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! ENUM, SET and BIT columns. TiKV stores each value as a number. TiForth
//! reads and returns the bytes of a TiDB chunk cell: for an ENUM or a SET the
//! little-endian number and the names of its members, joined by commas
//! (`tiforth_types::TiDbEnumSet`), for a BIT its big-endian bytes.
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, ArrowPrimitiveType, BinaryArray, PrimitiveArray};
use arrow_schema::{DataType, Field};
use codec::prelude::NumberDecoder;
use tidb_query_common::{Result, error::Error};
use tidb_query_datatype::{
    FieldTypeAccessor, FieldTypeTp,
    codec::{
        batch::LazyBatchColumn,
        data_type::{ChunkedVec, ChunkedVecEnum, ChunkedVecSized, Enum, VectorValue},
        datum,
        datum_codec::{EvaluableDatumEncoder, decode_int_datum},
    },
};
use tiforth_memory::{HostMemory, ScalarLayout};
use tiforth_types::{IntegerStorage, TiDbEnumSet};
use tipb::FieldType;

use super::{
    column_values::{Cell, VARIABLE_INPUT},
    diagnostic,
};

/// How the numbers of a column are read, from its declaration.
#[derive(Clone, Copy)]
pub(crate) enum Numbered<'a> {
    Enum(&'a [String]),
    Set(&'a [String]),
    /// A BIT column of this many bytes.
    Bit(usize),
}

impl<'a> Numbered<'a> {
    /// None for a column of any other type.
    pub(crate) fn of(native: &'a FieldType) -> Option<Self> {
        let field = native.as_accessor();
        Some(match field.tp() {
            FieldTypeTp::Enum => Self::Enum(native.get_elems()),
            FieldTypeTp::Set => Self::Set(native.get_elems()),
            FieldTypeTp::Bit => Self::Bit(bit_bytes(native)),
            _ => return None,
        })
    }

    /// The number a stored datum holds.
    pub(crate) fn datum(self, stored: &[u8]) -> Result<Option<u64>> {
        let stored = match stored.split_first() {
            // The number as a var-uint inside of compact bytes
            // (`EnumDatumPayloadDecoder`).
            Some((&datum::COMPACT_BYTES_FLAG, mut payload)) => {
                payload.read_var_i64().map_err(diagnostic)?;
                Some(payload.read_var_u64().map_err(diagnostic)?)
            }
            _ => decode_int_datum(stored)?.map(|word| word as u64),
        };
        stored.map(|stored| self.number(stored)).transpose()
    }

    /// The value of a stored number, as Go reads it (`tablecodec.Unflatten`):
    /// an ENUM number past the members is the empty value 0, and a SET number
    /// with a bit past them is an error.
    pub(crate) fn number(self, stored: u64) -> Result<u64> {
        Ok(match self {
            Self::Enum(members) if stored > members.len() as u64 => 0,
            Self::Set(members) if members.len() < 64 && stored >> members.len() != 0 => {
                return Err(diagnostic(format!(
                    "invalid number {stored} for Set {members:?}"
                )));
            }
            _ => stored,
        })
    }

    /// The TiForth cell of a value.
    pub(crate) fn cell(self, number: u64) -> NumberCell<'a> {
        NumberCell {
            column: self,
            number,
        }
    }
}

/// The bytes of a BIT column's cells.
pub(crate) fn bit_bytes(native: &FieldType) -> usize {
    (native.as_accessor().flen().clamp(1, 64) as usize).div_ceil(8)
}

pub(crate) struct NumberCell<'a> {
    column: Numbered<'a>,
    number: u64,
}

const NUMBER: usize = size_of::<u64>();

impl<'a> NumberCell<'a> {
    /// The member of an ENUM value, or the members of a SET value.
    fn names(&self) -> impl Iterator<Item = &'a [u8]> + 'a {
        let number = self.number;
        let (member, set) = match self.column {
            Numbered::Enum(members) => (
                number
                    .checked_sub(1)
                    .and_then(|index| members.get(index as usize)),
                &[][..],
            ),
            Numbered::Set(members) => (None, members),
            Numbered::Bit(_) => (None, &[][..]),
        };
        let set = set.iter().zip(0..64);
        member
            .into_iter()
            .chain(set.filter_map(move |(name, bit)| (number >> bit & 1 != 0).then_some(name)))
            .map(|name| name.as_bytes())
    }
}

impl Cell for NumberCell<'_> {
    fn size(&self) -> usize {
        if let Numbered::Bit(bytes) = self.column {
            return bytes;
        }
        let names: usize = self.names().map(|name| name.len() + 1).sum();
        NUMBER + names.saturating_sub(1)
    }

    fn write(&self, cell: &mut [u8]) {
        if let Numbered::Bit(bytes) = self.column {
            cell.copy_from_slice(&self.number.to_be_bytes()[NUMBER - bytes..]);
            return;
        }
        let (number, mut rest) = cell.split_at_mut(NUMBER);
        number.copy_from_slice(&self.number.to_le_bytes());
        for (index, name) in self.names().enumerate() {
            if index > 0 {
                rest[0] = b',';
                rest = &mut rest[1..];
            }
            let (bytes, tail) = rest.split_at_mut(name.len());
            bytes.copy_from_slice(name);
            rest = tail;
        }
    }
}

/// The number of a BIT cell. A constant can have fewer bytes than its column.
pub(crate) fn bit_number(cell: &[u8]) -> Result<u64> {
    let mut number = [0; NUMBER];
    let start = NUMBER
        .checked_sub(cell.len())
        .ok_or_else(|| diagnostic("a BIT value has more than 64 bits"))?;
    number[start..].copy_from_slice(cell);
    Ok(u64::from_be_bytes(number))
}

/// The number and the names of an ENUM or a SET cell.
pub(crate) fn enum_set(cell: &[u8]) -> Result<(u64, &[u8])> {
    TiDbEnumSet::value_and_label(cell).map_err(layout)
}

/// The declared column of a Binary result that holds the cells of an ENUM, SET
/// or BIT. None for bytes.
pub(crate) fn result<'a>(native: &'a FieldType, field: &Field) -> Result<Option<Numbered<'a>>> {
    let column = Numbered::of(native);
    let named = matches!(column, Some(Numbered::Enum(_) | Numbered::Set(_)));
    if named != TiDbEnumSet::is_arrow_field(field).map_err(layout)? {
        return Err(diagnostic("unexpected ENUM or SET result"));
    }
    Ok(column)
}

fn layout(error: tiforth_types::ErrorCode) -> Error {
    diagnostic(format!("{error:?}"))
}

/// The numbers of ENUM or SET cells, as an integer column of type `to`.
pub(crate) fn numbers(cells: &BinaryArray, to: &DataType, memory: &HostMemory) -> Result<ArrayRef> {
    let storage = IntegerStorage::from_data_type(to)
        .ok_or_else(|| diagnostic("unexpected type of an ENUM or SET number"))?;
    tiforth_types::with_integer_storage!(storage, T => {
        let mut values = ScalarLayout::<<T as ArrowPrimitiveType>::Native>::try_new(cells.len(), 0)
            .and_then(|layout| layout.try_allocate(memory, VARIABLE_INPUT))
            .map_err(diagnostic)?;
        for (value, cell) in values.as_mut_slice().iter_mut().zip(cells) {
            if let Some(cell) = cell {
                *value = T::store(enum_set(cell)?.0 as i64);
            }
        }
        let nulls = cells.nulls().cloned();
        Ok(Arc::new(PrimitiveArray::<T>::new(values.freeze(), nulls)))
    })
}

/// The TiKV column of ENUM, SET or BIT results. A SET column has no decoded
/// form in TiKV: it holds the datums a scan reads.
pub(super) fn write(values: &BinaryArray, column: Numbered<'_>) -> Result<LazyBatchColumn> {
    let len = values.len();
    Ok(match column {
        Numbered::Enum(_) => {
            let mut output = ChunkedVecEnum::with_capacity(len);
            for cell in values {
                output.push(match cell {
                    Some(cell) => {
                        let (number, name) = enum_set(cell)?;
                        Some(Enum::new(name.to_vec(), number))
                    }
                    None => None,
                });
            }
            VectorValue::Enum(output).into()
        }
        Numbered::Set(_) => {
            let mut output = LazyBatchColumn::raw_with_capacity(len);
            let raw = output.mut_raw();
            let mut stored = Vec::with_capacity(1 + NUMBER);
            for cell in values {
                stored.clear();
                match cell {
                    Some(cell) => {
                        stored.write_evaluable_datum_int(enum_set(cell)?.0 as i64, true)?
                    }
                    None => stored.write_evaluable_datum_null()?,
                }
                raw.push(&stored);
            }
            output
        }
        Numbered::Bit(_) => {
            let mut output = ChunkedVecSized::with_capacity(len);
            for cell in values {
                output.push(cell.map(bit_number).transpose()?.map(|bits| bits as i64));
            }
            VectorValue::Int(output).into()
        }
    })
}

#[cfg(test)]
mod tests {
    use arrow_array::{UInt16Array, UInt64Array};
    use codec::prelude::NumberEncoder;
    use tidb_query_datatype::{
        FieldTypeFlag,
        codec::{Datum, batch::LazyBatchColumnVec},
        expr::EvalContext,
    };
    use tikv_util::memory::MemoryQuota;

    use super::*;

    fn column(tp: FieldTypeTp, flen: i32, members: &[&str]) -> FieldType {
        let mut field = FieldType::from(tp);
        field.set_flen(flen);
        field.set_elems(members.iter().map(|name| (*name).to_owned()).collect());
        field
    }

    fn cell(native: &FieldType, number: u64) -> Vec<u8> {
        let numbers = Numbered::of(native).unwrap();
        let cell = numbers.cell(numbers.number(number).unwrap());
        let mut bytes = vec![0xaa; cell.size()];
        cell.write(&mut bytes);
        bytes
    }

    fn named(number: u64, names: &str) -> Vec<u8> {
        [&number.to_le_bytes()[..], names.as_bytes()].concat()
    }

    #[test]
    fn a_cell_holds_the_number_and_the_names() {
        let e = column(FieldTypeTp::Enum, -1, &["b", "", "a"]);
        // 0 is the value of an invalid insert. Go reads a number past the
        // members the same way.
        for (number, names) in [(0, ""), (1, "b"), (2, ""), (3, "a")] {
            assert_eq!(cell(&e, number), named(number, names));
        }
        for past in [4, 65_536, u64::MAX] {
            assert_eq!(cell(&e, past), named(0, ""));
        }

        let s = column(FieldTypeTp::Set, -1, &["x", "yy", "z"]);
        for (number, names) in [(0, ""), (1, "x"), (2, "yy"), (5, "x,z"), (7, "x,yy,z")] {
            assert_eq!(cell(&s, number), named(number, names));
        }
        let error = Numbered::of(&s).unwrap().number(8).unwrap_err();
        assert!(error.to_string().contains("invalid number 8 for Set"));
        let members: Vec<_> = (0..64).map(|member| member.to_string()).collect();
        let members: Vec<_> = members.iter().map(String::as_str).collect();
        let full = column(FieldTypeTp::Set, -1, &members);
        assert_eq!(cell(&full, u64::MAX), named(u64::MAX, &members.join(",")));
        assert_eq!(cell(&full, 1 << 63), named(1 << 63, "63"));

        for (width, number, bytes) in [
            (1, 1, &[1][..]),
            (8, 0xff, &[0xff]),
            (10, 0x3ff, &[0x03, 0xff]),
            (10, 0, &[0, 0]),
            (64, u64::MAX, &[0xff; 8]),
        ] {
            let bit = column(FieldTypeTp::Bit, width, &[]);
            assert_eq!(cell(&bit, number), bytes, "BIT({width})");
            assert_eq!(bit_number(bytes).unwrap(), number);
        }
        assert!(bit_number(&[0; 9]).is_err());
        assert!(Numbered::of(&column(FieldTypeTp::LongLong, 20, &[])).is_none());
    }

    #[test]
    fn every_stored_datum_gives_the_number() {
        let e = column(FieldTypeTp::Enum, -1, &["b", "a"]);
        let numbers = Numbered::of(&e).unwrap();
        let mut ctx = EvalContext::default();
        for number in [0, 1, 2] {
            let mut compact = vec![datum::COMPACT_BYTES_FLAG];
            compact.write_var_i64(1).unwrap();
            compact.write_var_u64(number).unwrap();
            for stored in [
                datum::encode_value(&mut ctx, &[Datum::U64(number)]).unwrap(),
                datum::encode_key(&mut ctx, &[Datum::U64(number)]).unwrap(),
                compact,
            ] {
                assert_eq!(numbers.datum(&stored).unwrap(), Some(number), "{stored:?}");
            }
        }
        assert_eq!(numbers.datum(datum::DATUM_DATA_NULL).unwrap(), None);
        assert!(numbers.datum(&[datum::COMPACT_BYTES_FLAG]).is_err());
    }

    /// The TiKV column of a result encodes as the scanned column does, and the
    /// number of each value is the one that was read. TiKV has no chunk form
    /// of a SET.
    #[test]
    fn results_encode_as_the_scanned_column() {
        let mut ctx = EvalContext::default();
        // TiDB declares every BIT column unsigned.
        let mut bit = column(FieldTypeTp::Bit, 10, &[]);
        bit.set_flag(FieldTypeFlag::UNSIGNED.bits());
        let quota = Arc::new(MemoryQuota::new(1 << 20));
        let memory = crate::tiforth_memory::host_memory(quota.clone());
        for (native, values, to) in [
            (
                column(FieldTypeTp::Enum, -1, &["b", "", "a"]),
                [Some(3), None, Some(0), Some(2), Some(1)],
                Some(DataType::UInt16),
            ),
            (
                column(FieldTypeTp::Set, -1, &["x", "y"]),
                [Some(3), None, Some(0), Some(2), Some(1)],
                Some(DataType::UInt64),
            ),
            (bit, [Some(1023), None, Some(0), Some(2), Some(1)], None),
        ] {
            let schema = [native];
            let stored = Numbered::of(&schema[0]).unwrap();
            let mut scanned = LazyBatchColumn::raw_with_capacity(values.len());
            for value in values {
                let value = value.map_or(Datum::Null, Datum::U64);
                let value = datum::encode_value(&mut ctx, &[value]).unwrap();
                scanned.mut_raw().push(value);
            }
            let cells = values.map(|value| value.map(|number| cell(&schema[0], number)));
            let cells = BinaryArray::from_iter(cells);
            let written = write(&cells, stored).unwrap();

            let rows = [4, 0, 1, 2, 3];
            let [scanned, written] = [scanned, written].map(|column| {
                let mut batch = LazyBatchColumnVec::from(vec![column]);
                let mut chunk = Vec::new();
                if !matches!(stored, Numbered::Set(_)) {
                    batch
                        .encode_chunk(&rows, &[0], &schema, &mut chunk, &mut ctx)
                        .unwrap();
                }
                let mut datums = Vec::new();
                batch
                    .encode(&rows, &[0], &schema, &mut datums, &mut ctx)
                    .unwrap();
                (chunk, datum::decode(&mut &datums[..]).unwrap())
            });
            assert_eq!(scanned, written, "{schema:?}");

            let Some(to) = to else { continue };
            let read = numbers(&cells, &to, &memory).unwrap();
            assert_eq!(read.data_type(), &to);
            assert_eq!(words(&read), values);
        }
        assert_eq!(quota.in_use(), 0);
    }

    fn words(numbers: &ArrayRef) -> Vec<Option<u64>> {
        let numbers = numbers.as_any();
        match numbers.downcast_ref::<UInt16Array>() {
            Some(ordinals) => ordinals.iter().map(|n| n.map(u64::from)).collect(),
            None => numbers
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .iter()
                .collect(),
        }
    }
}
