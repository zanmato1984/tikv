// Copyright 2019 TiKV Project Authors. Licensed under Apache-2.0.

//! A compatible layer for converting V2 row datum into V1 row datum.

use codec::{number::NumberCodec, prelude::BufferWriter};

use crate::{
    FieldTypeAccessor, FieldTypeTp,
    codec::{Error, Result, datum, datum_codec::DatumFlagAndPayloadEncoder},
};

#[inline]
pub fn decode_v2_u64(v: &[u8]) -> Result<u64> {
    // See `decodeInt` in TiDB.
    match v.len() {
        1 => Ok(u64::from(v[0])),
        2 => Ok(u64::from(NumberCodec::decode_u16_le(v))),
        4 => Ok(u64::from(NumberCodec::decode_u32_le(v))),
        8 => Ok(NumberCodec::decode_u64_le(v)),
        _ => Err(Error::InvalidDataType(
            "Failed to decode row v2 data as u64".to_owned(),
        )),
    }
}

#[inline]
pub fn decode_v2_i64(v: &[u8]) -> Result<i64> {
    // See `decodeUint` in TiDB.
    match v.len() {
        1 => Ok(i64::from(v[0] as i8)),
        2 => Ok(i64::from(NumberCodec::decode_u16_le(v) as i16)),
        4 => Ok(i64::from(NumberCodec::decode_u32_le(v) as i32)),
        8 => Ok(NumberCodec::decode_u64_le(v) as i64),
        _ => Err(Error::InvalidDataType(
            "Failed to decode row v2 data as i64".to_owned(),
        )),
    }
}

/// The 64-bit word of a row v2 integer payload, as `write_v2_as_datum`
/// followed by `decode_int_datum` produces it: signed kinds and YEAR are
/// sign-extended, unsigned kinds, ENUM, BIT and SET are zero-extended and
/// reinterpreted. A BIGINT payload keeps only its first eight bytes (see
/// `write_v2_as_datum`). Returns `None` for a field type that is not stored as
/// an integer word.
#[inline]
pub fn decode_v2_int_word(src: &[u8], ft: &dyn FieldTypeAccessor) -> Option<Result<i64>> {
    match ft.tp() {
        FieldTypeTp::LongLong => {
            let src = src.get(..8).unwrap_or(src);
            Some(if ft.is_unsigned() {
                decode_v2_u64(src).map(|v| v as i64)
            } else {
                decode_v2_i64(src)
            })
        }
        FieldTypeTp::Tiny | FieldTypeTp::Short | FieldTypeTp::Int24 | FieldTypeTp::Long => {
            Some(if ft.is_unsigned() {
                decode_v2_u64(src).map(|v| v as i64)
            } else {
                decode_v2_i64(src)
            })
        }
        FieldTypeTp::Enum | FieldTypeTp::Bit | FieldTypeTp::Set => {
            Some(decode_v2_u64(src).map(|v| v as i64))
        }
        FieldTypeTp::Year => Some(decode_v2_i64(src)),
        _ => None,
    }
}

pub trait V1CompatibleEncoder: DatumFlagAndPayloadEncoder {
    /// Read a legacy bytes/float cell through the V2 BIGINT representation
    /// produced by TiDB's old-row encoder. Unknown widths keep their original
    /// tagged form so the native consumer retains its existing error order.
    fn write_legacy_bigint_datum(&mut self, raw: &[u8], ft: &dyn FieldTypeAccessor) -> Result<()> {
        use codec::prelude::NumberDecoder;

        let Some((tag, mut src)) = raw.split_first() else {
            return Ok(());
        };
        if ft.tp() != FieldTypeTp::LongLong {
            return Ok(self.write_bytes(raw)?);
        }
        let owned;
        let float;
        let payload = match *tag {
            datum::COMPACT_BYTES_FLAG => match src.read_var_i64() {
                Ok(length) if usize::try_from(length).ok() == Some(src.len()) => src,
                _ => return Ok(self.write_bytes(raw)?),
            },
            datum::BYTES_FLAG => match crate::codec::datum_codec::decode_bytes_datum(raw) {
                Ok(Some(decoded)) => {
                    owned = decoded;
                    owned.as_slice()
                }
                _ => return Ok(self.write_bytes(raw)?),
            },
            datum::FLOAT_FLAG if src.len() == 8 => {
                // Go rowcodec encodes the decoded float with codec.EncodeFloat;
                // its sign comparison also determines the encoding of -0 and NaN.
                let number = NumberCodec::decode_f64(src);
                let bits = if number >= 0.0 {
                    number.to_bits() | (1 << 63)
                } else {
                    !number.to_bits()
                };
                float = bits.to_be_bytes();
                &float
            }
            _ => return Ok(self.write_bytes(raw)?),
        };
        if matches!(payload.len(), 1 | 2 | 4) || payload.len() >= 8 {
            self.write_v2_as_datum(payload, ft)
        } else {
            Ok(self.write_bytes(raw)?)
        }
    }

    fn write_v2_as_datum_i64(&mut self, src: &[u8]) -> Result<()> {
        self.write_datum_i64(decode_v2_i64(src)?)
    }

    fn write_v2_as_datum_u64(&mut self, src: &[u8]) -> Result<()> {
        self.write_datum_u64(decode_v2_u64(src)?)
    }

    fn write_v2_as_datum_duration(&mut self, src: &[u8]) -> Result<()> {
        self.write_u8(datum::DURATION_FLAG)?;
        self.write_datum_payload_i64(decode_v2_i64(src)?)
    }

    fn write_v2_as_datum(&mut self, src: &[u8], ft: &dyn FieldTypeAccessor) -> Result<()> {
        // Go rowcodec.decodeInt/decodeUint read the first eight little-endian
        // bytes of a full-width BIGINT. Old-row conversion may leave trailing
        // payload bytes in the field. Keep the strict short-width checks and
        // the decoding contracts of every other field type.
        let src = if ft.tp() == FieldTypeTp::LongLong {
            src.get(..8).unwrap_or(src)
        } else {
            src
        };
        // See `fieldType2Flag.go` in TiDB.
        match ft.tp() {
            FieldTypeTp::Tiny
            | FieldTypeTp::Short
            | FieldTypeTp::Int24
            | FieldTypeTp::Long
            | FieldTypeTp::LongLong => {
                if ft.is_unsigned() {
                    self.write_v2_as_datum_u64(src)?;
                } else {
                    self.write_v2_as_datum_i64(src)?;
                }
            }
            FieldTypeTp::Float | FieldTypeTp::Double => {
                self.write_u8(datum::FLOAT_FLAG)?;
                // Copy datum payload as it is
                self.write_bytes(src)?;
            }
            FieldTypeTp::VarChar
            | FieldTypeTp::VarString
            | FieldTypeTp::String
            | FieldTypeTp::Geometry
            | FieldTypeTp::TinyBlob
            | FieldTypeTp::MediumBlob
            | FieldTypeTp::LongBlob
            | FieldTypeTp::Blob => {
                self.write_datum_compact_bytes(src)?;
            }
            FieldTypeTp::Date
            | FieldTypeTp::DateTime
            | FieldTypeTp::Timestamp
            | FieldTypeTp::Enum
            | FieldTypeTp::Bit
            | FieldTypeTp::Set => {
                self.write_v2_as_datum_u64(src)?;
            }
            FieldTypeTp::Year => {
                self.write_v2_as_datum_i64(src)?;
            }
            FieldTypeTp::Duration => {
                // This implementation is different from TiDB. TiDB encodes v2 duration into v1
                // with datum flag VarInt, but we will encode with datum flag Duration, since
                // Duration datum flag results in fixed-length datum payload, which is faster
                // to encode and decode.
                self.write_v2_as_datum_duration(src)?;
            }
            FieldTypeTp::NewDecimal => {
                self.write_u8(datum::DECIMAL_FLAG)?;
                // Copy datum payload as it is
                self.write_bytes(src)?;
            }
            FieldTypeTp::Json => {
                self.write_u8(datum::JSON_FLAG)?;
                // Copy datum payload as it is
                self.write_bytes(src)?;
            }
            FieldTypeTp::TiDbVectorFloat32 => {
                self.write_u8(datum::VECTOR_FLOAT32_FLAG)?;
                self.write_bytes(src)?;
            }
            FieldTypeTp::Null => {
                self.write_u8(datum::NIL_FLAG)?;
            }
            fp => {
                return Err(Error::InvalidDataType(format!(
                    "Unsupported FieldType {:?}",
                    fp
                )));
            }
        }
        Ok(())
    }

    /// The datum [`write_v2_as_datum`](Self::write_v2_as_datum) writes for a
    /// row v2 integer, date or time payload, from the 64-bit word that
    /// payload holds: `decode_v2_u64` (reinterpreted) for an unsigned
    /// integer, DATE, DATETIME, TIMESTAMP, ENUM, BIT and SET, `decode_v2_i64`
    /// for a signed integer, YEAR and TIME. A caller that has already
    /// decoded the payload to check it writes the same bytes without
    /// decoding it again.
    fn write_v2_word_as_datum(&mut self, word: i64, ft: &dyn FieldTypeAccessor) -> Result<()> {
        match ft.tp() {
            FieldTypeTp::Tiny
            | FieldTypeTp::Short
            | FieldTypeTp::Int24
            | FieldTypeTp::Long
            | FieldTypeTp::LongLong => {
                if ft.is_unsigned() {
                    self.write_datum_u64(word as u64)
                } else {
                    self.write_datum_i64(word)
                }
            }
            FieldTypeTp::Date
            | FieldTypeTp::DateTime
            | FieldTypeTp::Timestamp
            | FieldTypeTp::Enum
            | FieldTypeTp::Bit
            | FieldTypeTp::Set => self.write_datum_u64(word as u64),
            FieldTypeTp::Year => self.write_datum_i64(word),
            FieldTypeTp::Duration => {
                self.write_u8(datum::DURATION_FLAG)?;
                self.write_datum_payload_i64(word)
            }
            fp => Err(Error::InvalidDataType(format!(
                "Unsupported FieldType {:?} for a row v2 word",
                fp
            ))),
        }
    }
}

impl<T: BufferWriter> V1CompatibleEncoder for T {}

/// These tests mainly focus on transfer the v2 encoding to v1-compatible
/// encoding.
///
/// The test path is:
/// - Encode value using v2
/// - Use `V1CompatibleEncoder` to transfer the encoded bytes from v2 to
///   v1-compatible
/// - Use `RawDatumDecoder` decode the encoded bytes, check the result.
///
/// Note: a value encoded using v2 then transfer to v1-compatible encoding, is
/// not always equals the encoded-bytes using v1 directly.
#[cfg(test)]
mod tests {
    use super::{
        super::encoder_for_test::{Column, ScalarValueEncoder},
        V1CompatibleEncoder,
    };
    use crate::{
        FieldTypeTp,
        codec::{data_type::*, datum_codec::RawDatumDecoder},
        expr::EvalContext,
    };

    fn encode_to_v1_compatible(ctx: &mut EvalContext, col: &Column) -> Vec<u8> {
        let mut buf_v2 = vec![];
        buf_v2.write_value(ctx, col).unwrap();
        let mut buf_v1 = vec![];
        buf_v1.write_v2_as_datum(&buf_v2, col.ft()).unwrap();
        buf_v1
    }

    /// `decode_v2_int_word` returns the word `write_v2_as_datum` followed by
    /// `decode_int_datum` produces, and the same error, for every integer
    /// word kind and payload width.
    #[test]
    fn test_int_word_matches_datum() {
        use tipb::FieldType;

        use crate::{
            FieldTypeFlag,
            codec::{datum_codec::decode_int_datum, row::v2::decode_v2_int_word},
        };
        let kinds = [
            FieldTypeTp::Tiny,
            FieldTypeTp::Short,
            FieldTypeTp::Int24,
            FieldTypeTp::Long,
            FieldTypeTp::LongLong,
            FieldTypeTp::Year,
            FieldTypeTp::Enum,
            FieldTypeTp::Bit,
            FieldTypeTp::Set,
        ];
        let payloads: Vec<Vec<u8>> = vec![
            vec![0x00],
            vec![0x7f],
            vec![0x80],
            vec![0xff],
            vec![0x00, 0x80],
            vec![0xff, 0x7f],
            vec![0xff, 0xff],
            vec![0x00, 0x00, 0x80],
            vec![0x00, 0x00, 0x00, 0x80],
            vec![0xff, 0xff, 0xff, 0xff],
            vec![0, 0, 0, 0, 0, 0, 0, 0x80],
            vec![0xff; 8],
            // BIGINT keeps its first eight bytes of a longer payload.
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9],
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            vec![],
            vec![1, 2, 3, 4, 5],
        ];
        for kind in kinds {
            for unsigned in [false, true] {
                let mut ft = FieldType::default();
                ft.set_tp(kind as i32);
                if unsigned {
                    ft.set_flag(FieldTypeFlag::UNSIGNED.bits());
                }
                for payload in &payloads {
                    let mut datum = vec![];
                    let expected = datum
                        .write_v2_as_datum(payload, &ft)
                        .map(|_| decode_int_datum(&datum).unwrap().unwrap());
                    let actual = decode_v2_int_word(payload, &ft).unwrap();
                    let valid = matches!(payload.len(), 1 | 2 | 4 | 8)
                        || kind == FieldTypeTp::LongLong && payload.len() > 8;
                    assert_eq!(expected.is_ok(), valid, "{kind:?} {unsigned} {payload:?}");
                    match (expected, actual) {
                        (Ok(e), Ok(a)) => assert_eq!(e, a, "{kind:?} {unsigned} {payload:?}"),
                        (Err(e), Err(a)) => {
                            assert_eq!(e.to_string(), a.to_string(), "{kind:?} {payload:?}")
                        }
                        (e, a) => panic!("{kind:?} {unsigned} {payload:?}: {e:?} vs {a:?}"),
                    }
                }
            }
        }
        let mut ft = FieldType::default();
        ft.set_tp(FieldTypeTp::VarChar as i32);
        assert!(decode_v2_int_word(&[1], &ft).is_none());
    }

    /// TD-1: from the word a payload's check decodes, the word writer
    /// writes exactly the bytes the payload writer writes, for every type
    /// whose row v2 payload is a word and every valid width; an invalid
    /// width fails the check with the payload writer's error.
    #[test]
    fn test_word_writer_matches_payload_writer() {
        use tipb::FieldType;

        use crate::{
            FieldTypeFlag,
            codec::row::v2::{decode_v2_i64, decode_v2_u64},
        };
        // Each kind with the check that decodes its payload: signed kinds,
        // YEAR and TIME sign-extend; unsigned kinds, the civil types, ENUM,
        // BIT and SET zero-extend.
        let mut kinds = vec![];
        for tp in [
            FieldTypeTp::Tiny,
            FieldTypeTp::Short,
            FieldTypeTp::Int24,
            FieldTypeTp::Long,
            FieldTypeTp::LongLong,
        ] {
            kinds.push((tp, false, false));
            kinds.push((tp, true, true));
        }
        for tp in [
            FieldTypeTp::Date,
            FieldTypeTp::DateTime,
            FieldTypeTp::Timestamp,
            FieldTypeTp::Enum,
            FieldTypeTp::Bit,
            FieldTypeTp::Set,
        ] {
            kinds.push((tp, false, true));
        }
        kinds.push((FieldTypeTp::Year, false, false));
        kinds.push((FieldTypeTp::Duration, false, false));
        let mut payloads: Vec<Vec<u8>> = vec![];
        for word in [
            0u64,
            1,
            0x7f,
            0x80,
            0xff,
            0x7fff,
            0x8000,
            0xffff,
            0x7fff_ffff,
            0x8000_0000,
            0xffff_ffff,
            i64::MAX as u64,
            i64::MIN as u64,
            u64::MAX,
            0x0123_4567_89ab_cdef,
        ] {
            for width in [1, 2, 4, 8] {
                payloads.push(word.to_le_bytes()[..width].to_vec());
            }
        }
        let invalid: Vec<Vec<u8>> = vec![
            vec![],
            vec![1, 2, 3],
            vec![1, 2, 3, 4, 5],
            vec![1; 7],
            vec![1; 9],
        ];
        for (tp, unsigned_flag, unsigned_word) in kinds {
            let mut ft = FieldType::default();
            ft.set_tp(tp as i32);
            if unsigned_flag {
                ft.set_flag(FieldTypeFlag::UNSIGNED.bits());
            }
            // A BIGINT payload keeps its first eight bytes, as in
            // `write_v2_as_datum`.
            let word = |payload: &[u8]| {
                let payload = if tp == FieldTypeTp::LongLong {
                    payload.get(..8).unwrap_or(payload)
                } else {
                    payload
                };
                if unsigned_word {
                    decode_v2_u64(payload).map(|v| v as i64)
                } else {
                    decode_v2_i64(payload)
                }
            };
            for payload in &payloads {
                let mut expected: Vec<u8> = vec![];
                expected.write_v2_as_datum(payload, &ft).unwrap();
                let mut actual: Vec<u8> = vec![];
                actual
                    .write_v2_word_as_datum(word(payload).unwrap(), &ft)
                    .unwrap();
                assert_eq!(actual, expected, "{tp:?} {unsigned_flag} {payload:?}");
            }
            for payload in &invalid {
                if tp == FieldTypeTp::LongLong && payload.len() > 8 {
                    let mut expected: Vec<u8> = vec![];
                    expected.write_v2_as_datum(payload, &ft).unwrap();
                    let mut actual: Vec<u8> = vec![];
                    actual
                        .write_v2_word_as_datum(word(payload).unwrap(), &ft)
                        .unwrap();
                    assert_eq!(actual, expected, "{tp:?} {unsigned_flag} {payload:?}");
                    continue;
                }
                let expected = Vec::<u8>::new()
                    .write_v2_as_datum(payload, &ft)
                    .map_err(|e| e.to_string());
                let actual = word(payload).map(|_| ()).map_err(|e| e.to_string());
                assert!(expected.is_err(), "{tp:?} {payload:?}");
                assert_eq!(actual, expected, "{tp:?} {payload:?}");
            }
        }
        let mut ft = FieldType::default();
        ft.set_tp(FieldTypeTp::VarChar as i32);
        assert!(Vec::<u8>::new().write_v2_word_as_datum(1, &ft).is_err());
    }

    #[test]
    fn test_int() {
        let cases = vec![
            0,
            i64::from(i8::MIN),
            i64::from(u8::MAX),
            i64::from(i8::MAX),
            i64::from(i16::MIN),
            i64::from(u16::MAX),
            i64::from(i16::MAX),
            i64::from(i32::MIN),
            i64::from(u32::MAX),
            i64::from(i32::MAX),
            i64::MAX,
            i64::MIN,
        ];
        let mut ctx = EvalContext::default();
        for value in cases {
            let col = Column::new(1, value).with_tp(FieldTypeTp::LongLong);
            let buf = encode_to_v1_compatible(&mut ctx, &col);
            let got: Int = buf.decode(col.ft(), &mut ctx).unwrap().unwrap();
            assert_eq!(value, got);
        }
    }

    #[test]
    fn test_uint() {
        let cases = vec![
            0,
            i8::MAX as u64,
            u64::from(u8::MAX),
            i16::MAX as u64,
            u64::from(u16::MAX),
            i32::MAX as u64,
            u64::from(u32::MAX),
            i64::MAX as u64,
            u64::MAX,
        ];
        let mut ctx = EvalContext::default();
        for value in cases {
            let col = Column::new(1, value as i64)
                .with_unsigned()
                .with_tp(FieldTypeTp::LongLong);
            let buf = encode_to_v1_compatible(&mut ctx, &col);
            let got: Int = buf.decode(col.ft(), &mut ctx).unwrap().unwrap();
            assert_eq!(value, got as u64);
        }
    }

    #[test]
    fn test_real() {
        let cases = vec![
            Real::new(0.0).unwrap(),
            Real::new(1.3).unwrap(),
            Real::new(-1.234).unwrap(),
            Real::new(f64::MAX).unwrap(),
            Real::new(f64::MIN).unwrap(),
            Real::new(f64::MIN_POSITIVE).unwrap(),
            Real::new(f64::INFINITY).unwrap(),
            Real::new(f64::NEG_INFINITY).unwrap(),
        ];
        let mut ctx = EvalContext::default();
        for value in cases {
            let col = Column::new(1, value).with_tp(FieldTypeTp::Double);
            let buf = encode_to_v1_compatible(&mut ctx, &col);
            let got: Real = buf.decode(col.ft(), &mut ctx).unwrap().unwrap();
            assert_eq!(value, got);
        }
    }

    #[test]
    fn test_decimal() {
        use std::str::FromStr;
        let cases = vec![
            Decimal::from(1i64),
            Decimal::from(i64::MIN),
            Decimal::from(i64::MAX),
            Decimal::from_str("10.123").unwrap(),
            Decimal::from_str("-10.123").unwrap(),
            Decimal::from_str("10.111").unwrap(),
            Decimal::from_str("-10.111").unwrap(),
        ];
        let mut ctx = EvalContext::default();
        for value in cases {
            let col = Column::new(1, value).with_tp(FieldTypeTp::NewDecimal);
            let buf = encode_to_v1_compatible(&mut ctx, &col);
            let got: Decimal = buf.decode(col.ft(), &mut ctx).unwrap().unwrap();
            assert_eq!(value, got);
        }
    }

    #[test]
    fn test_bytes() {
        let cases = vec![b"".to_vec(), b"abc".to_vec(), "数据库".as_bytes().to_vec()];
        let mut ctx = EvalContext::default();

        for value in cases {
            let col = Column::new(1, value.clone()).with_tp(FieldTypeTp::String);
            let buf = encode_to_v1_compatible(&mut ctx, &col);
            let got: Bytes = buf.decode(col.ft(), &mut ctx).unwrap().unwrap();
            assert_eq!(value, got);
        }
    }

    #[test]
    fn test_datetime() {
        let mut ctx = EvalContext::default();
        let cases = vec![
            DateTime::parse_date(&mut ctx, "2019-12-31").unwrap(),
            DateTime::parse_datetime(&mut ctx, "2019-09-16 10:11:12", 0, false).unwrap(),
            DateTime::parse_timestamp(&mut ctx, "2019-09-16 10:11:12.111", 3, false).unwrap(),
            DateTime::parse_timestamp(&mut ctx, "2019-09-16 10:11:12.67", 2, true).unwrap(),
        ];

        for value in cases {
            let col = Column::new(1, value).with_tp(FieldTypeTp::DateTime);
            let buf = encode_to_v1_compatible(&mut ctx, &col);
            let got: DateTime = buf.decode(col.ft(), &mut ctx).unwrap().unwrap();
            assert_eq!(value, got);
        }
    }

    #[test]
    fn test_json() {
        let cases: Vec<Json> = vec![
            r#"[1,"sdf",2,[3,4]]"#.parse().unwrap(),
            r#"{"1":"sdf","2":{"3":4},"asd":"qwe"}"#.parse().unwrap(),
            r#""hello""#.parse().unwrap(),
        ];

        let mut ctx = EvalContext::default();
        for value in cases {
            let col = Column::new(1, value.clone()).with_tp(FieldTypeTp::Json);
            let buf = encode_to_v1_compatible(&mut ctx, &col);
            let got: Json = buf.decode(col.ft(), &mut ctx).unwrap().unwrap();
            assert_eq!(value, got);
        }
    }

    #[test]
    fn test_duration() {
        let mut ctx = EvalContext::default();
        let cases = vec![
            Duration::parse(&mut ctx, "31 11:30:45.123", 4).unwrap(),
            Duration::parse(&mut ctx, "-11:30:45.9233456", 4).unwrap(),
        ];

        let mut ctx = EvalContext::default();
        for value in cases {
            let col = Column::new(1, value)
                .with_tp(FieldTypeTp::Duration)
                .with_decimal(4);
            let buf = encode_to_v1_compatible(&mut ctx, &col);
            let got: Duration = buf.decode(col.ft(), &mut ctx).unwrap().unwrap();
            assert_eq!(value, got);
        }
    }
}
