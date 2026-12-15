// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! The one mapping from a TiKV column declaration (tipb `FieldType`) to a
//! TiForth `SqlType`: TiForth's shared wire field rules
//! (`tiforth_types::mysql`), with the collation resolved by TiKV. Each adapter
//! decides which declarations it routes to TiForth; the SQL type of a routed
//! declaration comes from here.
use tidb_query_datatype::{FieldTypeAccessor, FieldTypeTp};
use tiforth_collation::{Collation, CollationMode};
use tiforth_types::{
    ByteSemantics, SqlType,
    mysql::{FieldMetadata, FieldPurpose, WireFieldType},
};
use tipb::FieldType;

/// The byte semantics of a declaration's collation. TiDB sends a negative
/// collation ID under the new collation framework, a positive one otherwise.
pub(crate) fn semantics(f: &FieldType) -> Result<ByteSemantics, String> {
    let collate = f.get_collate();
    let mode = if collate < 0 {
        CollationMode::New
    } else {
        CollationMode::Legacy
    };
    Collation::semantics(collate.unsigned_abs(), mode)
        .ok_or_else(|| format!("unknown collation {collate}"))
}

/// TiDB's declaration in the form every host passes to the shared mapping.
pub(crate) fn wire_field(f: &FieldType) -> WireFieldType {
    WireFieldType {
        code: f.get_tp(),
        flags: f.get_flag(),
        flen: f.get_flen(),
        decimal: f.get_decimal(),
        elems: f.get_elems().len(),
        array: f.get_array(),
    }
}

/// Apply the shared wire field rules. Only the byte-string, ENUM and SET
/// declarations resolve their collation, as only they use it.
pub(crate) fn field_metadata(
    f: &FieldType,
    purpose: FieldPurpose,
) -> Result<FieldMetadata, String> {
    use FieldTypeTp::*;
    let bytes = match f.as_accessor().tp() {
        VarChar | Enum | Set | TinyBlob | MediumBlob | LongBlob | Blob | VarString | String => {
            Some(semantics(f)?)
        }
        _ => None,
    };
    wire_field(f)
        .field_metadata(bytes, purpose)
        .map_err(|error| format!("{error:?}"))
}

/// The SQL type of a declaration. `purpose` matters only for FLOAT, DOUBLE
/// and DECIMAL, whose produced values Go rewrites (see `FieldPurpose`).
pub(crate) fn sql_type(f: &FieldType, purpose: FieldPurpose) -> Result<SqlType, String> {
    field_metadata(f, purpose)?
        .sql_type()
        .map_err(|error| error.to_string())
}
