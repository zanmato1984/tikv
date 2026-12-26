// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! A TiKV column declaration (tipb `FieldType`) in the form TiForth's shared
//! host binding (`tiforth_host_binding`) reads, and the declarations TiKV's
//! data path carries. The SQL type of a declaration comes from the shared
//! wire field rules; each adapter decides which declarations it routes.
use codec::prelude::NumberDecoder;
use tidb_query_datatype::FieldTypeTp;
use tiforth_host_binding::{CarrierSupport, DecimalCarrier, Decline, WireField};
use tiforth_types::{
    SqlType,
    mysql::{FieldPurpose, WireFieldType},
};
use tipb::{Expr, ExprType, FieldType};

/// The codes TiKV's typed inputs, literal decoders and output writers carry.
/// ENUM and SET integer views are not carried. DECIMAL crosses as TiKV's
/// working value (`DecimalIntermediate` words), see `BoundInputs::new`.
pub(crate) const TIKV_CARRIERS: CarrierSupport = CarrierSupport::new(
    &[
        FieldTypeTp::Tiny as i32,
        FieldTypeTp::Short as i32,
        FieldTypeTp::Int24 as i32,
        FieldTypeTp::Long as i32,
        FieldTypeTp::LongLong as i32,
        FieldTypeTp::Float as i32,
        FieldTypeTp::Double as i32,
        FieldTypeTp::NewDecimal as i32,
        FieldTypeTp::Json as i32,
        FieldTypeTp::Date as i32,
        FieldTypeTp::DateTime as i32,
        FieldTypeTp::Timestamp as i32,
        FieldTypeTp::Duration as i32,
        FieldTypeTp::TiDbVectorFloat32 as i32,
        FieldTypeTp::VarChar as i32,
        FieldTypeTp::VarString as i32,
        FieldTypeTp::String as i32,
        FieldTypeTp::TinyBlob as i32,
        FieldTypeTp::Blob as i32,
        FieldTypeTp::MediumBlob as i32,
        FieldTypeTp::LongBlob as i32,
    ],
    false,
    DecimalCarrier::Working,
)
// Projection and grouped aggregation share the result writer. Vector
// operands are readable, but cannot yet leave the fragment.
.with_output_codes(&[
    FieldTypeTp::Tiny as i32,
    FieldTypeTp::Short as i32,
    FieldTypeTp::Int24 as i32,
    FieldTypeTp::Long as i32,
    FieldTypeTp::LongLong as i32,
    FieldTypeTp::Float as i32,
    FieldTypeTp::DateTime as i32,
    FieldTypeTp::Timestamp as i32,
    FieldTypeTp::Duration as i32,
    FieldTypeTp::Double as i32,
    FieldTypeTp::NewDecimal as i32,
    FieldTypeTp::Json as i32,
    FieldTypeTp::Date as i32,
    FieldTypeTp::VarChar as i32,
    FieldTypeTp::VarString as i32,
    FieldTypeTp::String as i32,
    FieldTypeTp::TinyBlob as i32,
    FieldTypeTp::Blob as i32,
    FieldTypeTp::MediumBlob as i32,
    FieldTypeTp::LongBlob as i32,
])
.with_decimal_outputs(&[DecimalCarrier::Working, DecimalCarrier::Fitted]);

/// TiDB's declaration as the plan states it: the collation keeps its
/// framework sign and the charset name is passed as is. For an omitted
/// string collation, Go ProtoToCollation uses mysql.DefaultCollationID
/// (utf8mb4_bin). TiKV's Collation::from_i32(0) uses the legacy no-pad
/// behavior. Explicit, including negative, IDs still go through resolution.
pub(crate) fn wire(f: &FieldType) -> WireField<'_> {
    WireField {
        ty: WireFieldType {
            code: f.get_tp(),
            flags: f.get_flag(),
            flen: f.get_flen(),
            decimal: f.get_decimal(),
            elems: f.get_elems().len(),
            empty_member: f.get_elems().iter().any(String::is_empty),
            array: f.get_array(),
        },
        collate: match f.get_collate() {
            0 if matches!(f.get_tp(), 15 | 249..=254) => 46,
            id => id,
        },
        charset: f.get_charset(),
    }
}

/// The SQL type of a declaration. `purpose` matters only for FLOAT, DOUBLE
/// and DECIMAL, whose produced values Go rewrites (see `FieldPurpose`).
pub(crate) fn sql_type(f: &FieldType, purpose: FieldPurpose) -> Result<SqlType, Decline> {
    wire(f).sql_type(purpose)
}

/// The offset a plain column reference names.
pub(crate) fn column_offset(expr: &Expr) -> Option<usize> {
    if expr.get_tp() != ExprType::ColumnRef
        || !expr.get_children().is_empty()
        || expr.get_val().len() != 8
    {
        return None;
    }
    usize::try_from(expr.get_val().read_i64().ok()?).ok()
}
