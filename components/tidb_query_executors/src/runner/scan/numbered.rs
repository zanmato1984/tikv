// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! ENUM, SET, BIT and YEAR columns, which TiKV stores as numbers, through
//! every operator of a fragment and next to native: read from a table and
//! from an index, as payload, sort key, group key, argument and operand, and
//! written as datums and as chunks.
//!
//! TiDB never sends a SET column in an expression (`columnToPBExpr`), so here
//! it is payload only. TiKV has no chunk form of it, and a response that
//! returns one has datums.
use tidb_query_datatype::codec::chunk::Chunk;

use super::*;

const ENUM: usize = 0;
const SET: usize = 1;
const BIT: usize = 2;
const YEAR: usize = 3;

pub(super) type Values = fn(i64, usize) -> Datum;

/// Every value and NULL of each column, in no order.
fn scattered(i: i64, column: usize) -> Datum {
    match column {
        ENUM if i % 11 == 0 => Datum::Null,
        ENUM => Datum::U64((i * 7 % 4) as u64),
        SET if i % 13 == 0 => Datum::Null,
        SET => Datum::U64((i % 4) as u64),
        BIT if i % 7 == 3 => Datum::Null,
        BIT => Datum::U64((i * 37 % 1024) as u64),
        _ if i % 9 == 0 => Datum::Null,
        _ if i % 5 == 0 => Datum::I64(0),
        _ => Datum::I64(1901 + i % 255),
    }
}

/// Every column ascends with the handle: NULL, then runs of one value.
fn ordered(i: i64, column: usize) -> Datum {
    match column {
        _ if i < 10 => Datum::Null,
        ENUM => Datum::U64((i / 80) as u64),
        SET => Datum::U64((i / 80) as u64),
        BIT => Datum::U64((i / 3) as u64),
        _ => Datum::I64(1901 + i / 40),
    }
}

/// Columns next to the integer handle: the four numbered ones, or those of
/// another test.
pub(super) struct Input {
    source: Executor,
    entries: Vec<(Vec<u8>, Vec<u8>)>,
    range: KeyRange,
    pub(super) fields: Vec<FieldType>,
    /// The slot of the ENUM; the others follow.
    first: usize,
    handle: usize,
}

impl Input {
    fn fields() -> Vec<FieldType> {
        let none = FieldTypeFlag::empty();
        let named = |tp, members: &[&str]| {
            let mut field = field(tp, 5, 0, none);
            field.set_collate(-46);
            field.set_charset("utf8mb4".into());
            field.set_elems(members.iter().map(|name| (*name).to_owned()).collect());
            field
        };
        vec![
            named(FieldTypeTp::Enum, &["b", "a", "c"]),
            named(FieldTypeTp::Set, &["x", "yy"]),
            field(FieldTypeTp::Bit, 10, 0, FieldTypeFlag::UNSIGNED),
            field(FieldTypeTp::Year, 4, 0, none),
        ]
    }

    fn handle_field() -> FieldType {
        let key = FieldTypeFlag::from_bits_truncate(2) | FieldTypeFlag::NOT_NULL;
        field(FieldTypeTp::LongLong, 20, 0, key)
    }

    fn table(values: Values) -> Self {
        Self::of(Self::fields(), values)
    }

    /// A table of these columns after the handle.
    pub(super) fn of(columns: Vec<FieldType>, values: Values) -> Self {
        let mut fields = vec![Self::handle_field()];
        fields.extend(columns);
        Self {
            source: scan(&fields),
            entries: staging_entries(&fields, ROWS, None, |i, slot| values(i, slot - 1)),
            range: table_range(),
            fields,
            first: 1,
            handle: 0,
        }
    }

    fn index(values: Values) -> Self {
        let mut fields = Self::fields();
        fields.push(Self::handle_field());
        let mut ctx = EvalContext::default();
        let mut entries: Vec<_> = (0..ROWS)
            .map(|i| {
                let mut key: Vec<_> = (0..4).map(|column| values(i, column)).collect();
                key.push(Datum::I64(handle(i)));
                let key = datum::encode_key(&mut ctx, &key).unwrap();
                (table::encode_index_seek_key(TABLE, INDEX, &key), vec![b'0'])
            })
            .collect();
        entries.sort();
        Self {
            source: index_scan(&fields),
            entries,
            range: index_range(),
            fields,
            first: 0,
            handle: 4,
        }
    }

    fn column(&self, column: usize) -> Expr {
        super::column(self.first + column, &self.fields)
    }

    /// The ENUM as Go marks it under a cast to an integer or a real.
    fn enum_number(&self) -> Expr {
        let mut number = self.column(ENUM);
        let flags = number.get_field_type().get_flag() | FieldTypeFlag::ENUM_SET_AS_INT.bits();
        number.mut_field_type().set_flag(flags);
        number
    }

    fn slots(&self, set: bool) -> Vec<u32> {
        let kept = |slot: &u32| set || *slot as usize != self.first + SET;
        (0..self.fields.len() as u32).filter(kept).collect()
    }

    /// The pages of the request from native or from TiForth, which runs every
    /// executor above the scan.
    pub(super) fn pages(
        &self,
        executors: &[Executor],
        output: Vec<u32>,
        encode: EncodeType,
        paging: Option<u64>,
        tiforth: bool,
    ) -> Vec<Page> {
        let request = dag(
            [std::slice::from_ref(&self.source), executors].concat(),
            output,
            encode,
        );
        let quota = tiforth.then(|| Arc::new(MemoryQuota::new(64 << 20)));
        let capture = tiforth.then(|| RouteCapture::new("numbered".into(), "dag".into()));
        let range = self.range.clone();
        let pages = pages(
            &request,
            &self.entries,
            range,
            paging,
            quota,
            capture.clone(),
        );
        for route in capture.iter().flat_map(|capture| capture.take()) {
            let engine = if route["plan_id"] == "dag/0" {
                "host"
            } else {
                "tiforth"
            };
            assert_eq!(route["engine"], engine, "{route}");
        }
        pages
    }

    /// The pages of native, after TiForth answered the request alike. The
    /// rows of a HashAgg come in any order.
    pub(super) fn both(
        &self,
        executors: Vec<Executor>,
        output: Vec<u32>,
        encode: EncodeType,
        paging: Option<u64>,
    ) -> Vec<Vec<String>> {
        let width = output.len();
        let hashed = executors
            .iter()
            .any(|executor| executor.get_tp() == ExecType::TypeAggregation);
        let [native, tiforth] = [false, true]
            .map(|tiforth| self.pages(&executors, output.clone(), encode, paging, tiforth));
        assert_eq!(tiforth.len(), native.len());
        for (tiforth, native) in tiforth.iter().zip(&native) {
            assert_eq!(native.error, None);
            assert_eq!(tiforth.error, None);
            assert_eq!(tiforth.resume, native.resume);
            assert_eq!(tiforth.scanned, native.scanned);
            assert_eq!(tiforth.warnings, native.warnings);
        }
        if encode == EncodeType::TypeChunk {
            let last = executors.last().unwrap();
            let types = last.has_aggregation().then(|| {
                let columns = aggregate_types(last.get_aggregation());
                let types = output.iter().map(|&slot| columns[slot as usize].clone());
                types.collect::<Vec<_>>()
            });
            for (tiforth, native) in tiforth.iter().zip(&native) {
                assert_eq!(tiforth.chunks.len(), native.chunks.len());
                for (tiforth, native) in tiforth.chunks.iter().zip(&native.chunks) {
                    match &types {
                        Some(types) => assert_eq!(cells(tiforth, types), cells(native, types)),
                        None => assert_eq!(tiforth, native),
                    }
                }
            }
            return vec![];
        }
        // A datum has more than one form of an integer: compare the values.
        let [native, tiforth] = [native, tiforth].map(|pages| {
            let decode = |page: &Page| {
                let mut rows = Vec::new();
                for chunk in &page.chunks {
                    let datums = datum::decode(&mut &chunk[..]).unwrap();
                    rows.extend(datums.chunks_exact(width).map(|row| format!("{row:?}")));
                }
                if hashed {
                    rows.sort();
                }
                rows
            };
            pages.iter().map(decode).collect::<Vec<_>>()
        });
        assert_eq!(tiforth, native);
        native
    }
}

/// The columns of an aggregation. A partial AVG has a count and a sum. An ENUM
/// is read as its bytes, because `Column::get_enum` expects a fixed length.
fn aggregate_types(plan: &tipb::Aggregation) -> Vec<FieldType> {
    let mut types = Vec::new();
    for call in plan.get_agg_func() {
        if call.get_tp() == ExprType::Avg {
            types.push(bigint());
        }
        types.push(call.get_field_type().clone());
    }
    let keys = plan.get_group_by().iter();
    types.extend(keys.map(|key| key.get_field_type().clone()));
    for ty in &mut types {
        if ty.as_accessor().tp() == FieldTypeTp::Enum {
            ty.set_tp(FieldTypeTp::VarString as i32);
        }
    }
    types
}

/// The cells of a chunk by their values. A DECIMAL cell also counts its
/// integer digits, and native rounds the count of a sum up to whole words.
fn cells(mut chunk: &[u8], types: &[FieldType]) -> Vec<String> {
    let rows = Chunk::decode_for_test(&mut chunk, types).unwrap();
    assert!(chunk.is_empty());
    let mut cells = Vec::new();
    for row in rows.iter() {
        for (slot, ty) in types.iter().enumerate() {
            cells.push(match row.get_datum(slot, ty).unwrap() {
                Datum::Dec(value) => {
                    let (.., result_fraction, _) = value.tiforth_words();
                    format!("{value} {result_fraction}")
                }
                other => format!("{other:?}"),
            });
        }
    }
    cells
}

pub(super) fn function(sig: ScalarFuncSig, result: FieldType, operand: Expr) -> Expr {
    let mut expr = Expr::default();
    expr.set_tp(ExprType::ScalarFunc);
    expr.set_sig(sig);
    expr.set_field_type(result);
    expr.mut_children().push(operand);
    expr
}

fn bigint() -> FieldType {
    field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::empty())
}

#[test]
fn top_n_sorts_by_the_number_and_returns_every_column() {
    for input in [Input::table(scattered), Input::index(scattered)] {
        for key in [ENUM, BIT, YEAR] {
            for desc in [false, true] {
                for limit in [1, 40, 1000] {
                    let by = |expr, desc| {
                        let mut item = tipb::ByItem::default();
                        item.set_expr(expr);
                        item.set_desc(desc);
                        item
                    };
                    let mut top = Executor::default();
                    top.set_tp(ExecType::TypeTopN);
                    top.mut_top_n().set_limit(limit);
                    let handle = column(input.handle, &input.fields);
                    top.mut_top_n()
                        .set_order_by(vec![by(input.column(key), desc), by(handle, false)].into());
                    let rows = input.both(
                        vec![top.clone()],
                        input.slots(true),
                        EncodeType::TypeDefault,
                        None,
                    );
                    assert_eq!(rows.concat().len() as u64, limit.min(ROWS as u64));
                    input.both(vec![top], input.slots(false), EncodeType::TypeChunk, None);
                }
            }
        }
    }
}

pub(super) fn aggregate(tp: ExprType, result: FieldType, argument: Expr) -> Expr {
    let mut call = Expr::default();
    call.set_tp(tp);
    call.set_field_type(result);
    call.set_agg_func_mode(tipb::AggFunctionMode::Partial1Mode);
    call.mut_children().push(argument);
    call
}

/// The aggregates that TiDB sends over an ENUM, a BIT and a YEAR column, and
/// the keys. The result types are those of `typeInfer4Sum` and
/// `typeInfer4BitFuncs` (pkg/expression/aggregation/base_func.go).
fn aggregation(tp: ExecType, input: &Input, keys: &[usize]) -> (Executor, Vec<u32>) {
    let mut executor = Executor::default();
    executor.set_tp(tp);
    let plan = executor.mut_aggregation();
    let count = || field(FieldTypeTp::LongLong, 20, 0, FieldTypeFlag::UNSIGNED);
    plan.mut_agg_func()
        .push(aggregate(ExprType::Count, count(), literal(1)));
    for argument in [ENUM, BIT, YEAR] {
        let argument = input.column(argument);
        let ty = argument.get_field_type().clone();
        for (tp, result) in [
            (ExprType::Count, count()),
            (ExprType::Min, ty.clone()),
            (ExprType::Max, ty.clone()),
            (ExprType::First, ty),
        ] {
            plan.mut_agg_func()
                .push(aggregate(tp, result, argument.clone()));
        }
    }
    // The number of an ENUM: SUM casts the column, and TiDB marks the argument
    // of a bit function.
    let double = field(FieldTypeTp::Double, 23, -1, FieldTypeFlag::BINARY);
    let decimal = field(FieldTypeTp::NewDecimal, 25, 0, FieldTypeFlag::BINARY);
    for (argument, result) in [(ENUM, &double), (BIT, &double), (YEAR, &decimal)] {
        let argument = input.column(argument);
        plan.mut_agg_func()
            .push(aggregate(ExprType::Sum, result.clone(), argument));
    }
    let flags = FieldTypeFlag::BINARY | FieldTypeFlag::UNSIGNED;
    for argument in [input.enum_number(), input.column(BIT), input.column(YEAR)] {
        for tp in [ExprType::AggBitAnd, ExprType::AggBitOr, ExprType::AggBitXor] {
            let bits = field(FieldTypeTp::LongLong, 21, 0, flags);
            plan.mut_agg_func()
                .push(aggregate(tp, bits, argument.clone()));
        }
    }
    for &key in keys {
        plan.mut_group_by().push(input.column(key));
    }
    let width = plan.get_agg_func().len() + keys.len();
    (executor, (0..width as u32).collect())
}

#[test]
fn aggregates_group_by_and_read_the_columns() {
    for input in [Input::table(scattered), Input::index(scattered)] {
        for keys in [
            &[][..],
            &[ENUM],
            &[BIT],
            &[YEAR],
            &[ENUM, YEAR],
            &[BIT, ENUM],
        ] {
            let (executor, output) = aggregation(ExecType::TypeAggregation, &input, keys);
            for paging in [None, Some(64)] {
                let rows = input.both(
                    vec![executor.clone()],
                    output.clone(),
                    EncodeType::TypeDefault,
                    paging,
                );
                if keys == [ENUM] && paging.is_none() {
                    // NULL, the invalid value 0 and the three members.
                    assert_eq!(rows.concat().len(), 5);
                }
            }
        }
    }
    let input = Input::table(ordered);
    for keys in [&[ENUM][..], &[BIT], &[YEAR], &[ENUM, YEAR]] {
        let (executor, output) = aggregation(ExecType::TypeStreamAgg, &input, keys);
        for encode in [EncodeType::TypeDefault, EncodeType::TypeChunk] {
            input.both(vec![executor.clone()], output.clone(), encode, None);
        }
    }
}

/// Selections and Projections over the columns. The second Projection reads
/// the ENUM of the first as a value and as a number.
#[test]
fn expressions_read_the_columns() {
    let double = field(FieldTypeTp::Double, 22, -1, FieldTypeFlag::empty());
    let mut text = field(FieldTypeTp::VarString, 4, 0, FieldTypeFlag::empty());
    text.set_collate(-46);
    text.set_charset("utf8mb4".into());
    let mut null = Expr::default();
    null.set_tp(ExprType::Null);
    null.set_field_type(field(FieldTypeTp::Null, 0, 0, FieldTypeFlag::empty()));
    for input in [Input::table(scattered), Input::index(scattered)] {
        let number = || function(ScalarFuncSig::CastIntAsInt, bigint(), input.enum_number());
        let second = call(ScalarFuncSig::GeInt, number(), literal(2));
        let low = call(ScalarFuncSig::LtInt, input.column(BIT), literal(700));
        let years = call(ScalarFuncSig::GtInt, input.column(YEAR), input.column(BIT));
        for conditions in [
            vec![second.clone()],
            vec![low.clone()],
            vec![years.clone()],
            vec![second, low, years.clone()],
        ] {
            for paging in [None, Some(33)] {
                let filter = vec![selection(conditions.clone())];
                let datums = EncodeType::TypeDefault;
                let rows = input.both(filter.clone(), input.slots(true), datums, paging);
                assert!(!rows.concat().is_empty());
                input.both(filter, input.slots(false), EncodeType::TypeChunk, paging);
            }
        }
        let first = project(vec![
            input.column(ENUM),
            input.column(ENUM),
            input.column(BIT),
            input.column(YEAR),
            number(),
            function(
                ScalarFuncSig::CastIntAsReal,
                double.clone(),
                input.enum_number(),
            ),
            function(
                ScalarFuncSig::CastIntAsString,
                text.clone(),
                input.column(YEAR),
            ),
            years,
            null.clone(),
        ]);
        let fields: Vec<_> = first
            .get_projection()
            .get_exprs()
            .iter()
            .map(|expr| expr.get_field_type().clone())
            .collect();
        let mut again = column(1, &fields);
        let flag = FieldTypeFlag::ENUM_SET_AS_INT.bits();
        again.mut_field_type().set_flag(flag);
        let again = function(ScalarFuncSig::CastIntAsInt, bigint(), again);
        let above = project(vec![
            column(1, &fields),
            again,
            column(2, &fields),
            column(3, &fields),
        ]);
        for encode in [EncodeType::TypeDefault, EncodeType::TypeChunk] {
            for paging in [None, Some(33)] {
                let output = (0..fields.len() as u32).collect();
                input.both(vec![first.clone()], output, encode, paging);
                let both = vec![first.clone(), above.clone()];
                input.both(both, vec![0, 1, 2, 3], encode, paging);
            }
        }
    }
}

/// `CAST(n AS YEAR)` keeps all 64 bits of the number
/// (`builtinCastIntAsIntSig`), so a YEAR slot of a later page can hold more
/// than a stored YEAR does.
#[test]
fn a_cast_to_year_keeps_its_number_in_every_stage() {
    let year = || field(FieldTypeTp::Year, 4, 0, FieldTypeFlag::empty());
    let cast = |operand| function(ScalarFuncSig::CastIntAsInt, year(), operand);
    let mut text = field(FieldTypeTp::VarString, 20, 0, FieldTypeFlag::empty());
    text.set_collate(-46);
    text.set_charset("utf8mb4".into());
    let input = Input::table(scattered);
    let first = project(vec![
        cast(column(input.handle, &input.fields)),
        cast(input.column(YEAR)),
    ]);
    let years = [year(), year()];
    // The slots themselves, their text and a comparison.
    let read = |slots: usize| {
        let fields = vec![year(); slots];
        let slot = |slot| column(slot, &fields);
        let string = |slot| function(ScalarFuncSig::CastIntAsString, text.clone(), slot);
        let mut exprs: Vec<_> = (0..slots).map(slot).collect();
        exprs.extend((0..slots).map(|at| string(slot(at))));
        exprs.push(call(ScalarFuncSig::GtInt, slot(0), slot(slots - 1)));
        (
            project(exprs),
            (0..2 * slots as u32 + 1).collect::<Vec<_>>(),
        )
    };
    let datums = EncodeType::TypeDefault;
    for encode in [datums, EncodeType::TypeChunk] {
        input.both(vec![first.clone()], vec![0, 1], encode, None);
        let (above, output) = read(2);
        let stages = vec![first.clone(), above.clone()];
        let rows = input.both(stages, output.clone(), encode, None).concat();
        if encode == datums {
            // The handle and the column of this row are 0.
            let zeros = rows[150].matches("Bytes(\"0000\")").count();
            assert_eq!(zeros, 2, "{}", rows[150]);
        }
        let wide = call(ScalarFuncSig::GtInt, column(0, &years), literal(65_535));
        let stages = vec![first.clone(), selection(vec![wide]), above.clone()];
        input.both(stages, output.clone(), encode, None);

        let mut top = Executor::default();
        top.set_tp(ExecType::TypeTopN);
        top.mut_top_n().set_limit(40);
        let mut by = tipb::ByItem::default();
        by.set_expr(column(0, &years));
        by.set_desc(true);
        top.mut_top_n().mut_order_by().push(by);
        input.both(vec![first.clone(), top.clone()], vec![0, 1], encode, None);
        input.both(vec![first.clone(), top, above], output, encode, None);
    }
    for (tp, keys) in [
        (ExecType::TypeAggregation, 0),
        (ExecType::TypeAggregation, 1),
        (ExecType::TypeStreamAgg, 1),
    ] {
        let mut executor = Executor::default();
        executor.set_tp(tp);
        let plan = executor.mut_aggregation();
        for function in [ExprType::Min, ExprType::Max, ExprType::First] {
            for slot in 0..2 {
                let call = aggregate(function, year(), column(slot, &years));
                plan.mut_agg_func().push(call);
            }
        }
        if keys == 1 {
            plan.mut_group_by().push(column(0, &years));
        }
        let width = 6 + keys;
        let stages = vec![first.clone(), executor.clone()];
        input.both(stages, (0..width as u32).collect(), datums, None);
        let (above, output) = read(width);
        input.both(vec![first.clone(), executor, above], output, datums, None);
    }
}

/// Go stores a FLOAT result in 32 bits and evaluates everything else as a
/// double, so an expression above the Projection reads the narrowed value.
/// Native keeps the double (`Real`).
#[test]
fn a_float_result_is_narrowed_before_the_next_stage() {
    let input = Input::table(scattered);
    let float = field(FieldTypeTp::Float, 12, -1, FieldTypeFlag::empty());
    let wide = function(
        ScalarFuncSig::CastIntAsReal,
        float.clone(),
        literal(16_777_217),
    );
    let read = function(
        ScalarFuncSig::CastRealAsInt,
        bigint(),
        column(0, std::slice::from_ref(&float)),
    );
    for (stages, expected) in [
        (vec![project(vec![wide.clone()])], Datum::F64(16_777_216.0)),
        (
            vec![project(vec![wide]), project(vec![read])],
            Datum::I64(16_777_216),
        ),
    ] {
        let request = dag(
            [vec![input.source.clone()], stages].concat(),
            vec![0],
            EncodeType::TypeDefault,
        );
        let quota = Some(Arc::new(MemoryQuota::new(64 << 20)));
        let range = input.range.clone();
        let pages = pages(&request, &input.entries, range, None, quota, None);
        let [page] = &pages[..] else {
            panic!("{pages:?}")
        };
        assert_eq!(page.error, None);
        let mut rows = 0;
        for chunk in &page.chunks {
            for value in datum::decode(&mut &chunk[..]).unwrap() {
                assert_eq!(format!("{value:?}"), format!("{expected:?}"));
                rows += 1;
            }
        }
        assert_eq!(rows, ROWS);
    }
}
