// Copyright 2026 TiKV Project Authors. Licensed under Apache-2.0.

//! LIMIT and TopN that count rows by key. The rows a page scanned decide what
//! it returns, wherever a budget ends it: a partition that goes on in the next
//! page has its first rows in each of them.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    /// `Limit.truncate_key_expr`
    Ties,
    /// `Limit.partition_by`
    Runs,
    /// `TopN.partition_by`
    TopN { desc: bool },
}

const SHAPES: [Shape; 4] = [
    Shape::Ties,
    Shape::Runs,
    Shape::TopN { desc: false },
    Shape::TopN { desc: true },
];

/// A row of the scan. Its ID is its position.
#[derive(Clone, Copy)]
struct Row {
    /// The run of equal keys it belongs to.
    run: usize,
    /// No two rows of a run have the same one.
    score: Option<i64>,
    id: i64,
}

/// The key, the score and the ID.
fn fields() -> [FieldType; 3] {
    let mut key = field(FieldTypeTp::VarChar, 20, 0);
    key.set_collate(-45);
    key.set_charset("utf8mb4".into());
    [
        key,
        field(FieldTypeTp::LongLong, 20, 0),
        field(FieldTypeTp::LongLong, 20, 0),
    ]
}

/// Runs that end within a scan batch, at its end, and after it.
fn rows() -> Vec<Row> {
    let lengths = [40, 1, 2, 981, 1500, 3, 1, 600, 5, 7, 1030, 2];
    let runs = lengths.iter().enumerate();
    runs.flat_map(|(run, &len)| (0..len).map(move |at| (run, at)))
        .zip(0..)
        .map(|((run, at), id)| Row {
            run,
            score: (at != 1).then_some(id * 7919 % 100_003),
            id,
        })
        .collect()
}

/// The first key is NULL, and another one comes back after its run ended.
/// The rows of a run spell their key in different ways.
fn key(row: &Row) -> Datum {
    let name = match row.run {
        0 => return Datum::Null,
        9 => 2,
        run => run,
    };
    let text = match row.id % 3 {
        0 => format!("key{name}"),
        1 => format!("KEY{name}"),
        _ => format!("Key{name}  "),
    };
    Datum::Bytes(text.into_bytes())
}

fn by(slot: usize, desc: bool) -> tipb::ByItem {
    let mut by = tipb::ByItem::default();
    by.set_expr(column(slot, &fields()));
    by.set_desc(desc);
    by
}

fn node(shape: Shape, limit: u64) -> Executor {
    let mut exec = Executor::default();
    exec.set_tp(ExecType::TypeLimit);
    exec.mut_limit().set_limit(limit);
    match shape {
        Shape::Ties => exec
            .mut_limit()
            .mut_truncate_key_expr()
            .push(column(0, &fields())),
        Shape::Runs => exec.mut_limit().mut_partition_by().push(by(0, false)),
        Shape::TopN { desc } => {
            exec = Executor::default();
            exec.set_tp(ExecType::TypeTopN);
            let top_n = exec.mut_top_n();
            top_n.set_limit(limit);
            top_n.mut_partition_by().push(by(0, false));
            top_n.mut_order_by().push(by(1, desc));
        }
    }
    exec
}

fn request(nodes: &[Executor], output: Vec<u32>) -> DagRequest {
    let mut executors = vec![scan(&fields())];
    executors.extend_from_slice(nodes);
    let mut request = dag(executors, output);
    request.set_flags(482);
    request
}

/// What a request that scans `rows` returns.
fn expected(shape: Shape, limit: usize, rows: &[Row]) -> Vec<Value> {
    let kept: Vec<Row> = match shape {
        Shape::Ties => {
            let last = limit.checked_sub(1).and_then(|last| rows.get(last));
            let ties = |row: &&Row| last.is_some_and(|last| last.run == row.run);
            let first = rows.iter().take(limit);
            let rest = rows.iter().skip(limit).take_while(ties);
            first.chain(rest).copied().collect()
        }
        _ => rows
            .chunk_by(|a, b| a.run == b.run)
            .flat_map(|run| {
                let mut run = run.to_vec();
                if let Shape::TopN { desc } = shape {
                    run.sort_by_key(|row| row.score);
                    if desc {
                        run.reverse();
                    }
                }
                run.truncate(limit);
                run
            })
            .collect(),
    };
    kept.iter().map(|row| json!([row.score, row.id])).collect()
}

#[derive(Debug, PartialEq)]
struct Answer {
    rows: Vec<Value>,
    scanned: usize,
    /// How many rows each executor returned.
    produced: Vec<u64>,
}

/// Every page of `request`, each from where the one before stopped.
fn answers(
    request: &DagRequest,
    input: &[Vec<Datum>],
    page: Option<u64>,
    keys: Option<u64>,
    enabled: bool,
) -> Vec<Answer> {
    let (store, mut range) = fixture_storage(request, input);
    let mut answers = Vec::new();
    loop {
        let (result, routes) = submit_page(request, &store, &range, page, keys, enabled);
        let (response, next) = result.unwrap();
        assert!(!response.has_error());
        let engine = if enabled { "tiforth" } else { "native" };
        assert_eq!(routes.last().unwrap()["engine"], engine, "{routes:?}");
        answers.push(Answer {
            rows: decode(&response, request.get_output_offsets().len()),
            scanned: response.get_output_counts().iter().sum::<i64>() as usize,
            produced: response
                .get_execution_summaries()
                .iter()
                .map(|summary| summary.get_num_produced_rows())
                .collect(),
        });
        let Some(next) = next else {
            return answers;
        };
        assert!(next.upper_exclusive.as_slice() > range.get_start());
        range.set_start(next.upper_exclusive);
    }
}

fn input(rows: &[Row]) -> Vec<Vec<Datum>> {
    let cells = |row: &Row| {
        let score = row.score.map_or(Datum::Null, Datum::I64);
        vec![key(row), score, Datum::I64(row.id)]
    };
    rows.iter().map(cells).collect()
}

/// The answer to a request without a budget. The ID is the last cell of a row.
fn whole(request: &DagRequest, input: &[Vec<Datum>], shape: Shape, enabled: bool) -> Answer {
    let mut answers = answers(request, input, None, None, enabled);
    assert_eq!(answers.len(), 1);
    let mut answer = answers.pop().unwrap();
    if shape == Shape::Runs {
        // Native returns the rows of a partition in no order.
        let id = |row: &Value| row.as_array().unwrap().last().unwrap().as_i64();
        answer.rows.sort_by_key(id);
    }
    answer
}

#[test]
fn a_page_returns_the_first_rows_of_each_partition_it_scanned() {
    let rows = rows();
    let input = input(&rows);
    for shape in SHAPES {
        for limit in [0, 1, 3, 1000, 5000] {
            let request = request(&[node(shape, limit as u64)], vec![1, 2]);
            for (page, keys) in [
                (None, None),
                (Some(1), None),
                (Some(50), None),
                (Some(2000), None),
                (None, Some(1)),
                (None, Some(1500)),
                (Some(900), Some(1100)),
            ] {
                let label = format!("{shape:?} {limit} page={page:?} keys={keys:?}");
                let mut start = 0;
                let answers = answers(&request, &input, page, keys, true);
                for answer in &answers {
                    let scanned = &rows[start..start + answer.scanned];
                    assert_eq!(answer.rows, expected(shape, limit, scanned), "{label}");
                    start += answer.scanned;
                }
                let ends_early = shape == Shape::Ties || limit == 0;
                assert!(ends_early || start == rows.len(), "{label}: {start}");
                assert!(
                    limit == 0 || page != Some(1) || answers.len() > 1,
                    "{label}"
                );
            }
        }
    }
}

#[test]
fn a_request_without_a_budget_answers_as_native_does() {
    let rows = rows();
    let input = input(&rows);
    for shape in SHAPES {
        for limit in [1, 3, 1000, 5000] {
            let request = request(&[node(shape, limit as u64)], vec![1, 2]);
            let native = whole(&request, &input, shape, false);
            let bound = whole(&request, &input, shape, true);
            let label = format!("{shape:?} {limit}");
            assert_eq!(bound.rows, native.rows, "{label}");
            // Native reads a whole batch once it looks for ties.
            assert!(bound.scanned <= native.scanned, "{label}");
            assert_eq!(bound.produced[1], native.produced[1], "{label}");
        }
    }
}

#[test]
fn partitions_are_counted_in_every_place_of_a_fragment() {
    let input = input(&rows());
    let mut sort = Executor::default();
    sort.set_tp(ExecType::TypeTopN);
    sort.mut_top_n().set_limit(1000);
    sort.mut_top_n()
        .set_order_by(vec![by(0, true), by(1, false), by(2, false)].into());
    let mut total = Executor::default();
    total.set_tp(ExecType::TypeAggregation);
    let calls = vec![count(column(1, &fields())), count(column(2, &fields()))];
    total.mut_aggregation().set_agg_func(calls.into());
    let mut filter = Executor::default();
    filter.set_tp(ExecType::TypeSelection);
    let above = call(
        ScalarFuncSig::GtInt,
        column(2, &fields()),
        column(1, &fields()),
    );
    filter.mut_selection().mut_conditions().push(above);
    for shape in SHAPES {
        let node = node(shape, 7);
        for (id, nodes, output) in [
            (
                "selected",
                vec![filter.clone(), node.clone()],
                vec![0, 1, 2],
            ),
            ("above", vec![sort.clone(), node.clone()], vec![0, 1, 2]),
            ("below", vec![node.clone(), total.clone()], vec![0, 1]),
            (
                "between",
                vec![sort.clone(), node, total.clone()],
                vec![0, 1],
            ),
        ] {
            let request = request(&nodes, output);
            let native = whole(&request, &input, shape, false);
            let bound = whole(&request, &input, shape, true);
            assert_eq!(bound, native, "{shape:?} {id}");
        }
    }
}
