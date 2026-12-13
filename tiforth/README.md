# TiForth adapter for TiKV

This branch is upstream TiKV `33aa721d01822e97d31b4fe409abd4d70850bff1` plus one
commit that holds the whole TiForth host adapter as ordinary source. TiForth
(<https://github.com/zanmato1984/tiforth>) pins this branch's commit in
`tests/host-parity/pins.json` (entry `tikv`) and runs its TiKV host tests
against it with `experiments/host-parity/host-tests/tikv/fork.py` and
`run.sh`.

Until TiForth Raft #refine:#33 S5 the same code was produced at prepare time
by TiForth's `experiments/host-parity/host-tests/tikv/prepare.sh` on a private
TiKV revision: about 50 patch files, 7 Python rewriters and about 30 copied
`.rs` files, applied to two separate disposable trees (the `relational` and
`locate` suites). This commit is the union of the two prepared trees.

## Two suites in one tree

The two suites pinned different revisions of the same adapter modules: the
LOCATE suite replays the original ordered adapter and binary LOCATE paths,
the relational suite the later shared-validity, prepared HashAgg and simple
aggregation adapters. Both revisions are kept as they ran:

- `components/tidb_query_executors/src` holds the shared modules and the
  relational revision. This is the default build.
- `components/tidb_query_executors/src/tiforth_locate_suite` holds the LOCATE
  suite's revision of `runner`, `tiforth_bigint`, `tiforth_count`,
  `tiforth_count_test`, `tiforth_projection`, `tiforth_projection_test`,
  `tiforth_selection` and `tiforth_stream`, and its own modules
  (`tiforth_ordered_bigint`, `tiforth_ordered_selection`, the binary and dual
  LOCATE projections, column values, and the LOCATE runner cases).
  `lib.rs` selects them with the Cargo feature `tiforth-locate` of
  `tidb_query_executors`; the `tikv` crate forwards the feature and builds the
  LOCATE suite's Endpoint tests (`src/coprocessor/endpoint_tiforth_*_test.rs`)
  only with it.

Keeping two revisions is a known follow-up: merging them into one adapter is a
separate TiForth item, Raft #refine:#52 (after the TiFlash fold, with the
TiKV single-driver work; #refine:#33 decision d9b2f263).

Changes to upstream files that only one suite made (`projection_executor.rs`,
`limit_executor.rs`, the `tidb_query_datatype` codec additions,
`EvaluateError` variants) are shared by both builds.

The binary LOCATE projection of the LOCATE suite binds each request's literal
as runtime parameter 0 of TiForth's product `Projection`, built from the shared
bound call (TiForth Raft #refine:#33 decision D3). The prepared byte-column
Projection that the suite used to add to a private TiForth copy is retired.

## Linking TiForth and tipb

`components/tidb_query_executors/Cargo.toml` depends on the `tiforth-*`
crates by path in the sibling directory `../tiforth` of this checkout, and
the workspace patches tipb with the sibling `../tiforth-tipb`: tipb
`59b678398b175538bba2599a1aefd3b4ecb1fd3d` (the revision upstream's lockfile
resolves) plus `tiforth/tipb-protocol.patch`, which adds the optional
`Error.mysql_message` bytes field. Run the entry script once per checkout:

    tiforth/prepare.sh TIFORTH_DIR

It refuses a modified checkout, links `../tiforth` to `TIFORTH_DIR`, checks
that TiForth pins the same broken-pipeline revision as `Cargo.lock`, and
creates `../tiforth-tipb` from `TIFORTH_TIPB_SOURCE`, Cargo's git checkouts or
(when online) the tipb repository. `Cargo.lock` covers TiForth's
dependencies; a TiForth change to its dependency graph or its broken-pipeline
revision needs a new commit here and a pin bump.

The toolchain is `rust-toolchain.toml`.

## Builds

| Suite | Cargo features |
| --- | --- |
| relational | `-p tidb_query_executors --features testexport`; prepared HashAgg and simple aggregation through `-p tests --test integrations` |
| LOCATE | `-p tidb_query_executors --features testexport,tiforth-locate`; Endpoint tests `-p tikv --lib --no-default-features --features failpoints,testexport,tiforth-locate` |

The runners, fixtures and comparators stay in TiForth under
`experiments/host-parity/host-tests/tikv`.
