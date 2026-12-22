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

## One adapter

Both host suites (relational and LOCATE) run the same adapter modules in
`components/tidb_query_executors/src`, in one build. Until TiForth Raft
#refine:#52 the LOCATE suite kept its own revision of the conflicting modules
behind a Cargo feature; #52 merged the two revisions:

- `tiforth_selection` routes ordered integer comparisons through its
  integer plan and every other resolved predicate through `typed`;
- `tiforth_projection` holds the catalog binder, the binary and dual LOCATE
  projections and the resolved-expression binder;
- `tiforth_count` holds the grouped COUNT, prepared HashAgg and simple
  aggregation adapters;
- `tiforth_stream` holds the driver and the binary LOCATE fragment;
- `runner/host_parity.rs` holds both suites' cases (`runner/locate*.rs` for
  the LOCATE suite). The Endpoint tests (`src/coprocessor/endpoint_tiforth_*_test.rs`)
  build with `testexport`.

The binary LOCATE projection binds each request's literal as runtime
parameter 0 of TiForth's product `Projection`, built from the shared bound
call (TiForth Raft #refine:#33 decision D3).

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

| Tests | Cargo arguments |
| --- | --- |
| Adapter and both suites | `-p tidb_query_executors --features testexport` |
| Prepared HashAgg and simple aggregation | `-p tests --test integrations` |
| Endpoint | `-p tikv --lib --no-default-features --features failpoints,testexport` |

The runners, fixtures and comparators stay in TiForth under
`experiments/host-parity/host-tests/tikv`.
