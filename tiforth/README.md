# TiForth adapter for TiKV

This branch is upstream TiKV `33aa721d01822e97d31b4fe409abd4d70850bff1` plus
the TiForth host adapter as ordinary source. TiForth
(<https://github.com/zanmato1984/tiforth>) pins this branch's commit in
`tests/host-parity/pins.json` (entry `tikv`) and runs its TiKV host tests
against it with `tests/host-parity/host-tests/tikv/fork.py` and `run.sh`.

## Modules

In `components/tidb_query_executors/src`:

- `runner.rs` offers the executors of a DAG to TiForth and `runner/routes.rs`
  records where each one ran;
- `tiforth_scan` and `tiforth_direct` decode the scan columns that TiForth
  reads into Arrow;
- `tiforth_projection` binds resolved expressions;
- `tiforth_grouped` holds the aggregations and TopN;
- `tiforth_stream` builds and drives a fragment;
- `tiforth_wire` encodes its result pages;
- `runner/host_parity.rs` holds the host suites' cases (`runner/locate*.rs`
  for the LOCATE suite). The Endpoint tests
  (`src/coprocessor/endpoint_tiforth_*_test.rs`) build with `testexport`.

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
| Adapter and host suites | `-p tidb_query_executors --features testexport` |
| HashAgg through the endpoint | `-p tests --test integrations` |
| Endpoint | `-p tikv --lib --no-default-features --features failpoints,testexport` |

The runners, fixtures and comparators stay in TiForth under
`tests/host-parity/host-tests/tikv`.
