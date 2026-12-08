#!/usr/bin/env bash
# Link the TiForth checkout that this TiKV adapter builds against.
#
#   tiforth/prepare.sh TIFORTH_DIR
#
# The adapter's manifest names TiForth as the sibling directory `tiforth`
# next to this checkout (../tiforth), and the workspace patches tipb with the
# sibling `tiforth-tipb`. This script points ../tiforth at TIFORTH_DIR and
# creates ../tiforth-tipb: tipb at the revision Cargo.lock pins, plus
# tiforth/tipb-protocol.patch. The tipb source is TIFORTH_TIPB_SOURCE, a local
# clone that contains that revision, or else Cargo's git checkouts under
# CARGO_HOME, or else (unless CARGO_NET_OFFLINE=true) the tipb repository.
# Nothing in this checkout is rewritten.
set -euo pipefail
[[ $# == 1 ]] || { echo 'usage: tiforth/prepare.sh TIFORTH_DIR' >&2; exit 2; }
here=$(cd "$(dirname "$0")/.." && pwd -P)
tiforth=$(cd "$1" && pwd -P)
parent=$(dirname "$here")
manifest=$here/components/tidb_query_executors/Cargo.toml
for crate in $(sed -n 's|^\(tiforth-[a-z-]*\) = { path = "../../../tiforth/crates/\1" }$|\1|p' "$manifest"); do
    [[ -f $tiforth/crates/$crate/Cargo.toml ]] || {
        echo "$tiforth is not a TiForth tree (missing crates/$crate)" >&2; exit 1; }
done
if [[ -n $(git -C "$here" status --porcelain --untracked-files=no) ]]; then
    echo "$here has local changes; prepare a clean adapter checkout" >&2
    exit 1
fi
# Both sides must build Broken Pipeline from the same revision; Cargo.lock
# records this one. A TiForth change to it needs a new commit here.
bp='^broken-pipeline = { git = "https://github.com/zanmato1984/broken-pipeline-rs", rev = "\([0-9a-f]\{40\}\)"'
ours=$(sed -n "s|$bp.*|\1|p" "$manifest")
theirs=$(sed -n "s|$bp.*|\1|p" "$tiforth/Cargo.toml")
if [[ -z $ours || $ours != "$theirs" ]]; then
    echo "TiForth pins broken-pipeline ${theirs:-?}; this adapter is locked to ${ours:-?}" >&2
    exit 1
fi

link="$parent/tiforth"
if [[ -e $link || -L $link ]]; then
    [[ $link -ef $tiforth ]] || { echo "$link already exists and is not $tiforth" >&2; exit 1; }
else
    ln -s "$tiforth" "$link"
fi

# The tipb revision the upstream lockfile resolved; the [patch] replaces it.
tipb_rev=59b678398b175538bba2599a1aefd3b4ecb1fd3d
tipb="$parent/tiforth-tipb"
patch="$here/tiforth/tipb-protocol.patch"
if [[ -e $tipb ]]; then
    # Reuse only an identical earlier preparation.
    if [[ $(git -C "$tipb" rev-parse HEAD 2>/dev/null) == "$tipb_rev" ]] &&
            git -C "$tipb" apply --reverse --check "$patch" 2>/dev/null &&
            [[ $(git -C "$tipb" status --porcelain | wc -l) -eq 1 ]]; then
        exit 0
    fi
    echo "$tipb already exists and is not tipb $tipb_rev with tiforth/tipb-protocol.patch" >&2
    exit 1
fi
source=${TIFORTH_TIPB_SOURCE:-}
if [[ -z $source ]]; then
    for candidate in "${CARGO_HOME:-$HOME/.cargo}"/git/checkouts/tipb-*/*; do
        if git -C "$candidate" cat-file -e "$tipb_rev^{commit}" 2>/dev/null; then
            source=$candidate
            break
        fi
    done
fi
if [[ -n $source ]]; then
    git clone --quiet --shared --no-checkout "$source" "$tipb"
elif [[ ${CARGO_NET_OFFLINE:-} == true ]]; then
    echo "set TIFORTH_TIPB_SOURCE to a local tipb clone that contains $tipb_rev" >&2
    exit 1
else
    git clone --quiet --no-checkout https://github.com/pingcap/tipb.git "$tipb"
fi
git -C "$tipb" -c advice.detachedHead=false checkout --quiet --detach "$tipb_rev"
git -C "$tipb" apply "$patch"
