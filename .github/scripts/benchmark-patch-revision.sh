#!/usr/bin/env bash
set -euo pipefail

# Keep host and guest builds local to each checkout and bypass setup's sccache.
unset CARGO_TARGET_DIR RUSTC_WRAPPER SP1_PATCH_TEST_SEED
cd "$1"
cargo run -p sp1-cli --no-default-features -- prove install-toolchain
sha=$(git rev-parse HEAD)
compiler=$(rustc +succinct --version)
echo "$1 $sha $compiler" | tee -a "$GITHUB_WORKSPACE/results/toolchains.txt"

# Tests append one entry at a time. Publish only a completed run.
cd patch-testing
SP1_PATCH_BENCH="$2.partial" cargo test --release -- --test-threads=1
mv "$2.partial" "$2"
