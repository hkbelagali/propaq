#!/usr/bin/env bash
set -euo pipefail
example_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# The repository enables target-cpu=native. Use a portable x86-64 driver so a
# build on a newer development CPU can also run on an AMR node. LLVM kernels
# still compile for the CPU on which the example is executed.
RUSTFLAGS="-C target-cpu=x86-64" cargo build --release --offline \
    --manifest-path "$example_dir/native/Cargo.toml"
