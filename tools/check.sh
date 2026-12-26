#!/usr/bin/env bash
# shellcheck disable=SC2329 # `start` calls the functions
# Runs every check that needs no GPU: linters, builds of the kernels and benchmarks, and
# unit tests. `mise install` gets the linters. Set PYTHON to one that has PyTorch.
set -euo pipefail
cd "$(dirname "$0")/.."
python=$(command -v "${PYTHON:-python3}")
cuda=${CUDA_HOME:-/opt/cuda}
nvcc=$cuda/bin/nvcc
logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT

shopt -s globstar
kernels=(kernels/*)
benches=(tools/*.cu)
scripts=(tools/*.sh docs/**/*.sh tools/outshine-code .githooks/*)

rust() {
  cargo fmt --check
  cargo clippy --locked --all-targets -- -D warnings
  cargo test --locked
}
# `tools/fuzz.sh` runs them.
fuzz_targets() {
  RUSTFLAGS="--cfg fuzzing -D warnings" cargo check --locked \
    --manifest-path fuzz/Cargo.toml --target-dir "${CARGO_TARGET_DIR:-target}/fuzz-check"
}
dependencies() {
  cargo deny check
  cargo machete
}
spelling() { typos; }
cuda_format() { clang-format --dry-run --Werror "${kernels[@]}" "${benches[@]}"; }
cuda_lint() {
  local flags=(-x cuda "--cuda-path=$cuda" --cuda-host-only -std=c++17
    -Wno-unknown-cuda-version -isystem "$cuda/include/cccl" -isystem "$cuda/include")
  clang-tidy --quiet "$1" -- "${flags[@]}"
}
cuda_build() {
  # -Wcomment objects to the build commands at the top of the benchmarks, and
  # -Wunused-parameter to a header of CUDA. clang-tidy checks ours.
  "$nvcc" -std=c++17 -Xcicc -O0 -Xptxas -O0 -gencode arch=compute_120a,code=sm_120a \
    -Werror all-warnings \
    -Xcompiler -Wall,-Wextra,-Wshadow,-Wno-comment,-Wno-unused-parameter,-Werror \
    -c "$1" -o "$logs/$(basename "$1").o"
}
python_lint() {
  ruff check .
  ruff format --check .
  basedpyright --pythonpath "$python"
  "$python" -m unittest tests/test_benchmark.py tests/test_harbor.py
}
shell_lint() {
  shellcheck "${scripts[@]}"
  shfmt -i 2 -ci -d "${scripts[@]}"
}

slots=$(nproc)
names=()
pids=()
running=0
# At most one check per processor runs at a time.
start() {
  local name=$1
  shift
  if ((running == slots)); then
    # How it ended shows below.
    wait -n || true
  else
    running=$((running + 1))
  fi
  # A subshell of its own, so that `set -e` stops a check at its first failure.
  (
    set -e
    "$@"
  ) >"$logs/$name" 2>&1 &
  names+=("$name")
  pids+=($!)
}
start rust rust
start fuzz-targets fuzz_targets
start dependencies dependencies
start spelling spelling
start python python_lint
start shell shell_lint
start cuda-format cuda_format
for file in kernels/engine.cu "${benches[@]}"; do
  start "lint-$(basename "$file")" cuda_lint "$file"
  start "build-$(basename "$file")" cuda_build "$file"
done

failed=0
for i in "${!pids[@]}"; do
  if wait "${pids[i]}"; then
    echo "ok      ${names[i]}"
  else
    failed=1
    echo "FAILED  ${names[i]}"
    sed 's/^/    /' "$logs/${names[i]}"
  fi
done
exit "$failed"
