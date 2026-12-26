#!/usr/bin/env bash
# Fuzzes what reads input from outside, without a GPU:
#   tools/fuzz.sh [seconds for each target] [target...]
# The targets run side by side and share the cores. What they learn stays in `fuzz/corpus`,
# and an input that breaks a check goes to `fuzz/artifacts`. `mise install` gets cargo-fuzz.
set -euo pipefail
cd "$(dirname "$0")/.."
seconds=${1:-60}
shift || true
targets=("$@")
((${#targets[@]})) || targets=(request reply image safetensors)
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$PWD/target/fuzz}
# AddressSanitizer needs a nightly compiler, and the code under test has no `unsafe`.
options=(--sanitizer none)
cargo fuzz build "${options[@]}"

jobs=$(($(nproc) / ${#targets[@]}))
logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT
pids=()
# An accepted image of 130 megapixels takes 20 s in this build, and over a minute on a busy
# machine, so only what takes minutes counts as endless.
for target in "${targets[@]}"; do
  mkdir -p "fuzz/corpus/$target"
  cargo fuzz run "${options[@]}" --jobs "$((jobs > 0 ? jobs : 1))" "$target" \
    "fuzz/corpus/$target" "fuzz/seeds/$target" -- \
    -dict=fuzz/tokens.dict -max_total_time="$seconds" -max_len=8192 \
    -timeout=300 -rss_limit_mb=4096 -ignore_timeouts=0 -ignore_ooms=0 \
    >"$logs/$target" 2>&1 &
  pids+=($!)
done
failed=0
for i in "${!pids[@]}"; do
  if wait "${pids[i]}"; then
    # The last line of progress: inputs tried, coverage and speed.
    progress=$(awk '/^#[0-9]+: cov/ { last = $0 } END { print last }' "$logs/${targets[i]}")
    echo "ok      ${targets[i]}: $progress"
  else
    failed=1
    echo "FAILED  ${targets[i]}"
    tail -40 "$logs/${targets[i]}" | sed 's/^/    /'
  fi
done
exit "$failed"
