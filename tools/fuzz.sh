#!/usr/bin/env bash
# Fuzzes what reads input from outside, without a GPU:
#   tools/fuzz.sh [seconds for each target] [target...]
# The targets run side by side and share the cores. What they learn stays in `fuzz/corpus`,
# and an input that breaks a check goes to `fuzz/artifacts`.
set -euo pipefail
cd "$(dirname "$0")/.."
seconds=${1:-60}
shift || true
targets=("$@")
((${#targets[@]})) || targets=(request reply image safetensors)
logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT

# Blood compiles to LLVM's language, from which clang builds a program that counts what it runs.
build=target/fuzz
rm -rf "$build"
mkdir -p "$build/objects" fuzz/artifacts
tools/build.sh --kernels
blood build fuzz.main --emit ir -o "$build/code"
flags=$(sed -n 's/^cflags: //p' "$build/code/MANIFEST.txt")
read -ra flags <<<"$flags"
# shellcheck disable=SC2329 # `xargs` calls it
compile() {
  clang "${@:2}" -fsanitize=fuzzer-no-link -c "$1" -o "$build/objects/$(basename "$1").o"
}
export build
export -f compile
cores=$(nproc)
printf '%s\0' "$build"/code/*.ll fuzz/harness.c |
  xargs -0 -P "$cores" -I{} bash -c 'compile "$@"' compile {} "${flags[@]}"
fuzzer=$(clang -print-file-name=libclang_rt.fuzzer_no_main.a)
clang++ -Wl,--wrap=_exit,--wrap=raise "$build"/objects/*.o "$fuzzer" -o "$build/fuzz"

jobs=$((cores / ${#targets[@]}))
names=()
pids=()
export FUZZ_ARTIFACTS=fuzz/artifacts
# An image of 67 megapixels is accepted and takes seconds, and longer on a busy machine, so
# only what takes minutes counts as endless.
for target in "${targets[@]}"; do
  mkdir -p "fuzz/corpus/$target"
  for ((job = 0; job == 0 || job < jobs; job++)); do
    # Those of one target take over what the others have learned.
    FUZZ_TARGET=$target "$build/fuzz" "fuzz/corpus/$target" "fuzz/seeds/$target" \
      -artifact_prefix="$FUZZ_ARTIFACTS/$target-" -dict=fuzz/tokens.dict \
      -max_total_time="$seconds" -max_len=8192 -timeout=300 -rss_limit_mb=4096 \
      >"$logs/$target-$job" 2>&1 &
    names+=("$target-$job")
    pids+=($!)
  done
done
failed=0
for i in "${!pids[@]}"; do
  name=${names[i]}
  if wait "${pids[i]}"; then
    # Inputs tried, coverage and speed.
    progress=$(grep -a 'DONE' "$logs/$name" | tr -s '[:space:]' ' ')
    echo "ok      $name: $progress"
  else
    failed=1
    echo "FAILED  $name"
    tail -40 "$logs/$name" | sed 's/^/    /'
  fi
done
exit "$failed"
