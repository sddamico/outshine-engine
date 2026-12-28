#!/usr/bin/env bash
# Builds the CUDA kernels and the engine:
#   tools/build.sh [output]     by default target/outshine-engine
#   tools/build.sh --kernels    only what `blood check` and `blood test` need
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:-target/outshine-engine}
for cuda in "${CUDA_HOME:-/opt/cuda}" /usr/local/cuda; do
  [[ ! -x $cuda/bin/nvcc ]] || break
done

# Blood links only what is inside the package, so linker scripts there name CUDA's libraries.
libraries=engine/lib
mkdir -p "$libraries"
for name in cudart cublasLt cublas; do
  rm -f "$libraries/lib$name.so"
  echo "INPUT($cuda/lib64/lib$name.so)" >"$libraries/lib$name.so"
done

# Compiling the kernels takes over a minute.
compiler=$("$cuda/bin/nvcc" --version)
sources=$(cat kernels/* tools/build.sh - <<<"$compiler" | sha256sum)
built=$(cat "$libraries/sources" 2>/dev/null || true)
if [[ $sources != "$built" ]]; then
  work=$(mktemp -d)
  trap 'rm -r "$work"' EXIT
  "$cuda/bin/nvcc" -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a \
    -Xcompiler -fPIC -c kernels/engine.cu -o "$work/kernels.o"
  rm -f "$libraries/liboutshine_cuda.a"
  ar crs "$libraries/liboutshine_cuda.a" "$work/kernels.o"
  echo "$sources" >"$libraries/sources"
fi

blood pkg fetch

if [[ $output != --kernels ]]; then
  mkdir -p "$(dirname "$output")"
  blood build outshine.main -o "$output"
fi
