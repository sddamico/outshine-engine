#!/usr/bin/env bash
# Runs every check that needs the GPU, which has to be free:
#   tools/gpu-tests.sh [integration | kernels | engine] [pytest arguments for integration]
# or lets random clients loose on a server for as long as you give them:
#   tools/gpu-tests.sh soak [--minutes N] [--seed TEXT] [--replay FILE]
# Set PYTHON to one that has pytest, PyTorch, safetensors and Pillow.
set -euo pipefail
cd "$(dirname "$0")/.."
python=$(command -v "${PYTHON:-python3}")
export OUTSHINE_MODEL=${OUTSHINE_MODEL:-models/Muse-Glimmer-1.5-30B-NVFP4}
# A server may be running from target/outshine-engine, and must not come back as this build.
export OUTSHINE_BINARY=$PWD/target/tests/outshine-engine
suites=(integration kernels engine)
case ${1:-} in
  integration | kernels | engine | soak)
    suites=("$1")
    shift
    ;;
  *) ;; # all of them
esac

users=$(nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader)
if [[ -n $users ]]; then
  echo "the GPU is in use, and the tests need all of it:" >&2
  echo "$users" >&2
  exit 1
fi

integration() { "$python" -m pytest "$@"; }
kernels() {
  "${CUDA_HOME:-/opt/cuda}/bin/nvcc" -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a -Xcompiler -fPIC \
    -shared kernels/engine.cu -lcublasLt -lcublas -o artifacts/liboutshine_cuda.so
  "$python" tests/kernels.py
  "$python" tests/head_scales.py
  "$python" tests/prepare_media.py
  "$OUTSHINE_BINARY" vision "$OUTSHINE_MODEL" artifacts/shapes.png
  "$python" tests/vision_reference.py image
  "$OUTSHINE_BINARY" video "$OUTSHINE_MODEL" artifacts/moving-ball.mp4
  "$python" tests/vision_reference.py video
}
# Each test loads the model, so only one runs at a time.
engine() { BLOOD_JOBS=1 blood test --release --tag gpu; }
soak() { PYTHONPATH=tests "$python" tests/integration/soak.py "$@"; }

mkdir -p artifacts
tools/build.sh "$OUTSHINE_BINARY"
failed=()
for suite in "${suites[@]}"; do
  echo "== $suite"
  # A subshell without a condition around it, so that `set -e` stops the suite.
  set +e
  (
    set -e
    "$suite" "$@"
  )
  status=$?
  set -e
  ((status == 0)) || failed+=("$suite")
done
if ((${#failed[@]})); then
  echo "FAILED: ${failed[*]}"
  exit 1
fi
echo "all passed: ${suites[*]}"
