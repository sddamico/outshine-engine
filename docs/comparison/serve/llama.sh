#!/usr/bin/env bash
# llama.sh <command...>: serve llama.cpp with Unsloth's NVFP4 GGUF while a command runs. LLAMA is its llama-server.
set -euo pipefail
. "$(dirname "$0")/run.sh"
model=$WEIGHTS/Muse-Glimmer-1.5-30B-NVFP4-GGUF
serve health "${LLAMA:-llama-server}" -m "$model/Muse-Glimmer-1.5-30B-NVFP4.gguf" \
  -md "$model/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf" --host 127.0.0.1 --port "${URL##*:}" \
  -ngl all --spec-draft-ngl all -fa on -np 1 -c 131072 -b 2048 -ub 512 -t 8 -tb 16 --jinja \
  --spec-type draft-dflash2 --spec-draft-n-max 15 --cache-type-k q4_1 --cache-type-v q4_1 \
  --cache-type-k-swa f16 --cache-type-v-swa f16 -- "$@"
