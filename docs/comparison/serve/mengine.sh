#!/usr/bin/env bash
# mengine.sh <command...>: serve mengine with Meta's weights while a command runs. MENGINE is its checkout.
set -euo pipefail
. "$(dirname "$0")/run.sh"
model=$WEIGHTS/Muse-Glimmer-1.5-30B-NVFP4
serve v1/models "${MENGINE:?}/build/apps/mengine-serve" --model-dir "$model" --dflash-dir "$model-assistant" \
  --host 127.0.0.1 --port "${URL##*:}" --ctx auto --kv nvfp4 --spec auto --prefill-chunk 4096 -- "$@"
