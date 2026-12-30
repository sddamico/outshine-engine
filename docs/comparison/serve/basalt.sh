#!/usr/bin/env bash
# basalt.sh <slots> <command...>: serve Basalt with that many conversations at a time while a command runs. BASALT is its checkout, PACK the converted checkpoint.
set -euo pipefail
. "$(dirname "$0")/run.sh"
slots=$1
shift
serve health "${BASALT:?}/bin/basalt" serve \
  "${PACK:-$WEIGHTS/Muse-Glimmer-1.5-30B-NVFP4-Basalt/Muse-Glimmer-1.5-30B-NVFP4.basalt}" \
  --host 127.0.0.1 --port "${URL##*:}" --max-context 262144 --max-running "$slots" --kv int8 --spec 16 \
  --vision dynamic --conversation-cache-mib 32768 --answer-room 0 -- "$@"
