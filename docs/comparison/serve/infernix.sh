#!/usr/bin/env bash
# infernix.sh <command...>: serve Infernix while a command runs. INFERNIX is its checkout, ARTIFACT the converted checkpoint.
set -euo pipefail
. "$(dirname "$0")/run.sh"
# Its cache file is allocated at its full 64 GiB.
cache=$ROOT/artifacts/infernix-cache
mkdir -p "$cache"
CLEAN=$cache
serve v1/models "${INFERNIX:?}/build/apps/infernix-serve" \
  "${ARTIFACT:-$WEIGHTS/Muse-Glimmer-1.5-30B-NVFP4-Infernix/Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix}" \
  --host 127.0.0.1 --port "${URL##*:}" --model-id muse-glimmer-1.5-30b \
  --ram-free-mib 24576 --host-context-mib 32768 --ssd-context-gib 64 --ssd-context-dir "$cache" \
  --restore-reasoning --max-concurrency 2 --vision --kv-dtype int8 --max-context 1048576 \
  --spec dflash2 --draft-tokens auto --ngram-draft-tokens auto --reasoning-loop conclude --log-stats-panel off -- "$@"
