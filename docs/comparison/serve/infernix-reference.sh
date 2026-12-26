#!/usr/bin/env bash
# infernix-reference.sh <command...>: serve Infernix as the reference for the coding tasks while a
# command runs: 16-bit keys and values, 16-bit activations in attention, and none of the aids that
# Outshine has no equal for. INFERNIX is its checkout, ARTIFACT the converted checkpoint.
set -euo pipefail
. "$(dirname "$0")/run.sh"
serve v1/models "${INFERNIX:?}/build/apps/infernix-serve" \
  "${ARTIFACT:-$WEIGHTS/Muse-Glimmer-1.5-30B-NVFP4-Infernix/Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix}" \
  --host 127.0.0.1 --port "${URL##*:}" --model-id muse-glimmer-1.5-30b \
  --kv-dtype bf16 --reproducible --max-context 262144 --max-concurrency "${CONVERSATIONS:-4}" \
  --reasoning-loop off --no-thinking-answer-room --end-in-thinking allow \
  --ram-free-mib 24576 --host-context-mib 16384 --pending-timeout-ms 600000 --vision \
  --spec dflash2 --draft-tokens auto --ngram-draft-tokens auto --log-stats-panel off -- "$@"
