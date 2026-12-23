#!/usr/bin/env bash
# loopy.sh <context> <command...>: serve Loopy's RTX 5090 preset while a command runs. LOOPY is its checkout, GGUF Meta's INT4 file.
set -euo pipefail
. "$(dirname "$0")/run.sh"
context=$1
shift
export LOOPY_GLIMMER_PREFIX_CACHE=1
serve v1/models "${LOOPY:?}/scripts/glimmer_5090.sh" serve "${GGUF:?}" \
  --host 127.0.0.1 --port "${URL##*:}" --parallel 1 --ctx-size "$context" -- "$@"
