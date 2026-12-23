#!/usr/bin/env bash
# outshine.sh <command...>: serve this checkout's release build as its coding server while a command runs.
set -euo pipefail
. "$(dirname "$0")/run.sh"
PORT=${URL##*:} serve health "$ROOT/tools/outshine-code" serve -- "$@"
