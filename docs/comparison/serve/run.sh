# shellcheck shell=bash
# Sourced by the launchers in this directory.
ROOT=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../../..")
WEIGHTS=${WEIGHTS:-$ROOT/models}
export URL=${URL:-http://127.0.0.1:8001}

# serve <route> <server command...> -- <command...>: start the server with its log in $LOG, run the
# command once the route answers, then stop the server and remove the directory
# $CLEAN, if set.
serve() {
  local route=$1 server=() pid
  shift
  while [[ $1 != -- ]]; do
    server+=("$1")
    shift
  done
  shift
  LOG=${LOG:-$(mktemp --suffix=.log)}
  echo "server log: $LOG" >&2
  "${server[@]}" >"$LOG" 2>&1 &
  pid=$!
  # shellcheck disable=SC2064 # pid is local, so the trap needs its value now.
  trap "kill $pid 2>/dev/null; wait $pid 2>/dev/null || true; rm -rf ${CLEAN:+'$CLEAN'}" EXIT
  until curl -sf "$URL/$route" >/dev/null; do
    kill -0 "$pid" 2>/dev/null || {
      tail -15 "$LOG" >&2
      exit 1
    }
    sleep 0.5
  done
  "$@"
}
