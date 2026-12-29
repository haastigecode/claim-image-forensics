#!/usr/bin/env bash
# Run evaluation.benchmark until it completes, resuming after a crash, a kill or an out-of-memory stop.
#
#   scripts/run_benchmark_retry.sh OUT_DIR [evaluation.benchmark arguments...]
#   e.g. scripts/run_benchmark_retry.sh results/benchmark-core --core --limit 2000 --probe-patch-batch-size 1
#
# The first attempt runs with --out OUT_DIR, every later one with --resume OUT_DIR and the same
# arguments: images already scored are kept (the benchmark refuses a resume with changed parameters).
# A configuration error (the benchmark prints "error: ...") stops at once; any other failure, such as
# exit 137 (killed, usually out of memory), is retried after RETRY_WAIT seconds, at most MAX_TRIES times.
#
# To survive VS Code reloads, start it detached:
#   setsid nohup scripts/run_benchmark_retry.sh results/benchmark-core --core ... > /dev/null 2>&1 &
# Progress: OUT_DIR/retry.log (attempts and exit codes) and OUT_DIR/attempt-N.log (benchmark output).
set -uo pipefail
cd "$(dirname "$0")/.."

if [ $# -lt 1 ]; then
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
fi
OUT="$1"; shift
for arg in "$@"; do
  case "$arg" in
    --out|--resume|--dry-run) echo "pass OUT_DIR as the first argument, not $arg" >&2; exit 2 ;;
  esac
done
MAX_TRIES="${MAX_TRIES:-10}"
RETRY_WAIT="${RETRY_WAIT:-60}"
PYTHON="${PYTHON:-.venv/bin/python}"
export PYTHONUNBUFFERED=1
mkdir -p "$OUT"

log() { echo "$(date -Is) $*" | tee -a "$OUT/retry.log"; }

for try in $(seq 1 "$MAX_TRIES"); do
  if [ -f "$OUT/run.json" ]; then target=(--resume "$OUT"); else target=(--out "$OUT"); fi
  log "attempt $try/$MAX_TRIES: evaluation.benchmark ${target[*]} $*"
  "$PYTHON" -m evaluation.benchmark "${target[@]}" "$@" > "$OUT/attempt-$try.log" 2>&1
  code=$?
  if [ "$code" -eq 0 ]; then
    log "finished (attempt $try)"
    exit 0
  fi
  if grep -q '^error: ' "$OUT/attempt-$try.log"; then
    log "configuration error, not retrying: $(grep '^error: ' "$OUT/attempt-$try.log" | tail -1)"
    exit "$code"
  fi
  case "$code" in
    137) why="killed (SIGKILL; usually out of memory)" ;;
    139) why="segmentation fault" ;;
    143) why="terminated (SIGTERM)" ;;
    *)   why="exit $code" ;;
  esac
  log "attempt $try failed: $why; last line: $(tail -1 "$OUT/attempt-$try.log")"
  if [ "$code" -eq 143 ]; then
    log "stopped on request, not retrying"
    exit "$code"
  fi
  [ "$try" -lt "$MAX_TRIES" ] && sleep "$RETRY_WAIT"
done
log "giving up after $MAX_TRIES attempts"
exit 1
