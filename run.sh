#!/usr/bin/env bash
# NeuroFuse launcher (Ubuntu/Linux equivalent of run.bat)
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
APP="$ROOT/django_app"

if [ ! -f "$APP/manage.py" ]; then
  echo "NeuroFuse could not find django_app/manage.py" >&2
  exit 1
fi

# Interpreter: honour $PYTHON_EXE, else the dedicated Django venv.
if [ -z "${PYTHON_EXE:-}" ]; then
  if [ -x "$ROOT/.venv-django/bin/python" ]; then
    PYTHON_EXE="$ROOT/.venv-django/bin/python"
  elif [ -x "$ROOT/.venv/bin/python" ]; then
    PYTHON_EXE="$ROOT/.venv/bin/python"
  else
    PYTHON_EXE="python3"
  fi
fi
if ! command -v "$PYTHON_EXE" >/dev/null 2>&1 && [ ! -x "$PYTHON_EXE" ]; then
  echo "NeuroFuse could not find a Python interpreter at '$PYTHON_EXE'" >&2
  exit 1
fi

# First free TCP port from 8000 upwards (replaces the PowerShell probe).
port_in_use() {
  (exec 3<>"/dev/tcp/127.0.0.1/$1") >/dev/null 2>&1 && exec 3>&- && return 0
  return 1
}
PORT=8000
while [ "$PORT" -lt 8100 ] && port_in_use "$PORT"; do
  PORT=$((PORT + 1))
done

export NEUROFUSE_ENV="${NEUROFUSE_ENV:-local}"
export MRI_DEMO_ENABLED="${MRI_DEMO_ENABLED:-1}"

VOICE_DATASET_DIR="$ROOT/voice_features_dataset"
if [ ! -d "$VOICE_DATASET_DIR" ] && [ -d "$ROOT/../voice_features_dataset" ]; then
  VOICE_DATASET_DIR="$(cd -- "$ROOT/../voice_features_dataset" && pwd)"
fi
export VOICE_DATASET_DIR

cd -- "$APP" || exit 1

LOG_DIR="$ROOT/.run-logs"
mkdir -p "$LOG_DIR"
WORKER_LOG="$LOG_DIR/inference_worker.log"

WORKER_PID=""
SERVER_PID=""
stop_pid() {
  local pid="$1" name="$2"
  [ -n "$pid" ] || return 0
  kill -0 "$pid" 2>/dev/null || return 0
  echo "Stopping $name (pid $pid)..."
  kill -TERM "$pid" 2>/dev/null
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 0.5
  done
  kill -KILL "$pid" 2>/dev/null
}

shutdown() {
  trap - INT TERM EXIT
  echo
  stop_pid "$SERVER_PID" "Django server"
  stop_pid "$WORKER_PID" "inference worker"
  wait 2>/dev/null
}
trap shutdown INT TERM EXIT

echo "Starting NeuroFuse on http://127.0.0.1:$PORT"
echo "Python:  $PYTHON_EXE"
echo "Dataset: $VOICE_DATASET_DIR"

"$PYTHON_EXE" manage.py run_inference_worker >>"$WORKER_LOG" 2>&1 &
WORKER_PID=$!
echo "Inference worker started (pid $WORKER_PID), logging to $WORKER_LOG"

"$PYTHON_EXE" manage.py runserver "127.0.0.1:$PORT" --noreload &
SERVER_PID=$!

# Wait on the server; Ctrl+C or SIGTERM tears down both children.
wait "$SERVER_PID"
