#!/usr/bin/env bash
# Run the app WITHOUT Docker or sudo (for VMs where you have no admin rights yet).
# Uses uv (installed into your home folder) to create the Python environment.
#   bash deploy/run_no_docker.sh start | stop | status | logs
# Note: the app does not restart automatically after a VM reboot; run "start" again.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
PIDFILE="$HOME/stair_app.pid"; LOG="$HOME/stair_app.log"; PORT="${PORT:-8501}"

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

stop() {
  if running; then kill "$(cat "$PIDFILE")" && echo "stopped"; else echo "not running"; fi
  rm -f "$PIDFILE"
}

start() {
  [ -f .env ] || { echo "missing .env (cp .env.example .env, then fill it in)"; exit 1; }
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -d .venv ] || uv venv .venv
  uv pip install --python .venv/bin/python -q -r requirements-app.txt
  running && stop
  set -a; . ./.env; set +a               # GEMINI_API_KEY, APP_PASSWORD, ...
  export STAIR_APP_DATA="$HOME/stair_app_data"
  nohup .venv/bin/streamlit run app/streamlit_app.py --server.address=0.0.0.0 \
      --server.port="$PORT" --server.headless=true --browser.gatherUsageStats=false \
      --server.maxUploadSize=100 > "$LOG" 2>&1 &
  echo $! > "$PIDFILE"
  for i in $(seq 1 30); do
    if curl -fs "http://localhost:$PORT/_stcore/health" >/dev/null 2>&1; then
      echo "app is running on port $PORT (log: $LOG)"; return 0
    fi
    sleep 2
  done
  echo "app did not start; last log lines:"; tail -n 30 "$LOG"; exit 1
}

case "${1:-start}" in
  start) start ;;
  stop) stop ;;
  status) running && echo "running (pid $(cat "$PIDFILE"))" || echo "not running" ;;
  logs) tail -n 50 -f "$LOG" ;;
  *) echo "usage: $0 start|stop|status|logs"; exit 1 ;;
esac
