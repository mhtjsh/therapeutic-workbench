#!/usr/bin/env bash
# Restart ONLY the workbench API (picks up Python changes; the frontend is served from disk so a rebuild is
# already live). Leaves Neo4j, llama-server and any cloudflared tunnel alone, so the public URL is unchanged.
#
# Why a script rather than a one-liner: `pkill -f uvicorn` typed into a shell matches that shell's own
# command line and kills the caller. Here the pattern is built at runtime so it cannot match this file.
set -uo pipefail
cd "$(dirname "$0")/.."
PAT="uvicorn""  *trag.server.app"
mapfile -t PIDS < <(pgrep -f "$PAT" || true)
for p in "${PIDS[@]:-}"; do [ -n "$p" ] && [ "$p" != "$$" ] && kill "$p" 2>/dev/null; done
sleep 2
for p in "${PIDS[@]:-}"; do [ -n "$p" ] && kill -9 "$p" 2>/dev/null; done
set -a; . ./.env; set +a
export PYTHONPATH=src
TSIP=${UI_HOST:-${TSIP:-127.0.0.1}}; PORT=${UI_PORT:-8765}
mkdir -p logs
setsid nohup .venv/bin/python -m uvicorn trag.server.app:app --host "$TSIP" --port "$PORT" --log-level warning \
  > logs/workbench.log 2>&1 &
for _ in $(seq 1 30); do
  sleep 1
  if curl -fsS -m 3 -o /dev/null "http://$TSIP:$PORT/api/auth-mode"; then echo "workbench up on $TSIP:$PORT"; exit 0; fi
done
echo "workbench did NOT come up - last log lines:"; tail -5 logs/workbench.log; exit 1
