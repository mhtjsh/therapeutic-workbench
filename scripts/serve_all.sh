#!/usr/bin/env bash
# Starts: llama-server (127.0.0.1:8089) if not running, then the workbench (API+UI) on the Tailscale IP only.
cd "$(dirname "$0")/.."
set -a; . ./.env; set +a
TSIP=${TSIP:-$(tailscale ip -4 | head -1)}; PORT=${UI_PORT:-8765}
docker start optimuskg-neo4j >/dev/null 2>&1
curl -s http://127.0.0.1:8089/health | grep -q ok || { nohup scripts/serve_llm.sh > logs/llama_server.log 2>&1 & }
export PYTHONPATH=src
echo "Workbench: http://$TSIP:$PORT  (token in .env as UI_TOKEN)"
exec .venv/bin/python -m uvicorn trag.server.app:app --host "$TSIP" --port "$PORT" --log-level warning
