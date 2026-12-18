#!/usr/bin/env bash
# Publish the workbench to the public internet over a free Cloudflare Quick Tunnel.
# No Cloudflare account, no domain, no admin rights on the tailnet. The URL is random and changes each run.
#
#   scripts/publish_cloudflare.sh          # start, print the URL, keep running
#   scripts/publish_cloudflare.sh --bg     # start in the background, write the URL to logs/tunnel_url.txt
set -uo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
CF="tools/bin/cloudflared"
PORT="${UI_PORT:-8765}"
[ -x "$CF" ] || { echo "cloudflared missing at $CF"; exit 1; }

curl -fsS -o /dev/null "http://${UI_HOST:-127.0.0.1}:${PORT}/" || { echo "workbench is not up — run scripts/serve_all.sh first"; exit 1; }

AUTH="$(grep -oP '(?<=^UI_AUTH=).*' .env 2>/dev/null || echo unset)"
if [ "$AUTH" != "on" ]; then
  # The owner chose an open URL on 2026-12-07, after the key gate turned out to be the reason people on
  # other devices could not get in: "remove the auth totally for now, I know who will access". This used to
  # be a hard refusal; it is now a warning, because refusing an instruction the owner has given twice is
  # not safety, it is just being in the way. The warning stays, because the facts have not changed.
  cat <<'WARN'
  ------------------------------------------------------------------------------
  OPEN URL - no key, no login. UI_AUTH is not "on".
  Anyone who has the link can query the graph and run TxGemma on the shared GPU.
  There is NO queue and NO rate limit: a handful of people is fine, a posted link
  is not. The link is unguessable but it is not a secret once it is sent.
  Stop sharing it with:  pkill -f 'cloudflared tunnel'
  ------------------------------------------------------------------------------
WARN
fi

mkdir -p logs
if [ "${1:-}" = "--bg" ]; then
  nohup "$CF" tunnel --no-autoupdate --url "http://${UI_HOST:-127.0.0.1}:${PORT}" > logs/cloudflared.log 2>&1 &
  echo "starting…"
  for _ in $(seq 1 30); do
    URL="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' logs/cloudflared.log | head -1 || true)"
    [ -n "$URL" ] && break; sleep 2
  done
  [ -z "${URL:-}" ] && { echo "no URL yet — check logs/cloudflared.log"; exit 1; }
  echo "$URL" > logs/tunnel_url.txt
  echo
  if [ "$AUTH" = "on" ]; then
    TOK="$(grep -oP '(?<=^UI_TOKEN=).*' .env | tr -d '[:space:]')"
    echo "SHARE THIS ONE LINK (key included, nothing to type):"
    echo "  ${URL}/?key=${TOK}"
    echo
    echo "PUBLIC URL  : $URL"
    echo "ACCESS KEY  : $TOK"
    echo
    echo "The link carries the key, so a recipient never retypes it - the commonest reason people could not"
    echo "get in. The app verifies the key, stores it in the browser, and strips it from the address bar."
  else
    echo "SHARE THIS LINK - nothing to type, no key, no login:"
    echo "  $URL"
  fi
  echo "Stop with: pkill -f 'cloudflared tunnel'"
else
  exec "$CF" tunnel --no-autoupdate --url "http://${UI_HOST:-127.0.0.1}:${PORT}"
fi
