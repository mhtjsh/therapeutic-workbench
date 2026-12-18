#!/usr/bin/env bash
# Publish the workbench to the public internet over Tailscale Funnel.
#
# PREREQUISITE (one-off, admin only, cannot be done from the CLI):
#   1. enable Serve/Funnel for this tailnet:  https://login.tailscale.com/f/serve?node=npXb8XQEDb11CNTRL
#   2. in the ACL policy, grant this node the "funnel" nodeAttr:
#        "nodeAttrs": [{ "target": ["<your-tailscale-host>"], "attr": ["funnel"] }]
# Then run this script.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
HOST="$(tailscale status --json | python3 -c 'import sys,json;print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))')"
PORT="${UI_PORT:-8765}"

curl -fsS -o /dev/null "http://${UI_HOST:-127.0.0.1}:${PORT}/" || { echo "workbench is not up on :${PORT} — run scripts/serve_all.sh first"; exit 1; }

tailscale serve --bg --https=443 "http://${UI_HOST:-127.0.0.1}:${PORT}"
tailscale funnel --bg 443
echo
tailscale funnel status
echo
echo "PUBLIC URL:  https://${HOST}/"
echo
echo "This is the OPEN INTERNET, not just your tailnet. Anyone with the link can use it,"
echo "and UI_AUTH is currently '$(grep -oP '(?<=^UI_AUTH=).*' .env 2>/dev/null || echo unset)'."
echo "To take it down again:  tailscale funnel --https=443 off && tailscale serve --https=443 off"
