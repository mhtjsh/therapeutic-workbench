#!/usr/bin/env bash
# Take the public Funnel down. The app stays reachable on the tailnet.
set -uo pipefail
tailscale funnel --https=443 off 2>/dev/null || true
tailscale serve --https=443 off 2>/dev/null || true
tailscale funnel status 2>&1 | head -3
echo "public funnel is off; workbench still at http://100.117.58.12:8765 on the tailnet"
