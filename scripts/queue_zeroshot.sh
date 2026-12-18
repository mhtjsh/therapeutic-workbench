#!/usr/bin/env bash
cd "$(dirname "$0")/.."
until [ -f runs/random_v1/metrics.json ] || [ -f runs/final_v1/metrics.json ]; do sleep 20; done
PYTHONPATH=src exec .venv/bin/python -u -m txgnn.train --mode zeroshot --name zeroshot_v1 --pre 150 --ft 200 > logs/txgnn_zeroshot.log 2>&1
