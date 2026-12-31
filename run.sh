#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
echo "Dashboard: http://localhost:8000"
.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000
