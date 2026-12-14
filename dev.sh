#!/usr/bin/env bash
# Start the FastAPI backend (port 8000) and the Vite dev server (port 5173) together.
# Open http://localhost:5173 — the dev server proxies /api to the backend.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$ROOT/.venv/bin/python"
[ -x "$PYTHON" ] || PYTHON="python3"

"$PYTHON" -m uvicorn --app-dir "$ROOT/backend" app.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!
trap 'kill "$API_PID" 2>/dev/null || true' EXIT INT TERM

cd "$ROOT/frontend"
[ -d node_modules ] || npm install
npm run dev -- --host 127.0.0.1 --port 5173
