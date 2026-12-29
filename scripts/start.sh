#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -x .venv/bin/python ]; then python3 -m venv .venv; fi
if [ ! -f .venv/.installed ] || [ "${1:-}" = --rebuild ]; then
  .venv/bin/python -m pip install -r requirements.txt
  touch .venv/.installed
fi
if [ ! -f frontend/dist/index.html ] || [ ! -f frontend/dist/reference.html ] || [ "${1:-}" = --rebuild ]; then
  (cd frontend
   if command -v pnpm >/dev/null; then pnpm install --frozen-lockfile; else npm install --no-package-lock; fi
   node node_modules/typescript/bin/tsc --noEmit
   node node_modules/vite/bin/vite.js build)
fi
echo "Sign in as operator with the password from DATA_DIR/.operator-token (default .data)."
exec .venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port "${PORT:-8765}" --no-access-log
