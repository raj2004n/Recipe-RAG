#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export RECIPE_RAG_API_KEYS="${RECIPE_RAG_API_KEYS:-{\"dev-admin-key\":\"admin\",\"dev-public-key\":\"public\"\}}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

# 0.0.0.0 is a bind address, not something a browser can open
OPEN_HOST="$HOST"
if [ "$OPEN_HOST" = "0.0.0.0" ]; then
  OPEN_HOST="127.0.0.1"
fi
URL="http://${OPEN_HOST}:${PORT}/"

.venv/bin/python -m uvicorn src.serve.app:create_app \
  --factory \
  --host "$HOST" \
  --port "$PORT" &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true' EXIT INT TERM

(
  until curl -sf "$URL" >/dev/null 2>&1; do sleep 0.5; done
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL"
  else
    printf 'Open %s\n' "$URL"
  fi
) &
wait "$server_pid"
