#!/usr/bin/env bash
# Start the local OpenAI-compatible proxy (MiniCPM-V 4.7 35B-A3B only).
set -euo pipefail
cd "$(dirname "$0")"

KEY_FILE="$(pwd)/.api-key"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8010}"

# Direct mode (recommended): forward to the official OpenAI-compatible API
# with your own ModelBest key. Set UPSTREAM="" to fall back to the broken
# public demo Space.
UPSTREAM="${UPSTREAM:-https://api.modelbest.cn/v1}"
UPSTREAM_KEY_FILE="${UPSTREAM_KEY_FILE:-$(pwd)/.modelbest-key}"

if [ -n "$UPSTREAM" ]; then
  if [ ! -s "$UPSTREAM_KEY_FILE" ] && [ -z "${UPSTREAM_API_KEY:-${MODELBEST_API_KEY:-}}" ]; then
    echo "error: $UPSTREAM_KEY_FILE is missing/empty (create it or export UPSTREAM_API_KEY)" >&2
    exit 1
  fi
  exec python3 proxy.py --host "$HOST" --port "$PORT" --api-key-file "$KEY_FILE" \
    --upstream "$UPSTREAM" --upstream-key-file "$UPSTREAM_KEY_FILE" "$@"
else
  exec python3 proxy.py --host "$HOST" --port "$PORT" --api-key-file "$KEY_FILE" "$@"
fi
