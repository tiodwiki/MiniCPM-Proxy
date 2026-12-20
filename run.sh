#!/usr/bin/env bash
# Start the local OpenAI-compatible proxy.
set -euo pipefail
cd "$(dirname "$0")"

KEY_FILE="$(pwd)/.api-key"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8010}"

ARGS=(--host "$HOST" --port "$PORT")
case " $* " in
  *" --allow-no-auth "*) ;;
  *) ARGS+=(--api-key-file "$KEY_FILE") ;;
esac

exec python3 proxy.py "${ARGS[@]}" "$@"
