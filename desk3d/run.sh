#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${PYTHON:-$root/.venv/bin/python}" -m uvicorn --app-dir "$root" desk3d.app:app \
  --host 127.0.0.1 --port "${PORT:-8002}" "$@"
