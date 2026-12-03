#!/bin/bash
# Create (or update) the Label Studio project for glacier crevasse segmentation.
#
# This script only loads the variables of .env and starts setup_labelstudio.py, which does
# the work (see its docstring for what it does and for the LABELSTUDIO_* variables).
# `make labelstudio` calls this script on every start; it is safe to re-run.
#
# Requires: docker (running), python3 (any version 3.8+; only the standard library is used).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"

# .env supplies defaults, but variables already set in your environment win -- the same
# precedence python-dotenv uses in src/utils/settings.py.
if [ -f "$ROOT/.env" ]; then
  while IFS= read -r line; do
    case "$line" in "" | "#"*) continue ;; esac
    key=${line%%=*}
    [ "$key" = "$line" ] && continue      # line has no '='
    [ -n "${!key+x}" ] && continue        # already set in the environment
    export "$key=${line#*=}"
  done < "$ROOT/.env"
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required to run this script but was not found on your PATH." >&2
  exit 1
fi

exec python3 "$HERE/setup_labelstudio.py"
