#!/bin/bash
# Create (or update) the Label Studio project for glacier crevasse segmentation.
#
# Every tile of every HDF5 frame in $DATA_DIR (or $DATA_DIR/$LABELSTUDIO_IMAGE_SUBDIR, if set,
# and any subdirectories below it) becomes one task. The tiles themselves
# are rendered on request by the tileserver container (tileserver/tileserver.py); a task only
# holds the tile's URL.
#
# Optional: if LABELSTUDIO_ASSIGNEE is set, only the tiles assigned to that person in the
# assignment file (made once for the team with assign_tiles.py) become tasks. Each task then
# also carries its `tier` (small/medium/large), `order`, and `reviewer`, and tasks are added
# in `order`, so Label Studio's default sequential sampling serves them in that order.
# LABELSTUDIO_MAX_TIER limits loading to that tier and the ones before it.
#
# Safe to re-run: it reuses an existing project and only adds tiles it hasn't added before, so
# `make labelstudio` calls it on every start. Run it again after you add frames to
# $DATA_DIR or edit label_config.xml.
#
# The work is done by load_tasks.py, next to this script.
#
# Requires: docker (running), python3 (any version 3.8+; only the standard library is used).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"

# .env supplies defaults, but variables already set in your environment win -- the same
# precedence python-dotenv uses in src/utils/settings.py. load_tasks.py reads the
# LABELSTUDIO_* and TILESERVER_URL settings (and their defaults) from the environment.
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

exec python3 "$HERE/load_tasks.py"
