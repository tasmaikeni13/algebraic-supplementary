#!/usr/bin/env bash
# Sync standard_sink/ to the same absolute path on the named TPU slice workers.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HOSTS=("$@")
if [ ${#HOSTS[@]} -eq 0 ]; then HOSTS=(w0 w1 w2 w3 w4 w5 w6 w7); fi
LOCAL_HOST="$(hostname)"
for worker in "${HOSTS[@]}"; do
  ssh "$worker" "mkdir -p '$REPO_ROOT/standard_sink'"
  if [ "$(ssh "$worker" hostname)" = "$LOCAL_HOST" ]; then continue; fi
  rsync -a --delete --exclude runs --exclude data/evals --exclude data/recall \
    --exclude '*.egg-info' --exclude '__pycache__' --exclude .pytest_cache \
    "$REPO_ROOT/standard_sink/" "$worker:$REPO_ROOT/standard_sink/"
done
printf 'standard_sink synced to %s.\n' "${HOSTS[*]}"
