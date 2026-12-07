#!/usr/bin/env bash
# Bring finished jobs' small results home (logs, wandb offline runs, norm stats, eval JSON,
# staged_checkpoints.txt) into training/outputs/. Checkpoints stay in /staging.
#
# Usage: ./training/cluster/copy_to_local.sh [cluster_id ...] [--folder remote_folder]
# With no cluster ids it fetches every *_results directory in the submit folder.
set -euo pipefail

SUBMIT_HOST="${SUBMIT_HOST:-labiosa@ap2001.chtc.wisc.edu}"
SUBMIT_DEST="badfish"
CLUSTERS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --folder) SUBMIT_DEST="$2"; shift 2 ;;
    *) CLUSTERS+=("$1"); shift ;;
  esac
done

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
DEST="training/outputs"
mkdir -p "$DEST"

if [[ ${#CLUSTERS[@]} -eq 0 ]]; then
  PATTERN='*_results'
  LOGS='logs'
else
  PATTERN="$(printf '%s_*_results ' "${CLUSTERS[@]}")"
  LOGS="$(printf 'logs/%s_* ' "${CLUSTERS[@]}")"
fi

# One tar stream: much faster than scp -r over many small files through the jump host.
ssh "$SUBMIT_HOST" "cd ~/${SUBMIT_DEST}/cluster && tar -czf - ${PATTERN} ${LOGS} 2>/dev/null || true" \
  | tar -xzf - -C "$DEST"
echo "Fetched into $DEST:"
ls "$DEST"
find "$DEST" -name staged_checkpoints.txt -exec cat {} \; 2>/dev/null || true
