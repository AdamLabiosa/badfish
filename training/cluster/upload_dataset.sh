#!/usr/bin/env bash
# Copy converted dataset tarballs (preprocessing/convert_to_openpi.py --tar) to
# /staging/l/labiosa/badfish/datasets/, where train.sh unpacks them.
#
# Usage: ./training/cluster/upload_dataset.sh [tar ...]
# Default: gut_fish_1201_wrist.tar and gut_fish_1201_wrist_eval.tar from preprocessing/datasets/badfish/.
set -euo pipefail

SUBMIT_HOST="${SUBMIT_HOST:-labiosa@ap2001.chtc.wisc.edu}"
STAGING_DIR="/staging/l/labiosa/badfish/datasets"

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
if [[ $# -eq 0 ]]; then
  set -- preprocessing/datasets/badfish/gut_fish_1201_wrist.tar \
         preprocessing/datasets/badfish/gut_fish_1201_wrist_eval.tar
fi
for tar in "$@"; do
  [[ -f "$tar" ]] || { echo "Not found: $tar (convert with --tar first)" >&2; exit 1; }
done

ssh "$SUBMIT_HOST" "mkdir -p ${STAGING_DIR}"
for tar in "$@"; do
  echo "Uploading $tar ($(du -h "$tar" | cut -f1))"
  scp "$tar" "$SUBMIT_HOST:${STAGING_DIR}/"
done
ssh "$SUBMIT_HOST" "ls -lh ${STAGING_DIR}"
