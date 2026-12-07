#!/usr/bin/env bash
# One-time setup: put pi0.5's base weights and the PaliGemma tokenizer in
# /staging/l/labiosa/badfish/openpi_cache.tar (train.sh unpacks it as $OPENPI_DATA_HOME).
#
# Runs the download on the access point (it has internet; execute nodes don't, and
# uploading ~12.5 GB from here would be slower). No Hugging Face token is needed: the
# files come from openpi's public Google Cloud buckets.
#
# Usage: ./training/cluster/fetch_assets.sh
# Needs ~2x 12.5 GB free in /staging while it runs (download dir + tar); check first with
#   ssh labiosa@ap2001.chtc.wisc.edu get_quotas /staging/l/labiosa
set -euo pipefail

SUBMIT_HOST="${SUBMIT_HOST:-labiosa@ap2001.chtc.wisc.edu}"
STAGING_DIR="/staging/l/labiosa/badfish"
HERE="$(cd "$(dirname "$0")" && pwd)"

scp "$HERE/fetch_openpi_assets.py" "$SUBMIT_HOST:~/fetch_openpi_assets.py"
# The tar holds a top-level openpi_cache/ dir. tar keeps the mtimes, which matters:
# openpi re-downloads cached checkpoints older than early 2025 (download.py).
ssh "$SUBMIT_HOST" "set -e
  mkdir -p ${STAGING_DIR}
  python3 ~/fetch_openpi_assets.py ${STAGING_DIR}/openpi_cache
  tar -cf ${STAGING_DIR}/openpi_cache.tar.partial -C ${STAGING_DIR} openpi_cache
  mv ${STAGING_DIR}/openpi_cache.tar.partial ${STAGING_DIR}/openpi_cache.tar
  rm -rf ${STAGING_DIR}/openpi_cache ~/fetch_openpi_assets.py
  ls -lh ${STAGING_DIR}"
