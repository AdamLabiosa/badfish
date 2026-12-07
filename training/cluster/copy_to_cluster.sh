#!/usr/bin/env bash
# Ship the code to CHTC: a code tarball to /staging/l/labiosa/badfish/code/ (read by
# train.sh on the execute node) and the submit files to ~/<remote_folder>/cluster on the
# access point (with code_tarball_name.txt naming that tarball).
#
# Usage (from anywhere in the repo): ./training/cluster/copy_to_cluster.sh [remote_folder]
# remote_folder defaults to "badfish". Use another one for a second, independent setup.
# Adapted from learning_to_act_while_thinking/cluster/copy_to_cluster.sh.
set -euo pipefail

SUBMIT_DEST="${1:-badfish}"
SUBMIT_HOST="${SUBMIT_HOST:-labiosa@ap2001.chtc.wisc.edu}"
STAGING_DIR="/staging/l/labiosa/badfish"

SUBMIT_DEST_SAFE="$(printf '%s' "$SUBMIT_DEST" | tr -c 'A-Za-z0-9_.-' '_')"
CODE_TARBALL="badfish_${SUBMIT_DEST_SAFE}.tar.gz"
CLUSTER_TARBALL="badfish_cluster.tar.gz"

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "Creating code bundle: $CODE_TARBALL"
tar -czf "$TMP/$CODE_TARBALL" \
  --exclude="__pycache__" --exclude="*.pyc" \
  training/badfish_openpi \
  preprocessing/pose_format.py

echo "Creating submit bundle"
tar -czf "$TMP/$CLUSTER_TARBALL" \
  --exclude="cluster/logs" --exclude="cluster/results" --exclude="cluster/*.tar.gz" \
  -C training cluster

echo "Uploading to $SUBMIT_HOST"
ssh "$SUBMIT_HOST" "mkdir -p ${STAGING_DIR}/code"
scp "$TMP/$CODE_TARBALL" "$SUBMIT_HOST:${STAGING_DIR}/code/"
scp "$TMP/$CLUSTER_TARBALL" "$SUBMIT_HOST:/home/labiosa/"

# Keep logs/ and results/ from earlier runs; replace everything else.
ssh "$SUBMIT_HOST" "\
  mkdir -p /home/labiosa/${SUBMIT_DEST}/cluster/logs /home/labiosa/${SUBMIT_DEST}/cluster/results && \
  find /home/labiosa/${SUBMIT_DEST}/cluster -mindepth 1 -maxdepth 1 ! -name logs ! -name results -exec rm -rf {} + && \
  tar -xzf /home/labiosa/${CLUSTER_TARBALL} -C /home/labiosa/${SUBMIT_DEST} && \
  chmod +x /home/labiosa/${SUBMIT_DEST}/cluster/*.sh && \
  printf '%s\n' '${CODE_TARBALL}' > /home/labiosa/${SUBMIT_DEST}/cluster/code_tarball_name.txt && \
  rm -f /home/labiosa/${CLUSTER_TARBALL}"

echo "Done. Edit commands.txt if needed, then: ./training/cluster/cluster_submit.sh ${SUBMIT_DEST}"
