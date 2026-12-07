#!/usr/bin/env bash
# Submit every line of commands.txt (as installed by copy_to_cluster.sh) on the access point.
# commands.txt holds only job lines, no comments or blank lines: examples are in commands_examples.txt.
#
# Usage: ./training/cluster/cluster_submit.sh [remote_folder]
# Extra condor_submit arguments via CONDOR_ARGS, e.g. the smoke run on the 12 h queue:
#   CONDOR_ARGS='-a JobLength=short' ./training/cluster/cluster_submit.sh
set -euo pipefail

SUBMIT_DEST="${1:-badfish}"
SUBMIT_HOST="${SUBMIT_HOST:-labiosa@ap2001.chtc.wisc.edu}"

ssh "$SUBMIT_HOST" "cd ~/${SUBMIT_DEST}/cluster && echo '--- commands.txt:' && cat commands.txt && \
  condor_submit ${CONDOR_ARGS:-} train.sub"
echo "Follow with: ssh $SUBMIT_HOST 'tail -f ~/${SUBMIT_DEST}/cluster/logs/<cluster>_0.out'"
