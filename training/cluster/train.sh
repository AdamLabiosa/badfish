#!/usr/bin/env bash
# Job wrapper for openpi training/eval on CHTC (see train.sub, training/training.md).
#
# Usage: train.sh <star_separated_command> <cluster_id> <process_id>
#   e.g. python*-m*badfish_openpi.train*pi05_badfish*--exp-name=gut_fish_v1
# Leading NAME=value words are exported first, for this script and the command, e.g.
#   STAGE_ALL_STEPS=1*WANDB_MODE=online*python*-m*badfish_openpi.train*...
#
# Unpacks from /staging/l/labiosa/badfish: the code tarball (code/), the datasets
# (datasets/*.tar -> $HF_LEROBOT_HOME/badfish/) and the openpi asset cache
# (openpi_cache.tar: pi05_base weights + PaliGemma tokenizer -> $OPENPI_DATA_HOME),
# because execute nodes can't download anything.  On exit it copies the newest
# checkpoint's params/ + assets/ (what inference needs) to
# /staging/l/labiosa/badfish/checkpoints/<config>/<exp>_<cluster>/<step>/, and sends
# logs, wandb and norm stats home through transfer_output_files.
#
# Adapted from learning_to_act_while_thinking/cluster/eval.sh.
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <star_separated_command> <cluster_id> <process_id>" >&2
  exit 2
fi

cmd_arg="$1"
cluster="$2"
process="$3"
job_id="${cluster}_${process}"
initial_dir="$(pwd)"

IFS='*' read -r -a cmd_parts <<< "${cmd_arg}"
while [[ ${#cmd_parts[@]} -gt 0 && "${cmd_parts[0]}" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; do
  export "${cmd_parts[0]}"
  cmd_parts=("${cmd_parts[@]:1}")
done
if [[ ${#cmd_parts[@]} -eq 0 ]]; then
  echo "No command in '${cmd_arg}'" >&2
  exit 2
fi

STAGING="${BADFISH_STAGING:-/staging/l/labiosa/badfish}"
WORK_DIR="${initial_dir}/${job_id}_work"
RESULTS_PATH="${initial_dir}/${job_id}_results"
OUTPUT_PATH="outputs/chtc"
# Datasets to unpack (tars in $STAGING/datasets). Override with DATASETS=a.tar,b.tar in the command.
DATASETS="${DATASETS:-gut_fish_1210_wrist.tar,gut_fish_1210_wrist_eval.tar}"

# Wall-clock marks for benchmarking: "[timing] <what>: <seconds since job start> s".
mark() { echo "[timing] $1: ${SECONDS} s since start ($(date '+%F %T'))"; }

stage_checkpoints() {
  # checkpoints/<config>/<exp>/<step>/{params,train_state,assets}: keep params + assets of
  # the newest step (STAGE_ALL_STEPS=1: of every step still on disk). train_state is only
  # needed to resume, and is the bulk of it.
  [[ -d "${WORK_DIR}/checkpoints" ]] || return 0
  local exp_dir
  for exp_dir in "${WORK_DIR}"/checkpoints/*/*/; do
    [[ -d "${exp_dir}" ]] || continue
    local config exp steps
    config="$(basename "$(dirname "${exp_dir}")")"
    exp="$(basename "${exp_dir}")"
    steps="$(find "${exp_dir}" -mindepth 1 -maxdepth 1 -type d -exec basename {} \; | grep -E '^[0-9]+$' | sort -n || true)"
    [[ -n "${steps}" ]] || continue
    if [[ "${STAGE_ALL_STEPS:-0}" != "1" ]]; then
      steps="$(tail -n 1 <<< "${steps}")"
    fi
    local step dest
    for step in ${steps}; do
      if [[ ! -d "${exp_dir}/${step}/params" ]]; then
        echo "checkpoint ${exp_dir}${step} has no params/ (save interrupted?), skipping" >&2
        continue
      fi
      dest="${STAGING}/checkpoints/${config}/${exp}_${cluster}/${step}"
      echo "Staging ${exp_dir}${step} -> ${dest}"
      mkdir -p "${dest}"
      cp -r "${exp_dir}/${step}/params" "${dest}/"
      [[ -d "${exp_dir}/${step}/assets" ]] && cp -r "${exp_dir}/${step}/assets" "${dest}/"
      printf '%s\n' "${dest}" >> "${WORK_DIR}/${OUTPUT_PATH}/staged_checkpoints.txt"
    done
  done
}

collect_results() {
  local status=$?
  set +e
  mkdir -p "${WORK_DIR}/${OUTPUT_PATH}" "${RESULTS_PATH}"
  stage_checkpoints
  mark "job done (exit ${status})"
  # Norm stats are small and needed by anything that runs the policy.
  [[ -d "${WORK_DIR}/assets" ]] && cp -r "${WORK_DIR}/assets" "${WORK_DIR}/${OUTPUT_PATH}/norm_stats"
  local destination="${RESULTS_PATH}/${job_id}_chtc"
  rm -rf "${destination}"
  mv "${WORK_DIR}/${OUTPUT_PATH}" "${destination}"
  # HTCondor refuses to transfer symlinks to directories, and wandb leaves some.
  find "${RESULTS_PATH}" -type l -delete 2>/dev/null
  rm -rf "${WORK_DIR}"
  exit "${status}"
}
trap collect_results EXIT
# HTCondor sends SIGTERM on removal / at the time limit: exit so the EXIT trap still stages.
trap 'echo "SIGTERM received" >&2; exit 143' TERM

echo "Command: ${cmd_parts[*]}"
echo "Host: $(hostname)  Job: ${job_id}"
mark "job start"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

# --- code --------------------------------------------------------------------------------
if [[ -f "${initial_dir}/code_tarball_name.txt" ]]; then
  CODE_TARBALL="$(tr -d '\r\n' < "${initial_dir}/code_tarball_name.txt")"
else
  echo "No ${initial_dir}/code_tarball_name.txt (transferred by train.sub from copy_to_cluster.sh)." >&2
  exit 1
fi
if [[ ! -f "${STAGING}/code/${CODE_TARBALL}" ]]; then
  echo "Code bundle ${STAGING}/code/${CODE_TARBALL} is missing - re-run training/cluster/copy_to_cluster.sh." >&2
  exit 1
fi
mkdir -p "${WORK_DIR}/${OUTPUT_PATH}"
cd "${WORK_DIR}"
tar -xzf "${STAGING}/code/${CODE_TARBALL}"
export PYTHONPATH="${WORK_DIR}/training${PYTHONPATH:+:${PYTHONPATH}}"

# --- data and model assets ---------------------------------------------------------------
# Everything that would otherwise be downloaded or cached under $HOME goes to scratch
# (the container filesystem is read-only, and there is no network).
export HF_HOME="${WORK_DIR}/hf_home"
export HF_LEROBOT_HOME="${WORK_DIR}/lerobot"
export OPENPI_DATA_HOME="${WORK_DIR}/openpi_cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export XDG_CACHE_HOME="${WORK_DIR}/.cache" MPLCONFIGDIR="${WORK_DIR}/.cache/matplotlib"
# Write print()/tqdm.write output (openpi's "Step N: loss=..." lines) to the log as it
# happens: stdout is a pipe into tee, so Python would otherwise buffer it in 8 KB blocks.
export PYTHONUNBUFFERED=1
# Let JAX take most of the GPU (openpi's recommendation for training).
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"
mkdir -p "${HF_HOME}" "${HF_LEROBOT_HOME}/badfish" "${XDG_CACHE_HOME}"

IFS=',' read -r -a dataset_tars <<< "${DATASETS}"
for tarname in "${dataset_tars[@]}"; do
  [[ -n "${tarname}" ]] || continue
  if [[ ! -f "${STAGING}/datasets/${tarname}" ]]; then
    echo "Dataset ${STAGING}/datasets/${tarname} is missing - run training/cluster/upload_dataset.sh." >&2
    exit 1
  fi
  echo "Unpacking dataset ${tarname}"
  tar -xf "${STAGING}/datasets/${tarname}" -C "${HF_LEROBOT_HOME}/badfish"
done

if [[ ! -f "${STAGING}/openpi_cache.tar" ]]; then
  echo "${STAGING}/openpi_cache.tar is missing - run training/cluster/fetch_assets.sh once." >&2
  exit 1
fi
echo "Unpacking openpi asset cache"
tar -xf "${STAGING}/openpi_cache.tar" -C "${WORK_DIR}"   # -> openpi_cache/{openpi-assets,big_vision}/...
df -h "${WORK_DIR}" | tail -1
mark "data and assets unpacked"

# --- environment checks ------------------------------------------------------------------
source "${VENV:-/opt/venv}/bin/activate"
python --version
# REQUIRE_GPU=0 skips this (only for testing the wrapper off-cluster).
[[ "${REQUIRE_GPU:-1}" == "0" ]] || python - <<'PY'
import jax

print("JAX", jax.__version__, "devices:", jax.devices())
if not any(d.platform == "gpu" for d in jax.devices()):
    raise SystemExit("JAX did not detect a GPU")
import badfish_openpi.configs  # noqa: F401  (fails early if the code bundle is broken)
PY

# --- wandb ---------------------------------------------------------------------------------
# The key comes through transfer_input_files, so it is never in the image or in condor_q.
if [[ -f "${initial_dir}/.wandb_key" ]]; then
  WANDB_API_KEY="$(tr -d '\r\n' < "${initial_dir}/.wandb_key")"
  export WANDB_API_KEY
fi
# Offline by default (execute nodes may have no network); the run dir comes home with the
# results: `wandb sync <results>/.../wandb/offline-run-*`. Set WANDB_MODE=online in the command to try live.
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_DIR="${WORK_DIR}/${OUTPUT_PATH}/wandb"
export WANDB_CACHE_DIR="${WORK_DIR}/wandb_cache"
export WANDB_CONFIG_DIR="${WORK_DIR}/wandb_config"
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_CONFIG_DIR}"

# --- run -----------------------------------------------------------------------------------
# Run from WORK_DIR: openpi writes ./assets/<config>/... (norm stats) and ./checkpoints/....
echo "Running: ${cmd_parts[*]}"
mark "command start"
"${cmd_parts[@]}" 2>&1 | tee "${WORK_DIR}/${OUTPUT_PATH}/command.log"
mark "command done"

# --- offline eval of the new checkpoint ------------------------------------------------------
# After a successful badfish_openpi.train run, score its final checkpoint on the held-out demos
# (<config dataset>_eval, see eval_offline.py) while the GPU and the checkpoint are still here.
# Writes eval.json / eval.log into the results. Never fails the job or blocks staging: it is
# time-limited and its errors are only reported. AUTO_EVAL=0 turns it off.
# Note: it rebuilds the config by name, so training overrides that change the model or data
# (e.g. --model.action-horizon) are not applied; run eval_offline separately for those.
auto_eval() {
  local config="" i exp_dir step
  for i in "${!cmd_parts[@]}"; do
    [[ "${cmd_parts[$i]}" == "badfish_openpi.train" ]] && config="${cmd_parts[$((i + 1))]:-}"
  done
  [[ -n "${config}" ]] || return 0   # not a training command
  exp_dir="$(find "${WORK_DIR}/checkpoints/${config}" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | head -n 1)"
  step="$(find "${exp_dir:-/nonexistent}" -mindepth 1 -maxdepth 1 -type d -exec basename {} \; 2>/dev/null \
          | grep -E '^[0-9]+$' | sort -n | tail -n 1)"
  if [[ -z "${step}" || ! -d "${exp_dir}/${step}/params" ]]; then
    echo "auto eval: no checkpoint with params/ under checkpoints/${config}, skipping" >&2
    return 0
  fi
  echo "Auto eval: ${config} ${exp_dir}/${step}"
  mark "auto eval start"
  timeout "${AUTO_EVAL_TIMEOUT_S:-3600}" python -m badfish_openpi.eval_offline --config "${config}" \
      --checkpoint "${exp_dir}/${step}" --out "${OUTPUT_PATH}/eval.json" \
      2>&1 | tee "${WORK_DIR}/${OUTPUT_PATH}/eval.log"
  local status=$?
  mark "auto eval done (exit ${status})"
  return "${status}"
}
if [[ "${AUTO_EVAL:-1}" == "1" ]]; then
  # `if !` also turns off set -e inside the function, so nothing in it can end the job.
  if ! auto_eval; then
    echo "auto eval failed or timed out (see eval.log); the checkpoint is staged regardless" >&2
  fi
fi
