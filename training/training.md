# Training: fine-tune pi0.5 (openpi) on CHTC

This fine-tunes Physical Intelligence's pi0.5 base model with their own code
([openpi](https://github.com/Physical-Intelligence/openpi), JAX) on the gut_fish demos. It's a full
fine-tune on one H100 or H200 on CHTC.

```
preprocessing/convert_to_openpi.py   recordings -> LeRobot v2.1 dataset (the format openpi reads)
training/badfish_openpi/              our openpi pieces: transforms, configs, entry points, offline eval
training/Dockerfile                   openpi at a pinned commit, deps from its uv.lock
training/cluster/                     submit file, job wrapper, upload/download scripts
```

openpi itself is not forked. `badfish_openpi.configs.register()` adds our configs to openpi's registry,
and `badfish_openpi.train` / `compute_norm_stats` run openpi's own `scripts/*.py` with them.

## What the model learns

| | |
|---|---|
| Input image | Wrist camera only (`left_wrist_0_rgb`). The third-person and right-wrist slots are masked out. Frames are stored at 320x180, and openpi pads them to 224x224. |
| State | Flange pose in the arm base frame: x, y, z in mm plus a 6D rotation (9 numbers, `preprocessing/pose_format.py`). |
| Actions | The next 30 poses (1 s at 30 fps), trained as offsets from the current pose. openpi's `DeltaActions` handles this, and the policy outputs absolute poses again. |
| Prompt | "gut the fish" (the `task` in each demo's `_meta.json`) |
| Normalisation | q01/q99 quantiles from openpi's `compute_norm_stats`. They are computed automatically on the first run. |

Configs (`training/badfish_openpi/configs.py`):
- `pi05_badfish`: batch 32, 20k steps, metrics logged every 50 steps, and openpi's default optimizer, LR schedule and EMA. Only the final checkpoint is saved and staged, so a job that dies early leaves none.
- `pi05_badfish_smoke`: the same model and data for 60 steps, without wandb.

## One-time setup

1. **Converter venv.** lerobot is pinned to the commit openpi pins.
   ```bash
   uv venv --python 3.11 preprocessing/.venv-openpi
   GIT_LFS_SKIP_SMUDGE=1 uv pip install --python preprocessing/.venv-openpi/bin/python -r preprocessing/requirements-openpi.txt
   ```
2. **Training image.** Build and push it (≈10 GB; Docker Desktop must be running):
   ```bash
   docker login -u labiosa
   docker buildx build --platform linux/amd64 -f training/Dockerfile \
       -t labiosa/badfish_openpi:0.1.0 --push training
   ```
   Bump the tag on every rebuild, and update it in `training/cluster/train.sub`.
3. **Staging space.** Check it first: `ssh labiosa@ap2001.chtc.wisc.edu get_quotas /staging/l/labiosa`. You need about:
   - 12.5 GB for the base weights (25 GB while fetching)
   - 2 GB for the datasets
   - about 12.5 GB per staged checkpoint (one per run)
4. **Base weights and tokenizer into /staging.** This runs on the access point, which has internet.
   ```bash
   ./training/cluster/fetch_assets.sh
   ```
5. **wandb key on the access point** (optional):
   ```bash
   printf '%s' '<key>' > ~/.wandb_key && chmod 600 ~/.wandb_key
   ```
   Runs log offline. Sync them afterwards with `wandb sync training/outputs/<job>_results/*/wandb/offline-run-*`.

## Each dataset / run

```bash
# 1. convert (from preprocessing/): the 12-01, 12-08 and 12-10 demos -> badfish/gut_fish_1210_wrist
#    (+ _eval for the held-out ones). Demos with mocap tracking gaps are skipped automatically.
cd preprocessing
R=../data_collection/recordings
.venv-openpi/bin/python convert_to_openpi.py $R/12-01-2026 $R/12-08-2026 $R/12-10-2026 \
    --exclude gut_fish_023 --holdout gut_fish_020 gut_fish_021 gut_fish_064 gut_fish_065 \
    --max-gap 0.15 --dry-run                             # check, then drop --dry-run, add --tar
cd ..

# 2. upload datasets and code
./training/cluster/upload_dataset.sh
./training/cluster/copy_to_cluster.sh

# 3. pilot first (commands.txt holds it: the full config for 2k of the 20k steps); 12 h queue
CONDOR_ARGS='-a JobLength=short' ./training/cluster/cluster_submit.sh
ssh labiosa@ap2001.chtc.wisc.edu 'tail -f ~/badfish/cluster/logs/<cluster>_0.out'

# 4. full run: put the line from commands_examples.txt into training/cluster/commands.txt,
#    re-run copy_to_cluster.sh, then cluster_submit.sh

# 5. watch the curves while it runs (see "Monitoring" below)
uv run training/cluster/plot_training.py --watch 120

# 6. results home (logs, wandb, norm stats, where the checkpoint was staged)
./training/cluster/copy_to_local.sh <cluster>
```

**Pilot checklist** (in `logs/<cluster>_0.out`, or `plot_training.py`):
- JAX sees the GPU.
- `Loaded norm stats` appears, or they are computed.
- The weights load from `openpi_cache` with no download attempt.
- The loss is printed every 50 steps and falls (warmup is the first 1k steps).
- No OOM.
- `Staging ... -> /staging/l/labiosa/badfish/checkpoints/pi05_badfish/pilot_2k_<cluster>/1999`

**Benchmark.** The `[timing]` lines split the job into unpacking, norm stats (first run only),
training (weights load + JIT compile + steps + final save) and staging; tqdm's `s/it` is the
steady-state step time. Full-run estimate ≈ fixed overhead + 20,000 × s/it. If that's over the 24 h
`medium` limit, lower `--num-train-steps` or move to `JobLength=long`.

`pi05_badfish_smoke` (60 steps) is still there for a quicker plumbing check after code changes.

## Monitoring

openpi prints `Step N: grad_norm=…, loss=…, param_norm=…` every `log_interval` steps, and the
submit file streams stdout to `~/badfish/cluster/logs/<cluster>_0.out` on the access point while
the job runs. `plot_training.py` reads those lines over ssh and plots them. It has no setup: uv
installs matplotlib on the fly.

```bash
uv run training/cluster/plot_training.py                  # newest job
uv run training/cluster/plot_training.py 123456 123460    # overlay runs
uv run training/cluster/plot_training.py --watch 120      # redraw every 2 min
uv run training/cluster/plot_training.py --out curves.png --no-show
```

It also prints the latest step, loss, tqdm's elapsed/remaining time and step rate, and any
traceback. The loss is the training flow-matching loss only; openpi has no validation loss.
For held-out numbers, use the offline eval below. wandb also logs the same metrics, offline,
synced after the job (see setup step 5).

**Offline eval.** It reports the position (mm) and rotation (deg) error of the predicted chunks on the held-out demos (the dataset's `_eval` set: `gut_fish_020`, `021`, `064`, `065`), at horizons 1–30, next to a "hold the current pose" baseline. Use it to compare runs before trying one on the arm.
- **Automatic:** every `badfish_openpi.train` job runs it on its final checkpoint after training, on the same GPU. `eval.json` and `eval.log` come home in the results. It can't fail the job or stop the checkpoint from being staged: errors are only reported, and it is cut off after `AUTO_EVAL_TIMEOUT_S` (default 3600). Put `AUTO_EVAL=0` in front of the command to skip it.
- **Separately:** for an older checkpoint, another held-out set (`--dataset`), or a run trained with model/data overrides (the automatic eval rebuilds the config by name), queue the `eval_offline` line from `commands_examples.txt` with the staged checkpoint path. Use `DATASETS=gut_fish_1210_wrist_eval.tar` so only the eval set is unpacked.

## Job layout on CHTC

```
/staging/l/labiosa/badfish/
  code/badfish_<folder>.tar.gz       copy_to_cluster.sh
  datasets/gut_fish_1201_wrist{,_eval}.tar   upload_dataset.sh
  openpi_cache.tar                   fetch_assets.sh (pi05_base params + paligemma tokenizer)
  checkpoints/<config>/<exp>_<cluster>/<step>/{params,assets}   written by train.sh at job exit
~/badfish/cluster/                   train.sub, train.sh, commands.txt, logs/, <job>_results/
```

`train.sh` unpacks the code, the datasets (`$HF_LEROBOT_HOME`) and the asset cache (`$OPENPI_DATA_HOME`) into job scratch, sets everything offline, and runs the command.
- **On exit,** including a time-limit SIGTERM, it copies the newest checkpoint's `params/` and `assets/` (norm stats) to staging. Those are all that inference needs. The optimizer state is not kept, so a run can't resume across jobs.
- **Leading `NAME=value` words** in a command line are exported, e.g. `WANDB_MODE=online` or `DATASETS=a.tar,b.tar`.

## Not done yet
- **Running the policy on the arm.** openpi's `scripts/serve_policy.py` serves a checkpoint over a websocket. It needs a GPU machine.
  - **Client inputs:** the client sends `observation/wrist_image` (the 1280x720 frame resized to 320x180 with `cv2.INTER_AREA`, RGB), `observation/state` (the current flange pose as 9 numbers) and `prompt`.
  - **Client outputs:** it receives 30 absolute poses, which go to IK through `pose_format.vec_to_pose`.
- **Per-step prompts** from the `steps` in `_meta.json` (4 steps per demo). The step marks in `gut_fish_014` and `gut_fish_020` look off.
- **Global camera:** `--cameras wrist global` in the converter, plus `cameras=("wrist", "global")` in the data config.
