"""Offline check of a trained policy on held-out demos: predicted vs. recorded action chunks.

    python -m badfish_openpi.eval_offline --config pi05_badfish \\
        --checkpoint /staging/l/labiosa/badfish/checkpoints/<run>/<step> --out outputs/chtc/eval.json

The held-out demos default to the config's dataset + "_eval" (--dataset to change it).
train.sh also runs this automatically at the end of every badfish_openpi.train job.

For every --stride'th frame of each held-out episode it runs the policy on that
frame's wrist image, state and task, exactly as a robot client would, and compares
the predicted chunk (absolute flange poses) with the poses the demonstrator actually
reached.  Reported per horizon: position error (mm) and rotation error (deg), next to
a "hold the current pose" baseline, which a useful policy has to beat clearly at the
longer horizons.  This needs a GPU (or a lot of patience on CPU).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from PIL import Image

HORIZONS = (1, 5, 10, 20, 30)


def rotations(vec: np.ndarray) -> np.ndarray:
    """(..., 9) pose vectors -> (..., 3, 3), re-orthonormalised (same as pose_format.vec_to_pose)."""
    a, b = vec[..., 3:6], vec[..., 6:9]
    c0 = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - np.sum(c0 * b, axis=-1, keepdims=True) * c0
    c1 = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([c0, c1, np.cross(c0, c1)], axis=-1)


def errors(pred: np.ndarray, true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-step position error (mm) and rotation angle (deg) between (H, 9) chunks."""
    pos = np.linalg.norm(pred[:, :3] - true[:, :3], axis=-1)
    rel = np.einsum("hji,hjk->hik", rotations(pred), rotations(true))
    cos = np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return pos, np.degrees(np.arccos(cos))


def load_episodes(root: pathlib.Path) -> list[dict]:
    tasks = {}
    for line in (root / "meta" / "tasks.jsonl").read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            tasks[entry["task_index"]] = entry["task"]
    episodes = []
    for path in sorted(root.glob("data/*/episode_*.parquet")):
        df = pd.read_parquet(path).sort_values("frame_index")
        episodes.append({
            "name": path.stem,
            "df": df,
            "state": np.stack(df["state"].to_numpy()).astype(np.float32),
            "actions": np.stack(df["actions"].to_numpy()).astype(np.float32),
            "task": tasks[int(df["task_index"].iloc[0])],
        })
    return episodes


def decode(cell) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="pi05_badfish")
    p.add_argument("--checkpoint", required=True, help="a checkpoint step dir (with params/ and assets/)")
    p.add_argument("--dataset", default=None,
                   help="repo id under $HF_LEROBOT_HOME, or a path to the dataset folder "
                        "(default: the config's dataset + '_eval', convert_to_openpi.py --holdout)")
    p.add_argument("--stride", type=int, default=10, help="evaluate every n-th frame")
    p.add_argument("--out", type=pathlib.Path, help="write the results as JSON here")
    args = p.parse_args()

    from openpi.policies import policy_config
    import openpi.training.config as _config

    from badfish_openpi import configs

    configs.register()
    config = _config.get_config(args.config)
    cameras = config.data.cameras  # type: ignore[attr-defined]
    policy = policy_config.create_trained_policy(config, args.checkpoint)
    horizon = config.model.action_horizon

    dataset = args.dataset or config.data.repo_id + "_eval"
    root = pathlib.Path(dataset)
    if not root.is_dir():
        root = pathlib.Path(os.environ.get("HF_LEROBOT_HOME", "~/.cache/huggingface/lerobot")).expanduser() / dataset
    if not (root / "meta" / "tasks.jsonl").is_file():
        raise SystemExit(f"no held-out dataset at {root}")
    episodes = load_episodes(root)
    if not episodes:
        raise SystemExit(f"no episodes under {root}")

    rows = {"model": {h: ([], []) for h in HORIZONS}, "hold": {h: ([], []) for h in HORIZONS}}
    per_episode = []
    for ep in episodes:
        n = len(ep["state"])
        ep_pos = []
        for t in range(0, n, args.stride):
            obs = {f"observation/{cam}_image": decode(ep["df"][f"{cam}_image"].iloc[t]) for cam in cameras}
            obs["observation/state"] = ep["state"][t]
            obs["prompt"] = ep["task"]
            pred = np.asarray(policy.infer(obs)["actions"])[:horizon]
            idx = np.minimum(np.arange(t, t + horizon), n - 1)
            true = ep["actions"][idx]
            hold = np.repeat(ep["state"][t][None], horizon, axis=0)
            for name, chunk in (("model", pred), ("hold", hold)):
                pos, rot = errors(chunk, true)
                for h in HORIZONS:
                    if h <= horizon:
                        rows[name][h][0].append(pos[h - 1])
                        rows[name][h][1].append(rot[h - 1])
            ep_pos.append(errors(pred, true)[0][min(horizon, 10) - 1])
        per_episode.append({"episode": ep["name"], "frames": n, "pos_err_mm_at_10": float(np.mean(ep_pos))})
        print(f"{ep['name']}: {n} frames, mean position error at step 10: {np.mean(ep_pos):.1f} mm")

    summary = {
        name: {
            str(h): {"pos_mm": float(np.mean(v[0])), "rot_deg": float(np.mean(v[1]))}
            for h, v in table.items() if v[0]
        }
        for name, table in rows.items()
    }
    print(f"\n{'horizon':>8} {'model mm':>9} {'hold mm':>9} {'model deg':>10} {'hold deg':>9}")
    for h in summary["model"]:
        m, b = summary["model"][h], summary["hold"][h]
        print(f"{h:>8} {m['pos_mm']:>9.1f} {b['pos_mm']:>9.1f} {m['rot_deg']:>10.2f} {b['rot_deg']:>9.2f}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "config": args.config, "checkpoint": args.checkpoint, "dataset": str(root),
            "stride": args.stride, "summary": summary, "episodes": per_episode,
        }, indent=2))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
