#!/usr/bin/env python3
"""Convert recorded demonstrations into a LeRobot v2.1 dataset for openpi (pi0.5).

Same demos, same poses and the same frame timing as convert_to_lerobot.py: that
script's planning code (calibration, still-time trimming, mocap -> 30 fps
resampling and smoothing, video sync) is reused as is.  Only the writer differs:
openpi reads the older LeRobot v2.1 format with the plain keys its examples use
(examples/libero/convert_libero_data_to_lerobot.py in openpi):

    <cam>_image   RGB frame per camera (dtype "image", stored in the parquet files)
    state         flange pose at frame t   (9 floats, pose_format.py)
    actions       flange pose at frame t+1 (absolute; openpi turns it into a delta
                  relative to the current state, see training/badfish_openpi/configs.py)
    task          the instruction, used as the prompt (prompt_from_task=True)

Run it with the openpi converter venv (lerobot pinned to openpi's commit):

    uv venv --python 3.11 preprocessing/.venv-openpi
    uv pip install --python preprocessing/.venv-openpi/bin/python -r preprocessing/requirements-openpi.txt

    cd preprocessing
    .venv-openpi/bin/python convert_to_openpi.py ../data_collection/recordings/12-01-2026 --dry-run
    .venv-openpi/bin/python convert_to_openpi.py ../data_collection/recordings/12-01-2026 \\
        --repo-id badfish/gut_fish_1201_wrist --holdout gut_fish_020 gut_fish_021 --tar

That writes datasets/badfish/gut_fish_1201_wrist (training) and, for the held-out
demos, datasets/badfish/gut_fish_1201_wrist_eval.  openpi finds a dataset at
$HF_LEROBOT_HOME/<repo-id>.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import shutil
import sys
import tarfile
from pathlib import Path
from typing import List

import numpy as np

import convert_to_lerobot as base  # planning/pose/frame code (also sets up sys.path)
from convert_to_lerobot import Episode, FrameReader, episode_poses, plan_episode
from pose_format import POSE_DIM, POSE_NAMES

DEFAULT_OUT = base.HERE / "datasets"


def image_key(camera: str) -> str:
    return f"{camera}_image"


def build_features(cameras: List[str], size: tuple) -> dict:
    width, height = size
    features = {
        "state": {"dtype": "float32", "shape": (POSE_DIM,), "names": list(POSE_NAMES)},
        "actions": {"dtype": "float32", "shape": (POSE_DIM,), "names": list(POSE_NAMES)},
    }
    for cam in cameras:
        features[image_key(cam)] = {
            "dtype": "image", "shape": (height, width, 3),
            "names": ["height", "width", "channel"],
        }
    return features


def write_dataset(episodes: List[Episode], cameras: List[str], size: tuple,
                  args: argparse.Namespace, repo_id: str, root: Path) -> None:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset.create(
        repo_id=repo_id, fps=args.fps, root=root, robot_type="xarm6",
        features=build_features(cameras, size), use_videos=False,
        image_writer_threads=args.image_writer_threads,
        image_writer_processes=args.image_writer_processes,
    )
    sources = []
    for index, ep in enumerate(episodes):
        times, poses = episode_poses(ep, args)
        # actions[t] = pose at t+1; the last frame holds its pose (demos end at rest).
        actions = np.concatenate([poses[1:], poses[-1:]], axis=0)
        readers = {cam: FrameReader(ep.videos[cam], size) for cam in cameras}
        try:
            for k, t in enumerate(times):
                frame = {"state": poses[k], "actions": actions[k], "task": ep.task}
                for cam, reader in readers.items():
                    frame[image_key(cam)] = reader.at_time(t)
                dataset.add_frame(frame)
        finally:
            for reader in readers.values():
                reader.close()
        dataset.save_episode()
        sources.append({
            "episode_index": index, "recording": str(ep.csv.relative_to(base.REPO)),
            "window_s": [round(ep.window[0], 3), round(ep.window[1], 3)],
            "frames": len(times), "task": ep.task,
            "videos": {cam: ep.videos[cam].name for cam in cameras},
            "calibration": str(ep.calibration.path),
        })
        print(f"  [{index + 1}/{len(episodes)}] {ep.name}: {len(times)} frames")

    # The PNGs were embedded into the parquet files by save_episode(); the loose
    # copies are only a write buffer.
    shutil.rmtree(root / "images", ignore_errors=True)

    (root / "meta" / "badfish_sources.json").write_text(json.dumps({
        "format": "openpi (LeRobot v2.1): <cam>_image, state, actions, task",
        "pose_format": "flange pose in arm base frame: x,y,z mm + first two rotation "
                       "matrix columns (preprocessing/pose_format.py)",
        "action": "absolute flange pose of the next frame",
        "image_size": list(size), "image_resize": "cv2.INTER_AREA from the recorded video",
        "smooth_s": args.smooth, "auto_trim": not args.no_auto_trim,
        "episodes": sources,
    }, indent=2))


def make_tar(root: Path) -> Path:
    # Images are PNGs inside parquet, already compressed; a plain tar is as small and faster.
    tar_path = root.with_name(root.name + ".tar")
    with tarfile.open(tar_path, "w") as tar:
        tar.add(root, arcname=root.name)
    return tar_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recordings", nargs="+", type=Path,
                   help="recording CSVs (or their _meta.json / base path), or folders to "
                        "take every recording in")
    p.add_argument("--repo-id", default="badfish/gut_fish_1201_wrist",
                   help="dataset id: openpi's config refers to it (training/badfish_openpi/configs.py)")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT,
                   help="datasets go to <output-dir>/<repo-id> (default: preprocessing/datasets)")
    p.add_argument("--overwrite", action="store_true", help="replace existing datasets")
    p.add_argument("--dry-run", action="store_true", help="only list what would be converted")

    g = p.add_argument_group("content")
    g.add_argument("--task", help="instruction for every demo without a more specific one")
    g.add_argument("--tasks-file", type=Path, help='JSON {"<demo name or glob>": "<instruction>"}')
    g.add_argument("--exclude", nargs="+", default=[], metavar="GLOB",
                   help="skip demos whose name matches")
    g.add_argument("--holdout", nargs="+", default=[], metavar="GLOB",
                   help="demos written to a separate <repo-id>_eval dataset instead "
                        "(for training/badfish_openpi/eval_offline.py)")
    g.add_argument("--main-camera", default="main",
                   help="camera name for <name>.mp4 in demos without a 'videos' entry in the meta")
    g.add_argument("--cameras", nargs="+", default=["wrist"],
                   help="cameras to include, stored as <cam>_image (default: wrist)")
    g.add_argument("--image-size", type=base.parse_size, default=(320, 180),
                   help="stored WIDTHxHEIGHT (default 320x180; openpi pads/resizes to 224x224)")
    g.add_argument("--fps", type=int, default=30, help="dataset frame rate (default 30, the camera's)")

    g = p.add_argument_group("trajectory (same meaning/defaults as rollout_trajectory.py)")
    g.add_argument("--no-auto-trim", action="store_true", help="keep still time at start/end")
    g.add_argument("--still-mm", type=float, default=5.0)
    g.add_argument("--still-deg", type=float, default=3.0)
    g.add_argument("--still-pad", type=float, default=0.5)
    g.add_argument("--smooth", type=float, default=0.04, help="Gaussian sigma in s (0 = off)")
    g.add_argument("--max-gap", type=float, default=0.1, help="longest tracking dropout allowed, s")
    g.add_argument("--min-duration", type=float, default=2.0, help="skip shorter demos, s")
    g.add_argument("--calibration", type=Path, help="override the calibration for every demo")
    g.add_argument("--allow-calibration-fallback", action="store_true",
                   help="convert demos whose recorded calibration is missing using the newest one")

    g = p.add_argument_group("output")
    g.add_argument("--tar", action="store_true", help="also write <dataset>.tar (to copy to CHTC)")
    g.add_argument("--image-writer-threads", type=int, default=8)
    g.add_argument("--image-writer-processes", type=int, default=0)
    args = p.parse_args()
    if args.image_size is None:
        p.error("--image-size original isn't supported here; give WIDTHxHEIGHT")
    return args


def main() -> int:
    args = parse_args()
    tasks = base.load_tasks_file(args.tasks_file)
    csvs = [c for c in base.find_recordings(args.recordings)
            if not any(fnmatch.fnmatch(c.stem, g) for g in args.exclude)]
    if not csvs:
        raise SystemExit("No recordings found")

    episodes = [plan_episode(csv, args, tasks) for csv in csvs]
    cameras = list(args.cameras)
    for ep in episodes:
        missing = [c for c in cameras if c not in ep.videos]
        if missing and not ep.problems:
            ep.problems.append(f"missing camera(s) {missing}; has {sorted(ep.videos)}")
    usable = [ep for ep in episodes if not ep.problems]
    held_names = {ep.name for ep in usable if any(fnmatch.fnmatch(ep.name, g) for g in args.holdout)}
    held = [ep for ep in usable if ep.name in held_names]
    train = [ep for ep in usable if ep.name not in held_names]
    unmatched = [g for g in args.holdout if not any(fnmatch.fnmatch(ep.name, g) for ep in usable)]
    if unmatched:
        raise SystemExit(f"--holdout matches no usable demo: {unmatched}")

    print(f"{'demo':<28} {'split':>5} {'frames':>6} {'kept (s)':>13}  task / problem")
    for ep in episodes:
        rel = ep.csv.parent.name + "/" + ep.name
        if ep.problems:
            print(f"{rel:<28} {'-':>5} {'-':>6} {'-':>13}  SKIP: {'; '.join(ep.problems)}")
        else:
            split = "eval" if ep.name in held_names else "train"
            win = f"{ep.window[0]:.1f}-{ep.window[1]:.1f}"
            print(f"{rel:<28} {split:>5} {ep.num_frames:>6} {win:>13}  {ep.task}")
    for name, group in (("train", train), ("eval", held)):
        total = sum(ep.num_frames for ep in group)
        print(f"{name}: {len(group)} demos, {total} frames ({total / args.fps:.0f} s)")
    print(f"{len(usable)} of {len(episodes)} demos usable, {args.fps} fps, "
          f"cameras {cameras}, images {args.image_size}")
    if not train:
        return 1
    if args.dry_run:
        return 0

    outputs = [(args.repo_id, train)] + ([(args.repo_id + "_eval", held)] if held else [])
    for repo_id, _ in outputs:
        root = (args.output_dir / repo_id).resolve()
        if root.exists() and not args.overwrite:
            raise SystemExit(f"{root} exists; pass --overwrite to replace it")
    for repo_id, group in outputs:
        root = (args.output_dir / repo_id).resolve()
        if root.exists():
            shutil.rmtree(root)
        root.parent.mkdir(parents=True, exist_ok=True)
        print(f"\nWriting {root}")
        write_dataset(group, cameras, args.image_size, args, repo_id, root)
        print(f"Done: {root}")
        if args.tar:
            print(f"Tarball: {make_tar(root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
