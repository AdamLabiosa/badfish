"""openpi's scripts/train.py, with the badfish configs registered.

    python -m badfish_openpi.train pi05_badfish --exp-name=gut_fish_v1 [--batch-size=... etc.]

Takes the same arguments as openpi's train.py (config name, then overrides).  If
the config's norm stats don't exist yet, they are computed first (openpi's
compute_norm_stats.py), so one command does the whole job.  Set
NORM_STATS_MAX_FRAMES to compute them on a random subset instead of every frame.

Every STACK_DUMP_S seconds (default 600, 0 = off) the Python stacks of this process are
written to stderr, so a job that hangs shows where in the log (CHTC can't attach to jobs).
"""

from __future__ import annotations

import faulthandler
import os
import sys
import time

import openpi.training.config as _config

from badfish_openpi import _openpi_scripts, configs


def ensure_norm_stats(config: _config.TrainConfig) -> None:
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.norm_stats is not None:
        return
    max_frames = os.environ.get("NORM_STATS_MAX_FRAMES")
    print(f"No norm stats for {config.name} yet: computing them", flush=True)
    start = time.monotonic()
    _openpi_scripts.load("compute_norm_stats").main(config.name, int(max_frames) if max_frames else None)
    print(f"[timing] norm stats: {time.monotonic() - start:.0f} s", flush=True)


def main() -> None:
    dump_every = int(os.environ.get("STACK_DUMP_S", "600"))
    if dump_every > 0:
        faulthandler.dump_traceback_later(dump_every, repeat=True, file=sys.stderr)
    configs.register()
    config = _config.cli()
    ensure_norm_stats(config)
    start = time.monotonic()
    _openpi_scripts.load("train").main(config)
    # Includes loading weights, JIT compilation and the final checkpoint save; tqdm's s/it in
    # the log is the steady-state step time.
    print(f"[timing] train.py ({config.num_train_steps} steps): {time.monotonic() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
