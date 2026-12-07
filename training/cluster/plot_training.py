# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib"]
# ///
"""Plot the training curves of CHTC jobs, live, from their streamed logs on the access point.

openpi's train.py prints `Step N: grad_norm=..., loss=..., param_norm=...` every log_interval
steps (50 in pi05_badfish), and train.sub streams stdout to ~/badfish/cluster/logs/<cluster>_<proc>.out.
This reads those lines over ssh and plots them; wandb isn't needed.

Usage (uv installs matplotlib on the fly):
  uv run training/cluster/plot_training.py                 # newest job
  uv run training/cluster/plot_training.py 123456 123457   # these clusters, overlaid
  uv run training/cluster/plot_training.py --watch 120     # refresh every 2 min
  uv run training/cluster/plot_training.py --out curves.png --no-show
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys

STEP_RE = re.compile(r"Step (\d+): (.*)")
KV_RE = re.compile(r"(\w+)=([-+0-9.eE]+|nan|inf)")
# Training progress: openpi's tqdm_loggable logs (no TTY on CHTC), e.g.
# "Progress on: 258it/2.00kit rate:1.3s/it remaining:36:43 elapsed:06:11 postfix:-"
# (before the first step: "Progress on: -/2000 rate:- remaining:? ...")
TRAIN_PROGRESS_RE = re.compile(r"Progress on: (\S+)/(\S+) rate:(\S+) remaining:(\S+) elapsed:(\S+)")
# Plain tqdm bars, e.g. compute_norm_stats' "Computing stats: 670/670 [00:56<00:00, 11.78it/s]".
# Not training progress: train.py's bar only appears as TRAIN_PROGRESS_RE lines.
BAR_RE = re.compile(r"([\w ]+):\s+\d+%\|.*?\| (\d+)/(\d+) \[([0-9:]+)<")
# faulthandler stack dumps (badfish_openpi/train.py, every STACK_DUMP_S seconds)
DUMP_RE = re.compile(r"^(Timeout \(|Thread 0x|Current thread 0x|  File \")")
FILE_MARK = "##FILE "


def fetch(host: str, folder: str, clusters: list[str]) -> dict[str, list[str]]:
    """Return {log file name: relevant lines} for the chosen jobs' .out files."""
    if clusters:
        pattern = " ".join(f"{shlex.quote(c)}_*.out" for c in clusters)
        select = f"ls {pattern} 2>/dev/null"
    else:
        select = "ls -t *.out 2>/dev/null | head -1"
    # tqdm separates updates with \r, so turn those into newlines before grepping.
    remote = (
        f"cd ~/{folder}/cluster/logs && for f in $({select}); do echo '{FILE_MARK}'$f; "
        r"tr '\r' '\n' < $f | grep -aE '\[timing\]|Step [0-9]+:|Progress on:|[0-9]+/[0-9]+ \[|^Command:|^Host:|Staging |Traceback|Error|^Timeout \(|^(Current t|T)hread 0x|^  File \"' ; done"
    )
    out = subprocess.run(["ssh", host, remote], capture_output=True, text=True, check=False)
    if out.returncode not in (0, 1):
        sys.exit(f"ssh failed: {out.stderr.strip()}")
    logs: dict[str, list[str]] = {}
    current = None
    for line in out.stdout.splitlines():
        if line.startswith(FILE_MARK):
            current = line[len(FILE_MARK):]
            logs[current] = []
        elif current is not None:
            logs[current].append(line)
    if not logs:
        sys.exit(f"No matching .out files in ~/{folder}/cluster/logs on {host}")
    return logs


def parse(lines: list[str]) -> tuple[dict[str, list[tuple[int, float]]], dict[str, str]]:
    metrics: dict[str, list[tuple[int, float]]] = {}
    info: dict[str, str] = {}
    dumps: list[list[str]] = []
    for line in lines:
        if m := STEP_RE.search(line):
            step = int(m.group(1))
            for k, v in KV_RE.findall(m.group(2)):
                metrics.setdefault(k, []).append((step, float(v)))
        elif m := TRAIN_PROGRESS_RE.search(line):
            done, total, rate, left, elapsed = m.groups()
            done, total = done.removesuffix("it"), total.removesuffix("it")
            info["progress"] = f"{done}/{total} steps, {elapsed} elapsed, ~{left} left ({rate})"
        elif m := BAR_RE.search(line):
            desc, done, total, elapsed = m.groups()
            info[desc.strip().lower()] = f"{done}/{total} ({elapsed} elapsed)"
        elif DUMP_RE.match(line):
            if line.startswith("Timeout ("):
                dumps.append([])
            elif dumps:
                dumps[-1].append(line)
        elif line.startswith("[timing]"):
            info["timing"] = info.get("timing", "") + "\n    " + line[len("[timing] "):]
        elif line.startswith("Command:"):
            exp = re.search(r"--exp-name[= ](\S+)", line)
            info["exp"] = exp.group(1) if exp else line.split()[-1]
        elif "Traceback" in line or "Error" in line:
            info.setdefault("error", line.strip())
        elif line.startswith("Staging "):
            info["staged"] = line.split("->")[-1].strip()
    if dumps:
        info["stack dumps"] = f"{len(dumps)}; main thread in the latest:\n" + main_thread(dumps[-1])
    return metrics, info


def main_thread(dump: list[str]) -> str:
    """The innermost frames of the thread that is running badfish_openpi/train.py."""
    threads: list[list[str]] = []
    for line in dump:
        if line.startswith(("Thread 0x", "Current thread 0x")):
            threads.append([])
        elif threads:
            threads[-1].append(line.strip())
    main = next((t for t in threads if any("badfish_openpi/train.py" in f for f in t)), None)
    if main is None:
        return "      (not found)"
    return "\n".join("      " + f for f in main[:8])  # most recent call first


def summarize(name: str, metrics, info) -> str:
    parts = [f"{name} ({info.get('exp', '?')})"]
    if "loss" in metrics:
        step, loss = metrics["loss"][-1]
        parts.append(f"step {step}, loss {loss:.4f}")
    else:
        parts.append("no Step lines yet")
    for key in ("computing stats", "progress", "timing", "staged", "error", "stack dumps"):
        if key in info:
            parts.append(f"{key}: {info[key]}")
    return "\n  ".join(parts)


def plot(all_runs, fig=None):
    import matplotlib.pyplot as plt

    names = sorted({k for metrics, _ in all_runs.values() for k in metrics}, key=lambda k: (k != "loss", k))
    if not names:
        return fig
    if fig is None:
        fig = plt.figure(figsize=(5 * len(names), 4))
    fig.clear()
    axes = fig.subplots(1, len(names), squeeze=False)[0]
    for ax, key in zip(axes, names):
        for run, (metrics, info) in all_runs.items():
            if key in metrics:
                steps, vals = zip(*metrics[key])
                ax.plot(steps, vals, label=f"{run.removesuffix('.out')} {info.get('exp', '')}".strip())
        ax.set_title(key)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
        if key == "loss":
            ax.set_yscale("log")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clusters", nargs="*", help="cluster ids (default: the newest job's log)")
    ap.add_argument("--host", default="labiosa@ap2001.chtc.wisc.edu")
    ap.add_argument("--folder", default="badfish", help="submit folder under ~ on the access point")
    ap.add_argument("--watch", type=float, metavar="SEC", help="re-fetch and redraw every SEC seconds")
    ap.add_argument("--out", help="also save the figure here (png/pdf)")
    ap.add_argument("--no-show", action="store_true", help="don't open a window")
    args = ap.parse_args()

    import matplotlib

    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = None
    while True:
        runs = {name: parse(lines) for name, lines in fetch(args.host, args.folder, args.clusters).items()}
        print("\n".join(summarize(n, *r) for n, r in runs.items()), flush=True)
        fig = plot(runs, fig)
        if fig is not None and args.out:
            fig.savefig(args.out, dpi=120)
            print(f"saved {args.out}")
        if not args.watch:
            break
        if not args.no_show and fig is not None:
            plt.pause(args.watch)  # keeps the window responsive while waiting
        else:
            import time

            time.sleep(args.watch)
    if not args.no_show and fig is not None:
        plt.show()


if __name__ == "__main__":
    main()
