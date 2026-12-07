#!/usr/bin/env python3
"""Render presentation media for the badfish demos (videos + figures).

    .venv/bin/python presentation/make_media.py            # everything
    .venv/bin/python presentation/make_media.py grid       # one item: grid, showcase,
                                                           # timeline, paths, sheets, replay,
                                                           # sidebyside
    .venv/bin/python presentation/make_media.py showcase --demo gut_fish_005

Writes to presentation/out/ (git-ignored).  Needs numpy, opencv, matplotlib, pillow (the repo
.venv has them) and ffmpeg with libx264 on PATH.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RECORDINGS = REPO / "data_collection" / "recordings"
GUT_FISH = RECORDINGS / "12-01-2026"
OUT = Path(__file__).resolve().parent / "out"
FPS = 30.0

# Step marks known to be wrong (training/training.md); shown as unlabelled.
BAD_STEPS = {"gut_fish_014", "gut_fish_020"}
HELD_OUT = {"gut_fish_020", "gut_fish_021"}

# Phase colours: two validated categorical hues + a neutral for the tool switches.
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PHASES = {  # category -> (colour, short label)
    "cut": (BLUE, "cut open belly"),
    "switch": (GRAY, "switch tool"),
    "guts": (ORANGE, "remove guts"),
}

FONT = "/System/Library/Fonts/HelveticaNeue.ttc"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT, size, index=1 if bold else 0)


def hex_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (4, 2, 0))  # type: ignore[return-value]


def hex_rgb(h: str) -> tuple[int, int, int]:
    return hex_bgr(h)[::-1]  # type: ignore[return-value]


# --------------------------------------------------------------------------- data


@dataclass
class Phase:
    name: str        # recorded step name
    category: str    # cut / switch / guts
    start: float
    end: float


@dataclass
class Demo:
    name: str
    folder: Path
    meta: dict
    duration: float
    phases: list[Phase]  # empty when the step marks are unreliable
    t: np.ndarray        # mocap capture time (s)
    xyz: np.ndarray      # flange position in the arm base frame (mm)

    @property
    def short(self) -> str:
        return self.name.rsplit("_", 1)[-1]

    def video(self, cam: str) -> Path:
        return self.folder / self.meta["videos"][cam]

    def phase_at(self, t: float) -> Phase | None:
        for p in self.phases:
            if p.start <= t < p.end:
                return p
        return self.phases[-1] if self.phases and t >= self.phases[-1].start else None

    def xyz_at(self, t: np.ndarray | float) -> np.ndarray:
        return np.stack([np.interp(t, self.t, self.xyz[:, i]) for i in range(3)], axis=-1)


def category(step_name: str) -> str:
    s = step_name.lower()
    if s.startswith("cut"):
        return "cut"
    if s.startswith("remove"):
        return "guts"
    return "switch"


def load_demo(folder: Path) -> Demo:
    meta = json.loads(next(folder.glob("*_meta.json")).read_text())
    duration = float(meta["video_frames"]) / FPS
    phases = []
    if folder.name not in BAD_STEPS:
        steps = meta.get("steps", [])
        for i, s in enumerate(steps):
            end = steps[i + 1]["start_s"] if i + 1 < len(steps) else duration
            phases.append(Phase(s["name"], category(s["name"]), s["start_s"], end))
    t, xyz = [], []
    with (folder / meta["csv"]).open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row["tracking_valid"] != "1" or not row["flange_x_mm"]:
                continue
            t.append(float(row["capture_time_s"]))
            xyz.append([float(row[f"flange_{a}_mm"]) for a in "xyz"])
    return Demo(folder.name, folder, meta, duration, phases, np.asarray(t), np.asarray(xyz))


def load_all() -> list[Demo]:
    return [load_demo(d) for d in sorted(GUT_FISH.glob("gut_fish_*")) if d.is_dir()]


# --------------------------------------------------------------------------- video helpers


class Encoder:
    """Pipe BGR frames into ffmpeg/libx264 (plays in Keynote, PowerPoint, browsers)."""

    def __init__(self, path: Path, w: int, h: int, fps: float = FPS):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium",
             "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
            stdin=subprocess.PIPE)
        self.path = path

    def write(self, frame: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())  # type: ignore[union-attr]

    def close(self) -> None:
        self.proc.stdin.close()  # type: ignore[union-attr]
        self.proc.wait()
        print(f"wrote {self.path.relative_to(REPO)}")


def draw_text(img: np.ndarray, items: list[tuple]) -> np.ndarray:
    """items: (xy, text, size, rgb, bold[, anchor]). One PIL pass per frame."""
    pil = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(pil)
    for it in items:
        xy, text, size, rgb, bold = it[:5]
        anchor = it[5] if len(it) > 5 else "la"
        d.text(xy, text, font=font(size, bold), fill=rgb, anchor=anchor)
    return np.asarray(pil)[:, :, ::-1].copy()


def legend_items(x: int, y: int, size: int = 22) -> tuple[list, list]:
    """Swatches (drawn with cv2) + labels (drawn with PIL) for the three phases."""
    rects, texts = [], []
    for cat in ("cut", "switch", "guts"):
        col, label = PHASES[cat]
        rects.append(((x, y + 4), (x + 18, y + 22), hex_bgr(col)))
        texts.append(((x + 28, y), label, size, (235, 235, 235), False))
        x += 28 + int(font(size).getlength(label)) + 34
    return rects, texts


# --------------------------------------------------------------------------- 1. grid video


def render_grid(demos: list[Demo], speed: float = 2.0) -> None:
    """All demos at once from the overview camera, 6x4 tiles, played at `speed`x."""
    W, H, cols, tw, th = 1920, 1080, 6, 320, 270
    crop_x, crop_w = 330, 853  # 853x720 window of the 1280x720 view (arm, hand and fixture)
    caps = [cv2.VideoCapture(str(d.video("global"))) for d in demos]
    last = [np.zeros((th, tw, 3), np.uint8) for _ in demos]
    total = max(d.duration for d in demos)
    n_out = int(np.ceil(total / speed * FPS)) + int(FPS)  # +1 s hold at the end
    minutes = sum(d.duration for d in demos) / 60
    enc = Encoder(OUT / "all_demos_grid.mp4", W, H)
    src_idx = [0] * len(demos)
    for k in range(n_out):
        t = min(k * speed / FPS, total)
        frame = np.zeros((H, W, 3), np.uint8)
        texts = []
        for i, (d, cap) in enumerate(zip(demos, caps)):
            want = int(t * FPS)
            done = t >= d.duration - 1 / FPS
            while not done and src_idx[i] <= want:
                ok, img = cap.read()
                if not ok:
                    break
                src_idx[i] += 1
                if src_idx[i] > want - 1:  # keep only the last decoded frame
                    last[i] = cv2.resize(img[:, crop_x:crop_x + crop_w], (tw, th),
                                         interpolation=cv2.INTER_AREA)
            tile = last[i].copy()
            if done:
                tile = (tile * 0.35).astype(np.uint8)
            r, c = divmod(i, cols)
            x0, y0 = c * tw, r * th
            frame[y0:y0 + th, x0:x0 + tw] = tile
            # bottom band: phase stripe + label
            band = frame[y0 + th - 30:y0 + th, x0:x0 + tw]
            band[:] = (band * 0.35).astype(np.uint8)
            p = d.phase_at(t)
            if done:
                label, col = "done", None
            elif p is None:
                label, col = "steps not labelled", None
            else:
                col, label = PHASES[p.category]
            if col:
                cv2.rectangle(frame, (x0, y0 + th - 30), (x0 + 6, y0 + th), hex_bgr(col), -1)
            texts.append(((x0 + 14, y0 + th - 15), label, 18, (240, 240, 240), False, "lm"))
            cv2.rectangle(frame, (x0 + 6, y0 + 6), (x0 + 50, y0 + 34), (25, 25, 25), -1)
            texts.append(((x0 + 28, y0 + 20), d.short[-2:], 20, (255, 255, 255), True, "mm"))
            cv2.rectangle(frame, (x0, y0), (x0 + tw - 1, y0 + th - 1), (0, 0, 0), 2)
        # info panel in the 3 spare tiles
        px, py = len(demos) % cols * tw, (len(demos) // cols) * th
        texts += [
            ((px + 30, py + 26), "Task prompt: “gut the fish”", 30, (255, 255, 255), True),
            ((px + 30, py + 72), f"{len(demos)} human demonstrations · {minutes:.1f} min total "
             f"· {min(d.duration for d in demos):.0f}–{max(d.duration for d in demos):.0f} s each",
             22, (210, 210, 210), False),
            ((px + 30, py + 104), "Hand-held tool tracked by motion capture + wrist & overview cameras",
             19, (170, 170, 170), False),
            ((px + 30, py + 210), f"t = {t:4.1f} s   ({speed:g}× speed)", 22, (210, 210, 210), False),
        ]
        rects, ltexts = legend_items(px + 30, py + 150)
        for a, b, col in rects:
            cv2.rectangle(frame, a, b, col, -1)
        frame = draw_text(frame, texts + ltexts)
        enc.write(frame)
    enc.close()


# --------------------------------------------------------------------------- 2. showcase video


VIEW_AZ, VIEW_EL = np.deg2rad(-60.0), np.deg2rad(28.0)


def projector(xyz: np.ndarray, box: tuple[int, int, int, int]):
    """Orthographic 3D -> 2D fitted to box (x, y, w, h); returns f(points) -> int pixels."""
    rz = np.array([[np.cos(VIEW_AZ), -np.sin(VIEW_AZ), 0], [np.sin(VIEW_AZ), np.cos(VIEW_AZ), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(VIEW_EL), -np.sin(VIEW_EL)], [0, np.sin(VIEW_EL), np.cos(VIEW_EL)]])
    # rotate so the arm's z axis points up on screen: view (x right, z up)
    rot = rx @ rz
    v = xyz @ rot.T
    lo, hi = v.min(0), v.max(0)
    bx, by, bw, bh = box
    s = 0.85 * min(bw / (hi[0] - lo[0]), bh / (hi[2] - lo[2]))
    cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2

    def f(p: np.ndarray) -> np.ndarray:
        q = np.atleast_2d(p) @ rot.T
        return np.rint(np.column_stack([bx + bw / 2 + (q[:, 0] - cx) * s,
                                        by + bh / 2 - (q[:, 2] - cz) * s])).astype(np.int32)
    return f, s


def render_showcase(demo: Demo) -> None:
    """One demo in real time: overview + wrist cameras, live tool path and the task phase."""
    W, H = 1920, 1080
    cam_w, cam_h = 960, 540
    bar_y, bar_h = 1010, 34
    caps = {c: cv2.VideoCapture(str(demo.video(c))) for c in ("global", "wrist")}
    n = int(demo.meta["video_frames"])
    times = np.arange(n) / FPS
    path = demo.xyz_at(times)
    proj, scale = projector(path, (0, 600, 960, 390))
    pix = proj(path)
    cats = [demo.phase_at(t).category if demo.phase_at(t) else "switch" for t in times]
    enc = Encoder(OUT / f"showcase_{demo.name}.mp4", W, H)
    last = {c: np.zeros((cam_h, cam_w, 3), np.uint8) for c in caps}
    for k in range(n + int(FPS)):
        kk = min(k, n - 1)
        t = times[kk]
        for c, cap in caps.items():
            ok, img = cap.read()
            if ok:
                last[c] = cv2.resize(img, (cam_w, cam_h), interpolation=cv2.INTER_AREA)
        frame = np.full((H, W, 3), 22, np.uint8)
        frame[:cam_h, :cam_w] = last["global"]
        frame[:cam_h, cam_w:] = last["wrist"]
        cv2.line(frame, (cam_w, 0), (cam_w, cam_h), (22, 22, 22), 4)
        # tool path: whole demo faint, travelled part coloured by phase
        cv2.polylines(frame, [pix], False, (70, 70, 70), 2, cv2.LINE_AA)
        for j in range(1, kk + 1):
            cv2.line(frame, tuple(pix[j - 1]), tuple(pix[j]), hex_bgr(PHASES[cats[j]][0]), 3, cv2.LINE_AA)
        cv2.circle(frame, tuple(pix[kk]), 9, (255, 255, 255), -1, cv2.LINE_AA)
        bar_px = int(round(100 * scale))
        cv2.line(frame, (40, 960), (40 + bar_px, 960), (200, 200, 200), 2)
        # phase timeline across the bottom
        for p in demo.phases:
            x0 = int(40 + (W - 80) * p.start / demo.duration)
            x1 = int(40 + (W - 80) * p.end / demo.duration)
            cv2.rectangle(frame, (x0 + 1, bar_y), (x1 - 1, bar_y + bar_h), hex_bgr(PHASES[p.category][0]), -1)
        px = int(40 + (W - 80) * t / demo.duration)
        cv2.line(frame, (px, bar_y - 8), (px, bar_y + bar_h + 8), (255, 255, 255), 3)
        p = demo.phase_at(t)
        step_i = demo.phases.index(p) + 1 if p else 0
        texts = [
            ((20, 16), "overview camera", 22, (255, 255, 255), True),
            ((cam_w + 20, 16), "wrist camera (the policy's input)", 22, (255, 255, 255), True),
            ((40, 570), "tool path (motion capture, arm base frame)", 22, (200, 200, 200), True),
            ((48 + bar_px, 960), "100 mm", 18, (200, 200, 200), False, "lm"),
            ((1020, 600), "Task prompt", 22, (160, 160, 160), False),
            ((1020, 630), "“gut the fish”", 44, (255, 255, 255), True),
            ((1020, 730), f"Step {step_i} of {len(demo.phases)}" if p else "", 22, (160, 160, 160), False),
            ((1020, 760), p.name if p else "", 40, (255, 255, 255), True),
            ((1020, 880), f"{demo.name}   t = {t:5.1f} s / {demo.duration:.1f} s   (real time)",
             22, (160, 160, 160), False),
        ]
        if p:
            cv2.rectangle(frame, (1000, 768), (1008, 808), hex_bgr(PHASES[p.category][0]), -1)
        for q in demo.phases:
            x0 = int(40 + (W - 80) * q.start / demo.duration)
            x1 = int(40 + (W - 80) * q.end / demo.duration)
            label = PHASES[q.category][1]
            if font(18).getlength(label) < x1 - x0 - 12:
                texts.append((((x0 + x1) // 2, bar_y + bar_h // 2), label, 18, (25, 25, 25), True, "mm"))
        enc.write(draw_text(frame, texts))
    enc.close()


# --------------------------------------------------------------------------- 2b. side-by-side views


def label_pill(frame: np.ndarray, x: int, y: int, text: str, size: int = 26) -> list:
    """Darken a rounded-ish box behind a label; returns the text item for draw_text."""
    w = int(font(size, True).getlength(text)) + 28
    h = size + 18
    roi = frame[y:y + h, x:x + w]
    roi[:] = (roi * 0.35).astype(np.uint8)
    return [((x + 14, y + h // 2), text, size, (255, 255, 255), True, "lm")]


def render_side_by_side(demo: Demo, plain: bool = False) -> None:
    """Overview and wrist cameras at full resolution, side by side: a real-time video plus a
    still from the middle of 'remove guts' (or of the demo)."""
    gap = 16
    cam_w, cam_h = 1280, 720
    W, H = 2 * cam_w + gap, cam_h
    caps = {c: cv2.VideoCapture(str(demo.video(c))) for c in ("global", "wrist")}
    labels = {"global": "Overview camera", "wrist": "Wrist camera"}
    guts = [p for p in demo.phases if p.category == "guts"]
    still_t = (guts[0].start + guts[0].end) / 2 if guts else demo.duration / 2
    still_k = int(still_t * FPS)
    suffix = "_plain" if plain else ""
    enc = Encoder(OUT / f"side_by_side_{demo.name}{suffix}.mp4", W, H)
    last = {c: np.zeros((cam_h, cam_w, 3), np.uint8) for c in caps}
    for k in range(int(demo.meta["video_frames"])):
        for c, cap in caps.items():
            ok, img = cap.read()
            if ok:
                last[c] = img if img.shape[:2] == (cam_h, cam_w) else cv2.resize(img, (cam_w, cam_h))
        frame = np.zeros((H, W, 3), np.uint8)
        frame[:, :cam_w] = last["global"]
        frame[:, cam_w + gap:] = last["wrist"]
        if not plain:
            texts = label_pill(frame, 24, 24, labels["global"]) + \
                label_pill(frame, cam_w + gap + 24, 24, labels["wrist"])
            frame = draw_text(frame, texts)
        enc.write(frame)
        if k == still_k:
            out = OUT / f"side_by_side_{demo.name}{suffix}.png"
            cv2.imwrite(str(out), frame)
            print(f"wrote {out.relative_to(REPO)}  (t = {still_t:.1f} s)")
    enc.close()


# --------------------------------------------------------------------------- 3. figures


def style() -> None:
    plt.rcParams.update({
        "font.family": "Helvetica Neue", "font.size": 12, "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 15,
        "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def fig_timeline(demos: list[Demo]) -> None:
    """Phase timing of every demo (a Gantt-style bar per demo)."""
    fig, ax = plt.subplots(figsize=(12, 7.2))
    ax.grid(axis="y", visible=False)
    for i, d in enumerate(demos):
        y = len(demos) - 1 - i
        if not d.phases:
            ax.barh(y, d.duration, height=0.72, color="#ffffff", edgecolor=GRAY, hatch="////",
                    linewidth=0.8)
            ax.text(d.duration / 2, y, "step marks unreliable", ha="center", va="center",
                    fontsize=9, color=INK2, bbox=dict(fc="white", ec="none", pad=1))
        for p in d.phases:
            col, label = PHASES[p.category]
            ax.barh(y, p.end - p.start, left=p.start, height=0.72, color=col, edgecolor="white",
                    linewidth=2)
            if p.category != "switch" and p.end - p.start > 6:
                ax.text((p.start + p.end) / 2, y, label, ha="center", va="center", fontsize=9,
                        color="white" if p.category == "cut" else INK)
        if d.name in HELD_OUT:
            ax.text(d.duration + 0.6, y, "held out (eval)", va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(demos)), [d.short for d in reversed(demos)])
    ax.set_ylabel("demo")
    ax.set_xlabel("time since start of recording (s)")
    ax.set_xlim(0, max(d.duration for d in demos) + 8)
    ax.set_title(f"{len(demos)} demonstrations of “gut the fish”: what happens when", pad=26)
    handles = [plt.Rectangle((0, 0), 1, 1, color=PHASES[c][0]) for c in ("cut", "switch", "guts")]
    ax.legend(handles, [PHASES[c][1] for c in ("cut", "switch", "guts")], ncol=3, frameon=False,
              loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=11, handlelength=1.2)
    fig.savefig(OUT / "phase_timeline.png")
    plt.close(fig)
    print("wrote presentation/out/phase_timeline.png")


def fig_paths(demos: list[Demo]) -> None:
    """Every demo's tool path in the arm base frame, coloured by phase."""
    fig = plt.figure(figsize=(15, 6.4))
    fig.subplots_adjust(wspace=0.3)
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2)
    for d in demos:
        times = np.arange(0, d.duration, 1 / FPS)
        p = d.xyz_at(times)
        if not d.phases:
            ax3.plot(*p.T, color=GRAY, lw=0.6, alpha=0.5)
            ax2.plot(p[:, 0], p[:, 1], color=GRAY, lw=0.6, alpha=0.5)
            continue
        for ph in d.phases:
            m = (times >= ph.start) & (times <= ph.end)
            col = PHASES[ph.category][0]
            lw, a = (0.6, 0.45) if ph.category == "switch" else (1.0, 0.75)
            ax3.plot(*p[m].T, color=col, lw=lw, alpha=a)
            ax2.plot(p[m, 0], p[m, 1], color=col, lw=lw, alpha=a)
    ax3.set_xlabel("x (mm)")
    ax3.set_ylabel("y (mm)")
    ax3.set_zlabel("z (mm)", labelpad=8)
    ax3.view_init(elev=24, azim=-60)
    ax3.set_box_aspect(np.ptp(np.concatenate([d.xyz for d in demos]), axis=0))
    ax3.set_title("Tool (flange) path, all demos", pad=4)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x (mm, arm base frame)")
    ax2.set_ylabel("y (mm)")
    ax2.set_title("Top-down view")
    handles = [plt.Line2D([], [], color=PHASES[c][0], lw=3) for c in ("cut", "switch", "guts")]
    fig.legend(handles, [PHASES[c][1] for c in ("cut", "switch", "guts")], ncol=3, frameon=False,
               loc="upper center", fontsize=12)
    fig.savefig(OUT / "tool_paths.png")
    plt.close(fig)
    print("wrote presentation/out/tool_paths.png")


def fig_sheets(demos: list[Demo]) -> None:
    """One frame per demo (middle of 'remove guts', or of the demo) for each camera."""
    cols, tw, th = 7, 384, 216
    for cam in ("global", "wrist"):
        rows = int(np.ceil(len(demos) / cols))
        sheet = np.full((rows * th, cols * tw, 3), 255, np.uint8)
        texts = []
        for i, d in enumerate(demos):
            guts = [p for p in d.phases if p.category == "guts"]
            t = (guts[0].start + guts[0].end) / 2 if guts else d.duration / 2
            cap = cv2.VideoCapture(str(d.video(cam)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * FPS))
            ok, img = cap.read()
            if not ok:
                continue
            r, c = divmod(i, cols)
            sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.rectangle(sheet, (c * tw, r * th), ((c + 1) * tw - 1, (r + 1) * th - 1), (255, 255, 255), 2)
            cv2.rectangle(sheet, (c * tw + 6, r * th + 6), (c * tw + 52, r * th + 34), (25, 25, 25), -1)
            texts.append(((c * tw + 29, r * th + 20), d.short[-2:], 20, (255, 255, 255), True, "mm"))
        out = OUT / f"contact_sheet_{cam}.jpg"
        cv2.imwrite(str(out), draw_text(sheet, texts), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"wrote {out.relative_to(REPO)}")


def fig_replay() -> None:
    """test_06 replayed on the arm (Nov 12): planned path vs mocap-measured path + error."""
    rec = RECORDINGS / "11-12-2026"
    plan = list(csv.DictReader((rec / "test_06_plan.csv").open()))
    meas = list(csv.DictReader((rec / "test_06_rollout_131503_mocap.csv").open()))
    pp = np.array([[float(r[f"flange_{a}_mm"]) for a in "xyz"] for r in plan])
    mm = np.array([[float(r[f"flange_{a}_mm"]) for a in "xyz"] for r in meas if r["pos_err_mm"]])
    t = np.array([float(r["time_s"]) for r in meas if r["pos_err_mm"]])
    t -= t[0]
    err = np.array([float(r["pos_err_mm"]) for r in meas if r["pos_err_mm"]])
    rot = np.array([float(r["rot_err_deg"]) for r in meas if r["rot_err_deg"]])
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw=dict(width_ratios=[1, 1.4]))
    a.plot(pp[:, 0], pp[:, 1], color=INK2, lw=2.5, label="human demo (target)")
    a.plot(mm[:, 0], mm[:, 1], color=BLUE, lw=1.2, label="arm replay (measured by mocap)")
    a.set_aspect("equal")
    a.set_xlabel("x (mm)")
    a.set_ylabel("y (mm)")
    a.set_title("Top-down path")
    a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=10)
    b.plot(t, err, color=BLUE, lw=1.2)
    med = np.median(err)
    b.axhline(med, color=INK2, lw=1, ls="--")
    b.text(1, med + 0.3, f"median {med:.1f} mm", va="bottom", ha="left", color=INK, fontsize=11,
           bbox=dict(fc="white", ec="none", pad=1))
    b.set_ylim(0, None)
    b.set_xlabel("replay time (s; demo replayed at half speed)")
    b.set_ylabel("position error (mm)")
    b.set_title("Distance from the demonstrated pose")
    fig.suptitle("The arm replays a hand-held demonstration (test_06, 12 Nov)", x=0.06, ha="left",
                 fontsize=17, fontweight="bold", color=INK, y=1.07)
    fig.text(0.06, 0.975, f"Position error median {med:.1f} mm (95th pct {np.percentile(err, 95):.1f} mm), "
             f"orientation median {np.median(rot):.1f}°. Measured by mocap; includes calibration error.",
             ha="left", fontsize=12, color=INK2)
    fig.savefig(OUT / "replay_accuracy.png")
    plt.close(fig)
    print("wrote presentation/out/replay_accuracy.png")


def summary(demos: list[Demo]) -> None:
    good = [d for d in demos if d.phases]
    lines = ["# Demo dataset summary (generated by presentation/make_media.py)", "",
             f"- Demos: {len(demos)} (gut_fish_001-021, recorded 2026-12-01); 19 train, 2 held out",
             f"- Total: {sum(d.duration for d in demos) / 60:.1f} min, "
             f"{sum(int(d.meta['video_frames']) for d in demos):,} frames per camera at 30 fps",
             f"- Length: {min(d.duration for d in demos):.1f}-{max(d.duration for d in demos):.1f} s, "
             f"median {np.median([d.duration for d in demos]):.1f} s",
             f"- Tool path length (flange): median "
             f"{np.median([np.linalg.norm(np.diff(d.xyz, axis=0), axis=1).sum() for d in demos]) / 1000:.2f} m",
             "", f"Phase durations over the {len(good)} demos with reliable step marks (median, range):"]
    for name in dict.fromkeys(p.name for d in good for p in d.phases):
        dur = [p.end - p.start for d in good for p in d.phases if p.name == name]
        lines.append(f"- {name}: {np.median(dur):.1f} s ({min(dur):.1f}-{max(dur):.1f})")
    lines += ["", "Earlier sessions (pipeline development):"]
    for day in sorted(p for p in RECORDINGS.iterdir() if p.is_dir() and p != GUT_FISH):
        vids = [v for v in day.glob("*.mp4") if "visualization" not in v.name and v.stat().st_size > 10_000]
        rolls = list(day.glob("*_rollout_*_mocap.csv"))
        lines.append(f"- {day.name}: {len(vids)} recordings, {len(rolls)} arm replays tracked by mocap")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="*", default=["summary", "timeline", "paths", "sheets", "replay",
                                                 "showcase", "grid"])
    ap.add_argument("--demo", default="gut_fish_010", help="demo for the showcase / side-by-side")
    ap.add_argument("--speed", type=float, default=2.0, help="playback speed of the grid video")
    ap.add_argument("--plain", action="store_true", help="side-by-side without camera labels")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    demos = load_all()
    for item in args.items:
        if item == "summary":
            summary(demos)
        elif item == "timeline":
            fig_timeline(demos)
        elif item == "paths":
            fig_paths(demos)
        elif item == "sheets":
            fig_sheets(demos)
        elif item == "replay":
            fig_replay()
        elif item == "showcase":
            render_showcase(next(d for d in demos if d.name == args.demo))
        elif item == "grid":
            render_grid(demos, args.speed)
        elif item == "sidebyside":
            render_side_by_side(next(d for d in demos if d.name == args.demo), args.plain)
        else:
            raise SystemExit(f"unknown item {item}")


if __name__ == "__main__":
    main()
