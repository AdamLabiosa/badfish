#!/usr/bin/env python3
"""Record a hand-held end-effector demonstration: mocap rigid body + two cameras.

Hold the end effector (with its Motive markers, rigid body 7 by default) and
move it through the motion you want the arm to replay with
rollout_trajectory.py.  The CSV and both videos use the same monotonic clock:
frame k of either video is at about k / fps on the CSV's capture_time_s clock.
Each mocap sample also includes the index and time of the nearest wrist frame.
The cameras are not hardware-synced.

Cameras: "wrist" moves with the end effector (Innomaker U20CAM-720P), "global"
is the fixed overview (Innomaker U20CAM-1080p-S1).  On macOS both are found by
device name, since OpenCV indices change when cameras are replugged.  Pass
--camera / --global-camera to choose them yourself, or --global-camera none to
record the wrist camera only.

Flow:
  1. Opens the cameras and connects to Motive.  A status line shows whether the
     rigid body is tracked and -- using the newest arm<->mocap calibration --
     where the flange would be in the arm base frame and whether the arm could
     reach it (IK + joint limits + table/tool clearance).
  2. Press Enter, then a short countdown (--countdown) gives you time to pick
     the end effector up.  HOLD IT STILL for a moment at the start and end:
     the rollout starts and ends from rest, and trims still time automatically.
  3. While recording, press SPACE each time the next step of the task starts
     (u undoes the last mark).  Step 1 starts with the recording.
  4. With named steps (--preset/--steps), SPACE at the end of the last step
     stops and saves.  Enter (or Ctrl+C) stops at any time.

Run the same command again for the next demo: without --name, each demo gets its
own numbered folder, recordings/<MM-DD-YYYY>/<preset>_001/, then _002, ...
("demo" without a --preset).  Numbers continue across days, so names stay
unique; one is used up only if something was recorded.

Outputs in that folder (with --name, directly in recordings/<MM-DD-YYYY>/):
  <name>.csv        every mocap frame of the rigid body (raw Motive pose) plus
                    the calibrated flange pose in the arm base frame
  <name>.mp4        wrist camera video, constant FPS, same start/end as the CSV
  <name>_global.mp4 global camera video, same timeline
  <name>_meta.json  settings, calibration file used, frame counts, the task and
                    the step start times ("steps": [{"name", "start_s"}, ...],
                    on the same clock as the CSV's capture_time_s), and which
                    video is which camera ("videos", read by
                    preprocessing/convert_to_lerobot.py)

    python record_mocap_camera.py --list-cameras
    python record_mocap_camera.py                    # rigid body 7, both cameras
    python record_mocap_camera.py 7 --name pick_cup_01
    python record_mocap_camera.py --camera 1 --global-camera 0   # by OpenCV index
    python record_mocap_camera.py 8 --preset gut_fish   # gut_fish_001, _002, ...; task +
                                                # steps from task_presets.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import cv2
except ImportError as exc:
    raise SystemExit("OpenCV is required: python -m pip install opencv-python") from exc

import xarm6_kinematics as kin
from mocap_to_arm import RECORDINGS_DIR, MocapCalibration, load_calibration
from NatNetClient import NatNetClient
from xarm_keyboard_control import Keyboard
from xarm_mocap_auto_calibration import DEFAULT_READY_JOINTS, Safety, check_joints
from xarm_mocap_calibration import DEFAULT_RIGID_ID, MOCAP_SERVER_IP, resolve_client_ip


CameraSource = Union[int, str]

BACKENDS = {
    "auto": None,
    "any": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "avfoundation": cv2.CAP_AVFOUNDATION,
    "v4l2": cv2.CAP_V4L2,
}

TASK_PRESETS = Path(__file__).resolve().parent / "task_presets.json"

# Part of each camera's device name, used to find its OpenCV index on macOS.
WRIST_CAMERA_NAME = "U20CAM-720P"
GLOBAL_CAMERA_NAME = "U20CAM-1080p"

# How long a camera may go without delivering a frame before we give up.
CAMERA_STALL_S = 2.0
STATUS_PERIOD_S = 0.25
# A SPACE this soon after the previous one is a double-tap or a held key.
SPACE_REPEAT_S = 1.0

CSV_HEADER = [
    "mocap_frame", "natnet_timestamp_s", "capture_time_s",
    "rigid_id", "x_m", "y_m", "z_m",
    "qx", "qy", "qz", "qw", "tracking_valid", "mean_error_m",
    "video_frame", "video_frame_time_s", "sync_offset_s",
    # Calibrated flange pose in the arm base frame (empty without a calibration).
    "flange_x_mm", "flange_y_mm", "flange_z_mm",
    "flange_roll_deg", "flange_pitch_deg", "flange_yaw_deg",
]


class ReachChecker:
    """Cheap live check: could the arm put its flange at this pose?"""

    def __init__(self, tool_length: float) -> None:
        # No table check, as in rollout_trajectory.py: you're holding the tool, so
        # it's above the table by construction.
        self.safety = Safety(tool_length=tool_length, tool_radius=25.0, table_z=0.0,
                             table_margin=-math.inf, link_radius=60.0, self_margin=30.0)
        self.seed = np.array(DEFAULT_READY_JOINTS, float)

    def check(self, flange: np.ndarray) -> str:
        q = kin.inverse(flange, self.seed, iterations=60)
        if q is None:
            q = kin.inverse(flange, DEFAULT_READY_JOINTS, iterations=200)
        off = ""
        margin = self.safety.joint_margin + 0.01
        if q is None or not kin.within_limits(q, margin):
            # Same fallback as rollout_trajectory.py: closest pose within the joint limits.
            q, mm, deg = kin.inverse_closest(flange, self.seed, self.safety.tool_length, margin)
            if mm > 25.0 or deg > 15.0:  # rollout_trajectory.py --max-deviation default
                self.seed = np.array(DEFAULT_READY_JOINTS, float)
                return f"OUT OF REACH ({mm:.0f} mm / {deg:.0f} deg)"
            if mm > 1.0 or deg > 1.0:
                off = f" (at joint limit, {mm:.0f} mm / {deg:.0f} deg off)"
        self.seed = q
        reason = check_joints(q, self.safety)
        return "reachable" + off if reason is None else f"UNSAFE: {reason}"


class CameraTrack:
    """One camera and the video it records (used by its own Recorder.camera_loop thread)."""

    def __init__(self, name: str, source: CameraSource, device: Optional[str],
                 path: Path) -> None:
        self.name = name            # "wrist" or "global"
        self.source = source
        self.device = device        # device name, if found by name
        self.path = path
        self.ready = threading.Event()
        self.frames: Deque[Tuple[int, int]] = deque(maxlen=240)  # (video frame, time ns)
        self.lock = threading.Lock()
        self.info = ""
        self.fps = 0.0
        self.frames_written = 0
        self.frames_repeated = 0    # written again to keep the constant-FPS timeline
        self.dropouts = 0

    def describe(self) -> str:
        device = f" ({self.device})" if self.device else ""
        return f"{self.name} camera {self.source!r}{device}"

    def meta(self) -> dict:
        return {
            "source": str(self.source),
            "device": self.device,
            "info": self.info,
            "video_fps": self.fps,
            "video_frames": self.frames_written,
            "video_frames_repeated": self.frames_repeated,
            "failed_reads": self.dropouts,
        }


class Recorder:
    def __init__(self, args: argparse.Namespace,
                 calibration: Optional[MocapCalibration]) -> None:
        self.args = args
        self.calibration = calibration
        self.reach = ReachChecker(args.tool_length) if calibration is not None else None
        self.stop_event = threading.Event()
        self.mocap_done = threading.Event()        # no more samples: videos can finish
        self.armed = threading.Event()             # user pressed Enter + countdown done
        self.recording_started = threading.Event()  # first sample written
        self.clock_zero_ns = time.monotonic_ns()
        self.csv_lock = threading.Lock()
        self.camera_error: Optional[str] = None
        self.latest_mocap_ns = 0
        self.rows_written = 0
        self.rows_invalid = 0
        self.show_status = False

        # Task steps: step 1 starts at t=0; step_marks holds when steps 2, 3, ... start
        # (s, recording clock), from SPACE presses.
        self.step_names: List[str] = list(args.steps or [])
        self.step_marks: List[float] = []
        self.step_lock = threading.Lock()
        self.last_space = -math.inf  # monotonic s; only used by the key thread

        # Latest pose for the status line (written by the NatNet thread).
        self.latest_lock = threading.Lock()
        self.latest: Optional[tuple] = None   # (monotonic, valid, pos, quat)
        self.seen_rigid_ids: set = set()

        if args.client_ip is None:  # can fail, so before creating any files
            args.client_ip = resolve_client_ip(args.server_ip)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = args.output_dir / f"{args.name}.csv"
        self.meta_path = args.output_dir / f"{args.name}_meta.json"
        # The wrist camera is the main one: its video is <name>.mp4 and the CSV's
        # video_frame columns refer to it.
        self.wrist = CameraTrack("wrist", *args.wrist_source,
                                 args.output_dir / f"{args.name}.mp4")
        self.cameras = [self.wrist]
        if args.global_source is not None:
            self.cameras.append(CameraTrack("global", *args.global_source,
                                            args.output_dir / f"{args.name}_global.mp4"))
        for path in (self.csv_path, self.meta_path, *(cam.path for cam in self.cameras)):
            if path.exists():
                raise SystemExit(f"{path} already exists; pick another --name")
        # Line-buffered so a crash loses at most one row.
        self.csv_file = self.csv_path.open("w", newline="", encoding="utf-8", buffering=1)
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(CSV_HEADER)

        print(f"Recording {args.name} in {args.output_dir}")
        print(f"Mocap: Motive at {args.server_ip}, listening on {args.client_ip} "
              f"({'unicast' if args.unicast else 'multicast'}), rigid body {args.rigid_id}")
        self.client = NatNetClient()
        self.client.set_client_address(args.client_ip)
        self.client.set_server_address(args.server_ip)
        self.client.set_use_multicast(not args.unicast)
        self.client.set_print_level(0)
        self.client.new_frame_with_data_listener = self.on_mocap_frame

    def elapsed_ns(self) -> int:
        return time.monotonic_ns() - self.clock_zero_ns

    def nearest_camera_frame(self, sample_ns: int) -> Tuple[Optional[int], Optional[int]]:
        with self.wrist.lock:
            if not self.wrist.frames:
                return None, None
            return min(self.wrist.frames, key=lambda item: abs(item[1] - sample_ns))

    # ----------------------------------------------------------------- mocap
    def on_mocap_frame(self, data: dict) -> None:
        """NatNet callback; invoked after a complete mocap frame is decoded."""
        rigid_bodies = data["mocap_data"].rigid_body_data.rigid_body_list
        self.seen_rigid_ids.update(rb.id_num for rb in rigid_bodies)
        body = next((rb for rb in rigid_bodies if rb.id_num == self.args.rigid_id), None)
        if body is None:
            return
        valid = bool(body.tracking_valid)
        with self.latest_lock:
            self.latest = (time.monotonic(), valid, tuple(body.pos), tuple(body.rot))
        if not self.armed.is_set() or self.stop_event.is_set():
            return

        # The first valid sample after the countdown is the common zero time
        # for the CSV and the videos.
        if not self.recording_started.is_set():
            if not valid:
                return
            self.clock_zero_ns = time.monotonic_ns()
            self.recording_started.set()
        capture_ns = self.elapsed_ns()

        flange = [""] * 6
        if self.calibration is not None and valid:
            flange = [round(v, 3) for v in kin.matrix_to_pose(
                self.calibration.flange_pose(body.pos, body.rot))]

        video_index, video_ns = self.nearest_camera_frame(capture_ns)
        video_time = "" if video_ns is None else video_ns / 1e9
        sync_offset = "" if video_ns is None else (capture_ns - video_ns) / 1e9
        row = [
            data["frame_number"], data["timestamp"], capture_ns / 1e9,
            body.id_num, *body.pos, *body.rot, int(valid), body.error,
            "" if video_index is None else video_index, video_time, sync_offset,
            *flange,
        ]
        with self.csv_lock:
            if self.csv_file.closed:
                return
            self.csv_writer.writerow(row)
            self.latest_mocap_ns = capture_ns
            self.rows_written += 1
            self.rows_invalid += not valid

    def status_line(self) -> str:
        with self.latest_lock:
            latest = self.latest
        if latest is None or time.monotonic() - latest[0] > 0.5:
            seen = sorted(self.seen_rigid_ids)
            return (f"rigid body {self.args.rigid_id}: NO DATA "
                    f"(streaming IDs: {seen or 'none'})")
        _, valid, pos, quat = latest
        if not valid:
            return f"rigid body {self.args.rigid_id}: TRACKING LOST"
        if self.calibration is None:
            return ("tracked  mocap xyz=[{:7.3f} {:7.3f} {:7.3f}] m".format(*pos))
        flange = self.calibration.flange_pose(pos, quat)
        x, y, z, roll, pitch, yaw = kin.matrix_to_pose(flange)
        return (f"tracked  flange xyz=[{x:6.0f} {y:6.0f} {z:6.0f}] mm "
                f"rpy=[{roll:5.0f} {pitch:5.0f} {yaw:5.0f}]  {self.reach.check(flange)}")

    def status_loop(self) -> None:
        width = 0
        while not self.stop_event.wait(STATUS_PERIOD_S):
            if not self.show_status:
                continue
            prefix = ""
            if self.recording_started.is_set():
                prefix = f"REC {self.elapsed_ns() / 1e9:6.1f}s | "
                if self.step_names or self.step_marks:
                    with self.step_lock:
                        n = len(self.step_marks) + 1
                    total = len(self.step_names) or "?"
                    prefix += f"step {n}/{total} {self.step_name(n)} | "
            line = prefix + self.status_line()
            # Pad to wipe the previous (possibly longer) line.
            sys.stdout.write("\r" + line.ljust(width))
            sys.stdout.flush()
            width = len(line)

    # ---------------------------------------------------------------- camera
    def camera_failed(self, message: str) -> None:
        """Stop the whole recording: a demo needs every camera."""
        if self.camera_error is None:  # keep the first error, it's the cause
            self.camera_error = message
        self.stop_event.set()

    def camera_loop(self, cam: CameraTrack) -> None:
        try:
            self.record_camera(cam)
        except Exception as exc:  # otherwise the other camera would record on alone
            self.camera_failed(f"{cam.describe()}: {exc}")

    def record_camera(self, cam: CameraTrack) -> None:
        cap = open_camera(cam.source, self.args.backend)
        try:
            if not cap.isOpened():
                self.camera_failed(f"Could not open {cam.describe()} "
                                   f"(backend {self.args.backend}); try --list-cameras")
                return

            if self.args.width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
            if self.args.height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
            if self.args.fps:
                cap.set(cv2.CAP_PROP_FPS, self.args.fps)

            # Size the writer from a real frame: some backends (notably MSMF
            # on Windows) report 0x0 or a stale size before the first read,
            # and VideoWriter silently drops frames whose size doesn't match.
            first = read_first_frame(cap, timeout_s=10.0)
            if first is None:
                self.camera_failed(f"{cam.describe()} opened but returned no frames")
                return
            height, width = first.shape[:2]
            fps = self.args.fps or cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(fps) or fps <= 1:
                fps = 30.0
            cam.fps = fps

            writer = cv2.VideoWriter(
                str(cam.path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                (width, height),
            )
            if not writer.isOpened():
                self.camera_failed(f"Could not create video {cam.path}")
                return

            cam.info = f"{width}x{height} @ {fps:g} fps"
            print(f"{cam.describe()}: {cam.info}")
            last_written_frame = None
            try:
                cam.ready.set()
                last_ok = time.monotonic()
                while not self.stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        # Backends drop the occasional frame; only a sustained
                        # stall ends the recording.
                        if time.monotonic() - last_ok > CAMERA_STALL_S:
                            self.camera_failed(f"{cam.describe()} returned no frames "
                                               f"for {CAMERA_STALL_S:g}s")
                            break
                        cam.dropouts += 1
                        time.sleep(0.005)
                        continue
                    last_ok = time.monotonic()
                    if frame.shape[:2] != (height, width):
                        frame = cv2.resize(frame, (width, height))
                    if not self.recording_started.is_set():
                        continue

                    frame_ns = self.elapsed_ns()
                    # VideoWriter has no per-frame timestamps.  Map elapsed
                    # real time onto its constant-FPS timeline: drop frames
                    # from over-producing cameras and duplicate when needed.
                    # Never let video run beyond the most recently received
                    # mocap sample. This gives all files the same endpoint.
                    target_ns = min(frame_ns, self.latest_mocap_ns)
                    target_index = int(target_ns / 1e9 * fps)
                    if target_index < cam.frames_written:
                        continue
                    output_frame = frame if last_written_frame is None else last_written_frame
                    while cam.frames_written <= target_index:
                        if cam.frames_written == target_index:
                            output_frame = frame
                        else:
                            cam.frames_repeated += 1
                        frame_index = cam.frames_written
                        writer.write(output_frame)
                        with cam.lock:
                            cam.frames.append((frame_index, frame_ns))
                        cam.frames_written += 1
                    last_written_frame = frame
            finally:
                # Wait until mocap has stopped, then pad to its final sample so
                # the CSV and every video cover the identical time interval.
                if self.recording_started.is_set():
                    self.mocap_done.wait(timeout=10.0)
                    if last_written_frame is None:
                        self.camera_failed(f"{cam.describe()} recorded no frames")
                    else:
                        final_index = int(self.latest_mocap_ns / 1e9 * fps)
                        while cam.frames_written <= final_index:
                            writer.write(last_written_frame)
                            cam.frames_written += 1
                            cam.frames_repeated += 1
                writer.release()
        finally:
            cap.release()

    # ------------------------------------------------------------------ main
    def connect(self) -> bool:
        if not self.client.run("d"):
            self.camera_error = "Could not start the NatNet client"
            return False
        time.sleep(1.0)
        if not self.client.connected():
            self.camera_error = ("Could not connect to Motive; check streaming and IP "
                                 "settings (find_mocap.py)")
            return False
        return True

    def wait_for_cameras(self) -> bool:
        # Each camera thread has its own 10 s first-frame timeout; this is a backstop.
        deadline = time.monotonic() + 15.0
        while not self.stop_event.is_set():
            waiting = [cam.describe() for cam in self.cameras if not cam.ready.is_set()]
            if not waiting:
                break
            if time.monotonic() >= deadline:
                self.camera_failed("Timed out waiting for the first frame from "
                                   + ", ".join(waiting))
                return False
            time.sleep(0.01)
        return not self.stop_event.is_set()

    def countdown(self) -> bool:
        for i in range(int(self.args.countdown), 0, -1):
            print(f"  {i} ...", flush=True)
            if self.stop_event.wait(1.0):
                return False
        frac = self.args.countdown - int(self.args.countdown)
        return not (frac > 0 and self.stop_event.wait(frac))

    def run(self) -> int:
        camera_threads = {cam.name: threading.Thread(target=self.camera_loop, args=(cam,),
                                                     name=f"camera-{cam.name}", daemon=True)
                          for cam in self.cameras}
        status_thread = threading.Thread(target=self.status_loop, name="status", daemon=True)
        for thread in camera_threads.values():
            thread.start()
        connected = False
        try:
            if self.wait_for_cameras():
                connected = self.connect()
                if not connected:
                    self.stop_event.set()
            if not self.stop_event.is_set():
                status_thread.start()
                print("\nPick up the end effector and check the status line.  Press Enter "
                      f"to start (recording begins after a {self.args.countdown:g} s "
                      "countdown); Ctrl+C quits.")
                self.show_status = True
                input()
                self.show_status = False
                if self.countdown():
                    self.armed.set()
                    print("RECORDING -- hold still for a moment, do the motion, hold "
                          "still, then press Enter (or Ctrl+C) to stop.")
                    if sys.stdin.isatty():
                        print("Press SPACE when each new step starts (u undoes the last "
                              "mark)." + (" SPACE at the end of the last step stops and "
                                          "saves." if self.step_names else ""))
                        self.show_status = True
                        with Keyboard() as keyboard:
                            threading.Thread(target=self.key_loop, args=(keyboard,),
                                             name="keys", daemon=True).start()
                            self.monitor()
                    else:  # piped stdin: no single-key input, Enter only
                        self.show_status = True
                        threading.Thread(target=self.wait_for_enter, name="stdin",
                                         daemon=True).start()
                        self.monitor()
        except (KeyboardInterrupt, EOFError):
            pass
        finally:
            self.show_status = False
            self.stop_event.set()
            print()
            if connected:
                self.client.shutdown()
            with self.csv_lock:  # no rows after this, so latest_mocap_ns is final
                self.csv_file.close()
            self.mocap_done.set()
            for name, thread in camera_threads.items():
                thread.join(timeout=10.0)
                if thread.is_alive():
                    self.camera_failed(f"the {name} camera did not shut down; "
                                       "its video may be unreadable")

        for cam in self.cameras:
            if cam.dropouts:
                print(f"Note: {cam.name} camera had {cam.dropouts} failed reads (frames were "
                      "repeated to keep timing).", file=sys.stderr)
        if not self.recording_started.is_set():
            for path in (self.csv_path, *(cam.path for cam in self.cameras)):
                path.unlink(missing_ok=True)
            if self.args.auto_named:  # free the number for the next run
                try:
                    self.args.output_dir.rmdir()
                except OSError:  # not empty
                    pass
            if self.camera_error:
                print(f"ERROR: {self.camera_error}", file=sys.stderr)
                return 1
            if self.armed.is_set():
                print(f"ERROR: nothing recorded: rigid body {self.args.rigid_id} was never "
                      "tracked after the countdown", file=sys.stderr)
                return 1
            print("Nothing recorded.")
            return 0
        self.write_meta()
        duration = self.latest_mocap_ns / 1e9
        print("Saved " + "\n      ".join(str(path) for path in (
            self.csv_path, *(cam.path for cam in self.cameras), self.meta_path)))
        steps = self.steps()
        if steps:
            print("Steps: " + ", ".join(f"{s['name']} @ {s['start_s']:.1f}s" for s in steps))
            if self.step_names and len(steps) != len(self.step_names):
                print(f"WARNING: {len(steps)} steps marked but --steps lists "
                      f"{len(self.step_names)}; fix \"steps\" in {self.meta_path.name}",
                      file=sys.stderr)
        print(f"{duration:.1f} s, {self.rows_written} mocap frames "
              f"({self.rows_written / max(duration, 1e-9):.0f} Hz, {self.rows_invalid} "
              f"untracked)")
        for cam in self.cameras:
            print(f"  {cam.name}: {cam.frames_written} video frames "
                  f"({cam.frames_repeated} repeated)")
        if self.camera_error:
            print(f"ERROR: {self.camera_error}", file=sys.stderr)
            return 1
        return 0

    def monitor(self) -> None:
        warned_stale = False
        warned_waiting = False
        armed_at = time.monotonic()
        while not self.stop_event.wait(0.1):
            # Recording starts at the first tracked sample, which may not come.
            if not self.recording_started.is_set():
                if not warned_waiting and time.monotonic() - armed_at > 0.5:
                    print(f"\nWARNING: NOT RECORDING YET -- waiting for rigid body "
                          f"{self.args.rigid_id} to be tracked", file=sys.stderr)
                    warned_waiting = True
            elif warned_waiting:
                print("\nTracking found: RECORDING now.", file=sys.stderr)
                warned_waiting = False
            # Video is capped at the latest mocap sample, so if mocap stops
            # arriving the video silently stalls too -- say so.
            if self.recording_started.is_set():
                stale_s = (self.elapsed_ns() - self.latest_mocap_ns) / 1e9
                if stale_s > 1.0 and not warned_stale:
                    print(f"\nWARNING: no samples for rigid body {self.args.rigid_id} "
                          f"in {stale_s:.1f}s (lost tracking or stream dropped?)",
                          file=sys.stderr)
                    warned_stale = True
                elif stale_s <= 1.0 and warned_stale:
                    print("\nMocap samples resumed.", file=sys.stderr)
                    warned_stale = False

    def wait_for_enter(self) -> None:
        try:
            if sys.stdin.readline():
                self.stop_event.set()
        except (OSError, ValueError):
            pass

    def key_loop(self, keyboard: Keyboard) -> None:
        """While recording: Enter stops, SPACE marks the next step (or stops after
        the last named one), u undoes a mark."""
        while not self.stop_event.is_set():
            try:
                key = keyboard.read_key(0.1)
            except KeyboardInterrupt:  # Windows delivers Ctrl+C here
                self.stop_event.set()
                return
            except (OSError, ValueError):
                return
            if key in ("\n", "\r"):
                self.stop_event.set()
            elif key == " ":
                # Time from the last press, even an ignored one: a held key repeats.
                now = time.monotonic()
                repeat = now - self.last_space < SPACE_REPEAT_S
                self.last_space = now
                if repeat:
                    print("\nIgnored SPACE: too soon after the last one")
                else:
                    self.mark_step()
            elif key == "u":
                self.undo_step()
                self.last_space = -math.inf  # so the step can be re-marked right away

    # ----------------------------------------------------------------- steps
    def step_name(self, number: int) -> str:
        """Name of step `number` (1-based)."""
        if number <= len(self.step_names):
            return self.step_names[number - 1]
        return f"step {number}"

    def mark_step(self) -> None:
        if not self.recording_started.is_set():
            print("\nStep not marked: not recording yet (waiting for tracking)")
            return
        t = self.elapsed_ns() / 1e9
        with self.step_lock:
            number = len(self.step_marks) + 2  # the step this press would start
            finished = bool(self.step_names) and number > len(self.step_names)
            if not finished:
                self.step_marks.append(t)
        if finished:
            print(f"\nLast step done at {t:.1f} s: stopping")
            self.stop_event.set()
            return
        print(f"\nStep {number} \"{self.step_name(number)}\" starts at {t:.1f} s")

    def undo_step(self) -> None:
        with self.step_lock:
            if not self.step_marks:
                return
            t = self.step_marks.pop()
            number = len(self.step_marks) + 2
        print(f"\nUndid the start of step {number} \"{self.step_name(number)}\" "
              f"(was at {t:.1f} s)")

    def steps(self) -> List[dict]:
        """[{"name", "start_s"}] for the recorded steps; empty if steps weren't used."""
        with self.step_lock:
            marks = list(self.step_marks)
        if not self.step_names and not marks:
            return []
        return [{"name": self.step_name(i + 1), "start_s": round(t, 3)}
                for i, t in enumerate([0.0] + marks)]

    def write_meta(self) -> None:
        args = self.args
        meta = {
            "csv": self.csv_path.name,
            "video": self.wrist.path.name,
            "videos": {cam.name: cam.path.name for cam in self.cameras},
            "rigid_id": args.rigid_id,
            "server_ip": args.server_ip,
            "client_ip": args.client_ip,
            "duration_s": self.latest_mocap_ns / 1e9,
            "mocap_frames": self.rows_written,
            "mocap_frames_untracked": self.rows_invalid,
            # The wrist camera's, as in single-camera recordings; "cameras" has them all.
            "camera": str(self.wrist.source),
            "camera_info": self.wrist.info,
            "video_fps": self.wrist.fps,
            "video_frames": self.wrist.frames_written,
            "cameras": {cam.name: cam.meta() for cam in self.cameras},
            "calibration": None if self.calibration is None else str(self.calibration.path),
            "tool_length": args.tool_length,
            "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if args.task:
            meta["task"] = args.task
        steps = self.steps()
        if steps:
            meta["steps"] = steps
        self.meta_path.write_text(json.dumps(meta, indent=2))


def choose_output(args: argparse.Namespace) -> None:
    """Fill in args.name and args.output_dir.  Without --name, use the next free
    <preset>_NNN, in a folder of its own."""
    root = args.output_dir or RECORDINGS_DIR
    day_dir = args.output_dir or RECORDINGS_DIR / time.strftime("%m-%d-%Y")
    args.auto_named = args.name is None
    if not args.auto_named:
        args.output_dir = day_dir
        return
    prefix = args.preset or "demo"
    pattern = re.compile(re.escape(prefix) + r"_(\d+)")
    # Look through every day, so a name is never used twice.
    used = [int(m.group(1)) for path in root.rglob(f"{prefix}_*")
            if (path.is_dir() or path.suffix == ".csv")
            and (m := pattern.fullmatch(path.stem))
            and len(m.group(1)) < 8]  # not an old demo_<date>_<time> name
    args.name = f"{prefix}_{max(used, default=0) + 1:03d}"
    args.output_dir = day_dir / args.name


def default_backend() -> str:
    # DirectShow opens much faster and more reliably than MSMF (OpenCV's
    # Windows default) for most USB webcams.
    return "dshow" if sys.platform == "win32" else "auto"


def open_camera(source: CameraSource, backend: str) -> "cv2.VideoCapture":
    api = BACKENDS[backend]
    if api is None or isinstance(source, str):  # URLs/files go through FFmpeg
        return cv2.VideoCapture(source)
    return cv2.VideoCapture(source, api)


def mac_cameras() -> List[str]:
    """Camera names in OpenCV index order: its AVFoundation backend sorts by unique ID."""
    try:
        out = subprocess.run(["system_profiler", "-json", "SPCameraDataType"],
                             capture_output=True, text=True, timeout=20, check=True).stdout
        devices = json.loads(out)["SPCameraDataType"]
        devices.sort(key=lambda d: d["spcamera_unique-id"])
        return [d["_name"].strip() for d in devices]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        raise SystemExit(f"Could not list the cameras ({exc}); pass --camera and "
                         "--global-camera indices instead")


def resolve_cameras(args: argparse.Namespace) -> None:
    """Set args.wrist_source / args.global_source to (source, device name or None);
    global_source is None when only the wrist camera is recorded."""
    by_name: Dict[str, Tuple[int, str]] = {}
    wanted = {}
    if args.camera is None:
        wanted["wrist"] = (WRIST_CAMERA_NAME, "--camera N")
    if args.global_camera is None:
        wanted["global"] = (GLOBAL_CAMERA_NAME, "--global-camera N (or none)")
    if wanted:
        if sys.platform != "darwin":
            raise SystemExit("Cameras are only found by name on macOS; pass "
                             + " and ".join(flag for _, flag in wanted.values())
                             + " (see --list-cameras)")
        names = mac_cameras()
        for role, (text, flag) in wanted.items():
            matches = [(i, n) for i, n in enumerate(names) if text.lower() in n.lower()]
            if len(matches) != 1:
                raise SystemExit(f"Expected one {role} camera named *{text}*, found "
                                 f"{len(matches)} (connected: {', '.join(names) or 'none'}). "
                                 f"Check its cable, or pass {flag}")
            by_name[role] = matches[0]

    args.wrist_source = by_name.get("wrist", (args.camera, None))
    args.global_source = (None if args.global_camera == "none"
                          else by_name.get("global", (args.global_camera, None)))
    if args.global_source is not None and args.wrist_source[0] == args.global_source[0]:
        raise SystemExit(f"The wrist and global cameras are both {args.wrist_source[0]!r}; "
                         "pass different --camera and --global-camera")


def read_first_frame(cap: "cv2.VideoCapture", timeout_s: float):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
        time.sleep(0.05)
    return None


def measure_fps(cap: "cv2.VideoCapture", seconds: float = 1.5) -> float:
    """Frames actually delivered per second (the reported FPS is often wrong)."""
    start = time.monotonic()
    n = 0
    while time.monotonic() - start < seconds:
        ok, _ = cap.read()
        n += bool(ok)
    return n / (time.monotonic() - start)


def list_cameras(backend: str, max_index: int = 10) -> None:
    snap_dir = Path(tempfile.gettempdir()) / "camera_probe"
    snap_dir.mkdir(exist_ok=True)
    print(f"Probing cameras (backend {backend}); snapshots go to {snap_dir}")
    found = False
    for index in range(max_index):
        cap = open_camera(index, backend)
        try:
            if not cap.isOpened():
                break  # indices are contiguous; stop instead of spamming errors
            frame = read_first_frame(cap, timeout_s=3.0)
            if frame is None:
                print(f"  {index}: opens but returns no frames")
            else:
                h, w = frame.shape[:2]
                actual = measure_fps(cap)
                snap = snap_dir / f"camera_{index}.jpg"
                cv2.imwrite(str(snap), frame)
                note = "  <- too slow for recording" if actual < 10 else ""
                print(f"  {index}: {w}x{h}, reports {cap.get(cv2.CAP_PROP_FPS):g} fps, "
                      f"delivers {actual:.0f} fps  ({snap.name}){note}")
            found = True
        finally:
            cap.release()
    if not found:
        print("  no cameras found; try a different --backend")
    else:
        print(f"Open the snapshots to see which is which:  open {snap_dir}")


def camera_source(value: str) -> CameraSource:
    try:
        return int(value)
    except ValueError:
        return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rigid_id", type=int, nargs="?", default=DEFAULT_RIGID_ID,
                        help="Motive rigid-body streaming ID (default: %(default)s)")
    parser.add_argument("--server-ip", default=MOCAP_SERVER_IP,
                        help="Motive/NatNet server IP (default: %(default)s)")
    parser.add_argument("--client-ip", default=None,
                        help="local network-interface IP (default: this machine's address "
                             "on the interface that reaches --server-ip)")
    parser.add_argument("--unicast", action="store_true", help="use unicast instead of multicast")
    parser.add_argument("--camera", "--wrist-camera", type=camera_source, default=None,
                        help="wrist camera index or stream URL (default: found by name, "
                             f"*{WRIST_CAMERA_NAME}*; macOS only)")
    parser.add_argument("--global-camera", type=camera_source, default=None,
                        help="global camera index or stream URL, or 'none' to record only "
                             f"the wrist camera (default: found by name, "
                             f"*{GLOBAL_CAMERA_NAME}*; macOS only)")
    parser.add_argument("--backend", choices=sorted(BACKENDS), default=default_backend(),
                        help="OpenCV capture backend (default: %(default)s)")
    parser.add_argument("--list-cameras", action="store_true",
                        help="list working camera indices and exit")
    parser.add_argument("--width", type=int, default=1280,
                        help="requested width, both cameras (default: %(default)s)")
    parser.add_argument("--height", type=int, default=720,
                        help="requested height, both cameras (default: %(default)s)")
    parser.add_argument("--fps", type=float, default=30.0,
                        help="requested/output frame rate, both cameras (default: %(default)g)")
    parser.add_argument("--calibration", type=Path, default=None,
                        help="solve_mocap_calibration.py *_solution.json (or a folder) used "
                             "for the live reach check and the flange_* columns "
                             "(default: newest under calibration/)")
    parser.add_argument("--no-calibration", action="store_true",
                        help="record raw mocap only (no flange columns or reach check)")
    parser.add_argument("--tool-length", type=float, default=None,
                        help="end-effector length along the flange Z axis for the reach "
                             "check, mm (default: from the calibration run's config)")
    parser.add_argument("--countdown", type=float, default=3.0,
                        help="seconds between pressing Enter and recording (default: "
                             "%(default)s)")
    parser.add_argument("--output-dir", type=Path,
                        help="output folder (default: recordings/<MM-DD-YYYY>)")
    parser.add_argument("--name",
                        help="file name, saved directly in the output folder (default: the "
                             "next <preset>_NNN, in its own folder)")
    parser.add_argument("--preset", help=f"task + steps from {TASK_PRESETS.name} (e.g. gut_fish); "
                                         "--task/--steps override")
    parser.add_argument("--task", help='task instruction saved in _meta.json, e.g. "gut the fish"')
    parser.add_argument("--steps", nargs="+", metavar="NAME",
                        help="names of the task's steps, in order; press SPACE while "
                             "recording when each next step starts")
    args = parser.parse_args()
    if args.preset:
        presets = json.loads(TASK_PRESETS.read_text())
        if args.preset not in presets:
            parser.error(f"unknown --preset {args.preset!r}; {TASK_PRESETS.name} has: "
                         + ", ".join(sorted(presets)))
        preset = presets[args.preset]
        args.task = args.task or preset.get("task")
        args.steps = args.steps or preset.get("steps")
    return args


def main() -> int:
    args = parse_args()
    if args.list_cameras:
        list_cameras(args.backend)
        return 0
    resolve_cameras(args)
    calibration = None
    if not args.no_calibration:
        calibration = load_calibration(args.calibration)
        print(f"Calibration: {calibration.describe()}")
    if args.tool_length is None:
        args.tool_length = (calibration.tool_length if calibration is not None
                            and calibration.tool_length is not None else 0.0)
    choose_output(args)
    recorder = Recorder(args, calibration)

    def request_stop(_signum: int, _frame: object) -> None:
        recorder.stop_event.set()

    signal.signal(signal.SIGTERM, request_stop)
    return recorder.run()


if __name__ == "__main__":
    raise SystemExit(main())
