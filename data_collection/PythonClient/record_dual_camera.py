"""Record two cameras at once and save them side by side in one video.

    python record_dual_camera.py                      # 5 s, camera 1 left, camera 0 right
    python record_dual_camera.py --seconds 10 --left 0 --right 1

A quick camera check only: no mocap, and the cameras are not hardware-synced.
Each output frame pairs the newest image from each camera. OpenCV indices can
change when cameras are replugged, so check which view is which in the video.
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import cv2

RECORDINGS_DIR = Path(__file__).resolve().parent.parent / "recordings"
BACKEND = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY


class Camera:
    """Reads a camera on its own thread and keeps only the newest frame."""

    def __init__(self, index: int, width: int, height: int, fps: float) -> None:
        self.index = index
        self.size = (width, height)
        self.frame = None
        self.count = 0
        self.last_read = 0.0
        self.stop = threading.Event()
        self.cap = cv2.VideoCapture(index, BACKEND)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self) -> None:
        while not self.stop.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            if frame.shape[1::-1] != self.size:
                frame = cv2.resize(frame, self.size)
            self.frame = frame
            self.last_read = time.monotonic()
            self.count += 1

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=2)
        if not self.thread.is_alive():
            self.cap.release()


def record(cams, args) -> int:
    # Wait for both cameras, then give auto-exposure a second to settle.
    deadline = time.monotonic() + 10
    while any(cam.frame is None for cam in cams):
        if time.monotonic() > deadline:
            missing = [cam.index for cam in cams if cam.frame is None]
            print(f"No frames from camera(s) {missing}; check the index and connection")
            return 1
        time.sleep(0.02)
    time.sleep(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (args.width * 2, args.height))
    if not writer.isOpened():
        print(f"Could not create {args.output}")
        return 1

    total = round(args.seconds * args.fps)
    print(f"Recording {args.seconds:g} s: camera {cams[0].index} (left), "
          f"camera {cams[1].index} (right)...")
    counts = [cam.count for cam in cams]
    late = 0
    start = time.monotonic()
    try:
        for i in range(total):
            delay = start + i / args.fps - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            elif delay < -1 / args.fps:
                late += 1
            for cam in cams:
                if time.monotonic() - cam.last_read > 2:
                    print(f"Camera {cam.index} stopped sending frames; "
                          f"{args.output} is incomplete")
                    return 1
            writer.write(cv2.hconcat([cam.frame for cam in cams]))
        elapsed = time.monotonic() - start
        received = [cam.count - n for cam, n in zip(cams, counts)]
    finally:
        writer.release()

    for cam, n in zip(cams, received):
        print(f"  camera {cam.index}: received {n} frames ({n / elapsed:.1f} fps)")
    print(f"  wrote {total} frames in {elapsed:.2f} s, {late} more than one frame late")
    print(f"Saved {args.output.resolve()}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--left", type=int, default=1, help="OpenCV index (default: 1)")
    parser.add_argument("--right", type=int, default=0, help="OpenCV index (default: 0)")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=1280, help="width of each view")
    parser.add_argument("--height", type=int, default=720, help="height of each view")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--output", type=Path, default=RECORDINGS_DIR
                        / time.strftime("%m-%d-%Y/dual_%Y%m%d_%H%M%S.mp4"))
    args = parser.parse_args()
    if args.left == args.right:
        parser.error("--left and --right must be different cameras")
    if min(args.seconds, args.fps, args.width, args.height) <= 0:
        parser.error("--seconds, --fps, --width and --height must be positive")

    cams = []
    try:
        for index in (args.left, args.right):
            cams.append(Camera(index, args.width, args.height, args.fps))
        return record(cams, args)
    finally:
        for cam in cams:
            cam.close()


if __name__ == "__main__":
    sys.exit(main())
