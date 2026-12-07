"""Live camera preview for aiming the cameras. Nothing is saved.

    python preview_cameras.py               # opens on the global camera (index 0)
    python preview_cameras.py --view both   # both cameras side by side

Keys (click the preview window first):
    v       switch view: global -> both -> close
    g       grid and center lines on/off
    q, ESC  quit (or close the window)

OpenCV indices can change when cameras are replugged. If the views are swapped,
use --global-cam 1 --close-cam 0. Quit the preview before recording.
"""

import argparse
import sys
import time

import cv2

from record_dual_camera import Camera

WINDOW = "Camera preview"
VIEWS = ("global", "both", "close")


def draw_grid(image) -> None:
    """Draw lines at each third, plus center lines."""
    h, w = image.shape[:2]
    for k in (1, 2):
        cv2.line(image, (w * k // 3, 0), (w * k // 3, h), (255, 255, 255), 1)
        cv2.line(image, (0, h * k // 3), (w, h * k // 3), (255, 255, 255), 1)
    cv2.line(image, (w // 2, 0), (w // 2, h), (0, 255, 255), 1)
    cv2.line(image, (0, h // 2), (w, h // 2), (0, 255, 255), 1)


def annotate(cam: Camera, name: str, grid: bool):
    image = cam.frame.copy()  # the reader thread owns the original
    if grid:
        draw_grid(image)
    stalled = time.monotonic() - cam.last_read > 1
    label = f"{name} (camera {cam.index})" + (" - NO NEW FRAMES" if stalled else "")
    color = (0, 0, 255) if stalled else (0, 255, 0)
    cv2.putText(image, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 5)
    cv2.putText(image, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    return image


def window_open() -> bool:
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:  # raised once the window has been closed
        return False


def preview(cams, view: str) -> int:
    deadline = time.monotonic() + 10
    while any(cam.frame is None for cam in cams.values()):
        if time.monotonic() > deadline:
            missing = [cam.index for cam in cams.values() if cam.frame is None]
            print(f"No frames from camera(s) {missing}; check the index and connection")
            return 1
        time.sleep(0.02)

    grid = False
    shown_view = None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    while True:
        names = ("close", "global") if view == "both" else (view,)
        image = cv2.hconcat([annotate(cams[name], name, grid) for name in names])
        if view != shown_view:
            h, w = image.shape[:2]
            width = min(w, 1280)
            cv2.resizeWindow(WINDOW, width, round(width * h / w))
        cv2.imshow(WINDOW, image)
        key = cv2.waitKey(15) & 0xFF
        if not window_open():
            break
        if shown_view is None:
            print("Preview open: v = switch view, g = grid, q = quit", flush=True)
        shown_view = view
        if key in (ord("q"), 27):
            break
        if key == ord("v"):
            view = VIEWS[(VIEWS.index(view) + 1) % len(VIEWS)]
        elif key == ord("g"):
            grid = not grid
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--global-cam", type=int, default=0, help="OpenCV index (default: 0)")
    parser.add_argument("--close-cam", type=int, default=1, help="OpenCV index (default: 1)")
    parser.add_argument("--view", choices=VIEWS, default="global", help="starting view")
    parser.add_argument("--width", type=int, default=1280, help="width of each view")
    parser.add_argument("--height", type=int, default=720, help="height of each view")
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    if args.global_cam == args.close_cam:
        parser.error("--global-cam and --close-cam must be different cameras")
    if min(args.fps, args.width, args.height) <= 0:
        parser.error("--fps, --width and --height must be positive")

    cams = {}
    try:
        for name, index in (("global", args.global_cam), ("close", args.close_cam)):
            cams[name] = Camera(index, args.width, args.height, args.fps)
        return preview(cams, args.view)
    except KeyboardInterrupt:
        return 0
    finally:
        for cam in cams.values():
            cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
