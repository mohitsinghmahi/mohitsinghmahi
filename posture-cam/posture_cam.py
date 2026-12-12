#!/usr/bin/env python3
"""
posture-cam: a virtual webcam that straightens a tilted head.

It reads your real webcam, measures how tilted your eye line is, and rotates
ONLY your head (around the base of your neck) so it looks upright, while your
shoulders and the rest of the picture stay where they are. The result goes to
a virtual camera ("OBS Virtual Camera") that Zoom / Google Meet / Teams /
FaceTime can use.

Keys (click the preview window first):
  c      calibrate: lock the correction to your current tilt (recommended)
  a      switch between LOCKED angle and AUTO follow mode
  + / -  nudge the correction by 0.5 degrees
  s      switch style: HEAD only (default) / whole FRAME
  d      show the area being reshaped (for tuning)
  0      turn correction off (compare before/after)
  m      mirror the preview (the meeting feed is never mirrored)
  h      hide/show the on-screen info in the preview
  q      quit
"""

import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx")
SETTINGS_PATH = os.path.expanduser("~/.posture-cam.json")


# --------------------------------------------------------------------------- #
# Settings (remembers your calibrated angle between meetings)
# --------------------------------------------------------------------------- #
def load_settings():
    try:
        with open(SETTINGS_PATH) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_settings(data):
    try:
        with open(SETTINGS_PATH, "w") as f:
            json.dump(data, f, indent=2)
    except OSError as e:
        print(f"Could not save settings: {e}")


# --------------------------------------------------------------------------- #
# Face measurement
# --------------------------------------------------------------------------- #
class FaceDetector:
    """Finds your face and returns eye positions, head roll and size."""

    def __init__(self, det_width=640):
        self.det_width = det_width
        self.detector = None
        self.input_size = None
        if os.path.exists(MODEL_PATH):
            try:
                self.detector = cv2.FaceDetectorYN.create(
                    MODEL_PATH, "", (320, 320), score_threshold=0.7
                )
            except Exception as e:  # pragma: no cover
                print(f"Face detector failed to load ({e}).")
        else:
            print(f"Face model not found at {MODEL_PATH}.")

    def measure(self, frame):
        """Return dict(roll, cx, cy, eye_dist) in frame pixels, or None."""
        if self.detector is None:
            return None
        h, w = frame.shape[:2]
        scale = self.det_width / w
        small = cv2.resize(frame, (self.det_width, int(round(h * scale))))
        size = (small.shape[1], small.shape[0])
        if size != self.input_size:
            self.detector.setInputSize(size)
            self.input_size = size
        _, faces = self.detector.detect(small)
        if faces is None or len(faces) == 0:
            return None
        # Pick the biggest face (that's you, not someone walking past).
        f = max(faces, key=lambda r: r[2] * r[3])
        rx, ry, lx, ly = f[4], f[5], f[6], f[7]
        if lx < rx:  # always go from image-left eye to image-right eye
            rx, ry, lx, ly = lx, ly, rx, ry
        return {
            "roll": math.degrees(math.atan2(ly - ry, lx - rx)),
            "cx": (rx + lx) / 2 / scale,
            "cy": (ry + ly) / 2 / scale,
            "eye_dist": math.hypot(lx - rx, ly - ry) / scale,
        }


# --------------------------------------------------------------------------- #
# Image correction
# --------------------------------------------------------------------------- #
def crop_resize(frame, out_w, out_h):
    """Centre-crop the camera image to the output aspect ratio and resize."""
    h, w = frame.shape[:2]
    target_ar = out_w / out_h
    if w / h > target_ar:
        cw, ch = int(h * target_ar), h
    else:
        cw, ch = w, int(w / target_ar)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (out_w, out_h),
                      interpolation=cv2.INTER_AREA)


def cover_scale(angle_deg, w, h):
    """Zoom needed so a frame rotated by angle has no empty corners."""
    a = math.radians(abs(angle_deg))
    return max(math.cos(a) + math.sin(a) * (w / h),
               math.cos(a) + math.sin(a) * (h / w))


def rotate_whole_frame(img, angle_deg, zoom_fill):
    """Old style: rotate everything (head, shoulders, background)."""
    h, w = img.shape[:2]
    zoom = 1.0 + (cover_scale(angle_deg, w, h) - 1.0) * zoom_fill
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, zoom)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def head_weight_and_pivot(w, h, face, region=1.0, neck=1.0, grid=8):
    """
    Build a low-resolution map of how much each pixel should rotate
    (1 = fully, inside the head; 0 = not at all, shoulders/background),
    plus the pivot point at the base of the neck.
    """
    d = face["eye_dist"]
    cx, cy = face["cx"], face["cy"]
    roll = math.radians(face["roll"])
    # "Down" along the face, from the eyes towards the chin and neck.
    dx, dy = -math.sin(roll), math.cos(roll)
    # Base of the neck: ~2.4 eye-distances below the eyes along the face.
    neck_len = 2.4 * d * neck
    px, py = cx + dx * neck_len, cy + dy * neck_len
    # Middle of the head (a bit above the eyes, because of the forehead/hair).
    hx, hy = cx - dx * 0.3 * d, cy - dy * 0.3 * d

    gw, gh = w // grid + 2, h // grid + 2
    xs = (np.arange(gw, dtype=np.float32) * grid)[None, :]
    ys = (np.arange(gh, dtype=np.float32) * grid)[:, None]

    # Vertical: nothing below the base of the neck, full effect from the chin up.
    above = py - ys  # positive above the pivot
    w_v = _smoothstep(0.15 * d, 1.3 * d, above)
    # Around the head: full inside the head, fading out into the background.
    r = np.sqrt((xs - hx) ** 2 + (ys - hy) ** 2)
    r_in, r_out = 1.9 * d * region, 3.4 * d * region
    w_r = 1.0 - _smoothstep(r_in, r_out, r)
    # Keep the neck column rotating even below the head circle.
    col = np.abs(xs - (hx + px) / 2)
    w_col = 1.0 - _smoothstep(0.9 * d * region, 1.6 * d * region, col)
    w_low = 1.0 - _smoothstep(1.2 * d, 2.4 * d, above)  # neck part only
    weight = w_v * (w_r + (1.0 - w_r) * w_col * w_low)
    # A final soft blur removes any remaining kinks in the blend.
    weight = cv2.GaussianBlur(weight.astype(np.float32), (0, 0), max(1.0, d / grid * 0.5))
    return weight.astype(np.float32), (px, py), grid


def warp_head(img, angle_deg, face, region=1.0, neck=1.0, strength=1.0):
    """
    Rotate only the head by angle_deg around the base of the neck.
    The amount of rotation fades smoothly to zero towards the shoulders and
    the background, so there are no visible seams.
    """
    h, w = img.shape[:2]
    weight, (px, py), grid = head_weight_and_pivot(w, h, face, region, neck)
    weight *= strength
    gh, gw = weight.shape
    xs = np.arange(gw, dtype=np.float32)[None, :] * grid
    ys = np.arange(gh, dtype=np.float32)[:, None] * grid
    th = np.radians(angle_deg) * weight
    c, s = np.cos(th), np.sin(th)
    rx, ry = xs - px, ys - py
    # Inverse of the rotation that cv2.getRotationMatrix2D(+angle) applies.
    map_x = (c * rx - s * ry + px).astype(np.float32)
    map_y = (s * rx + c * ry + py).astype(np.float32)
    # Upsample the smooth low-res maps to full resolution (cheap and seamless).
    full = (gw * grid, gh * grid)
    map_x = cv2.resize(map_x, full, interpolation=cv2.INTER_LINEAR)[:h, :w]
    map_y = cv2.resize(map_y, full, interpolation=cv2.INTER_LINEAR)[:h, :w]
    out = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101)
    return out, weight, grid


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def open_camera(index, width, height, fps):
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def draw_hud(img, lines):
    y = 28
    for text in lines:
        cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        y += 24


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0,
                   help="camera index (0 = built-in FaceTime camera)")
    p.add_argument("--width", type=int, default=1280, help="output width")
    p.add_argument("--height", type=int, default=720, help="output height")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--style", choices=["head", "frame"], default="head",
                   help="head = rotate only the head (default); "
                        "frame = rotate the whole picture")
    p.add_argument("--angle", type=float, default=None,
                   help="fixed correction in degrees (skips calibration)")
    p.add_argument("--auto", action="store_true",
                   help="start in AUTO mode (follows your head continuously)")
    p.add_argument("--strength", type=float, default=0.85,
                   help="AUTO mode: fraction of tilt to correct (0-1)")
    p.add_argument("--smooth", type=float, default=1.5,
                   help="AUTO mode: smoothing time in seconds (higher = calmer)")
    p.add_argument("--region", type=float, default=1.0,
                   help="HEAD style: size of the reshaped area around the head "
                        "(bigger = smoother blend, smaller = less background moves)")
    p.add_argument("--neck", type=float, default=1.0,
                   help="HEAD style: how far down the pivot sits (1 = base of "
                        "the neck; raise it if your shoulders still move)")
    p.add_argument("--zoom-fill", type=float, default=0.6,
                   help="FRAME style: 0 = no zoom, 1 = zoom to hide corners")
    p.add_argument("--no-preview", action="store_true",
                   help="don't show the preview window")
    p.add_argument("--no-virtual", action="store_true",
                   help="preview only, don't start the virtual camera")
    args = p.parse_args()

    settings = load_settings()
    locked_angle = args.angle if args.angle is not None else settings.get("angle")
    mode = "auto" if args.auto or locked_angle is None else "locked"
    if locked_angle is None:
        locked_angle = 0.0
        print("No saved calibration yet: starting in AUTO mode. "
              "Sit naturally and press 'c' to lock it in.")
    style = args.style

    # Grab more pixels than we output so detail is kept.
    cap = open_camera(args.camera, 1920, 1080, args.fps)
    if not cap.isOpened():
        sys.exit("Could not open the camera. On macOS, allow camera access for "
                 "your terminal app in System Settings > Privacy & Security > "
                 "Camera, and close other apps using the camera.")

    detector = FaceDetector()

    vcam = None
    if not args.no_virtual:
        try:
            import pyvirtualcam
            vcam = pyvirtualcam.Camera(width=args.width, height=args.height,
                                       fps=args.fps, fmt=pyvirtualcam.PixelFormat.BGR)
            print(f"Virtual camera running: '{vcam.device}'. "
                  f"Pick it as the camera in Zoom/Meet/Teams.")
        except Exception as e:
            print(f"Virtual camera unavailable ({e}).\n"
                  "Install OBS Studio and start its Virtual Camera once "
                  "(see README). Running preview only.")

    show_preview = not args.no_preview
    mirror_preview = True
    show_hud = True
    show_debug = False
    enabled = True
    auto_angle = 0.0
    face = None          # smoothed face geometry
    presence = 0.0       # fades the head warp out if your face disappears
    last_seen = 0.0
    last_t = time.monotonic()
    frame_i = 0

    if show_preview:
        cv2.namedWindow("posture-cam", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("posture-cam", 640, 360)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            now = time.monotonic()
            dt, last_t = now - last_t, now
            frame_i += 1

            base = crop_resize(frame, args.width, args.height)

            # Face detection every other frame is plenty and saves battery.
            if frame_i % 2 == 0 or face is None:
                m = detector.measure(base)
                if m is not None:
                    last_seen = now
                    if face is None:
                        face = m
                    else:
                        k = 1.0 - math.exp(-dt * 2 / 0.12)  # light de-jitter
                        for key in face:
                            face[key] += (m[key] - face[key]) * k

            seen = face is not None and now - last_seen < 0.7
            presence += ((1.0 if seen else 0.0) - presence) * min(1.0, dt / 0.3)

            if mode == "auto" and seen:
                target = face["roll"] * args.strength
                k = 1.0 - math.exp(-dt / max(args.smooth, 1e-3))
                auto_angle += (target - auto_angle) * k

            angle = (auto_angle if mode == "auto" else locked_angle) if enabled else 0.0

            weight = None
            if style == "head":
                if face is not None and presence > 0.01 and abs(angle) > 0.05:
                    out, weight, grid = warp_head(base, angle, face, args.region,
                                                  args.neck, presence)
                else:
                    out = base
            else:
                out = rotate_whole_frame(base, angle, args.zoom_fill)

            if vcam is not None:
                vcam.send(out)
                vcam.sleep_until_next_frame()

            if show_preview:
                view = out.copy()
                if show_debug and weight is not None:
                    wmap = cv2.resize(weight, (weight.shape[1] * grid,
                                               weight.shape[0] * grid))
                    wmap = wmap[:view.shape[0], :view.shape[1]]
                    tint = np.zeros_like(view)
                    tint[..., 1] = 255
                    a = (wmap * 0.35)[..., None]
                    view = (view * (1 - a) + tint * a).astype(np.uint8)
                if mirror_preview:
                    view = cv2.flip(view, 1)
                if show_hud:
                    draw_hud(view, [
                        f"{style.upper()} | {mode.upper()} | correction "
                        f"{angle:+.1f} deg" + ("" if enabled else " (OFF)"),
                        f"head tilt seen: {face['roll']:+.1f} deg" if seen
                        else "head tilt seen: no face",
                        "c=calibrate a=auto/lock +/-=adjust s=style d=area 0=off q=quit",
                        "virtual cam: ON" if vcam else "virtual cam: OFF",
                    ])
                cv2.imshow("posture-cam", view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c"):
                    if seen:
                        locked_angle = face["roll"]
                        mode, enabled = "locked", True
                        settings["angle"] = round(locked_angle, 2)
                        save_settings(settings)
                        print(f"Calibrated and saved: {locked_angle:+.1f} deg")
                    else:
                        print("No face found - look at the camera and try again.")
                elif key == ord("a"):
                    mode = "locked" if mode == "auto" else "auto"
                    if mode == "auto":
                        auto_angle = locked_angle
                elif key in (ord("+"), ord("="), ord("-"), ord("_")):
                    step = 0.5 if key in (ord("+"), ord("=")) else -0.5
                    if mode == "auto":
                        locked_angle, mode = auto_angle, "locked"
                    locked_angle += step
                    settings["angle"] = round(locked_angle, 2)
                    save_settings(settings)
                elif key == ord("s"):
                    style = "frame" if style == "head" else "head"
                elif key == ord("d"):
                    show_debug = not show_debug
                elif key == ord("0"):
                    enabled = not enabled
                elif key == ord("m"):
                    mirror_preview = not mirror_preview
                elif key == ord("h"):
                    show_hud = not show_hud
            elif vcam is None:
                time.sleep(1 / args.fps)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if vcam is not None:
            vcam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
