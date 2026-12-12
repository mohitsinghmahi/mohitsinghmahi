#!/usr/bin/env python3
"""
posture-cam: a virtual webcam that gently levels a tilted head.

It reads your real webcam, measures how tilted your eye line is, rotates the
picture to straighten it, and sends the result to a virtual camera
("OBS Virtual Camera") that Zoom / Google Meet / Teams / FaceTime can use.

Keys (click the preview window first):
  c      calibrate: lock the correction to your current tilt (recommended)
  a      switch between LOCKED angle and AUTO follow mode
  + / -  nudge the correction by 0.5 degrees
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
# Head tilt measurement
# --------------------------------------------------------------------------- #
class TiltDetector:
    """Measures head roll (degrees) from the line between the two eyes."""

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
                print(f"Face detector failed to load ({e}); auto mode disabled.")
        else:
            print(f"Face model not found at {MODEL_PATH}; auto mode disabled.")

    def measure(self, frame):
        """Return (roll_degrees, face_center_xy) or (None, None)."""
        if self.detector is None:
            return None, None
        h, w = frame.shape[:2]
        scale = self.det_width / w
        small = cv2.resize(frame, (self.det_width, int(round(h * scale))))
        size = (small.shape[1], small.shape[0])
        if size != self.input_size:
            self.detector.setInputSize(size)
            self.input_size = size
        _, faces = self.detector.detect(small)
        if faces is None or len(faces) == 0:
            return None, None
        # Pick the biggest face (that's you, not someone walking past).
        f = max(faces, key=lambda r: r[2] * r[3])
        # YuNet landmarks: [4,5]=right eye (image left), [6,7]=left eye.
        rx, ry, lx, ly = f[4], f[5], f[6], f[7]
        if lx < rx:  # make sure we go from image-left eye to image-right eye
            rx, ry, lx, ly = lx, ly, rx, ry
        roll = math.degrees(math.atan2(ly - ry, lx - rx))
        cx, cy = (rx + lx) / 2 / scale, (ry + ly) / 2 / scale
        return roll, (cx, cy)


# --------------------------------------------------------------------------- #
# Image correction
# --------------------------------------------------------------------------- #
def cover_scale(angle_deg, w, h):
    """Zoom needed so a frame rotated by angle has no empty corners."""
    a = math.radians(abs(angle_deg))
    return max(
        math.cos(a) + math.sin(a) * (w / h),
        math.cos(a) + math.sin(a) * (h / w),
    )


def correct_frame(frame, angle_deg, out_w, out_h, zoom_fill, pivot=None):
    """
    Rotate `frame` by -angle_deg (cancelling the measured tilt) and produce an
    out_w x out_h image. `zoom_fill` in [0,1]: 1 = zoom in enough to hide all
    corners, 0 = no extra zoom (corners filled by mirrored edge pixels).
    """
    h, w = frame.shape[:2]
    # Fit the source to the output aspect ratio (center crop).
    target_ar = out_w / out_h
    if w / h > target_ar:
        cw, ch = int(h * target_ar), h
    else:
        cw, ch = w, int(w / target_ar)
    x0, y0 = (w - cw) // 2, (h - ch) // 2

    s_out = out_w / cw  # source px -> output px
    zoom = 1.0 + (cover_scale(angle_deg, cw, ch) - 1.0) * zoom_fill
    s = s_out * zoom

    # Rotate about the crop centre, or about the face if given (keeps face put).
    if pivot is None:
        px, py = x0 + cw / 2, y0 + ch / 2
    else:
        # Blend toward face so the frame doesn't swing wildly.
        px = 0.5 * (x0 + cw / 2) + 0.5 * pivot[0]
        py = 0.5 * (y0 + ch / 2) + 0.5 * pivot[1]

    # The measured roll is positive when the head leans so the image-left eye
    # is higher; rotating the image by +roll (OpenCV: CCW) levels the eyes.
    M = cv2.getRotationMatrix2D((px, py), angle_deg, s)
    # Move the pivot to where it should land in the output.
    M[0, 2] += out_w / 2 + (px - (x0 + cw / 2)) * s_out - px
    M[1, 2] += out_h / 2 + (py - (y0 + ch / 2)) * s_out - py
    return cv2.warpAffine(
        frame, M, (out_w, out_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
    )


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
    p.add_argument("--angle", type=float, default=None,
                   help="fixed correction in degrees (skips calibration)")
    p.add_argument("--auto", action="store_true",
                   help="start in AUTO mode (follows your head continuously)")
    p.add_argument("--strength", type=float, default=0.85,
                   help="AUTO mode: fraction of tilt to correct (0-1). "
                        "Below 1 keeps some natural head movement.")
    p.add_argument("--smooth", type=float, default=1.5,
                   help="AUTO mode: smoothing time in seconds (higher = calmer)")
    p.add_argument("--zoom-fill", type=float, default=0.6,
                   help="0 = no zoom (edges mirrored), 1 = zoom to hide corners")
    p.add_argument("--no-preview", action="store_true",
                   help="don't show the preview window")
    p.add_argument("--no-virtual", action="store_true",
                   help="preview only, don't start the virtual camera")
    args = p.parse_args()

    settings = load_settings()
    if args.angle is not None:
        locked_angle = args.angle
    else:
        locked_angle = settings.get("angle")
    mode = "auto" if args.auto or locked_angle is None else "locked"
    if locked_angle is None:
        locked_angle = 0.0
        print("No saved calibration yet: starting in AUTO mode. "
              "Sit naturally and press 'c' to lock it in.")

    # Grab more pixels than we output so the zoom doesn't cost sharpness.
    cap = open_camera(args.camera, 1920, 1080, args.fps)
    if not cap.isOpened():
        sys.exit("Could not open the camera. On macOS, allow camera access for "
                 "your terminal app in System Settings > Privacy & Security > "
                 "Camera, and close other apps using the camera.")

    detector = TiltDetector()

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
    enabled = True
    auto_angle = 0.0
    measured = None
    pivot = None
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

            # Face detection every other frame is plenty and saves battery.
            if frame_i % 2 == 0 or measured is None:
                roll, center = detector.measure(frame)
                if roll is not None:
                    measured = roll
                    pivot = center

            if mode == "auto" and measured is not None:
                target = measured * args.strength
                k = 1.0 - math.exp(-dt / max(args.smooth, 1e-3))
                auto_angle += (target - auto_angle) * k

            angle = (auto_angle if mode == "auto" else locked_angle) if enabled else 0.0
            out = correct_frame(frame, angle, args.width, args.height,
                                args.zoom_fill, pivot if mode == "auto" else None)

            if vcam is not None:
                vcam.send(out)
                vcam.sleep_until_next_frame()

            if show_preview:
                view = cv2.flip(out, 1) if mirror_preview else out.copy()
                if show_hud:
                    draw_hud(view, [
                        f"mode: {mode.upper()}  correction: {angle:+.1f} deg"
                        + ("" if enabled else "  (OFF)"),
                        f"head tilt seen: {measured:+.1f} deg" if measured is not None
                        else "head tilt seen: no face",
                        "c=calibrate a=auto/lock +/-=adjust 0=off q=quit",
                        "virtual cam: ON" if vcam else "virtual cam: OFF",
                    ])
                cv2.imshow("posture-cam", view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("c"):
                    if measured is not None:
                        locked_angle = measured
                        mode = "locked"
                        enabled = True
                        settings["angle"] = round(locked_angle, 2)
                        save_settings(settings)
                        print(f"Calibrated and saved: {locked_angle:+.1f} deg")
                    else:
                        print("No face found - look at the camera and try again.")
                elif key == ord("a"):
                    mode = "locked" if mode == "auto" else "auto"
                    auto_angle = locked_angle if mode == "auto" else auto_angle
                elif key in (ord("+"), ord("=")):
                    locked_angle += 0.5
                    if mode == "auto":
                        locked_angle, mode = auto_angle + 0.5, "locked"
                    settings["angle"] = round(locked_angle, 2)
                    save_settings(settings)
                elif key in (ord("-"), ord("_")):
                    locked_angle -= 0.5
                    if mode == "auto":
                        locked_angle, mode = auto_angle - 0.5, "locked"
                    settings["angle"] = round(locked_angle, 2)
                    save_settings(settings)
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
