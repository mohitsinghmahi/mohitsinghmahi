#!/usr/bin/env python3
"""
posture-cam: a virtual webcam that straightens a tilted head and can lift a
dropped head to show a neck.

It reads your real webcam, measures how tilted your eye line is, and rotates
ONLY your head (around the base of your neck) so it looks upright, while your
shoulders and the rest of the picture stay where they are. Optionally it also
lifts your head and draws a neck between your chin and your collar, coloured
and lit to match your face. The result goes to a virtual camera
("OBS Virtual Camera") that Zoom / Google Meet / Teams / FaceTime can use.

Keys (click the preview window first):
  c      calibrate: lock the tilt correction to your current tilt
  + / -  nudge the tilt correction by 0.5 degrees
  ] / [  lift the head up / down (creates the neck)
  n      neck drawing on/off (off = just stretch the area under the chin)
  a      switch between LOCKED angle and AUTO follow mode
  s      switch style: HEAD only (default) / whole FRAME
  d      show what's being reshaped: green = moved, pink = drawn neck
  0      turn everything off (compare before/after)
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
# Settings (remembers your calibration between meetings)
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
    """Finds your face and returns eye/mouth positions, head roll and size."""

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
        """Return dict(roll, cx, cy, eye_dist, mouth_dist) in pixels, or None."""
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
        roll = math.atan2(ly - ry, lx - rx)
        cx, cy = (rx + lx) / 2, (ry + ly) / 2
        mx, my = (f[10] + f[12]) / 2, (f[11] + f[13]) / 2
        # Distance from the eyes down to the mouth, measured along the face.
        mouth = (mx - cx) * -math.sin(roll) + (my - cy) * math.cos(roll)
        return {
            "roll": math.degrees(roll),
            "cx": cx / scale,
            "cy": cy / scale,
            "eye_dist": math.hypot(lx - rx, ly - ry) / scale,
            "mouth_dist": mouth / scale,
        }


def _axes(face):
    """Unit vectors (right, down) along the face."""
    a = math.radians(face["roll"])
    return (math.cos(a), math.sin(a)), (-math.sin(a), math.cos(a))


def sample_skin(img, face):
    """
    Skin colour of the image-left and image-right lower cheeks (near the jaw,
    which is closer to neck tone than the brighter upper cheeks).
    """
    d = face["eye_dist"]
    right, down = _axes(face)
    h, w = img.shape[:2]
    cols = []
    for side in (-1, 1):
        x = face["cx"] + right[0] * side * 0.5 * d + down[0] * 0.95 * d
        y = face["cy"] + right[1] * side * 0.5 * d + down[1] * 0.95 * d
        r = max(2, int(0.13 * d))
        x0, x1 = int(x) - r, int(x) + r
        y0, y1 = int(y) - r, int(y) + r
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            return None
        px = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        # Ignore the brightest pixels (shine) and darkest (stubble, shadow).
        lum = px.sum(1)
        lo, hi = np.percentile(lum, [20, 70])
        keep = px[(lum >= lo) & (lum <= hi)]
        cols.append(keep.mean(0) if len(keep) else px.mean(0))
    return np.array(cols, dtype=np.float32)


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


def _rot_fwd(x, y, px, py, angle_deg):
    """Where point (x, y) ends up after rotating by angle around (px, py)."""
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    rx, ry = x - px, y - py
    return c * rx + s * ry + px, -s * rx + c * ry + py


def chin_distance(face, chin_factor=1.0):
    """Eyes-to-chin distance along the face (from the mouth position)."""
    d = face["eye_dist"]
    mouth = face.get("mouth_dist", 1.05 * d)
    return max(1.67 * mouth * chin_factor, 1.2 * d)


def head_weight_and_pivot(w, h, face, region=1.0, neck=1.0, grid=8,
                          chin_factor=1.0):
    """
    Build a low-resolution map of how much each pixel should rotate
    (1 = fully, inside the head; 0 = not at all, shoulders/background),
    plus the pivot point at the base of the neck.
    """
    d = face["eye_dist"]
    cx, cy = face["cx"], face["cy"]
    _, (dx, dy) = _axes(face)
    # Pivot at the base of the neck, a bit below the chin. Everything from
    # the chin up turns fully, so the jaw is never left half-turned.
    chin = chin_distance(face, chin_factor)
    neck_len = chin + 0.9 * d * neck
    px, py = cx + dx * neck_len, cy + dy * neck_len
    # Middle of the head (a bit above the eyes, because of the forehead/hair).
    hx, hy = cx - dx * 0.3 * d, cy - dy * 0.3 * d

    gw, gh = w // grid + 2, h // grid + 2
    xs = (np.arange(gw, dtype=np.float32) * grid)[None, :]
    ys = (np.arange(gh, dtype=np.float32) * grid)[:, None]

    # Vertical: nothing below the base of the neck, full effect from the chin up.
    above = py - ys  # positive above the pivot
    w_v = _smoothstep(0.05 * d, (neck_len - chin) + 0.1 * d, above)
    # Around the head: full inside the head, fading out into the background.
    r = np.sqrt((xs - hx) ** 2 + (ys - hy) ** 2)
    r_in, r_out = 1.9 * d * region, 3.4 * d * region
    w_r = 1.0 - _smoothstep(r_in, r_out, r)
    # Keep the neck column rotating even below the head circle.
    col = np.abs(xs - (hx + px) / 2)
    w_col = 1.0 - _smoothstep(0.9 * d * region, 1.6 * d * region, col)
    w_low = 1.0 - _smoothstep(neck_len - chin + 0.2 * d,
                              neck_len - chin + 1.2 * d, above)  # neck only
    weight = w_v * (w_r + (1.0 - w_r) * w_col * w_low)
    # A final soft blur removes any remaining kinks in the blend.
    weight = cv2.GaussianBlur(weight.astype(np.float32), (0, 0),
                              max(1.0, d / grid * 0.5))
    return weight.astype(np.float32), (px, py), grid


def warp_head(img, angle_deg, face, opts, presence=1.0):
    """
    Rotate only the head by angle_deg around the base of the neck, and
    optionally lift it by opts.lift eye-distances. The amount of movement
    fades smoothly to zero towards the shoulders and the background.

    Returns (image, rotation_weight_map, grid, neck_geometry or None).
    """
    h, w = img.shape[:2]
    d = face["eye_dist"]
    cx, cy = face["cx"], face["cy"]
    _, down = _axes(face)
    weight, (px, py), grid = head_weight_and_pivot(w, h, face, opts.region,
                                                   opts.neck,
                                                   chin_factor=opts.chin)
    weight *= presence
    gh, gw = weight.shape
    xs = np.arange(gw, dtype=np.float32)[None, :] * grid
    ys = np.arange(gh, dtype=np.float32)[:, None] * grid

    # Where the eyes and chin end up after the rotation.
    chin_dist = chin_distance(face, opts.chin)
    chin_x, chin_y = cx + down[0] * chin_dist, cy + down[1] * chin_dist
    gi = int(np.clip(round(chin_y / grid), 0, gh - 1))
    gj = int(np.clip(round(chin_x / grid), 0, gw - 1))
    chin_rx, chin_ry = _rot_fwd(chin_x, chin_y, px, py,
                                angle_deg * float(weight[gi, gj]))
    eye_rx, eye_ry = _rot_fwd(cx, cy, px, py, angle_deg * presence)

    # ---- Lift: move the head up, stretch the band between chin and collar.
    L = opts.lift * d * presence
    sx = np.broadcast_to(xs, (gh, gw))
    sy = np.broadcast_to(ys, (gh, gw))
    neck_geom = None
    w_head = None
    if L > 0.5:
        dr = d * opts.region
        top = chin_ry - L                    # where the chin ends up
        base = chin_ry + opts.collar * d     # stretching stops here
        # 1) The head itself (an oval covering hair and jaw) moves up by L,
        #    with the background just around it following smoothly.
        hcx, hcy = eye_rx, eye_ry - L - 0.2 * d
        rn = np.sqrt(((xs - hcx) / (1.3 * dr)) ** 2
                     + ((ys - hcy) / (1.9 * dr)) ** 2)
        w_head = 1.0 - _smoothstep(1.0, 1.5, rn)
        # 2) A column under the chin stretches down into the shirt (the drawn
        #    neck goes on top). It widens towards the shoulders so the shirt
        #    rises in a gentle slope to the neck, like real shoulders.
        s = np.clip((ys - top) / (base - top), 0.0, 1.0)
        col_c = chin_rx + (0.5 * chin_rx + 0.5 * px - chin_rx) * s
        hw_n = 0.6 * dr
        w_col = (1.0 - s) * (1.0 - _smoothstep(hw_n, hw_n + dr * (0.4 + 1.6 * s),
                                               np.abs(xs - col_c)))
        wl = np.maximum(w_head, w_col)
        sy = ys + L * wl
        neck_geom = {
            "eye": (eye_rx, eye_ry - L), "chin": (chin_rx, top),
            "base": (0.5 * chin_rx + 0.5 * px, chin_ry + opts.neckline * d),
            "d": d, "amount": min(1.0, L / (0.4 * d)),
        }

    # ---- Rotation (weights looked up where each pixel came from).
    w2 = cv2.remap(weight, (sx / grid).astype(np.float32),
                   (sy / grid).astype(np.float32), cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE)
    th = np.radians(angle_deg) * w2
    c, s_ = np.cos(th), np.sin(th)
    rx, ry = sx - px, sy - py
    # Inverse of the rotation that cv2.getRotationMatrix2D(+angle) applies.
    map_x = (c * rx - s_ * ry + px).astype(np.float32)
    map_y = (s_ * rx + c * ry + py).astype(np.float32)
    # Never let the picture fold back on itself (would mirror content).
    map_y = np.maximum.accumulate(map_y, axis=0)

    if w_head is not None:
        # Beside the new neck, the old (un-lifted) jaw would still show. Where
        # a pixel would come from the old lower face but isn't part of the
        # moved head, take it from just outside the old face instead (wall or
        # shoulders), sliding sideways along the face. Done in camera
        # coordinates, where the old face's position and tilt are exact.
        right, _ = _axes(face)
        ux = (map_x - cx) * right[0] + (map_y - cy) * right[1]
        vy = (map_x - cx) * down[0] + (map_y - cy) * down[1]
        o_my = 0.1 * chin_dist
        o_av = max(chin_dist - o_my, 1.0)
        q = np.clip((vy - o_my) / o_av, 0.0, 1.0)
        R = (1.15 * d * np.sqrt(1.0 - q * q) * (1.0 - 0.35 * q)
             + opts.fill_margin * d)
        au = np.abs(ux)
        M, hw_in = 1.0 * d, 0.4 * d
        t = np.clip((au - hw_in) / (R + M - hw_in), 0.0, 1.0)
        new_au = R + t * M
        rows = (_smoothstep(o_my - 0.3 * d, o_my, vy)
                * (1.0 - _smoothstep(chin_dist, chin_dist + 0.25 * d, vy)))
        push = ((1.0 - w_head) * rows * (au < R + M)
                * _smoothstep(0.3 * d, 0.55 * d, au))
        du = (np.sign(ux) * (au + (new_au - au) * push) - ux).astype(np.float32)
        map_x = map_x + du * right[0]
        map_y = map_y + du * right[1]

    # Upsample the smooth low-res maps to full resolution (cheap and seamless).
    full = (gw * grid, gh * grid)
    map_x = cv2.resize(map_x, full, interpolation=cv2.INTER_LINEAR)[:h, :w]
    map_y = cv2.resize(map_y, full, interpolation=cv2.INTER_LINEAR)[:h, :w]
    out = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101)
    return out, weight, grid, neck_geom


def draw_neck(img, geom, skin, opts, rng):
    """
    Paint a neck between the (lifted) chin and the collar. Colour comes from
    your cheeks (left/right, so side lighting matches), with a cylinder-like
    shading and a soft shadow under the jaw. Returns the alpha mask used.
    """
    h, w = img.shape[:2]
    d = geom["d"]
    ex, ey = geom["eye"]
    tx, ty = geom["chin"]
    bx, by = geom["base"]
    # Lower outline of the face: an ellipse from eye level down to the chin.
    hc = max(ty - ey, 0.8 * d)
    mx, my = ex, ey + 0.1 * hc
    a_v, a_h = ty - my, 1.08 * d * opts.neck_width
    hw_top, hw_bot = 0.58 * d * opts.neck_width, 0.8 * d * opts.neck_width

    x0 = int(max(0, min(tx, bx) - hw_bot - 4))
    x1 = int(min(w, max(tx, bx) + hw_bot + 4))
    y0 = int(max(0, my))
    y1 = int(min(h, by + 0.3 * d))
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return None
    xs = np.arange(x0, x1, dtype=np.float32)[None, :]
    ys = np.arange(y0, y1, dtype=np.float32)[:, None]

    # Lower face outline: U-shaped (narrows towards the chin, like a jaw).
    qs = np.linspace(0.0, 1.0, 64, dtype=np.float32)
    ws = a_h * np.sqrt(1.0 - qs * qs) * (1.0 - 0.35 * qs)   # half-width at q
    dxj = np.abs(xs - mx)
    jaw_y = my + a_v * np.interp(dxj, ws[::-1], qs[::-1]).astype(np.float32)
    jaw_y = np.where(dxj >= a_h, my, jaw_y)
    below = ys - jaw_y                               # >0 under the jaw line

    t = np.clip((ys - ty) / max(by - ty, 1.0), 0.0, 1.0)
    centre = tx + (bx - tx) * t
    hw = hw_top + (hw_bot - hw_top) * t * t
    u = (xs - centre) / hw                          # -1..1 across the neck
    side = 1.0 - _smoothstep(0.86, 1.0, np.abs(u))
    jaw = _smoothstep(-0.01 * d, 0.05 * d, below)   # stay out of the face
    # The shirt collar overlaps the bottom of the neck in a soft U curve.
    neckline = by + 0.12 * d - 0.3 * d * np.clip(u * u, 0.0, 1.0)
    bottom = 1.0 - _smoothstep(neckline - 0.07 * d, neckline + 0.07 * d, ys)
    alpha = side * jaw * bottom * geom["amount"] * opts.neck_opacity

    # Colour: blend left/right cheek colours across the neck (keeps side light).
    k = np.clip((u + 1.0) / 2.0, 0.0, 1.0)[..., None]
    colour = skin[0] * (1.0 - k) + skin[1] * k
    below = np.maximum(below, 0.0)
    roundness = np.clip(1.0 - u * u, 0.0, 1.0) ** 0.35   # a neck is a cylinder
    shade = (opts.neck_shade
             * (0.55 + 0.45 * roundness)
             # The jaw casts a shadow: darkest right under it, fading down.
             * (1.0 - 0.5 * np.exp(-below / (0.3 * d)))
             # ...and the collar shades the bottom of the neck a little.
             * (1.0 - 0.25 * _smoothstep(by - 0.45 * d, by + 0.1 * d, ys)))
    # Gentle blotchy variation so it isn't a flat colour (fixed per session).
    hh, ww = shade.shape
    tex = getattr(draw_neck, "_tex", None)
    if tex is None or tex.shape[0] < hh or tex.shape[1] < ww:
        tex = cv2.GaussianBlur(rng.normal(0, 1, (max(hh, 400), max(ww, 400)))
                               .astype(np.float32), (0, 0), max(2.0, d * 0.12))
        tex /= max(1e-6, tex.std())
        draw_neck._tex = tex
    shade = shade * (1.0 + 0.025 * tex[:hh, :ww])
    # Skin gets warmer (redder) in shadow, not greyer: darken blue the most.
    sh = np.clip(shade, 0.05, 2.0)[..., None]
    neck = colour * np.power(sh, np.array([1.25, 1.05, 0.85], np.float32))
    neck += rng.normal(0.0, 1.8, neck.shape).astype(np.float32)  # camera grain

    roi = img[y0:y1, x0:x1].astype(np.float32)
    a = alpha[..., None]
    img[y0:y1, x0:x1] = np.clip(roi * (1.0 - a) + neck * a, 0, 255).astype(np.uint8)
    full = np.zeros((h, w), np.float32)
    full[y0:y1, x0:x1] = alpha
    return full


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


def tint(view, mask, bgr, strength=0.35):
    a = (mask * strength)[..., None]
    return (view * (1 - a) + np.array(bgr, np.float32) * a).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0,
                   help="camera index (0 = built-in FaceTime camera)")
    p.add_argument("--width", type=int, default=1280, help="output width")
    p.add_argument("--height", type=int, default=720, help="output height")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--style", choices=["head", "frame"], default="head",
                   help="head = move only the head (default); "
                        "frame = rotate the whole picture")
    p.add_argument("--angle", type=float, default=None,
                   help="fixed tilt correction in degrees (skips calibration)")
    p.add_argument("--lift", type=float, default=None,
                   help="lift the head by this many eye-distances to show a "
                        "neck (e.g. 0.6). Keys ] and [ adjust it live.")
    p.add_argument("--no-neck", action="store_true",
                   help="don't draw a neck, just stretch the area under the chin")
    p.add_argument("--auto", action="store_true",
                   help="start in AUTO mode (follows your head continuously)")
    p.add_argument("--strength", type=float, default=0.85,
                   help="AUTO mode: fraction of tilt to correct (0-1)")
    p.add_argument("--smooth", type=float, default=1.5,
                   help="AUTO mode: smoothing time in seconds (higher = calmer)")
    p.add_argument("--region", type=float, default=1.0,
                   help="size of the reshaped area around the head")
    p.add_argument("--neck", type=float, default=1.0,
                   help="how far down the rotation pivot sits")
    p.add_argument("--collar", type=float, default=0.8,
                   help="lift: how far below the chin the stretching reaches "
                        "into your shirt (higher = less stretched shirt "
                        "pattern, but the shoulders move a bit more)")
    p.add_argument("--neckline", type=float, default=0.15,
                   help="lift: where the drawn neck goes behind your collar, "
                        "in eye-distances below your real chin")
    p.add_argument("--chin", type=float, default=1.0,
                   help="lift: chin position estimate (raise if the drawn neck "
                        "covers your chin, lower if there's a gap under it)")
    p.add_argument("--fill-margin", type=float, default=0.3,
                   help="lift: raise if a sliver of your old jaw shows beside "
                        "the neck")
    p.add_argument("--neck-width", type=float, default=1.0,
                   help="drawn neck width")
    p.add_argument("--neck-shade", type=float, default=0.95,
                   help="drawn neck brightness compared with your cheeks")
    p.add_argument("--neck-opacity", type=float, default=1.0,
                   help="how strongly the drawn neck covers what's under it")
    p.add_argument("--zoom-fill", type=float, default=0.6,
                   help="FRAME style: 0 = no zoom, 1 = zoom to hide corners")
    p.add_argument("--no-preview", action="store_true",
                   help="don't show the preview window")
    p.add_argument("--no-virtual", action="store_true",
                   help="preview only, don't start the virtual camera")
    args = p.parse_args()

    settings = load_settings()
    locked_angle = args.angle if args.angle is not None else settings.get("angle")
    if args.lift is None:
        args.lift = float(settings.get("lift", 0.0))
    mode = "auto" if args.auto or locked_angle is None else "locked"
    if locked_angle is None:
        locked_angle = 0.0
        print("No saved calibration yet: starting in AUTO mode. "
              "Sit naturally and press 'c' to lock it in.")
    style = args.style
    draw_neck_on = not args.no_neck

    # Grab more pixels than we output so detail is kept.
    cap = open_camera(args.camera, 1920, 1080, args.fps)
    if not cap.isOpened():
        sys.exit("Could not open the camera. On macOS, allow camera access for "
                 "your terminal app in System Settings > Privacy & Security > "
                 "Camera, and close other apps using the camera.")

    detector = FaceDetector()
    rng = np.random.default_rng()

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
    skin = None          # smoothed cheek colours
    presence = 0.0       # fades the effect out if your face disappears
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
                    col = sample_skin(base, face)
                    if col is not None:
                        skin = col if skin is None else skin + (col - skin) * 0.1

            seen = face is not None and now - last_seen < 0.7
            presence += ((1.0 if seen else 0.0) - presence) * min(1.0, dt / 0.3)

            if mode == "auto" and seen:
                target = face["roll"] * args.strength
                k = 1.0 - math.exp(-dt / max(args.smooth, 1e-3))
                auto_angle += (target - auto_angle) * k

            angle = (auto_angle if mode == "auto" else locked_angle) if enabled else 0.0
            lift_on = enabled and args.lift > 0.01

            weight = neck_alpha = None
            if style == "head":
                if (face is not None and presence > 0.01
                        and (abs(angle) > 0.05 or lift_on)):
                    saved_lift = args.lift
                    args.lift = args.lift if lift_on else 0.0
                    out, weight, grid, geom = warp_head(base, angle, face, args,
                                                        presence)
                    args.lift = saved_lift
                    if geom is not None and draw_neck_on and skin is not None:
                        neck_alpha = draw_neck(out, geom, skin, args, rng)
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
                    view = tint(view, wmap[:view.shape[0], :view.shape[1]],
                                (0, 255, 0))
                    if neck_alpha is not None:
                        view = tint(view, neck_alpha, (255, 0, 255), 0.5)
                if mirror_preview:
                    view = cv2.flip(view, 1)
                if show_hud:
                    draw_hud(view, [
                        f"{style.upper()} | {mode.upper()} | tilt {angle:+.1f} deg"
                        f" | lift {args.lift:.1f}"
                        + (" | neck" if draw_neck_on else "")
                        + ("" if enabled else " | OFF"),
                        f"head tilt seen: {face['roll']:+.1f} deg" if seen
                        else "head tilt seen: no face",
                        "c=calibrate +/-=tilt ]/[=lift n=neck d=show 0=off q=quit",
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
                elif key in (ord("]"), ord("[")):
                    step = 0.1 if key == ord("]") else -0.1
                    args.lift = round(min(2.0, max(0.0, args.lift + step)), 2)
                    settings["lift"] = args.lift
                    save_settings(settings)
                elif key == ord("n"):
                    draw_neck_on = not draw_neck_on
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
        if show_preview:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
