# posture-cam

A webcam filter for macOS that straightens a tilted head in video calls.

It reads your MacBook camera, works out how tilted the line between your eyes
is, and rotates **only your head** (around the base of your neck) so it looks
upright. Your shoulders and most of the background stay exactly where they
are. The result goes to a virtual camera.

![before and after](docs/before-after.png) Zoom, Google Meet, Teams, Slack and FaceTime can all pick that
camera like any other.

Everything runs on your Mac. No video leaves your computer except through your
meeting app, as usual.

## One-time setup (about 10 minutes)

1. **Install OBS Studio** (free). It provides the virtual camera driver:
   download it from https://obsproject.com and drag it into Applications.
2. **Turn on the OBS virtual camera once.** Open OBS, click **Start Virtual
   Camera** (bottom right), and allow the system extension if macOS asks
   (System Settings > General > Login Items & Extensions > Camera Extensions).
   Click **Stop Virtual Camera** and quit OBS. You won't need to open OBS again.
3. **Install Python and the filter.** In Terminal:

   ```bash
   # Install Homebrew first if you don't have it: https://brew.sh
   brew install python
   # Unzip posture-cam.zip (e.g. into your home folder), then:
   cd ~/posture-cam
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

4. **First run and camera permission:**

   ```bash
   python posture_cam.py
   ```

   macOS will ask whether Terminal can use the camera. Click Allow. If you
   don't get the prompt, turn Terminal on in System Settings > Privacy &
   Security > Camera, then run the command again.

## Calibrate once

1. Sit the way you normally sit in meetings and look at the camera.
2. Click the preview window and press **c**.

The filter now locks that correction and saves it to `~/.posture-cam.json`, so
it's used again next time. Press **0** to switch it off and on to compare. If it
looks slightly over- or under-corrected, use **+** and **-** to nudge it in
0.5° steps (that's saved too).

## Before each meeting

```bash
cd ~/posture-cam && source .venv/bin/activate && python posture_cam.py
```

Then in your meeting app, choose **OBS Virtual Camera** as the camera:

- **Zoom:** Settings > Video > Camera
- **Google Meet:** Settings (gear) > Video > Camera
- **Teams:** Settings > Devices > Camera

Leave the filter running during the call and press **q** in its window when
you're done. Restart the meeting app if the camera doesn't appear in the list.

## Keys (click the preview window first)

| Key | What it does |
| --- | --- |
| `c` | Calibrate: lock the correction to your current tilt and save it |
| `a` | Switch between LOCKED (fixed angle) and AUTO (follows your head) |
| `+` / `-` | Adjust the correction by 0.5° |
| `s` | Switch style: HEAD only (default) or whole FRAME |
| `d` | Tint the area being reshaped green, to help with tuning |
| `0` | Turn correction off and on |
| `m` | Mirror the preview. The meeting feed is never mirrored. |
| `h` | Hide or show the on-screen info |
| `q` | Quit |

## LOCKED or AUTO?

- **LOCKED (default after calibrating):** a fixed rotation. It looks the most
  natural because nods and small head movements still come through, and only
  your resting tilt is removed. Use this one.
- **AUTO:** continuously keeps your eyes level, with heavy smoothing. Try it if
  your tilt changes a lot through the day. `--strength 0.85` (default) corrects
  85% of the tilt so you don't look unnaturally rigid. `--smooth 1.5` sets how
  calmly it follows you, in seconds.

## Tips for the most natural look

- **Turn on background blur in Zoom/Meet/Teams.** To straighten your head
  without moving your shoulders, the filter gently bends the patch of
  background right around your head. On a plain wall you won't notice it. With
  lines behind you (shelves, door frames) blur hides it completely, and blur
  works on top of the virtual camera.
- Press **d** to see the reshaped area. If your shoulders or collar still move,
  run with `--neck 1.2` (moves the pivot lower). If too much background bends,
  try `--region 0.8`. If you see a wobble at the edge of your hair, try
  `--region 1.2`.
- Press **s** for the whole-frame style: everything rotates, including your
  shoulders. It's included for comparison.

## Options

```text
python posture_cam.py --help
  --camera N        camera index (0 = built-in; try 1 for an external webcam)
  --angle DEG       use a fixed correction and skip calibration
  --auto            start in AUTO mode
  --strength 0-1    AUTO: how much of the tilt to correct
  --smooth SEC      AUTO: smoothing time
  --style head|frame  rotate only the head (default) or the whole picture
  --region N        head style: size of the blended area (default 1.0)
  --neck N          head style: how low the pivot sits (default 1.0)
  --zoom-fill 0-1   frame style: how much to zoom to hide rotated corners
  --width/--height  output size (default 1280x720)
  --no-preview      run without the preview window
```

## Troubleshooting

- **"Virtual camera unavailable":** repeat setup step 2 (start the OBS virtual
  camera once and approve the extension). Restarting the Mac sometimes helps.
- **"Could not open the camera":** another app may be using it. Quit the
  meeting app, start the filter first, then open the meeting app.
- **The picture rotates the wrong way:** press `-` until it looks right, or run
  with `--angle` and a negative number. Please also report it.
- **Center Stage** (the auto-framing in Control Center) affects the real camera,
  not this filter. Turn it off if the framing keeps shifting.

## How it works

- Face and eye detection uses OpenCV's YuNet model (`models/`, MIT licence,
  from [opencv_zoo](https://github.com/opencv/opencv_zoo)). It's small and fast,
  and runs on every other frame to save battery.
- The tilt is the angle of the line between your eyes.
- A smooth warp map rotates everything above your neck by that angle around
  the base of the neck. The amount fades to zero towards the shoulders and into
  the background, so there's no visible seam. It takes about 3 ms per frame.
- The result goes to the virtual camera through
  [pyvirtualcam](https://github.com/letmaik/pyvirtualcam).
