# posture-cam

A webcam filter for macOS that straightens a tilted head in video calls and
can lift a dropped head to show a neck.

It reads your MacBook camera and finds your face, then:

- **Straightens your head.** It rotates **only your head** (around the base of
  your neck) so your eyes are level. Your shoulders stay where they are.
- **Lifts your head and draws a neck (optional).** If your chin rests low or on
  your chest, it can raise your head and fill the space under your chin with a
  neck. The neck's colour and lighting come from your own cheeks, and it gets a
  shadow under the jaw and goes behind your collar.

The result goes to a virtual camera, which Zoom, Google Meet, Teams, Slack and
FaceTime can pick like any other camera.

![before and after](docs/before-after.png)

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
   # Download the code:
   git clone -b claude/webcam-posture-filter-70bw13 \
       https://github.com/mohitsinghmahi/mohitsinghmahi.git ~/posture-cam-repo
   ln -s ~/posture-cam-repo/posture-cam ~/posture-cam
   # (or unzip posture-cam.zip into your home folder instead)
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

## Set it up once

Click the preview window first, then:

1. **Tilt:** sit the way you normally sit in meetings, look at the camera and
   press **c**. If it's slightly off, nudge it with **+** and **-** (0.5° steps).
2. **Neck:** press **]** a few times to lift your head (each press is a small
   step) until there's a natural-looking neck. Press **[** to go back down.
   About 0.5 to 1.0 usually looks right. Lifting a lot looks unnatural.
3. Press **0** to compare with everything off.

All of this is saved to `~/.posture-cam.json` and used again next time.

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
| `c` | Calibrate: lock the tilt correction to your current tilt and save it |
| `+` / `-` | Adjust the tilt correction by 0.5° |
| `]` / `[` | Lift your head up or down, which creates the neck |
| `n` | Drawn neck on/off. Off just stretches what's under your chin, see below. |
| `a` | Switch between LOCKED (fixed angle) and AUTO (follows your head) |
| `s` | Switch style: HEAD only (default) or whole FRAME |
| `d` | Show what's changing: green = moved, pink = drawn neck |
| `0` | Turn everything off and on |
| `m` | Mirror the preview. The meeting feed is never mirrored. |
| `h` | Hide or show the on-screen info |
| `q` | Quit |

## Tips for the most natural look

- **Turn on background blur in Zoom/Meet/Teams.** To move your head without
  moving your shoulders, the filter bends the background right around your head
  and fills in where your head used to be. On a plain wall you'll barely notice
  it. With lines behind you (shelves, door frames), blur hides it completely,
  and blur works on top of the virtual camera.
- **A high collar or turtleneck can look the most natural.** Press **n** to turn
  off the drawn neck. The filter then stretches your collar up to your chin, so
  it looks like a high neckline, using only real pixels.
- **Plain, solid-colour tops work best with lift.** The shirt just under your
  chin gets stretched upwards, and stripes or prints would show the stretch.
- **Good, even light on your face** makes the drawn neck match better, because
  its colour and lighting are taken from your cheeks.
- Press **d** to see exactly what's being changed while you tune it.

### Fine-tuning the neck

Each of these is a command-line option:

| If you see... | Try |
| --- | --- |
| The drawn neck covers part of your chin | `--chin 1.1` (chin is lower than estimated) |
| A gap or smear between your chin and the neck | `--chin 0.9` |
| The neck is too wide or too narrow | `--neck-width 0.9` or `--neck-width 1.1` |
| The neck is too light or too dark | `--neck-shade 0.85` (darker) or `--neck-shade 1.05` (lighter) |
| The neck goes too far into or not far enough behind your collar | `--neckline 0.3` or `--neckline 0.05` |
| A sliver of your old jaw shows beside the neck | `--fill-margin 0.45` |
| Your shirt pattern looks stretched | `--collar 1.2`, which spreads the stretch over more of the shirt |
| Your shoulders or collar move during tilt correction | `--neck 1.3` (moves the pivot lower) |
| Too much background bends | `--region 0.8` |

## LOCKED or AUTO?

- **LOCKED (default after calibrating):** a fixed rotation. It looks the most
  natural because nods and small head movements still come through, and only
  your resting tilt is removed. Use this one.
- **AUTO:** continuously keeps your eyes level, with heavy smoothing. Try it if
  your tilt changes a lot through the day. `--strength 0.85` (default) corrects
  85% of the tilt so you don't look unnaturally rigid. `--smooth 1.5` sets how
  calmly it follows you, in seconds.

## All options

```text
python posture_cam.py --help
  --camera N          camera index (0 = built-in; try 1 for an external webcam)
  --angle DEG         fixed tilt correction (skips calibration)
  --lift N            lift in eye-distances, e.g. 0.7 (keys ] and [ adjust it)
  --no-neck           don't draw a neck, only stretch under the chin
  --auto              start in AUTO tilt mode
  --strength 0-1      AUTO: how much of the tilt to correct
  --smooth SEC        AUTO: smoothing time
  --style head|frame  move only the head (default) or rotate the whole picture
  --region N          size of the blended area around the head (default 1.0)
  --neck N            how low the rotation pivot sits (default 1.0)
  --collar N          lift: how far into the shirt the stretch reaches (0.8)
  --neckline N        lift: where the neck goes behind the collar (0.15)
  --chin N            lift: chin position estimate (1.0)
  --neck-width N      drawn neck width (1.0)
  --neck-shade N      drawn neck brightness compared with your cheeks (0.95)
  --neck-opacity 0-1  how solidly the neck is drawn (1.0)
  --fill-margin N     lift: widen the fill beside the neck (0.3)
  --zoom-fill 0-1     frame style: how much to zoom to hide rotated corners
  --width/--height    output size (default 1280x720)
  --no-preview        run without the preview window
```

## Limits

- The drawn neck is painted from your skin colour with shading and a little
  texture. It is not generated by AI. Over a compressed video call, with blur
  on, it usually passes at a glance, but up close it's smoother than real skin.
  If it doesn't look right for you, use a high collar with **n** (neck off).
- It works in 2D. It can turn your head in the picture and move it up, but it
  can't change which way your face points. If your face points downwards, a
  camera slightly below eye level shows more of it.
- With the head lifted, the top of your head moves up, so leave a little space
  above your head in the frame.

## Troubleshooting

- **"Virtual camera unavailable":** repeat setup step 2 (start the OBS virtual
  camera once and approve the extension). Restarting the Mac sometimes helps.
- **"Could not open the camera":** another app may be using it. Quit the
  meeting app, start the filter first, then open the meeting app.
- **The picture rotates the wrong way:** press `-` until it looks right, or run
  with `--angle` and a negative number. Please also report it.
- **The effect flickers or jumps:** make sure your face is well lit and fully
  in frame. If your face can't be found for a moment, the effect fades out
  smoothly instead of glitching.
- **Center Stage** (the auto-framing in Control Center) affects the real camera,
  not this filter. Turn it off if the framing keeps shifting.

## How it works

- Face, eye and mouth detection uses OpenCV's YuNet model (`models/`, MIT
  licence, from [opencv_zoo](https://github.com/opencv/opencv_zoo)). It's small
  and fast, and runs on every other frame to save battery.
- The tilt is the angle of the line between your eyes. The chin position is
  estimated from the eye-to-mouth distance.
- A single smooth warp map rotates everything from the chin up around the base
  of the neck, lifts the head, stretches a column under the chin into the shirt
  (widening into a shoulder slope), and fills the gap left beside the neck from
  what's next to it.
- The neck is drawn over that column, with its colour taken from your left and
  right lower cheeks.
- The whole thing takes about 7 ms per frame. The result goes to the virtual
  camera through [pyvirtualcam](https://github.com/letmaik/pyvirtualcam).
