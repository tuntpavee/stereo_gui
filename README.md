# Stereo Camera GUI & Depth Estimation

[![CI](https://github.com/tuntpavee/stereo_gui/actions/workflows/ci.yml/badge.svg)](https://github.com/tuntpavee/stereo_gui/actions/workflows/ci.yml)

A small Tkinter app that shows two webcams side by side and records matching **left/right image pairs**, which are used to calibrate a stereo camera. With that calibration, stereo matching turns the disparity between the two views into depth, so the system can measure how far an object is from the camera.

## Testing result

Measured depth was compared against a **tape measure** at several distances.

| Metric | Result |
|---|---|
| Depth error vs. tape measure | **about 3 cm** |
| Example reading (second demo) | object at about 0.29–0.31 m, disparity 227–240 px |

Depth follows the standard stereo relation `Z = f · B / d` (focal length × baseline ÷ disparity), so a larger disparity means the object is closer.

## Demo

**Test 1: measuring a target against a tape measure**

[▶ depth_demo_1.mp4](assets/depth_demo_1.mp4)

**Test 2: live disparity and depth readout on a handheld object**

[▶ depth_demo_2.mp4](assets/depth_demo_2.mp4)

## Capture app

```bash
pip install -r requirements.txt
python app.py                    # left camera 0, right camera 1
python app.py --left 1 --right 0 # swap the cameras
```

1. Enter the number of stereo pairs, a folder name and a base path (or click **Browse...**).
2. Click **Start Recording**. Move the calibration board around while the app saves pairs, and click again to stop early.
3. The pairs are saved as:

```
<base path>/<folder name>/
  left/frame_0000.jpg ...
  right/frame_0000.jpg ...
```

Frames are saved at 1280×720. A pair is only saved when **both** cameras return a frame, so left and right files with the same number always belong together.
