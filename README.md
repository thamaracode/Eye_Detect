# GAZE 3D — Real-Time 3D Eye-Gaze Studio & Chrome Extension

Real-time 3D eye-movement and line-of-sight projection for **any local video, YouTube video, live webcam, or playing browser video**.

## Features

- **3D Eye-Gaze Projection** — MediaPipe `FaceLandmarker` (478 landmarks + iris + 3D transformation matrix + calibrated blendshapes) with binocular-convergence 3D rays, expanding translucent cone, 1px perspective depth ring, target lock-on reticles, side-profile / single-eye tracking, and zoomed eye-crop inset.
- **GAZE 3D Studio Web App** (`http://127.0.0.1:8085`):
  - **Live Webcam + 5-Point Planar Calibration + Live Thermal Heatmap** (WebGL GPU).
  - **Local Video (Instant GPU + Audio)** or **HQ MP4 Render & Export**.
  - **Watch Any YouTube Video** (Instant Live Stream or HQ Render with Audio via `yt-dlp` + bundled FFmpeg).
  - **80-Class COCO Object Detection** (`EfficientDet-Lite0`) with gaze-to-object lock-on (`laptop`, `cell phone`, `tv`, `cup`, etc.).
  - **Unified Event Pipeline & Export** — Temporal fixation detection (`>= 250ms`) with one-click **JSON** and **CSV** session export.
- **Standalone Chrome / Edge / Brave Extension** (`extension/`):
  - Manifest V3 extension with bundled MediaPipe WASM + GPU offscreen detector.
  - Automatically scans any playing `<video>` on YouTube, Shorts, X, Instagram, Twitch, Vimeo, or local tabs (including Fullscreen).

## Quick Start — Web Studio

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

Open **http://127.0.0.1:8085** in your browser. Models (`face_landmarker.task` and `efficientdet_lite0.tflite`) download automatically on first run.

## Quick Start — Chrome Extension

1. Double-click `run_chrome_extension.bat`, **or** open `chrome://extensions` manually.
2. Enable **Developer mode** → click **Load unpacked** → select the `extension/` folder.
3. Play any video on YouTube or any other site; click the **GAZE 3D** toolbar icon to toggle or tune settings live.
