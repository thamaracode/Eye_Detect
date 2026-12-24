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

### Tracking and export

The local studio uses the bundled browser vision runtime. For video exports, **Export Analysis Rate** controls landmark inference. Adaptive mode uses optical flow between inference frames and requests fresh landmarks when motion or eye appearance changes. Choose **Every frame** when inspecting very brief eye movements. The exported video retains its original frame rate.

The result inspector includes an eye crop, horizontal and vertical movement curves, and a subject selector. Curves use estimated gaze angles. Face visibility, resolution, camera perspective, and calibration affect accuracy. Sightlines and target locks are approximate, and a single video cannot establish a person's exact point of attention.

The export pipeline encodes rendered frames directly to H.264 and includes source audio when available. Run the local checks with

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Quick Start — Chrome Extension

1. Double-click `run_chrome_extension.bat`, **or** open `chrome://extensions` manually.
2. Enable **Developer mode** → click **Load unpacked** → select the `extension/` folder.
3. Play a video and click the **GAZE 3D** toolbar icon to toggle tracking or tune the overlay.
4. Enable **Zoomed Eye Inset** and **Live Gaze Angle Chart** for the compact inspector. The chart shows estimated horizontal and vertical gaze over the last eight seconds for the primary face.

For the full workspace, click the extension icon and select **Open GAZE 3D Studio**. The studio includes local video playback, webcam calibration, an eye-detail and subject chart, a filmstrip, gaze-lock timeline, heatmap, and session exports. Annotated WebM recording runs in real time and has no audio. YouTube opens in a separate tab for the page overlay.

The default **White sightline** style draws a thin white line, distance ticks, and eye and target markers. Select **3D colored beam** in the popup or studio settings for the colored cones and compact eye overlays.

### Full-body anatomy and X-ray view

Open the extension popup and choose **Open 3D anatomy viewer** to rotate and zoom a full-body reference model. Toggle the skeleton, organs, and deep or surface muscles. Use **Muscle volume reveal** to sweep from white bone to muscle, or enable **Blue X-ray**. Choose **Skull and brain** under Focus for a close view, or use the sagittal cutaway slider to reveal internal structures.

For a playing video, choose **Play white skull → muscles** in the popup or Studio. The overlay follows up to four detected people. Choose **Skull → muscles reveal** and adjust **Muscle reveal** for a manual sweep. **White bone and natural muscle** is the default appearance. Blue X-ray remains available. The tracker uses overlapping crops, pose depth and face landmarks where available, and can clip the overlay to detected person silhouettes. Occlusion, camera angle and framing can affect alignment. The model is illustrative and cannot reveal a person's actual internal anatomy.

The extension includes the reduced meshes and pose model for local use. Model credits and licenses are in [extension/anatomy/CREDITS.md](extension/anatomy/CREDITS.md). To rebuild the meshes from the credited sources, run

```powershell
.\.venv\Scripts\python.exe tools/fetch_anatomy.py
.\.venv\Scripts\python.exe tools/build_anatomy.py
node --test tests/anatomy.test.cjs
```

After updating the extension, click **Reload** on its card in `chrome://extensions` and refresh the video tab. Existing saved settings are preserved.

The extension can only analyze frames the browser makes available to the page. Some sites restrict frame access. The popup reports this when tracking is unavailable. Gaze angles and target hits are estimates and can be affected by face size, lighting, and head pose.
