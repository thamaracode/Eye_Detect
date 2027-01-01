# Open-Source Repository Evaluation, Gap Analysis & Commercial License Matrix (KLYVEN)

**Target Environment:** Windows 11, Python 3.12, Intel Core i5 (8 logical cores), 12 GB RAM (CPU-first, optional GPU).  
**Existing Foundation:** `GAZE 3D Studio` (`C:\Users\Work\Desktop\Eye_Detect`, `http://127.0.0.1:8085`).

---

## 1. Repository & Commercial License Evaluation (Task 1)

| Repository | Capabilities | License | Commercial (KLYVEN) Safe? | Hardware Fit (i5 / 12 GB) | Overlap with Existing GAZE 3D | Decision |
|---|---|---|---|---|---|---|
| **TadasBaltrusaitis/OpenFace** | Facial landmarks, head pose, eye gaze, **FACS Action Units (AU01–AU45)** | **Custom Non-Commercial Academic** | **NO** (requires paid commercial license from CMU/authors) | Moderate (C++ / dlib / OpenCV) | Landmarks, head pose & gaze already covered by MediaPipe `FaceLandmarker` | **Do not bundle.** Implemented commercial-safe Apache-2.0 **FACS AU extractor** (`backend/facial_action_units.py`) mapped from MediaPipe 52 ARKit blendshapes + temporal onset/peak tracking. |
| **emilianavt/OpenSeeFace** | Real-time CPU face & landmark tracking (ONNX) | **BSD-2-Clause** | **YES** | Good (CPU ONNX) | Redundant with MediaPipe `FaceLandmarker` (478 landmarks + iris + 52 blendshapes) | **Keep MediaPipe.** Do not stack duplicate face detectors. |
| **google-ai-edge/mediapipe** | `FaceLandmarker` (478 + iris + 52 blendshapes), `PoseLandmarker`, `ObjectDetector` | **Apache-2.0** | **YES** | Excellent (20–60 FPS on i5 CPU & WebGL GPU) | **Core existing engine** (`gaze_engine.py`, `body_language.py`, `object_detector.py`) | **Preserve & extend.** Zero-cost AU derivation from already-computed blendshapes. |
| **Tobias-Fischer/rt_gene** | Natural-environment gaze & blink estimation | **CC BY-NC-SA 4.0** | **NO** (Non-Commercial) | Heavy (PyTorch CNN) | Covered by calibrated iris + 3D head-pose fusion | **Do not integrate.** |
| **ultralytics/ultralytics** | YOLO person/object detection & ByteTrack | **AGPL-3.0** (Enterprise license required for closed-source) | **NO** (without commercial license) | Moderate (PyTorch) | Object detection already handled by Apache-2.0 MediaPipe `EfficientDet-Lite0` | **Keep Apache-2.0 EfficientDet-Lite0** by default; keep ByteTrack-style IoU/motion association in pure Python/Rust. |
| **open-mmlab/mmpose** | Research-grade whole-body pose estimation | **Apache-2.0** | **YES** | Heavy (PyTorch + MMCV; slow on i5 CPU without CUDA) | Upper-body & hand posture already covered by MediaPipe `PoseLandmarker` Lite (`pose_stride=3`, 480px downscale) | **Defer for GPU server tier.** Keep MediaPipe `PoseLandmarker` for real-time i5 CPU operation. |
| **m-bain/whisperX** (+ `faster-whisper`) | Speech-to-text, word-level timestamps, alignment | **BSD-4-Clause** (`faster-whisper`: **MIT**) | **YES** (with BSD attribution / MIT) | Good with `faster-whisper` (`tiny`/`base`, `compute_type="int8"` on CPU) | Currently uses browser Web Speech API; lacked server-side offline Whisper adapter | **Integrated as lazy on-demand adapter** (`backend/audio_engine.py`) with explicit availability reporting (never faked). |
| **pyannote/pyannote-audio** | Neural speaker diarization & overlapping speech | **MIT** (code) / Gated HF models | **YES** (verify per-checkpoint HF terms) | Heavy on CPU without CUDA | Multi-speaker turns supported in `conversation.py` | **Optional plugin hook** + built explicit **Visual-to-Audio `SpeakerPersonLinker`** (`backend/event_bus.py`) using `AU25`/`AU26` jaw/lip overlap + manual override. |
| **ifzhang/ByteTrack** & **roboflow/trackers** | Two-stage Kalman + Hungarian optimal multi-object tracking | **MIT** / **Apache-2.0** | **YES** | Ultra-light CPU (`scipy.optimize.linear_sum_assignment`) | Upgraded `PersistentPersonTracker` in `backend/temporal_perception.py` | **Adopted algorithmically** (Hungarian + IoU/Kalman two-stage association with 0-swap crossing-path verification). |
| **SYSTRAN/faster-whisper** & **snakers4/silero-vad** & **ufal/whisper_streaming** | 4× faster CTranslate2 CPU `int8` Whisper + native Silero VAD | **MIT** | **YES** | Excellent on i5 CPU (`tiny`/`base` `int8`) | Integrated in `backend/audio_engine.py` | **Adopted pattern** (`vad_filter=True`, `min_silence_duration_ms=450`, plus fast RMS energy pre-filter). |
| **yakhyo/gaze-estimation** & **hysts/pytorch_mpiigaze_demo (`ptgaze`)** | ONNX L2CS-Net / MobileOne / MPIIGaze real-time gaze pipelines | **MIT** (code; verify Gaze360 weights for commercial use) | **Code YES / Weights check** | Good via ONNX Runtime CPU | Reference for optional appearance-based gaze fusion alongside MediaPipe iris+pose | **Documented upgrade path** for future ONNX Runtime gaze refinement. |

---

## 2. Gap Analysis & Modules Added

1. **Facial Action Unit (FACS AU) Analysis (`backend/facial_action_units.py`)**:
   - Extracts **16 measurable FACS Action Units** (`AU01, AU02, AU04, AU05, AU06, AU07, AU09, AU10, AU12, AU14, AU15, AU17, AU20, AU23, AU25, AU26`) on the standard **0.0–5.0 FACS intensity scale**, plus left/right asymmetry and temporal activation events — zero extra ML inference cost.
2. **Unified Multimodal Event Bus & Speaker Linker (`backend/event_bus.py`)**:
   - Canonical event schema (`timestamp`, `person_id`, `module`, `event`, `measurements`, `confidence`).
   - Explicit `SpeakerPersonLinker` correlating audio `speaker_id` to visual `person_id` via `AU25`/`AU26` speech-mouth overlap with confidence scores and manual override (`POST /api/multimodal/speaker-override`).
3. **Lazy On-Demand Local Audio Transcription (`backend/audio_engine.py`)**:
   - `POST /api/audio/transcribe` lazily loads `faster-whisper` / `whisperx` (CPU `int8`) when installed, and returns an honest structured unavailable status with install command if not installed.
4. **System Resource & Performance Telemetry (`GET /api/system/metrics`)**:
   - Reports real process RSS memory (MB), CPU core count, loaded models, and event bus stats.
