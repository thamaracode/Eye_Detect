"""
High-Accuracy, Fast 3D Eye-Gaze Estimation, Multi-Person Tracking & Target Raycasting.

Key accuracy & speed improvements:
- One-Euro adaptive filter per person (zero-lag on fast saccades, rock-solid on fixations)
- Calibrated eyelid-baseline subtraction (prevents relaxed eyelids from biasing gaze downward)
- 3D head pose matrix composed with fused iris-landmark + blendshape eyeball rotation
- Fast downscaled detection input (<=640px) mapped back to full-resolution coordinates
- Per-frame IMAGE mode detection so rapid camera cuts & multi-person scenes never drop faces
"""

from __future__ import annotations

import math
import os
import urllib.request
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "face_landmarker.task",
)

# MediaPipe FaceLandmarker iris & eye corner landmark indices
LEFT_IRIS_CENTER = 468
RIGHT_IRIS_CENTER = 473
LEFT_EYE_OUTER = 263
LEFT_EYE_INNER = 362
RIGHT_EYE_OUTER = 33
RIGHT_EYE_INNER = 133
LEFT_EYE_TOP = 386
LEFT_EYE_BOTTOM = 374
RIGHT_EYE_TOP = 159
RIGHT_EYE_BOTTOM = 145

# Average human inter-ocular distance in cm
AVG_IOD_CM = 6.3


def project_gaze(gaze, origin, width, height):
    """Project a camera-space gaze direction through an approximate pinhole camera."""
    gx, gy, gz = gaze
    ox, oy = origin
    focal = 0.9 * max(width, height)
    dx = gx + (ox - width * 0.5) / focal * gz
    dy = -gy + (oy - height * 0.5) / focal * gz
    camera = np.array([-(ox - width * 0.5) / focal, (oy - height * 0.5) / focal, 1.0])
    camera /= np.linalg.norm(camera)
    camera_alignment = float(np.dot(camera, gaze))
    return dx, dy, camera_alignment


def ensure_model(model_path: str = DEFAULT_MODEL_PATH) -> str:
    """Download face_landmarker.task if not already present."""
    if os.path.isfile(model_path) and os.path.getsize(model_path) > 100_000:
        return model_path
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, model_path)
    return model_path


class _OneEuroVec:
    """Adaptive One-Euro filter for 2D/3D vectors: smooth when still, instant on fast movement."""

    def __init__(self, min_cutoff: float = 1.6, beta: float = 0.08, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[np.ndarray] = None
        self._dx_prev: Optional[np.ndarray] = None
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, x: np.ndarray, t_sec: float) -> np.ndarray:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = t_sec
            return x.copy()

        dt = max(1e-3, min(0.5, t_sec - self._t_prev))
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        speed = float(np.linalg.norm(dx_hat))
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t_sec
        return x_hat


@dataclass
class GazeConfig:
    max_faces: int = 10
    smoothing: float = 0.55  # 0.0 = raw, 0.88 = very smooth
    eye_sensitivity: float = 1.15
    ray_length_factor: float = 0.95
    beam_style: str = "astra"  # "astra" (minimalist white sightline), "straight", or "cone"
    show_all_faces: bool = True
    show_eye_inset: bool = True
    show_hud: bool = True
    show_depth_rings: bool = True
    show_reticle: bool = True
    enable_objects: bool = True  # Detect COCO objects (laptop, phone, cup, tv, etc.) & lock gaze onto them
    show_heatmap: bool = False   # Overlay live thermal gaze heatmap
    glow_intensity: float = 0.9
    min_detection_confidence: float = 0.28
    min_presence_confidence: float = 0.28
    min_tracking_confidence: float = 0.28
    detect_max_width: int = 640  # Resize detection input for 2.5-3x faster CPU inference
    inference_fps: float = 20.0  # Set to 0 to run the landmark model on every frame


@dataclass
class TargetHit:
    target_id: Optional[int]
    zone: str
    hit_point: Tuple[float, float]
    distance_to_face_cm: Optional[float] = None
    is_person_hit: bool = False
    is_camera_hit: bool = False
    is_object_hit: bool = False


@dataclass
class TrackedFaceGaze:
    track_id: int
    left_eye: Tuple[float, float]
    right_eye: Tuple[float, float]
    eye_mid: Tuple[float, float]
    face_center: Tuple[float, float]
    face_bbox: Tuple[float, float, float, float]
    iod_px: float
    cm_per_px: float
    gaze_3d: Tuple[float, float, float]
    yaw_deg: float
    pitch_deg: float
    blink_score: float
    eye_crop_box: Tuple[int, int, int, int]
    head_roll_deg: float = 0.0
    blendshapes: Dict[str, float] = field(default_factory=dict)
    target: Optional[TargetHit] = None


@dataclass
class _TrackState:
    track_id: int
    last_center: np.ndarray
    last_iod: float
    gaze_filter: _OneEuroVec
    left_eye_filter: _OneEuroVec
    right_eye_filter: _OneEuroVec
    crop_filter: _OneEuroVec
    frames_seen: int = 0
    frames_missed: int = 0


class GazeEngine:
    """Fast, high-accuracy frame-by-frame 3D gaze estimator with multi-face tracking."""

    def __init__(self, config: Optional[GazeConfig] = None, model_path: str = DEFAULT_MODEL_PATH):
        self.config = config or GazeConfig()
        resolved_model = ensure_model(model_path)

        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=resolved_model),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=max(1, min(12, self.config.max_faces)),
            min_face_detection_confidence=self.config.min_detection_confidence,
            min_face_presence_confidence=self.config.min_presence_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._detector = mp_vision.FaceLandmarker.create_from_options(options)
        self._tracks: Dict[int, _TrackState] = {}
        self._next_track_id = 1
        self._last_timestamp = -1
        self._frame_number = 0
        self._last_gray = None
        self._last_full_count = 0
        self._profile_boxes = []
        self._profile_detector = None
        self._cascades = None
        self._model_path = resolved_model
        self._flow_gray = None
        self._flow_faces = []
        self._next_inference_ms = None
        self._next_profile_search_ms = 0

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None
        if self._profile_detector is not None:
            self._profile_detector.close()
            self._profile_detector = None

    @staticmethod
    def _overlap(a, b) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
        area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        return intersection / max(1, area_a + area_b - intersection)

    def _find_profile_boxes(self, frame):
        """Find additional face regions when the full-frame landmark model misses profiles."""
        if self._cascades is None:
            root = cv2.data.haarcascades
            self._cascades = [
                cv2.CascadeClassifier(os.path.join(root, "haarcascade_frontalface_default.xml")),
                cv2.CascadeClassifier(os.path.join(root, "haarcascade_profileface.xml")),
            ]
        h, w = frame.shape[:2]
        scale = min(1.0, 800.0 / w, 1440.0 / h)
        small = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        boxes = []
        for cascade, flipped in ((self._cascades[0], False), (self._cascades[0], True), (self._cascades[1], False),
                                 (self._cascades[1], True)):
            if cascade is self._cascades[1] and boxes:
                break
            if cascade.empty():
                continue
            image = cv2.flip(gray, 1) if flipped else gray
            for x, y, bw, bh in cascade.detectMultiScale(image, 1.1, 4, minSize=(30, 30)):
                if flipped:
                    x = gray.shape[1] - x - bw
                box = (x / scale, y / scale, (x + bw) / scale, (y + bh) / scale)
                if not any(self._overlap(box, old) > 0.35 for old in boxes):
                    boxes.append(box)
        return boxes[:self.config.max_faces]

    def _profile_landmarks(self, frame, box):
        """Run the landmark model on a padded face crop and restore frame coordinates."""
        if self._profile_detector is None:
            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=self._model_path),
                running_mode=mp_vision.RunningMode.IMAGE, num_faces=1,
                min_face_detection_confidence=min(0.15, self.config.min_detection_confidence),
                min_face_presence_confidence=min(0.15, self.config.min_presence_confidence),
                output_face_blendshapes=True, output_facial_transformation_matrixes=True,
            )
            self._profile_detector = mp_vision.FaceLandmarker.create_from_options(options)
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        side = max(32, int(round(max(x2 - x1, y2 - y1) * 3.5)))
        x0 = int(round((x1 + x2 - side) / 2))
        y0 = int(round((y1 + y2 - side) / 2))
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + side), min(h, y0 + side)
        if xa >= xb or ya >= yb:
            return None
        crop = cv2.copyMakeBorder(frame[ya:yb, xa:xb], ya-y0, y0+side-yb,
                                  xa-x0, x0+side-xb, cv2.BORDER_CONSTANT, value=(90, 90, 90)).copy()
        # A neutral border keeps nearby faces, text and strong edges from
        # competing with the intended face in the crop detector.
        inner = max(16, int(side * 0.59))
        border = (side - inner) // 2
        crop[:border] = 90
        crop[side-border:] = 90
        crop[:, :border] = 90
        crop[:, side-border:] = 90
        crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LINEAR)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        result = self._profile_detector.detect(image)
        if not result.face_landmarks:
            return None
        landmarks = result.face_landmarks[0]
        for lm in landmarks:
            lm.x = (x0 + lm.x * side) / w
            lm.y = (y0 + lm.y * side) / h
            lm.z = lm.z * side / w
        mat = result.facial_transformation_matrixes[0] if result.facial_transformation_matrixes else np.eye(4)
        shapes = result.face_blendshapes[0] if result.face_blendshapes else []
        return landmarks, mat, shapes

    @staticmethod
    def _flow_image(frame):
        h, w = frame.shape[:2]
        scale = min(1.0, 640.0 / w, 960.0 / h)
        small = cv2.resize(frame, (max(2, round(w * scale)), max(2, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def _intermediate_faces(self, gray, width, height):
        """Move overlays between nearby inference frames using sparse optical flow.

        Return None when motion or eye appearance warrants fresh inference.
        """
        prev = self._flow_gray
        if prev is None or prev.shape != gray.shape:
            return None
        sh, sw = gray.shape
        sx, sy = sw / width, sh / height
        updated = []
        for face in self._flow_faces:
            x1, y1, x2, y2 = face.face_bbox
            xa, ya = max(0, int(x1 * sx)), max(0, int(y1 * sy))
            xb, yb = min(sw, int(x2 * sx)), min(sh, int(y2 * sy))
            if xb - xa < 12 or yb - ya < 12:
                return None
            pts = cv2.goodFeaturesToTrack(prev[ya:yb, xa:xb], 20, 0.02, 4)
            if pts is None or len(pts) < 5:
                return None
            pts = pts + np.array([[[xa, ya]]], dtype=np.float32)
            moved, status, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
            if moved is None or status is None:
                return None
            valid = status.ravel().astype(bool)
            if int(valid.sum()) < 5:
                return None
            affine, inliers = cv2.estimateAffinePartial2D(pts[valid], moved[valid], method=cv2.RANSAC,
                                                        ransacReprojThreshold=2.0)
            if affine is None or inliers is None or int(inliers.sum()) < 4:
                return None
            scale = math.hypot(affine[0, 0], affine[1, 0])
            if not 0.85 < scale < 1.18 or math.hypot(affine[0, 2], affine[1, 2]) > max(sw, sh) * 0.12:
                return None

            # Compare the aligned eye area to detect blinks and saccades.
            ex1, ey1, ex2, ey2 = face.eye_crop_box
            ex, ey = max(0, int(ex1 * sx)), max(0, int(ey1 * sy))
            ew, eh = min(sw, int(ex2 * sx)) - ex, min(sh, int(ey2 * sy)) - ey
            if ew < 4 or eh < 4:
                return None
            inv = cv2.invertAffineTransform(affine)
            inv[0, 2] -= ex
            inv[1, 2] -= ey
            aligned = cv2.warpAffine(gray, inv, (ew, eh))
            eye_diff = cv2.absdiff(prev[ey:ey+eh, ex:ex+ew], aligned)
            if float(eye_diff.mean()) > 10.0:
                return None

            def point(p):
                x, y = p[0] * sx, p[1] * sy
                return ((affine[0, 0]*x + affine[0, 1]*y + affine[0, 2]) / sx,
                        (affine[1, 0]*x + affine[1, 1]*y + affine[1, 2]) / sy)

            def box(b):
                corners = [point((x, y)) for x in (b[0], b[2]) for y in (b[1], b[3])]
                return (min(p[0] for p in corners), min(p[1] for p in corners),
                        max(p[0] for p in corners), max(p[1] for p in corners))

            gx, gy, gz = face.gaze_3d
            c, s = affine[0, 0] / scale, affine[1, 0] / scale
            gx, gy = c * gx + s * gy, -s * gx + c * gy
            gaze = (gx, gy, gz)
            left, right = point(face.left_eye), point(face.right_eye)
            center = point(face.face_center)
            crop = tuple(int(v) for v in box(face.eye_crop_box))
            updated.append(replace(face, left_eye=left, right_eye=right,
                eye_mid=point(face.eye_mid), face_center=center, face_bbox=box(face.face_bbox),
                iod_px=face.iod_px * scale, cm_per_px=face.cm_per_px / scale,
                gaze_3d=gaze, yaw_deg=math.degrees(math.atan2(gx, max(abs(gz), 1e-4))),
                pitch_deg=math.degrees(math.asin(float(np.clip(gy, -1, 1)))),
                eye_crop_box=crop, target=None))
        return updated

    def _compute_iris_offset(self, lms, w: int, h: int) -> Tuple[float, float]:
        """Compute normalized iris offset (dx_right, dy_up) from eye socket corners."""
        if len(lms) <= RIGHT_IRIS_CENTER:
            return 0.0, 0.0

        def pt(idx: int) -> np.ndarray:
            return np.array([lms[idx].x * w, lms[idx].y * h], dtype=np.float64)

        l_iris = pt(LEFT_IRIS_CENTER)
        l_in, l_out = pt(LEFT_EYE_INNER), pt(LEFT_EYE_OUTER)
        l_top, l_bot = pt(LEFT_EYE_TOP), pt(LEFT_EYE_BOTTOM)

        r_iris = pt(RIGHT_IRIS_CENTER)
        r_in, r_out = pt(RIGHT_EYE_INNER), pt(RIGHT_EYE_OUTER)
        r_top, r_bot = pt(RIGHT_EYE_TOP), pt(RIGHT_EYE_BOTTOM)

        def horiz_ratio(iris, c1, c2):
            left_c, right_c = (c1, c2) if c1[0] < c2[0] else (c2, c1)
            vec = right_c - left_c
            length = float(np.linalg.norm(vec))
            if length < 2.0:
                return 0.0
            proj = float(np.dot(iris - left_c, vec) / (length * length))
            return float(np.clip((proj - 0.5) * 2.0, -1.0, 1.0))

        def vert_ratio(iris, top_p, bot_p, inner, outer):
            mid = 0.5 * (top_p + bot_p)
            axis = outer - inner
            axis_len = float(np.linalg.norm(axis))
            if axis_len < 2.0:
                return 0.0
            axis = axis / axis_len
            up = np.array([axis[1], -axis[0]]) if axis[0] >= 0 else np.array([-axis[1], axis[0]])
            height = abs(float(np.dot(bot_p - top_p, up)))
            if height < 1.5:
                return 0.0
            dy_up = float(np.dot(iris - mid, up)) / max(height * 0.5, 1.0) - 0.05
            return float(np.clip(dy_up, -1.0, 1.0))

        # Weight each eye by its visible width (profile faces see one eye much better)
        lw = float(np.linalg.norm(l_out - l_in))
        rw = float(np.linalg.norm(r_out - r_in))
        widest = max(lw, rw, 1e-4)
        wl = (lw / widest) ** 2 if lw / widest >= 0.42 else 0.0
        wr = (rw / widest) ** 2 if rw / widest >= 0.42 else 0.0
        wsum = max(wl + wr, 1e-4)
        hx = (wl * horiz_ratio(l_iris, l_in, l_out) + wr * horiz_ratio(r_iris, r_in, r_out)) / wsum
        hy = (wl * vert_ratio(l_iris, l_top, l_bot, l_in, l_out) +
              wr * vert_ratio(r_iris, r_top, r_bot, r_in, r_out)) / wsum
        return hx, hy

    def _estimate_gaze_3d(
        self,
        lms,
        mat: np.ndarray,
        blendshapes,
        w: int,
        h: int,
    ) -> Tuple[np.ndarray, float]:
        """Fuse orthonormal 3D head pose with calibrated eyeball rotation."""
        R_head = np.array(mat, dtype=np.float64)[:3, :3]
        u, _, vt = np.linalg.svd(R_head)
        R_head = u @ vt
        if np.linalg.det(R_head) < 0:
            R_head[:, 2] *= -1.0

        bmap = {b.category_name: float(b.score) for b in blendshapes} if blendshapes else {}

        lw = math.hypot((lms[LEFT_EYE_OUTER].x - lms[LEFT_EYE_INNER].x) * w,
                        (lms[LEFT_EYE_OUTER].y - lms[LEFT_EYE_INNER].y) * h)
        rw = math.hypot((lms[RIGHT_EYE_OUTER].x - lms[RIGHT_EYE_INNER].x) * w,
                        (lms[RIGHT_EYE_OUTER].y - lms[RIGHT_EYE_INNER].y) * h)
        widest = max(lw, rw, 1e-4)
        wl = (lw / widest) ** 2 if lw / widest >= 0.42 else 0.0
        wr = (rw / widest) ** 2 if rw / widest >= 0.42 else 0.0
        total = max(wl + wr, 1e-4)
        def eye_score(left, right):
            return (wl * bmap.get(left, 0.0) + wr * bmap.get(right, 0.0)) / total
        look_right = eye_score("eyeLookOutLeft", "eyeLookInRight")
        look_left = eye_score("eyeLookInLeft", "eyeLookOutRight")
        look_up = eye_score("eyeLookUpLeft", "eyeLookUpRight")
        # Calibrate eyeLookDown baseline (MediaPipe reports ~0.18-0.25 even on relaxed neutral eyelids)
        raw_down = eye_score("eyeLookDownLeft", "eyeLookDownRight")
        look_down = max(0.0, (raw_down - 0.18) / 0.82)
        blink = eye_score("eyeBlinkLeft", "eyeBlinkRight")

        # Blendshape eye rotation angles
        bs_yaw = (look_right - look_left) * math.radians(30.0)
        bs_pitch = (look_up - look_down) * math.radians(22.0)

        # Direct iris-in-socket geometry
        iris_hx, iris_hy = self._compute_iris_offset(lms, w, h)
        iris_yaw = iris_hx * math.radians(26.0)
        iris_pitch = iris_hy * math.radians(18.0)

        sens = float(np.clip(self.config.eye_sensitivity, 0.3, 2.0))
        eye_yaw = (0.55 * bs_yaw + 0.45 * iris_yaw) * sens
        eye_pitch = (0.52 * bs_pitch + 0.48 * iris_pitch) * sens

        eye_yaw = float(np.clip(eye_yaw, -math.radians(38.0), math.radians(38.0)))
        eye_pitch = float(np.clip(eye_pitch, -math.radians(28.0), math.radians(28.0)))

        eye_local = np.array(
            [
                math.sin(eye_yaw) * math.cos(eye_pitch),
                math.sin(eye_pitch),
                math.cos(eye_yaw) * math.cos(eye_pitch),
            ],
            dtype=np.float64,
        )

        gaze_3d = R_head @ eye_local
        norm = float(np.linalg.norm(gaze_3d))
        if norm > 1e-6:
            gaze_3d = gaze_3d / norm
        else:
            gaze_3d = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        return gaze_3d, blink

    def _match_track(self, center: np.ndarray, iod: float, used_ids=None) -> _TrackState:
        best_id = None
        best_dist = float("inf")
        max_match_dist = max(iod * 2.8, 95.0)

        for tid, st in self._tracks.items():
            if used_ids and tid in used_ids:
                continue
            dist = float(np.linalg.norm(center - st.last_center))
            if dist < max_match_dist and dist < best_dist:
                best_dist = dist
                best_id = tid

        if best_id is not None:
            return self._tracks[best_id]

        # Map smoothing slider [0.0..0.88] -> One-Euro min_cutoff [8.0..0.7]
        s = float(np.clip(self.config.smoothing, 0.0, 0.88))
        min_cut = 8.0 * (1.0 - s) + 0.7 * s
        beta = 0.20 * (1.0 - s * 0.6)

        tid = self._next_track_id
        self._next_track_id += 1
        state = _TrackState(
            track_id=tid,
            last_center=center.copy(),
            last_iod=iod,
            gaze_filter=_OneEuroVec(min_cutoff=min_cut, beta=beta),
            left_eye_filter=_OneEuroVec(min_cutoff=min_cut * 1.6, beta=0.05),
            right_eye_filter=_OneEuroVec(min_cutoff=min_cut * 1.6, beta=0.05),
            crop_filter=_OneEuroVec(min_cutoff=max(0.6, min_cut * 0.5), beta=0.02),
        )
        self._tracks[tid] = state
        return state

    def _compute_eye_crop(
        self, left_eye: np.ndarray, right_eye: np.ndarray, iod: float, w: int, h: int
    ) -> np.ndarray:
        mid = 0.5 * (left_eye + right_eye)
        half_w = max(iod * 1.15, 42.0)
        half_h = half_w * 0.56
        x1 = float(np.clip(mid[0] - half_w, 0, max(0, w - 10)))
        y1 = float(np.clip(mid[1] - half_h, 0, max(0, h - 10)))
        x2 = float(np.clip(mid[0] + half_w, x1 + 10, w))
        y2 = float(np.clip(mid[1] + half_h, y1 + 10, h))
        return np.array([x1, y1, x2, y2], dtype=np.float64)

    def _raycast_targets(self, faces: List[TrackedFaceGaze], w: int, h: int) -> None:
        diag = math.hypot(w, h)

        for person in faces:
            ox, oy = person.eye_mid
            dx, dy, camera_alignment = project_gaze(person.gaze_3d, (ox, oy), w, h)
            d2d_norm = math.hypot(dx, dy)

            if camera_alignment > math.cos(math.radians(8)):
                dir_x = dx / max(d2d_norm, 1e-4) if d2d_norm > 1e-4 else 0.0
                dir_y = dy / max(d2d_norm, 1e-4) if d2d_norm > 1e-4 else 0.15
                cam_len = max(person.iod_px * 2.2, min(w, h) * 0.14)
                person.target = TargetHit(
                    target_id=None,
                    zone="CAMERA LOCK",
                    hit_point=(ox + dir_x * cam_len, oy + dir_y * cam_len),
                    distance_to_face_cm=None,
                    is_person_hit=False,
                    is_camera_hit=True,
                )
                continue

            ux, uy = (dx / d2d_norm, dy / d2d_norm) if d2d_norm >= 1e-5 else (0.0, 0.0)

            best_hit: Optional[TargetHit] = None
            best_t = float("inf")

            for other in faces:
                if other.track_id == person.track_id:
                    continue

                fx1, fy1, fx2, fy2 = other.face_bbox
                fcx, fcy = other.face_center
                fw = max(fx2 - fx1, 20.0)
                fh = max(fy2 - fy1, 24.0)

                vx = fcx - ox
                vy = fcy - oy
                t_face = vx * ux + vy * uy
                if t_face <= person.iod_px * 0.6:
                    continue

                px_face = ox + t_face * ux
                py_face = oy + t_face * uy
                perp_face = math.hypot(px_face - fcx, py_face - fcy)
                face_radius = max(fw, fh) * 0.68

                if perp_face <= face_radius and t_face < best_t:
                    dist_cm = perp_face * other.cm_per_px
                    best_t = t_face
                    best_hit = TargetHit(
                        target_id=other.track_id,
                        zone=f"P{other.track_id} FACE HIT",
                        hit_point=(px_face, py_face),
                        distance_to_face_cm=round(dist_cm, 1),
                        is_person_hit=True,
                    )
                    continue

                ub_cx = fcx
                ub_top = fy2 - fh * 0.05
                ub_bot = min(float(h), fy2 + fh * 2.5)
                ub_half_w = fw * 1.35
                ub_cy = 0.5 * (ub_top + ub_bot)

                t_ub = (ub_cx - ox) * ux + (ub_cy - oy) * uy
                if t_ub <= person.iod_px * 0.6:
                    continue

                hit_pt = None
                hit_t = None
                for frac in (0.85, 0.92, 1.0, 1.08, 1.15):
                    tc = t_ub * frac
                    if tc <= person.iod_px * 0.6:
                        continue
                    rx = ox + tc * ux
                    ry = oy + tc * uy
                    if (ub_cx - ub_half_w) <= rx <= (ub_cx + ub_half_w) and ub_top <= ry <= ub_bot:
                        hit_pt = (rx, ry)
                        hit_t = tc
                        break

                if hit_pt is not None and hit_t is not None and hit_t < best_t:
                    dist_to_face_cm = math.hypot(hit_pt[0] - fcx, hit_pt[1] - fcy) * other.cm_per_px
                    best_t = hit_t
                    best_hit = TargetHit(
                        target_id=other.track_id,
                        zone=f"P{other.track_id} UPPER BODY",
                        hit_point=hit_pt,
                        distance_to_face_cm=round(dist_to_face_cm, 1),
                        is_person_hit=True,
                    )

            if best_hit is not None:
                person.target = best_hit
            else:
                foreshorten = float(np.clip(d2d_norm * 1.35, 0.25, 1.0))
                max_len = diag * self.config.ray_length_factor * foreshorten
                end_x = ox + ux * max_len
                end_y = oy + uy * max_len

                if abs(person.yaw_deg) < 12 and abs(person.pitch_deg) < 10:
                    zone = "FORWARD"
                else:
                    h_dir = "RIGHT" if person.yaw_deg > 10 else ("LEFT" if person.yaw_deg < -10 else "")
                    v_dir = "UP" if person.pitch_deg > 10 else ("DOWN" if person.pitch_deg < -10 else "")
                    zone = " ".join(p for p in ("LOOKING", v_dir, h_dir) if p) or "SCANNING"

                nearest_cm = None
                for other in faces:
                    if other.track_id != person.track_id:
                        fcx, fcy = other.face_center
                        t_proj = max(0.0, (fcx - ox) * ux + (fcy - oy) * uy)
                        px = ox + t_proj * ux
                        py = oy + t_proj * uy
                        d_cm = math.hypot(px - fcx, py - fcy) * other.cm_per_px
                        if nearest_cm is None or d_cm < nearest_cm:
                            nearest_cm = round(d_cm, 1)

                person.target = TargetHit(
                    target_id=None,
                    zone=zone,
                    hit_point=(end_x, end_y),
                    distance_to_face_cm=nearest_cm,
                    is_person_hit=False,
                )

    def process_frame(self, frame_bgr: np.ndarray, timestamp_ms: int) -> List[TrackedFaceGaze]:
        """Detect all faces in frame_bgr and compute smoothed 3D gaze vectors & targets."""
        h, w = frame_bgr.shape[:2]
        t_sec = timestamp_ms / 1000.0

        # Drop stale identities and filters on a seek or a hard scene cut.
        gray = cv2.cvtColor(cv2.resize(frame_bgr, (32, 18)), cv2.COLOR_BGR2GRAY)
        cut = self._last_gray is not None and float(
            np.mean(cv2.absdiff(gray, self._last_gray))
        ) > 45.0
        if timestamp_ms <= self._last_timestamp or cut:
            self._tracks.clear()
            self._profile_boxes = []
            self._last_full_count = 0
            self._frame_number = 0
            self._flow_gray = None
            self._flow_faces = []
            self._next_inference_ms = None
            self._next_profile_search_ms = timestamp_ms
        self._last_gray = gray

        flow_gray = self._flow_image(frame_bgr) if self.config.inference_fps > 0 else None
        if (flow_gray is not None and self._next_inference_ms is not None
                and timestamp_ms < self._next_inference_ms):
            intermediate = self._intermediate_faces(flow_gray, w, h)
            if intermediate is not None:
                for face in intermediate:
                    if face.track_id in self._tracks:
                        self._tracks[face.track_id].last_center = np.array(face.face_center)
                self._raycast_targets(intermediate, w, h)
                self._flow_gray, self._flow_faces = flow_gray, intermediate
                self._last_timestamp = timestamp_ms
                self._frame_number += 1
                return intermediate

        # Landmarks are normalized, so a smaller inference image still maps to
        # the original frame. VIDEO mode can reuse MediaPipe's tracking state.
        det_w = self.config.detect_max_width
        if det_w > 0 and w > det_w:
            scale_d = det_w / float(w)
            small = cv2.resize(frame_bgr, (det_w, max(2, int(round(h * scale_d)))), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        detector_ts = max(int(timestamp_ms), getattr(self, "_detector_timestamp", -1) + 1)
        self._detector_timestamp = detector_ts
        # When full-frame detection misses a profile, use the last recovered
        # crops between periodic full-frame searches.
        run_full = self._last_full_count > 0 or not self._profile_boxes or self._frame_number % 12 == 0
        result = self._detector.detect_for_video(mp_image, detector_ts) if run_full else None
        samples = []
        if result is not None:
            for i, lms in enumerate(result.face_landmarks):
                mat = result.facial_transformation_matrixes[i] if i < len(result.facial_transformation_matrixes) else np.eye(4)
                bs = result.face_blendshapes[i] if i < len(result.face_blendshapes) else []
                samples.append((lms, mat, bs))
        self._last_full_count = len(samples)
        if samples and self._frame_number == 0:
            self._next_profile_search_ms = timestamp_ms + 4000
        if len(samples) < self.config.max_faces and timestamp_ms >= self._next_profile_search_ms:
            self._profile_boxes = [(box, None, 0) for box in self._find_profile_boxes(frame_bgr)]
            self._next_profile_search_ms = timestamp_ms + (2000 if not samples else 4000)
        recovered_boxes = []
        full_boxes = []
        for lms, _, _ in samples:
            full_boxes.append((min(p.x for p in lms[:468]) * w, min(p.y for p in lms[:468]) * h,
                               max(p.x for p in lms[:468]) * w, max(p.y for p in lms[:468]) * h))
        for box, previous_center, failures in self._profile_boxes:
            if len(samples) >= self.config.max_faces:
                break
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in full_boxes):
                continue
            recovered = self._profile_landmarks(frame_bgr, box)
            if recovered is None:
                if failures < 2:
                    recovered_boxes.append((box, previous_center, failures + 1))
                continue
            lms = recovered[0]
            center = np.array([0.5 * (min(p.x for p in lms[:468]) + max(p.x for p in lms[:468])) * w,
                               0.5 * (min(p.y for p in lms[:468]) + max(p.y for p in lms[:468])) * h])
            if previous_center is not None:
                dx, dy = center - previous_center
                box = (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)
            recovered_boxes.append((box, center, 0))
            samples.append(recovered)
        if samples:
            # Retry unconfirmed proposals only when no face was recovered.
            recovered_boxes = [entry for entry in recovered_boxes if entry[2] == 0]
        elif self._profile_boxes and not recovered_boxes:
            self._next_profile_search_ms = min(self._next_profile_search_ms, timestamp_ms + 250)
        self._profile_boxes = recovered_boxes
        self._frame_number += 1
        self._last_timestamp = timestamp_ms

        seen_ids = set()
        tracked_faces: List[TrackedFaceGaze] = []

        for lms, mat, bs in samples:

            if len(lms) > RIGHT_IRIS_CENTER:
                l_eye = np.array([lms[LEFT_IRIS_CENTER].x * w, lms[LEFT_IRIS_CENTER].y * h], dtype=np.float64)
                r_eye = np.array([lms[RIGHT_IRIS_CENTER].x * w, lms[RIGHT_IRIS_CENTER].y * h], dtype=np.float64)
            else:
                l_eye = np.array(
                    [0.5 * (lms[LEFT_EYE_INNER].x + lms[LEFT_EYE_OUTER].x) * w,
                     0.5 * (lms[LEFT_EYE_INNER].y + lms[LEFT_EYE_OUTER].y) * h],
                    dtype=np.float64,
                )
                r_eye = np.array(
                    [0.5 * (lms[RIGHT_EYE_INNER].x + lms[RIGHT_EYE_OUTER].x) * w,
                     0.5 * (lms[RIGHT_EYE_INNER].y + lms[RIGHT_EYE_OUTER].y) * h],
                    dtype=np.float64,
                )

            iod = max(float(np.linalg.norm(l_eye - r_eye)), 12.0)
            xs = [lm.x * w for lm in lms[:468]]
            ys = [lm.y * h for lm in lms[:468]]
            fx1, fx2 = float(min(xs)), float(max(xs))
            fy1, fy2 = float(min(ys)), float(max(ys))
            face_center = np.array([0.5 * (fx1 + fx2), 0.5 * (fy1 + fy2)], dtype=np.float64)

            gaze_3d, blink = self._estimate_gaze_3d(lms, mat, bs, w, h)
            raw_crop = self._compute_eye_crop(l_eye, r_eye, iod, w, h)

            track = self._match_track(face_center, iod, seen_ids)
            seen_ids.add(track.track_id)

            # Iris measurements are unreliable during blinks. Hold the last
            # filtered direction until the eyes reopen.
            if blink > 0.55 and track.gaze_filter._x_prev is not None:
                sg = track.gaze_filter._x_prev.copy()
            else:
                sg = track.gaze_filter.filter(gaze_3d, t_sec)
            snorm = float(np.linalg.norm(sg))
            if snorm > 1e-6:
                sg = sg / snorm
            s_left = track.left_eye_filter.filter(l_eye, t_sec)
            s_right = track.right_eye_filter.filter(r_eye, t_sec)
            s_crop = track.crop_filter.filter(raw_crop, t_sec)

            track.last_center = face_center.copy()
            track.last_iod = iod
            track.frames_seen += 1
            track.frames_missed = 0

            yaw_deg = math.degrees(math.atan2(sg[0], max(abs(sg[2]), 1e-4)))
            pitch_deg = math.degrees(math.asin(float(np.clip(sg[1], -1.0, 1.0))))
            # Compute head roll from left vs right eye vector (image-right minus image-left)
            if s_left[0] >= s_right[0]:
                roll_deg = math.degrees(math.atan2(s_left[1] - s_right[1], max(1.0, s_left[0] - s_right[0])))
            else:
                roll_deg = math.degrees(math.atan2(s_right[1] - s_left[1], max(1.0, s_right[0] - s_left[0])))
            bmap = {b.category_name: round(float(b.score), 3) for b in bs} if bs else {}
            eye_mid = 0.5 * (s_left + s_right)
            cm_per_px = AVG_IOD_CM / iod

            tracked_faces.append(
                TrackedFaceGaze(
                    track_id=track.track_id,
                    left_eye=(float(s_left[0]), float(s_left[1])),
                    right_eye=(float(s_right[0]), float(s_right[1])),
                    eye_mid=(float(eye_mid[0]), float(eye_mid[1])),
                    face_center=(float(face_center[0]), float(face_center[1])),
                    face_bbox=(fx1, fy1, fx2, fy2),
                    iod_px=iod,
                    cm_per_px=cm_per_px,
                    gaze_3d=(float(sg[0]), float(sg[1]), float(sg[2])),
                    yaw_deg=round(yaw_deg, 1),
                    pitch_deg=round(pitch_deg, 1),
                    blink_score=round(blink, 2),
                    eye_crop_box=(int(s_crop[0]), int(s_crop[1]), int(s_crop[2]), int(s_crop[3])),
                    head_roll_deg=round(roll_deg, 1),
                    blendshapes=bmap,
                )
            )

        to_delete = []
        for tid, st in self._tracks.items():
            if tid not in seen_ids:
                st.frames_missed += 1
                if st.frames_missed > 20:
                    to_delete.append(tid)
        for tid in to_delete:
            del self._tracks[tid]

        tracked_faces.sort(key=lambda f: f.track_id)

        if tracked_faces:
            self._raycast_targets(tracked_faces, w, h)

        if flow_gray is not None:
            period = 1000.0 / self.config.inference_fps
            if self._next_inference_ms is None:
                self._next_inference_ms = timestamp_ms + period
            else:
                while self._next_inference_ms <= timestamp_ms:
                    self._next_inference_ms += period
            self._flow_gray, self._flow_faces = flow_gray, tracked_faces
        return tracked_faces
