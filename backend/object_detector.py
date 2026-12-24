"""
COCO 80-Class Object Detection & Gaze-to-Object Association Engine.

Uses MediaPipe ObjectDetector (EfficientDet-Lite0, Apache 2.0, 80 COCO classes)
so gaze rays can lock onto physical objects (laptop, cell phone, tv, cup, bottle,
book, keyboard, mouse, chair, etc.) with confidence thresholds and ray-box intersection.
"""

from __future__ import annotations

import math
import os
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from .gaze_engine import TargetHit, TrackedFaceGaze, project_gaze

OBJ_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/object_detector/"
    "efficientdet_lite0/int8/1/efficientdet_lite0.tflite"
)
DEFAULT_OBJ_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "efficientdet_lite0.tflite",
)


def ensure_object_model(model_path: str = DEFAULT_OBJ_MODEL_PATH) -> str:
    if os.path.isfile(model_path) and os.path.getsize(model_path) > 100_000:
        return model_path
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    urllib.request.urlretrieve(OBJ_MODEL_URL, model_path)
    return model_path


@dataclass
class DetectedObject:
    obj_id: int
    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    is_locked: bool = False


class SceneObjectDetector:
    """Fast COCO object detector with stride caching and ray-to-box gaze association."""

    def __init__(
        self,
        score_threshold: float = 0.38,
        max_results: int = 12,
        detect_stride: int = 6,
        model_path: str = DEFAULT_OBJ_MODEL_PATH,
    ):
        resolved = ensure_object_model(model_path)
        options = mp_vision.ObjectDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=resolved),
            running_mode=mp_vision.RunningMode.IMAGE,
            max_results=max_results,
            score_threshold=score_threshold,
        )
        self._detector = mp_vision.ObjectDetector.create_from_options(options)
        self._stride = max(1, detect_stride)
        self._frame_count = 0
        self._last_objects: List[DetectedObject] = []

    def close(self) -> None:
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def detect(self, frame_bgr: np.ndarray) -> List[DetectedObject]:
        self._frame_count += 1
        if self._frame_count > 1 and (self._frame_count - 1) % self._stride != 0:
            # Reset lock flags for fresh association this frame
            for o in self._last_objects:
                o.is_locked = False
            return self._last_objects

        h, w = frame_bgr.shape[:2]
        # Downscale detection input to <=480px wide for fast CPU inference
        if w > 480:
            scale = 480.0 / float(w)
            small = cv2.resize(frame_bgr, (480, max(2, int(round(h * scale)))), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            sx = w / 480.0
            sy = h / float(small.shape[0])
        else:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            sx = sy = 1.0

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._detector.detect(mp_img)

        objects: List[DetectedObject] = []
        for idx, det in enumerate(res.detections, start=1):
            if not det.categories:
                continue
            cat = det.categories[0]
            label = (cat.category_name or "object").strip()
            score = float(cat.score or 0.0)
            # Skip generic "person" boxes since GazeEngine already tracks precise face & upper-body targets
            if label.lower() == "person":
                continue
            bb = det.bounding_box
            x1 = max(0.0, bb.origin_x * sx)
            y1 = max(0.0, bb.origin_y * sy)
            x2 = min(float(w), (bb.origin_x + bb.width) * sx)
            y2 = min(float(h), (bb.origin_y + bb.height) * sy)
            if (x2 - x1) < 16 or (y2 - y1) < 16:
                continue
            objects.append(
                DetectedObject(
                    obj_id=idx,
                    label=label,
                    confidence=round(score, 2),
                    bbox=(x1, y1, x2, y2),
                )
            )

        self._last_objects = objects
        return objects


def _ray_aabb_intersect(
    ox: float,
    oy: float,
    ux: float,
    uy: float,
    box: Tuple[float, float, float, float],
    min_t: float,
) -> Optional[Tuple[float, Tuple[float, float]]]:
    """2D ray vs axis-aligned bounding box intersection (slab method)."""
    x1, y1, x2, y2 = box
    tmin = min_t
    tmax = 1e9

    if abs(ux) < 1e-6:
        if ox < x1 or ox > x2:
            return None
    else:
        tx1 = (x1 - ox) / ux
        tx2 = (x2 - ox) / ux
        tmin = max(tmin, min(tx1, tx2))
        tmax = min(tmax, max(tx1, tx2))

    if abs(uy) < 1e-6:
        if oy < y1 or oy > y2:
            return None
    else:
        ty1 = (y1 - oy) / uy
        ty2 = (y2 - oy) / uy
        tmin = max(tmin, min(ty1, ty2))
        tmax = min(tmax, max(ty1, ty2))

    if tmax < tmin or tmin < min_t:
        return None

    # Use midpoint of ray segment inside the box as the hit point
    t_hit = 0.5 * (tmin + min(tmax, tmin + 120.0))
    return t_hit, (ox + ux * t_hit, oy + uy * t_hit)


def associate_gaze_with_objects(
    faces: List[TrackedFaceGaze],
    objects: List[DetectedObject],
    width: int,
    height: int,
) -> None:
    """
    Associate non-person-locked gaze rays with detected scene objects.
    Preserves person face/upper-body locks as highest priority.
    """
    if not faces or not objects:
        return

    for person in faces:
        # Keep person lock-on or camera lock as higher priority
        if person.target and (person.target.is_person_hit or person.target.is_camera_hit):
            continue

        ox, oy = person.eye_mid
        # Object association uses the same perspective projection as person targets.
        dx, dy, _ = project_gaze(person.gaze_3d, (ox, oy), width, height)
        d2d = math.hypot(dx, dy)
        if d2d < 1e-4:
            continue
        ux, uy = dx / d2d, dy / d2d

        best_obj: Optional[DetectedObject] = None
        best_t = float("inf")
        best_pt: Optional[Tuple[float, float]] = None

        for obj in objects:
            hit = _ray_aabb_intersect(ox, oy, ux, uy, obj.bbox, min_t=person.iod_px * 0.7)
            if hit is not None:
                t_hit, pt = hit
                if t_hit < best_t:
                    best_t = t_hit
                    best_obj = obj
                    best_pt = pt

        if best_obj is not None and best_pt is not None:
            best_obj.is_locked = True
            person.target = TargetHit(
                target_id=best_obj.obj_id,
                zone=f"OBJ: {best_obj.label.upper()} ({int(best_obj.confidence * 100)}%)",
                hit_point=best_pt,
                distance_to_face_cm=None,
                is_person_hit=False,
                is_camera_hit=False,
                is_object_hit=True,
            )
