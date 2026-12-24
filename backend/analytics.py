"""
Unified GAZE 3D Event Pipeline, Temporal Fixation Analytics, Heatmap & JSON/CSV Exporter.

Enforces one shared timestamped event stream so the live dashboard, heatmap,
fixation timeline, and exported JSON/CSV reports always agree.
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .gaze_engine import TrackedFaceGaze


@dataclass
class _ActiveFixation:
    subject_id: int
    zone: str
    start_sec: float
    last_sec: float
    frames: int = 1


class SessionAnalytics:
    """Shared per-session event collector, fixation detector, heatmap accumulator & exporter."""

    def __init__(self, width: int, height: int, min_fixation_ms: int = 250):
        self.width = max(1, width)
        self.height = max(1, height)
        self.min_fixation_sec = max(0.05, min_fixation_ms / 1000.0)

        self.events: List[Dict[str, Any]] = []
        self.fixations: List[Dict[str, Any]] = []
        self._active: Dict[int, _ActiveFixation] = {}
        self._zone_counts: Counter = Counter()
        self._people_seen = set()

        # Compact normalized heatmap grid (64x36)
        self.hm_w = 64
        self.hm_h = 36
        self.heatmap = np.zeros((self.hm_h, self.hm_w), dtype=np.float32)

    def _close_fixation(self, subject_id: int) -> None:
        fx = self._active.pop(subject_id, None)
        if not fx:
            return
        dur = fx.last_sec - fx.start_sec
        if dur >= self.min_fixation_sec:
            self.fixations.append(
                {
                    "subject_id": f"P{fx.subject_id}",
                    "target": fx.zone,
                    "start_sec": round(fx.start_sec, 2),
                    "end_sec": round(fx.last_sec, 2),
                    "duration_ms": int(round(dur * 1000.0)),
                    "frames": fx.frames,
                }
            )

    def record_frame(
        self,
        frame_idx: int,
        t_sec: float,
        faces: List[TrackedFaceGaze],
        record_event: bool = True,
    ) -> None:
        seen_subjects = set()

        for f in faces:
            seen_subjects.add(f.track_id)
            self._people_seen.add(f.track_id)
            zone = f.target.zone if f.target else "NONE"
            self._zone_counts[zone] += 1

            hit_x = f.target.hit_point[0] if f.target else None
            hit_y = f.target.hit_point[1] if f.target else None

            # Accumulate gaze hit point into heatmap
            if hit_x is not None and hit_y is not None:
                gx = int(round((hit_x / self.width) * (self.hm_w - 1)))
                gy = int(round((hit_y / self.height) * (self.hm_h - 1)))
                if 0 <= gx < self.hm_w and 0 <= gy < self.hm_h:
                    self.heatmap[gy, gx] += 1.0

            # Temporal fixation tracking (requires stability >= min_fixation_sec)
            cur = self._active.get(f.track_id)
            if cur and cur.zone == zone and (t_sec - cur.last_sec) <= 0.35:
                cur.last_sec = t_sec
                cur.frames += 1
            else:
                if cur:
                    self._close_fixation(f.track_id)
                self._active[f.track_id] = _ActiveFixation(
                    subject_id=f.track_id,
                    zone=zone,
                    start_sec=t_sec,
                    last_sec=t_sec,
                    frames=1,
                )

            if record_event:
                self.events.append(
                    {
                        "frame": frame_idx,
                        "t_sec": round(t_sec, 3),
                        "subject_id": f"P{f.track_id}",
                        "yaw_deg": f.yaw_deg,
                        "pitch_deg": f.pitch_deg,
                        "gaze_3d": [round(v, 4) for v in f.gaze_3d],
                        "target": zone,
                        "is_locked": bool(f.target and (f.target.is_person_hit or f.target.is_object_hit)),
                        "hit_x": round(hit_x, 1) if hit_x is not None else None,
                        "hit_y": round(hit_y, 1) if hit_y is not None else None,
                        "distance_cm": f.target.distance_to_face_cm if f.target else None,
                    }
                )

        # Close fixations for subjects who left the frame
        for sid in list(self._active.keys()):
            if sid not in seen_subjects and (t_sec - self._active[sid].last_sec) > 0.35:
                self._close_fixation(sid)

    def finalize(self) -> None:
        for sid in list(self._active.keys()):
            self._close_fixation(sid)

    def render_heatmap_overlay(self, frame_bgr: np.ndarray, alpha: float = 0.42) -> np.ndarray:
        """Overlay smooth thermal gaze heatmap onto frame_bgr."""
        max_v = float(self.heatmap.max())
        if max_v <= 0.0:
            return frame_bgr

        norm = np.clip((self.heatmap / max_v) * 255.0, 0, 255).astype(np.uint8)
        blurred = cv2.GaussianBlur(norm, (9, 9), 0)
        h, w = frame_bgr.shape[:2]
        up = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_CUBIC)
        colored = cv2.applyColorMap(up, cv2.COLORMAP_INFERNO)

        mask = up > 18
        if not np.any(mask):
            return frame_bgr

        out = frame_bgr.copy()
        w_alpha = (up[mask].astype(np.float32) / 255.0 * alpha)[:, None]
        out[mask] = np.clip(
            out[mask].astype(np.float32) * (1.0 - w_alpha) + colored[mask].astype(np.float32) * w_alpha,
            0,
            255,
        ).astype(np.uint8)
        return out

    def export_json(self, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.finalize()
        return {
            "schema": "gaze3d-session-v1",
            "metadata": meta or {},
            "summary": {
                "unique_people": len(self._people_seen),
                "total_events": len(self.events),
                "confirmed_fixations": len(self.fixations),
                "min_fixation_ms": int(round(self.min_fixation_sec * 1000)),
            },
            "fixations": self.fixations,
            "events": self.events,
        }

    def export_csv(self) -> str:
        self.finalize()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "frame",
                "t_sec",
                "subject_id",
                "yaw_deg",
                "pitch_deg",
                "gaze_x",
                "gaze_y",
                "gaze_z",
                "target",
                "is_locked",
                "hit_x",
                "hit_y",
                "distance_cm",
            ]
        )
        for ev in self.events:
            g = ev["gaze_3d"]
            writer.writerow(
                [
                    ev["frame"],
                    ev["t_sec"],
                    ev["subject_id"],
                    ev["yaw_deg"],
                    ev["pitch_deg"],
                    g[0],
                    g[1],
                    g[2],
                    ev["target"],
                    ev["is_locked"],
                    ev["hit_x"] if ev["hit_x"] is not None else "",
                    ev["hit_y"] if ev["hit_y"] is not None else "",
                    ev["distance_cm"] if ev["distance_cm"] is not None else "",
                ]
            )
        return buf.getvalue()
