"""
Multi-Modal Body Language, Facial Micro-Expression & Behavioral State Analyzer.

Combines:
  1. 52 Facial Expression Blendshapes (smile/Duchenne, brow furrow, eye widen,
     lip press, jaw speech activity, facial asymmetry)
  2. Eye & Gaze Dynamics (social lock-on, cognitive gaze shift, stability, blink rate)
  3. Head Kinematics (tilt, nodding, shaking)
  4. Upper-Body Posture & Hand Gestures via MediaPipe PoseLandmarker (open vs.
     crossed/guarded arms, hand-to-face/chin touch, expressive hand motion)

Produces transparent, evidence-backed probabilistic behavioral state estimates
(never claiming mind-reading — always listing the exact visible cues observed).
"""

from __future__ import annotations

import math
import os
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from .gaze_engine import TrackedFaceGaze

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_POSE_MODEL = os.path.join(BASE_DIR, "extension", "vendor", "pose_landmarker_lite.task")


@dataclass
class _PersonHistory:
    yaw_hist: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=30))
    pitch_hist: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=30))
    wrist_hist: Deque[Tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=20))
    blink_times: Deque[float] = field(default_factory=lambda: deque(maxlen=40))
    in_blink: bool = False
    state_counts: Counter = field(default_factory=Counter)
    cue_counts: Counter = field(default_factory=Counter)
    channel_sums: Dict[str, float] = field(
        default_factory=lambda: {"eyes": 0.0, "face": 0.0, "head": 0.0, "posture": 0.0}
    )
    frames: int = 0
    last_state: str = ""
    key_moments: List[Dict[str, Any]] = field(default_factory=list)


STATE_DESCRIPTIONS: Dict[str, str] = {
    "Engaged & Receptive": "Steady visual attention and open posture suggest active listening and receptiveness.",
    "Warm / Genuine Positive": "Eye-crinkle (Duchenne) smile cues and relaxed facial muscles suggest genuine warmth or amusement.",
    "Deep Thinking / Recall": "Gaze aversion with brow concentration or hand-to-face touch suggests internal recall or careful thinking.",
    "Evaluating / Skeptical": "Asymmetric facial tension, brow furrow, or compressed lips suggest critical evaluation or hesitation.",
    "Guarded / Tense": "Closed/crossed posture, lip tension, or elevated blink/gaze shifts suggest guardedness or stress.",
    "Expressive / Explaining": "Active hand gestures paired with speech motion suggest high expressive energy while communicating.",
    "Surprised / Alert": "Widened eyes and raised brows suggest heightened alertness or sudden reaction.",
}


class BodyLanguageEngine:
    """Fuses eyes, 52 facial blendshapes, head kinematics, and PoseLandmarker body cues."""

    def __init__(self, pose_stride: int = 3, max_poses: int = 4):
        self._pose_detector = None
        self._pose_stride = max(1, pose_stride)
        self._frame_idx = 0
        self._last_poses: List[Any] = []
        self._history: Dict[int, _PersonHistory] = {}

        if os.path.isfile(DEFAULT_POSE_MODEL) and os.path.getsize(DEFAULT_POSE_MODEL) > 100_000:
            try:
                opts = mp_vision.PoseLandmarkerOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=DEFAULT_POSE_MODEL),
                    running_mode=mp_vision.RunningMode.IMAGE,
                    num_poses=max_poses,
                    min_pose_detection_confidence=0.35,
                    min_pose_presence_confidence=0.35,
                    min_tracking_confidence=0.35,
                )
                self._pose_detector = mp_vision.PoseLandmarker.create_from_options(opts)
            except Exception:
                self._pose_detector = None

    def close(self) -> None:
        if self._pose_detector is not None:
            try:
                self._pose_detector.close()
            except Exception:
                pass
            self._pose_detector = None

    def _detect_poses(self, frame_bgr: np.ndarray) -> List[Any]:
        self._frame_idx += 1
        if self._pose_detector is None:
            return []
        if self._frame_idx > 1 and (self._frame_idx - 1) % self._pose_stride != 0:
            return self._last_poses

        h, w = frame_bgr.shape[:2]
        if w > 480:
            scale = 480.0 / float(w)
            small = cv2.resize(frame_bgr, (480, max(2, int(round(h * scale)))), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        res = self._pose_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        self._last_poses = list(res.pose_landmarks or [])
        return self._last_poses

    def _match_pose(self, face: TrackedFaceGaze, poses: List[Any], w: int, h: int) -> Optional[Any]:
        if not poses:
            return None
        fcx, fcy = face.face_center
        best = None
        best_dist = float("inf")
        max_d = max(face.iod_px * 3.8, 130.0)
        for p in poses:
            if not p or len(p) < 25:
                continue
            nx, ny = p[0].x * w, p[0].y * h
            d = math.hypot(nx - fcx, ny - fcy)
            if d < max_d and d < best_dist:
                best_dist = d
                best = p
        return best

    def analyze_frame(
        self,
        frame_bgr: np.ndarray,
        t_sec: float,
        faces: List[TrackedFaceGaze],
    ) -> Dict[int, Dict[str, Any]]:
        """Analyze body language for every tracked face in the current frame."""
        h, w = frame_bgr.shape[:2]
        poses = self._detect_poses(frame_bgr) if faces else []
        frame_readings: Dict[int, Dict[str, Any]] = {}

        for face in faces:
            hist = self._history.setdefault(face.track_id, _PersonHistory())
            hist.frames += 1

            # --- 1. Facial Micro-Expression Signals (52 blendshapes) ---
            bs = face.blendshapes or {}
            smile_l = bs.get("mouthSmileLeft", 0.0)
            smile_r = bs.get("mouthSmileRight", 0.0)
            smile = 0.5 * (smile_l + smile_r)
            cheek = 0.5 * (bs.get("cheekSquintLeft", 0.0) + bs.get("cheekSquintRight", 0.0))
            duchenne = min(1.0, smile * 0.65 + cheek * 0.65) if smile > 0.18 else 0.0

            brow_down = 0.5 * (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0))
            brow_inner_up = bs.get("browInnerUp", 0.0)
            brow_outer_up = 0.5 * (bs.get("browOuterUpLeft", 0.0) + bs.get("browOuterUpRight", 0.0))
            eye_wide = 0.5 * (bs.get("eyeWideLeft", 0.0) + bs.get("eyeWideRight", 0.0))
            lip_press = 0.5 * (bs.get("mouthPressLeft", 0.0) + bs.get("mouthPressRight", 0.0))
            frown = 0.5 * (bs.get("mouthFrownLeft", 0.0) + bs.get("mouthFrownRight", 0.0))
            sneer = 0.5 * (bs.get("noseSneerLeft", 0.0) + bs.get("noseSneerRight", 0.0))
            jaw_open = bs.get("jawOpen", 0.0)
            asym_smile = abs(smile_l - smile_r)

            surprise = min(1.0, eye_wide * 0.55 + brow_outer_up * 0.45 + jaw_open * 0.35)
            tension_face = min(1.0, lip_press * 0.7 + frown * 0.45 + brow_down * 0.35)
            skeptic_face = min(1.0, asym_smile * 1.1 + sneer * 0.75 + brow_down * 0.45)

            # --- 2. Eye & Gaze Dynamics ---
            if face.blink_score > 0.52:
                if not hist.in_blink:
                    hist.in_blink = True
                    hist.blink_times.append(t_sec)
            else:
                hist.in_blink = False
            while hist.blink_times and (t_sec - hist.blink_times[0]) > 20.0:
                hist.blink_times.popleft()
            blink_bpm = len(hist.blink_times) * 3.0  # scaled to per-minute rate

            hist.yaw_hist.append((t_sec, face.yaw_deg))
            hist.pitch_hist.append((t_sec, face.pitch_deg))

            # Gaze stability & head nod/shake oscillation
            yaw_vals = [v for _, v in hist.yaw_hist]
            pitch_vals = [v for _, v in hist.pitch_hist]
            yaw_std = float(np.std(yaw_vals)) if len(yaw_vals) >= 4 else 0.0
            pitch_std = float(np.std(pitch_vals)) if len(pitch_vals) >= 4 else 0.0
            gaze_steady = max(0.0, min(1.0, 1.0 - (yaw_std + pitch_std) / 22.0))

            social_lock = 1.0 if (face.target and (face.target.is_person_hit or face.target.is_camera_hit)) else 0.0
            cognitive_gaze = 1.0 if (not social_lock and (abs(face.yaw_deg) > 16 or face.pitch_deg > 10)) else 0.0

            # --- 3. Head Kinematics ---
            head_tilt = abs(face.head_roll_deg)
            listening_tilt = 1.0 if 6.5 <= head_tilt <= 24.0 else 0.0
            nod_cue = 1.0 if (pitch_std > 3.2 and pitch_std > yaw_std * 1.3) else 0.0
            shake_cue = 1.0 if (yaw_std > 4.5 and yaw_std > pitch_std * 1.4) else 0.0

            # --- 4. Upper-Body Posture & Hand Gestures (PoseLandmarker) ---
            pose = self._match_pose(face, poses, w, h)
            hand_to_face = 0.0
            arms_crossed = 0.0
            gesture_energy = 0.0
            open_posture = 0.45

            if pose is not None:
                l_sh = np.array([pose[11].x * w, pose[11].y * h])
                r_sh = np.array([pose[12].x * w, pose[12].y * h])
                sh_w = max(float(np.linalg.norm(l_sh - r_sh)), 30.0)
                sh_mid = 0.5 * (l_sh + r_sh)

                l_wr = np.array([pose[15].x * w, pose[15].y * h]) if (pose[15].visibility or 0) > 0.35 else None
                r_wr = np.array([pose[16].x * w, pose[16].y * h]) if (pose[16].visibility or 0) > 0.35 else None
                fc = np.array(face.face_center)

                # Hand near face / chin / ear (thinking, evaluating, or self-soothing)
                for wr in (l_wr, r_wr):
                    if wr is not None:
                        d_face = float(np.linalg.norm(wr - fc)) / max(face.iod_px, 18.0)
                        if d_face < 3.4:
                            hand_to_face = max(hand_to_face, min(1.0, (3.4 - d_face) / 1.8))

                # Arms crossed / guarded posture (wrists near opposite shoulder/midline)
                if l_wr is not None and r_wr is not None:
                    wr_dist = float(np.linalg.norm(l_wr - r_wr)) / sh_w
                    wr_y_rel = (0.5 * (l_wr[1] + r_wr[1]) - sh_mid[1]) / sh_w
                    if wr_dist < 0.55 and 0.15 < wr_y_rel < 1.35 and hand_to_face < 0.3:
                        arms_crossed = min(1.0, (0.55 - wr_dist) / 0.35)
                    elif wr_dist > 0.85:
                        open_posture = 0.85

                # Hand motion energy (expressive gesturing)
                if l_wr is not None or r_wr is not None:
                    ref_wr = 0.5 * (l_wr + r_wr) if (l_wr is not None and r_wr is not None) else (l_wr if l_wr is not None else r_wr)
                    hist.wrist_hist.append((t_sec, float(ref_wr[0]) / sh_w, float(ref_wr[1]) / sh_w))
                    if len(hist.wrist_hist) >= 4:
                        xs = [p[1] for p in hist.wrist_hist]
                        ys = [p[2] for p in hist.wrist_hist]
                        motion = float(np.std(xs) + np.std(ys))
                        gesture_energy = min(1.0, motion * 4.2)

            # --- 5. Fuse Cues into Probabilistic Behavioral States ---
            scores = {
                "Engaged & Receptive": (
                    0.38 * social_lock
                    + 0.25 * gaze_steady
                    + 0.18 * open_posture
                    + 0.12 * listening_tilt
                    + 0.12 * nod_cue
                ),
                "Warm / Genuine Positive": (
                    0.62 * duchenne
                    + 0.22 * smile
                    + 0.12 * social_lock
                    + 0.08 * open_posture
                ),
                "Deep Thinking / Recall": (
                    0.34 * cognitive_gaze
                    + 0.30 * hand_to_face
                    + 0.24 * brow_down
                    + 0.14 * (1.0 if blink_bpm > 22 else 0.0)
                ),
                "Evaluating / Skeptical": (
                    0.36 * skeptic_face
                    + 0.24 * brow_down
                    + 0.22 * lip_press
                    + 0.18 * hand_to_face
                    + 0.14 * shake_cue
                ),
                "Guarded / Tense": (
                    0.38 * arms_crossed
                    + 0.30 * tension_face
                    + 0.20 * (1.0 if blink_bpm > 26 else 0.0)
                    + 0.14 * (1.0 - gaze_steady)
                ),
                "Expressive / Explaining": (
                    0.46 * gesture_energy
                    + 0.34 * min(1.0, jaw_open * 2.4)
                    + 0.20 * open_posture
                ),
                "Surprised / Alert": (
                    0.68 * surprise
                    + 0.22 * brow_inner_up
                    + 0.12 * eye_wide
                ),
            }

            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            top_state, top_raw = ranked[0]
            sec_state, sec_raw = ranked[1]

            # Calibrate raw score [0..1] into honest confidence [38..92%]
            confidence = int(round(min(92.0, max(38.0, 34.0 + top_raw * 64.0))))

            # Collect human-readable active visible cues
            cues: List[str] = []
            if social_lock > 0.5:
                cues.append("Steady eye contact / target lock")
            elif cognitive_gaze > 0.5:
                cues.append("Gaze shift away (thinking / recall)")
            if duchenne > 0.32:
                cues.append("Duchenne smile (eyes + cheeks raised)")
            elif smile > 0.28:
                cues.append("Polite / social smile")
            if brow_down > 0.28:
                cues.append("Brow furrow (focus / evaluation)")
            if brow_inner_up > 0.30:
                cues.append("Inner brow raise (empathy / concern)")
            if surprise > 0.35:
                cues.append("Widened eyes / raised brows")
            if lip_press > 0.28 or frown > 0.28:
                cues.append("Lip compression / subtle tension")
            if asym_smile > 0.20 or sneer > 0.25:
                cues.append("Asymmetric expression (skepticism)")
            if jaw_open > 0.16:
                cues.append("Active speaking motion")
            if hand_to_face > 0.35:
                cues.append("Hand near face / chin (evaluating)")
            if arms_crossed > 0.35:
                cues.append("Closed / crossed-arm posture")
            if gesture_energy > 0.32:
                cues.append("Expressive hand gesturing")
            if listening_tilt > 0.5:
                cues.append(f"Head tilt ({face.head_roll_deg:+.0f}°, listening)")
            if nod_cue > 0.5:
                cues.append("Head nodding motion")
            elif shake_cue > 0.5:
                cues.append("Head shake / hesitation")
            if not cues:
                cues.append("Neutral relaxed baseline")

            # Record history for full-video behavioral summary
            hist.state_counts[top_state] += 1
            for c in cues[:3]:
                hist.cue_counts[c] += 1

            ch_eyes = round(min(100.0, (0.55 * social_lock + 0.45 * gaze_steady) * 100.0), 1)
            ch_face = round(min(100.0, max(duchenne, brow_down, surprise, tension_face, jaw_open * 1.8) * 100.0), 1)
            ch_head = round(min(100.0, (0.5 * listening_tilt + 0.5 * max(nod_cue, shake_cue, gaze_steady * 0.6)) * 100.0), 1)
            ch_posture = round(min(100.0, max(open_posture, hand_to_face, gesture_energy, arms_crossed) * 100.0), 1)

            hist.channel_sums["eyes"] += ch_eyes
            hist.channel_sums["face"] += ch_face
            hist.channel_sums["head"] += ch_head
            hist.channel_sums["posture"] += ch_posture

            if top_state != hist.last_state and (not hist.key_moments or (t_sec - hist.key_moments[-1]["t"]) >= 1.5):
                hist.key_moments.append(
                    {
                        "t": round(t_sec, 2),
                        "state": top_state,
                        "confidence": confidence,
                        "cues": cues[:3],
                    }
                )
                hist.last_state = top_state

            frame_readings[face.track_id] = {
                "state": top_state,
                "confidence": confidence,
                "secondary_state": sec_state,
                "cues": cues[:4],
                "interpretation": STATE_DESCRIPTIONS.get(top_state, ""),
                "blink_bpm": round(blink_bpm, 1),
                "channels": {
                    "eyes": ch_eyes,
                    "face": ch_face,
                    "head": ch_head,
                    "posture": ch_posture,
                },
            }

        return frame_readings

    def summarize(self) -> Dict[str, Any]:
        """Generate full-video multi-person body language & behavioral summary."""
        subjects = []
        for tid in sorted(self._history.keys()):
            h = self._history[tid]
            if h.frames == 0:
                continue
            total_s = sum(h.state_counts.values()) or 1
            dominant_state, dom_cnt = h.state_counts.most_common(1)[0]
            dom_pct = round((dom_cnt / total_s) * 100.0, 1)
            state_dist = [
                {"state": s, "percent": round((cnt / total_s) * 100.0, 1)}
                for s, cnt in h.state_counts.most_common(5)
            ]
            top_cues = [c for c, _ in h.cue_counts.most_common(5)]
            channels = {k: round(v / h.frames, 1) for k, v in h.channel_sums.items()}

            subjects.append(
                {
                    "subject_id": f"P{tid}",
                    "frames_analyzed": h.frames,
                    "dominant_state": dominant_state,
                    "dominant_percent": dom_pct,
                    "interpretation": STATE_DESCRIPTIONS.get(dominant_state, ""),
                    "state_distribution": state_dist,
                    "top_cues": top_cues,
                    "channels": channels,
                    "key_moments": h.key_moments[:12],
                }
            )

        return {
            "disclaimer": "Probabilistic behavioral estimates derived from observable eye, facial, head, and body cues — not mind reading or lie detection.",
            "subjects": subjects,
        }
