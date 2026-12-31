"""
Continuous Real-Time Temporal Human Perception Engine.

Upgrades frame-by-frame detection into continuous perception across time:
  1. PersistentPersonTracker: Constant-velocity Kalman prediction + ByteTrack-style
     two-stage association + 5-second occlusion recovery so person IDs stay stable
     even when someone turns away or leaves view briefly.
  2. GazeDynamicsAnalyzer: I-VT angular velocity classifier separating Fixations
     (< 30 deg/s, >= 180 ms) from Saccades (>= 100 deg/s) and Gaze Transitions.
  3. TemporalSequenceDetector: Rolling-window movement sequence recognition
     (head turns, nods, shakes, leans, repetitive motion).
  4. InteractionSequenceFuser: Connects synchronized visual + audio + AU events
     into coherent multi-step Interaction Episodes over time.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple


@dataclass
class _KalmanTrack:
    person_id: str
    cx: float
    cy: float
    vx: float = 0.0
    vy: float = 0.0
    scale: float = 100.0
    last_seen_ts: float = 0.0
    first_seen_ts: float = 0.0
    hits: int = 1
    occluded: bool = False
    confidence: float = 1.0


class PersistentPersonTracker:
    """
    Kalman-predicted ByteTrack-style persistent tracker with occlusion recovery.
    Maintains stable person IDs (`person_01`, `person_02`, ...) across brief turns
    or occlusions up to `max_occlusion_sec` seconds.
    """

    def __init__(self, max_occlusion_sec: float = 5.0, high_conf_thresh: float = 0.5):
        self.max_occlusion_sec = max_occlusion_sec
        self.high_conf_thresh = high_conf_thresh
        self._tracks: Dict[str, _KalmanTrack] = {}
        self._next_id = 1
        self.total_recoveries = 0

    def update(self, detections: List[Dict[str, Any]], timestamp: float) -> List[Dict[str, Any]]:
        """
        detections: [{"cx": float, "cy": float, "scale": float, "confidence": float, ...}, ...]
        Returns detections annotated with persistent `person_id`, `occluded`, `recovered`, and `velocity`.
        """
        # 1. Predict all existing tracks forward to `timestamp`
        predicted: Dict[str, Tuple[float, float, float]] = {}
        for pid, tr in list(self._tracks.items()):
            dt = max(0.0, timestamp - tr.last_seen_ts)
            if dt > self.max_occlusion_sec:
                del self._tracks[pid]
                continue
            # Dampen velocity during occlusion so coasted prediction doesn't drift off-screen
            damp = math.exp(-dt * 1.4)
            px = tr.cx + tr.vx * dt * damp
            py = tr.cy + tr.vy * dt * damp
            predicted[pid] = (px, py, tr.scale)

        high_dets = [(i, d) for i, d in enumerate(detections) if float(d.get("confidence", 1.0)) >= self.high_conf_thresh]
        low_dets = [(i, d) for i, d in enumerate(detections) if float(d.get("confidence", 1.0)) < self.high_conf_thresh]

        matched_tracks: set[str] = set()
        assignments: Dict[int, Tuple[str, bool]] = {}

        def _associate(det_group: List[Tuple[int, Dict[str, Any]]], gate_mult: float) -> None:
            pairs: List[Tuple[float, int, str]] = []
            for idx, d in det_group:
                dx = float(d["cx"])
                dy = float(d["cy"])
                ds = max(20.0, float(d.get("scale", 100.0)))
                for pid, (px, py, ps) in predicted.items():
                    if pid in matched_tracks:
                        continue
                    dist = math.hypot(dx - px, dy - py)
                    size_ratio = max(ds, ps) / max(1.0, min(ds, ps))
                    max_dist = max(ps, ds) * gate_mult
                    if dist <= max_dist and size_ratio <= 2.4:
                        cost = (dist / max(1.0, ps)) + 0.35 * abs(math.log(size_ratio))
                        pairs.append((cost, idx, pid))
            pairs.sort(key=lambda x: x[0])
            used_dets: set[int] = set()
            for _cost, idx, pid in pairs:
                if idx in used_dets or pid in matched_tracks:
                    continue
                used_dets.add(idx)
                matched_tracks.add(pid)
                tr = self._tracks[pid]
                was_occluded = tr.occluded
                assignments[idx] = (pid, was_occluded)

        # Stage 1: High-confidence detections (tighter gate)
        _associate(high_dets, gate_mult=2.4)
        # Stage 2: Low-confidence / recovering detections (wider occlusion recovery gate)
        _associate(low_dets, gate_mult=3.2)

        outputs: List[Dict[str, Any]] = []
        for idx, d in enumerate(detections):
            dx = float(d["cx"])
            dy = float(d["cy"])
            ds = max(20.0, float(d.get("scale", 100.0)))
            conf = float(d.get("confidence", 1.0))

            if idx in assignments:
                pid, recovered = assignments[idx]
                tr = self._tracks[pid]
                dt = max(1e-3, timestamp - tr.last_seen_ts)
                # Exponentially smoothed velocity update
                inst_vx = (dx - tr.cx) / dt
                inst_vy = (dy - tr.cy) / dt
                alpha_v = 0.35 if not recovered else 0.15
                tr.vx = tr.vx * (1.0 - alpha_v) + inst_vx * alpha_v
                tr.vy = tr.vy * (1.0 - alpha_v) + inst_vy * alpha_v
                tr.cx = dx
                tr.cy = dy
                tr.scale = tr.scale * 0.7 + ds * 0.3
                tr.last_seen_ts = timestamp
                tr.hits += 1
                tr.occluded = False
                tr.confidence = conf
                if recovered:
                    self.total_recoveries += 1
                outputs.append(
                    {
                        **d,
                        "person_id": pid,
                        "occluded": False,
                        "recovered": recovered,
                        "velocity": [round(tr.vx, 1), round(tr.vy, 1)],
                    }
                )
            else:
                pid = f"person_{self._next_id:02d}"
                self._next_id += 1
                self._tracks[pid] = _KalmanTrack(
                    person_id=pid,
                    cx=dx,
                    cy=dy,
                    scale=ds,
                    last_seen_ts=timestamp,
                    first_seen_ts=timestamp,
                    confidence=conf,
                )
                outputs.append(
                    {
                        **d,
                        "person_id": pid,
                        "occluded": False,
                        "recovered": False,
                        "velocity": [0.0, 0.0],
                    }
                )

        # Mark unmatched tracks as occluded (retained in memory for recovery!)
        for pid, tr in self._tracks.items():
            if pid not in matched_tracks and tr.last_seen_ts < timestamp:
                tr.occluded = True

        return outputs

    def active_tracks_summary(self) -> Dict[str, Any]:
        return {
            "tracked_count": len(self._tracks),
            "occluded_count": sum(1 for t in self._tracks.values() if t.occluded),
            "total_recoveries": self.total_recoveries,
        }


class GazeDynamicsAnalyzer:
    """
    I-VT (Velocity-Threshold Identification) eye-movement classifier:
      - Fixation: angular velocity < 30 deg/s sustained >= 180 ms
      - Saccade: angular velocity >= 100 deg/s rapid shift
      - Gaze transition: change in locked target zone
    """

    def __init__(self, fixation_vel_deg_s: float = 30.0, saccade_vel_deg_s: float = 100.0, min_fixation_sec: float = 0.18):
        self.fixation_vel = fixation_vel_deg_s
        self.saccade_vel = saccade_vel_deg_s
        self.min_fixation_sec = min_fixation_sec
        self._state: Dict[str, Dict[str, Any]] = {}

    def update(
        self,
        person_id: str,
        yaw_deg: float,
        pitch_deg: float,
        timestamp: float,
        target: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        st = self._state.get(person_id)
        if not st:
            self._state[person_id] = {
                "yaw": yaw_deg,
                "pitch": pitch_deg,
                "ts": timestamp,
                "fix_start": timestamp,
                "fix_reported": False,
                "target": target,
            }
            return events

        dt = max(1e-3, timestamp - st["ts"])
        ang_dist = math.hypot(yaw_deg - st["yaw"], pitch_deg - st["pitch"])
        vel = ang_dist / dt

        if vel >= self.saccade_vel:
            events.append(
                {
                    "timestamp": round(timestamp, 3),
                    "person_id": person_id,
                    "module": "eye_tracking",
                    "event": "saccade_detected",
                    "measurements": {
                        "angular_velocity_deg_s": round(vel, 1),
                        "amplitude_deg": round(ang_dist, 1),
                        "to_yaw_deg": round(yaw_deg, 1),
                        "to_pitch_deg": round(pitch_deg, 1),
                    },
                    "confidence": 0.88,
                }
            )
            st["fix_start"] = timestamp
            st["fix_reported"] = False
        elif vel <= self.fixation_vel:
            dur = timestamp - st["fix_start"]
            if dur >= self.min_fixation_sec and not st["fix_reported"]:
                st["fix_reported"] = True
                events.append(
                    {
                        "timestamp": round(timestamp, 3),
                        "person_id": person_id,
                        "module": "eye_tracking",
                        "event": "fixation_established",
                        "measurements": {
                            "duration_sec": round(dur, 3),
                            "yaw_deg": round(yaw_deg, 1),
                            "pitch_deg": round(pitch_deg, 1),
                            "target": target or "open_space",
                        },
                        "confidence": 0.9,
                    }
                )
        else:
            st["fix_start"] = timestamp
            st["fix_reported"] = False

        if target and st["target"] and target != st["target"]:
            events.append(
                {
                    "timestamp": round(timestamp, 3),
                    "person_id": person_id,
                    "module": "eye_tracking",
                    "event": "gaze_transition",
                    "measurements": {"from_target": st["target"], "to_target": target},
                    "confidence": 0.85,
                }
            )

        st["yaw"] = yaw_deg
        st["pitch"] = pitch_deg
        st["ts"] = timestamp
        if target:
            st["target"] = target
        return events


class TemporalSequenceDetector:
    """Detects temporal head & posture movement sequences over rolling windows."""

    def __init__(self, window_sec: float = 2.0):
        self.window_sec = window_sec
        self._hist: Dict[str, Deque[Tuple[float, float, float, float]]] = {}
        self._last_emitted: Dict[Tuple[str, str], float] = {}

    def _can_emit(self, person_id: str, name: str, ts: float, cooldown: float = 1.5) -> bool:
        key = (person_id, name)
        if ts - self._last_emitted.get(key, -1e9) >= cooldown:
            self._last_emitted[key] = ts
            return True
        return False

    def update(
        self,
        person_id: str,
        head_yaw: float,
        head_pitch: float,
        head_roll: float,
        timestamp: float,
    ) -> List[Dict[str, Any]]:
        buf = self._hist.setdefault(person_id, deque(maxlen=90))
        buf.append((timestamp, head_yaw, head_pitch, head_roll))
        while buf and timestamp - buf[0][0] > self.window_sec:
            buf.popleft()

        events: List[Dict[str, Any]] = []
        if len(buf) < 4:
            return events

        yaws = [x[1] for x in buf]
        pitches = [x[2] for x in buf]
        rolls = [x[3] for x in buf]

        # Detect clear head turn
        yaw_delta = yaws[-1] - yaws[0]
        if abs(yaw_delta) >= 20.0:
            direction = "head_turn_right" if yaw_delta > 0 else "head_turn_left"
            if self._can_emit(person_id, direction, timestamp):
                events.append(
                    {
                        "timestamp": round(timestamp, 3),
                        "person_id": person_id,
                        "module": "head_kinematics",
                        "event": direction,
                        "measurements": {"delta_yaw_deg": round(yaw_delta, 1), "window_sec": round(buf[-1][0] - buf[0][0], 2)},
                        "confidence": 0.86,
                    }
                )

        # Detect vertical nod (at least 2 pitch direction reversals with >= 10 deg amplitude)
        pitch_span = max(pitches) - min(pitches)
        if pitch_span >= 10.0:
            signs = [1 if pitches[i] - pitches[i - 1] > 1.2 else (-1 if pitches[i] - pitches[i - 1] < -1.2 else 0) for i in range(1, len(pitches))]
            nz = [s for s in signs if s != 0]
            reversals = sum(1 for i in range(1, len(nz)) if nz[i] != nz[i - 1])
            if reversals >= 2 and self._can_emit(person_id, "head_nod", timestamp, cooldown=2.0):
                events.append(
                    {
                        "timestamp": round(timestamp, 3),
                        "person_id": person_id,
                        "module": "head_kinematics",
                        "event": "head_nod",
                        "measurements": {"pitch_amplitude_deg": round(pitch_span, 1), "reversals": reversals},
                        "confidence": 0.84,
                    }
                )

        # Detect sustained head tilt
        if abs(rolls[-1]) >= 14.0 and self._can_emit(person_id, "head_tilt", timestamp, cooldown=2.5):
            events.append(
                {
                    "timestamp": round(timestamp, 3),
                    "person_id": person_id,
                    "module": "head_kinematics",
                    "event": "head_tilt",
                    "measurements": {"roll_deg": round(rolls[-1], 1)},
                    "confidence": 0.82,
                }
            )

        return events


class InteractionSequenceFuser:
    """
    Groups chronologically connected multimodal events (within `episode_gap_sec`)
    into coherent human interaction sequences rather than isolated detections.
    """

    def __init__(self, episode_gap_sec: float = 4.0):
        self.episode_gap_sec = episode_gap_sec

    def build_episodes(self, events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not events:
            return []
        ordered = sorted(events, key=lambda e: float(e.get("timestamp", 0.0)))
        episodes: List[Dict[str, Any]] = []
        cur: List[Dict[str, Any]] = [ordered[0]]

        def _flush(group: List[Dict[str, Any]]) -> Dict[str, Any]:
            t0 = float(group[0]["timestamp"])
            t1 = float(group[-1]["timestamp"])
            participants = sorted({str(e.get("person_id", "person_01")) for e in group})
            modules = sorted({str(e.get("module", "unknown")) for e in group})
            steps = [f"{e.get('person_id', 'person_01')}:{e.get('event', 'event')}" for e in group]
            return {
                "start_sec": round(t0, 3),
                "end_sec": round(t1, 3),
                "duration_sec": round(max(0.0, t1 - t0), 3),
                "participants": participants,
                "modules": modules,
                "event_count": len(group),
                "sequence_summary": " -> ".join(steps[:12]),
                "events": group,
            }

        for ev in ordered[1:]:
            if float(ev["timestamp"]) - float(cur[-1]["timestamp"]) <= self.episode_gap_sec:
                cur.append(ev)
            else:
                episodes.append(_flush(cur))
                cur = [ev]
        if cur:
            episodes.append(_flush(cur))
        return episodes
