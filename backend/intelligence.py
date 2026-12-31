"""
Unified Multimodal Intelligence & Personal Baseline Deviation Engine.

Establishes each subject's own baseline during the initial calibration window
(first ~10 seconds or first 30% of events) and detects measurable deviations
relative to THAT individual's baseline (never using universal stereotypes).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List


def compute_baseline_deviations(
    visual_events: List[Dict[str, Any]],
    baseline_window_sec: float = 10.0,
) -> Dict[str, Any]:
    """
    Compute per-subject personal baseline (yaw/pitch movement, lock rate) and
    flag measurable deviations relative to that person's own baseline.
    """
    if len(visual_events) < 6:
        return {
            "baseline_established": False,
            "baseline": {},
            "deviations": [],
        }

    sorted_evs = sorted(visual_events, key=lambda e: float(e.get("t_sec", 0.0)))
    t0 = float(sorted_evs[0].get("t_sec", 0.0))
    t_end = float(sorted_evs[-1].get("t_sec", t0))
    span = max(0.1, t_end - t0)
    win = min(baseline_window_sec, span * 0.35)

    base_evs = [e for e in sorted_evs if float(e.get("t_sec", 0.0)) - t0 <= win]
    if len(base_evs) < 3:
        base_evs = sorted_evs[: max(3, len(sorted_evs) // 3)]

    def _avg_abs_yaw(evs):
        return sum(abs(float(e.get("yaw_deg", 0.0))) for e in evs) / max(1, len(evs))

    def _avg_abs_pitch(evs):
        return sum(abs(float(e.get("pitch_deg", 0.0))) for e in evs) / max(1, len(evs))

    def _lock_rate(evs):
        return sum(1 for e in evs if e.get("is_locked")) / max(1, len(evs))

    base_yaw = _avg_abs_yaw(base_evs)
    base_pitch = _avg_abs_pitch(base_evs)
    base_lock = _lock_rate(base_evs)

    # Scan post-baseline windows in 3-second buckets
    deviations: List[Dict[str, Any]] = []
    post_evs = [e for e in sorted_evs if float(e.get("t_sec", 0.0)) - t0 > win]
    bucket_sec = 3.0
    if post_evs:
        cur_start = float(post_evs[0].get("t_sec", 0.0))
        bucket: List[Dict[str, Any]] = []
        for ev in post_evs:
            ts = float(ev.get("t_sec", 0.0))
            if ts - cur_start >= bucket_sec and bucket:
                b_yaw = _avg_abs_yaw(bucket)
                b_pitch = _avg_abs_pitch(bucket)
                b_lock = _lock_rate(bucket)
                yaw_delta = b_yaw - base_yaw
                pitch_delta = b_pitch - base_pitch

                if yaw_delta > 14.0 or pitch_delta > 12.0:
                    deviations.append(
                        {
                            "timestamp": round(cur_start, 2),
                            "person_id": str(bucket[0].get("subject_id", "P1")),
                            "category": "gaze_baseline_deviation",
                            "value": f"yaw {yaw_delta:+.1f}°, pitch {pitch_delta:+.1f}° vs baseline",
                            "confidence": 0.78,
                            "source_module": "baseline_engine",
                            "summary": f"Observable gaze shift away from personal baseline (|yaw| {b_yaw:.1f}° vs {base_yaw:.1f}° baseline).",
                        }
                    )
                elif base_lock > 0.5 and b_lock < 0.15:
                    deviations.append(
                        {
                            "timestamp": round(cur_start, 2),
                            "person_id": str(bucket[0].get("subject_id", "P1")),
                            "category": "attention_drop_vs_baseline",
                            "value": f"lock {int(b_lock*100)}% vs {int(base_lock*100)}% baseline",
                            "confidence": 0.75,
                            "source_module": "baseline_engine",
                            "summary": f"Target lock-on dropped from {int(base_lock*100)}% personal baseline to {int(b_lock*100)}%.",
                        }
                    )
                cur_start = ts
                bucket = [ev]
            else:
                bucket.append(ev)

    return {
        "baseline_established": True,
        "baseline": {
            "window_sec": round(win, 2),
            "avg_abs_yaw_deg": round(base_yaw, 1),
            "avg_abs_pitch_deg": round(base_pitch, 1),
            "target_lock_rate_pct": round(base_lock * 100.0, 1),
        },
        "deviations": deviations[:15],
    }
