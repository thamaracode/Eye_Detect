"""
Unified Multimodal Event Bus & Explicit Visual-to-Audio Speaker Association.

Canonical Event Schema (Task 6):
{
    "timestamp": 1730000000.12,
    "person_id": "person_01",
    "module": "eye_tracking",
    "event": "gaze_direction_changed",
    "measurements": {},
    "confidence": 0.92
}

SpeakerPersonLinker never assumes visual person IDs and audio speaker IDs match.
It computes explicit temporal overlap between speech turns and visual mouth/jaw
activity (AU25/AU26), outputs association confidence, and supports manual override.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Any, Deque, Dict, List, Optional, Tuple


class MultimodalEventBus:
    """Thread-safe bounded ring-buffer event bus shared across all perception modules."""

    def __init__(self, max_events: int = 5000):
        self._events: Deque[Dict[str, Any]] = deque(maxlen=max_events)
        self._lock = threading.Lock()

    def publish(
        self,
        *,
        module: str,
        event: str,
        person_id: str = "person_01",
        measurements: Optional[Dict[str, Any]] = None,
        confidence: float = 0.0,
        timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        record = {
            "timestamp": round(float(timestamp if timestamp is not None else time.time()), 3),
            "person_id": str(person_id),
            "module": str(module),
            "event": str(event),
            "measurements": dict(measurements or {}),
            "confidence": round(max(0.0, min(1.0, float(confidence))), 3),
        }
        with self._lock:
            self._events.append(record)
        return record

    def publish_raw(self, record: Dict[str, Any]) -> Dict[str, Any]:
        return self.publish(
            module=str(record.get("module") or "unknown"),
            event=str(record.get("event") or "observation"),
            person_id=str(record.get("person_id") or "person_01"),
            measurements=record.get("measurements") if isinstance(record.get("measurements"), dict) else {},
            confidence=float(record.get("confidence") or 0.0),
            timestamp=float(record["timestamp"]) if "timestamp" in record else None,
        )

    def query(
        self,
        *,
        module: Optional[str] = None,
        person_id: Optional[str] = None,
        since_ts: Optional[float] = None,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._events)
        if module:
            items = [e for e in items if e["module"] == module]
        if person_id:
            items = [e for e in items if e["person_id"] == person_id]
        if since_ts is not None:
            items = [e for e in items if e["timestamp"] >= since_ts]
        return items[-max(1, min(2000, limit)) :]

    def clear(self) -> None:
        with self._lock:
            self._events.clear()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            items = list(self._events)
        by_mod: Dict[str, int] = defaultdict(int)
        for ev in items:
            by_mod[ev["module"]] += 1
        return {"total_buffered": len(items), "by_module": dict(by_mod)}


class SpeakerPersonLinker:
    """
    Explicit visual-person <-> audio-speaker associator with confidence & manual overrides.
    Uses temporal overlap between speech turns and visual mouth/jaw activity (AU25/AU26).
    """

    def __init__(self):
        self._overrides: Dict[str, str] = {}
        self._lock = threading.Lock()

    def set_manual_override(self, speaker_id: str, person_id: Optional[str]) -> Dict[str, str]:
        with self._lock:
            if person_id:
                self._overrides[str(speaker_id)] = str(person_id)
            else:
                self._overrides.pop(str(speaker_id), None)
            return dict(self._overrides)

    def get_overrides(self) -> Dict[str, str]:
        with self._lock:
            return dict(self._overrides)

    def associate(
        self,
        speech_turns: List[Dict[str, Any]],
        visual_mouth_samples: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        speech_turns: [{"speaker": "Speaker A", "start_sec": 1.0, "end_sec": 3.5}, ...]
        visual_mouth_samples: [{"person_id": "person_01", "t_sec": 1.2, "speech_mouth_activity": 0.42}, ...]
        """
        speakers = sorted({str(t.get("speaker") or "Speaker A") for t in speech_turns})
        persons = sorted({str(s.get("person_id") or "person_01") for s in visual_mouth_samples})
        overrides = self.get_overrides()
        results: List[Dict[str, Any]] = []

        for spk in speakers:
            if spk in overrides:
                results.append(
                    {
                        "speaker_id": spk,
                        "person_id": overrides[spk],
                        "confidence": 1.0,
                        "method": "manual_override",
                        "evidence": f"Manually linked {spk} -> {overrides[spk]} by operator.",
                    }
                )
                continue

            spk_turns = [t for t in speech_turns if str(t.get("speaker") or "Speaker A") == spk]
            if not persons or not spk_turns:
                results.append(
                    {
                        "speaker_id": spk,
                        "person_id": None,
                        "confidence": 0.0,
                        "method": "unlinked",
                        "evidence": "No overlapping visual mouth-activity samples available.",
                    }
                )
                continue

            scores: List[Tuple[str, float, int]] = []
            for pid in persons:
                p_samples = [s for s in visual_mouth_samples if str(s.get("person_id") or "person_01") == pid]
                in_turn_vals: List[float] = []
                for turn in spk_turns:
                    s0 = float(turn.get("start_sec", 0.0))
                    s1 = max(s0 + 0.1, float(turn.get("end_sec", s0 + 1.0)))
                    for sample in p_samples:
                        ts = float(sample.get("t_sec", 0.0))
                        if s0 - 0.15 <= ts <= s1 + 0.15:
                            in_turn_vals.append(float(sample.get("speech_mouth_activity", 0.0)))
                avg_act = (sum(in_turn_vals) / len(in_turn_vals)) if in_turn_vals else 0.0
                scores.append((pid, avg_act, len(in_turn_vals)))

            scores.sort(key=lambda x: x[1], reverse=True)
            best_pid, best_act, sample_count = scores[0]
            second_act = scores[1][1] if len(scores) > 1 else 0.0
            margin = max(0.0, best_act - second_act)

            if sample_count == 0 or best_act < 0.08:
                results.append(
                    {
                        "speaker_id": spk,
                        "person_id": None,
                        "confidence": 0.0,
                        "method": "insufficient_evidence",
                        "evidence": f"Insufficient mouth-motion overlap ({sample_count} samples, max activity {best_act:.2f}).",
                    }
                )
            else:
                conf = min(0.95, 0.45 + best_act * 0.5 + margin * 0.4)
                results.append(
                    {
                        "speaker_id": spk,
                        "person_id": best_pid,
                        "confidence": round(conf, 2),
                        "method": "au25_au26_temporal_overlap",
                        "evidence": (
                            f"{best_pid} showed mean AU25/AU26 mouth activity {best_act:.2f} "
                            f"across {sample_count} frames during {spk}'s turns (margin +{margin:.2f})."
                        ),
                    }
                )

        return results
