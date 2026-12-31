"""
Facial Action Unit (FACS AU) Analyzer — Commercial-Safe (Apache-2.0 MediaPipe).

Maps MediaPipe FaceLandmarker's 52 ARKit blendshapes into 16 measurable FACS
Action Units on the standard 0.0–5.0 intensity scale, plus left/right asymmetry
and temporal activation (onset/offset) events.

Zero extra ML model overhead: reuses blendshapes already extracted per frame.
Never infers hidden emotions with certainty — reports measurable muscle activations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# Each AU maps to (description, left_keys, right_keys, center_keys)
AU_DEFINITIONS: Dict[str, Tuple[str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]] = {
    "AU01": ("Inner Brow Raiser", (), (), ("browInnerUp",)),
    "AU02": ("Outer Brow Raiser", ("browOuterUpLeft",), ("browOuterUpRight",), ()),
    "AU04": ("Brow Lowerer", ("browDownLeft",), ("browDownRight",), ()),
    "AU05": ("Upper Lid Raiser", ("eyeWideLeft",), ("eyeWideRight",), ()),
    "AU06": ("Cheek Raiser", ("cheekSquintLeft",), ("cheekSquintRight",), ()),
    "AU07": ("Lid Tightener", ("eyeSquintLeft",), ("eyeSquintRight",), ()),
    "AU09": ("Nose Wrinkler", ("noseSneerLeft",), ("noseSneerRight",), ()),
    "AU10": ("Upper Lip Raiser", ("mouthUpperUpLeft",), ("mouthUpperUpRight",), ()),
    "AU12": ("Lip Corner Puller", ("mouthSmileLeft",), ("mouthSmileRight",), ()),
    "AU14": ("Dimpler", ("mouthDimpleLeft",), ("mouthDimpleRight",), ()),
    "AU15": ("Lip Corner Depressor", ("mouthFrownLeft",), ("mouthFrownRight",), ()),
    "AU17": ("Chin Raiser", (), (), ("mouthShrugLower",)),
    "AU20": ("Lip Stretcher", ("mouthStretchLeft",), ("mouthStretchRight",), ()),
    "AU23": ("Lip Tightener", ("mouthPressLeft",), ("mouthPressRight",), ()),
    "AU25": ("Lips Part", (), (), ("jawOpen", "mouthFunnel")),
    "AU26": ("Jaw Drop", (), (), ("jawOpen",)),
}


@dataclass
class ActionUnitFrame:
    timestamp: float
    person_id: str
    intensities: Dict[str, float]        # 0.0..5.0 FACS scale
    active_aus: List[str]                # AUs >= activation threshold
    asymmetries: Dict[str, float]        # 0.0..1.0 |L - R|
    speech_mouth_activity: float         # 0.0..1.0 combined AU25/AU26 cue

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": round(self.timestamp, 3),
            "person_id": self.person_id,
            "intensities": self.intensities,
            "active_aus": self.active_aus,
            "asymmetries": self.asymmetries,
            "speech_mouth_activity": round(self.speech_mouth_activity, 3),
        }


def extract_action_units(
    blendshapes: Dict[str, float],
    timestamp: float = 0.0,
    person_id: str = "person_01",
    activation_threshold: float = 1.25,
) -> ActionUnitFrame:
    """
    Convert a dict of MediaPipe blendshape scores (0..1) into FACS AU intensities (0..5).
    """
    intensities: Dict[str, float] = {}
    asymmetries: Dict[str, float] = {}
    active: List[str] = []

    def _mean(keys: Tuple[str, ...]) -> float:
        if not keys:
            return 0.0
        return sum(max(0.0, min(1.0, float(blendshapes.get(k, 0.0)))) for k in keys) / len(keys)

    for au_code, (_name, l_keys, r_keys, c_keys) in AU_DEFINITIONS.items():
        if l_keys and r_keys:
            lv = _mean(l_keys)
            rv = _mean(r_keys)
            raw = 0.5 * (lv + rv)
            asym = abs(lv - rv)
            if asym >= 0.08:
                asymmetries[au_code] = round(asym, 3)
        else:
            raw = _mean(c_keys)

        intensity = round(raw * 5.0, 2)
        intensities[au_code] = intensity
        if intensity >= activation_threshold:
            active.append(au_code)

    au25 = intensities.get("AU25", 0.0) / 5.0
    au26 = intensities.get("AU26", 0.0) / 5.0
    speech_mouth = min(1.0, 0.45 * au25 + 0.55 * au26)

    return ActionUnitFrame(
        timestamp=timestamp,
        person_id=person_id,
        intensities=intensities,
        active_aus=active,
        asymmetries=asymmetries,
        speech_mouth_activity=speech_mouth,
    )


class FacialActionUnitTracker:
    """Tracks per-person AU onset/offset transitions and emits structured events."""

    def __init__(self, onset_threshold: float = 1.35, offset_threshold: float = 0.85):
        self.onset_threshold = onset_threshold
        self.offset_threshold = offset_threshold
        self._active_state: Dict[str, Dict[str, float]] = {}

    def update(
        self,
        person_id: str,
        blendshapes: Dict[str, float],
        timestamp: float,
    ) -> Tuple[ActionUnitFrame, List[Dict[str, Any]]]:
        frame = extract_action_units(blendshapes, timestamp=timestamp, person_id=person_id)
        prev = self._active_state.setdefault(person_id, {})
        events: List[Dict[str, Any]] = []

        for au_code, intensity in frame.intensities.items():
            was_on = au_code in prev
            if not was_on and intensity >= self.onset_threshold:
                prev[au_code] = timestamp
                events.append(
                    {
                        "timestamp": round(timestamp, 3),
                        "person_id": person_id,
                        "module": "facial_action_units",
                        "event": "au_onset",
                        "measurements": {
                            "au": au_code,
                            "label": AU_DEFINITIONS[au_code][0],
                            "intensity_0_5": intensity,
                            "asymmetry": frame.asymmetries.get(au_code, 0.0),
                        },
                        "confidence": round(min(0.95, 0.55 + intensity * 0.08), 2),
                    }
                )
            elif was_on and intensity <= self.offset_threshold:
                start_t = prev.pop(au_code)
                events.append(
                    {
                        "timestamp": round(timestamp, 3),
                        "person_id": person_id,
                        "module": "facial_action_units",
                        "event": "au_offset",
                        "measurements": {
                            "au": au_code,
                            "label": AU_DEFINITIONS[au_code][0],
                            "duration_sec": round(max(0.0, timestamp - start_t), 3),
                        },
                        "confidence": 0.82,
                    }
                )

        return frame, events
