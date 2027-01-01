"""
Lazy On-Demand Local Speech Transcription Engine (WhisperX / faster-whisper).

Designed for Windows 11 / Intel i5 / 12 GB RAM:
  - Never loads heavy models at startup (lazy load on first transcription request).
  - Prefers CPU int8 inference (`faster-whisper` MIT or `whisperx` BSD-4-Clause).
  - Strictly reports honest unavailability if neither package is installed
    (never fabricates transcripts or fake confidence scores).
"""

from __future__ import annotations

import importlib.util
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def has_speech_energy(pcm_int16: bytes, rms_threshold: float = 0.012) -> Tuple[bool, float]:
    """Fast zero-dependency CPU VAD pre-filter (drops pure silence before Whisper)."""
    if not pcm_int16 or len(pcm_int16) < 4:
        return False, 0.0
    samples = np.frombuffer(pcm_int16, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return False, 0.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    return rms >= rms_threshold, round(rms, 4)


class LocalAudioEngine:
    def __init__(self, model_size: str = "tiny", compute_type: str = "int8"):
        self.model_size = model_size
        self.compute_type = compute_type
        self._model: Any = None
        self._backend: Optional[str] = None
        self._lock = threading.Lock()

    def status(self) -> Dict[str, Any]:
        has_fw = importlib.util.find_spec("faster_whisper") is not None
        has_wx = importlib.util.find_spec("whisperx") is not None
        has_pyannote = importlib.util.find_spec("pyannote") is not None
        return {
            "available": bool(has_fw or has_wx),
            "faster_whisper_installed": has_fw,
            "whisperx_installed": has_wx,
            "pyannote_installed": has_pyannote,
            "loaded_backend": self._backend,
            "model_size": self.model_size,
            "compute_type": self.compute_type,
            "install_hint": "pip install faster-whisper" if not (has_fw or has_wx) else "",
        }

    def _ensure_loaded(self) -> str:
        with self._lock:
            if self._model is not None and self._backend:
                return self._backend
            if importlib.util.find_spec("faster_whisper") is not None:
                from faster_whisper import WhisperModel  # type: ignore

                self._model = WhisperModel(self.model_size, device="cpu", compute_type=self.compute_type)
                self._backend = "faster-whisper"
                return self._backend
            if importlib.util.find_spec("whisperx") is not None:
                import whisperx  # type: ignore

                self._model = whisperx.load_model(self.model_size, device="cpu", compute_type=self.compute_type)
                self._backend = "whisperx"
                return self._backend
            raise RuntimeError(
                "Local transcription engine not installed. Install with: pip install faster-whisper"
            )

    def transcribe_file(self, audio_path: str, language: Optional[str] = None) -> Dict[str, Any]:
        if not os.path.isfile(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        backend = self._ensure_loaded()
        turns: List[Dict[str, Any]] = []
        words: List[Dict[str, Any]] = []

        if backend == "faster-whisper":
            segments, info = self._model.transcribe(
                audio_path,
                language=language or None,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 450},
            )
            detected_lang = getattr(info, "language", language or "unknown")
            for seg in segments:
                text = (seg.text or "").strip()
                if not text:
                    continue
                turns.append(
                    {
                        "speaker": "Speaker A",
                        "text": text,
                        "start_sec": round(float(seg.start), 3),
                        "end_sec": round(float(seg.end), 3),
                        "language": detected_lang,
                    }
                )
                for w in getattr(seg, "words", None) or []:
                    words.append(
                        {
                            "word": (w.word or "").strip(),
                            "start_sec": round(float(w.start), 3),
                            "end_sec": round(float(w.end), 3),
                            "probability": round(float(getattr(w, "probability", 0.0)), 3),
                        }
                    )
            return {
                "backend": backend,
                "language": detected_lang,
                "turns": turns,
                "words": words,
            }

        # whisperx path
        import whisperx  # type: ignore

        audio = whisperx.load_audio(audio_path)
        res = self._model.transcribe(audio, batch_size=4, language=language or None)
        detected_lang = res.get("language", language or "unknown")
        for seg in res.get("segments", []):
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            turns.append(
                {
                    "speaker": str(seg.get("speaker") or "Speaker A"),
                    "text": text,
                    "start_sec": round(float(seg.get("start", 0.0)), 3),
                    "end_sec": round(float(seg.get("end", 0.0)), 3),
                    "language": detected_lang,
                }
            )
        return {
            "backend": backend,
            "language": detected_lang,
            "turns": turns,
            "words": words,
        }
