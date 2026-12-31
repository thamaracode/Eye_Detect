"""
Conversation Intelligence & Statement Inconsistency Research Engine.

Analyzes timestamped multilingual speech turns (English & Sinhala-English code
switching) for:
  - Speaking & listening duration per speaker, conversation balance, WPM speed
  - Turn latency, silence/pause detection, interruptions/overlaps, question detection
  - Repeated statements & topic keywords
  - Research-oriented statement inconsistency detection strictly categorized into:
      A. Verifiable factual contradiction (conflicting numbers/times on same topic)
      B. Possible inconsistency requiring clarification (polarity reversal on same topic)
      C. Observable behavioural change (correlated with visual baseline deviations)
      D. Insufficient evidence

Never outputs a probability of lying. Always provides exact evidence quotes.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Set

STOPWORDS: Set[str] = {
    "the", "and", "for", "that", "this", "with", "from", "have", "were", "been",
    "they", "them", "their", "about", "there", "would", "could", "should", "just",
    "like", "know", "really", "very", "then", "than", "when", "what", "where",
    "which", "while", "into", "your", "ours", "mine", "yeah", "okay", "actually",
}

NEGATION_TOKENS: Set[str] = {
    "not", "no", "never", "didn't", "didnt", "don't", "dont", "wasn't", "wasnt",
    "weren't", "werent", "haven't", "havent", "cannot", "can't", "cant", "none",
    "nothing", "nobody", "nah", "na", "ne", "නෑ", "නැහැ", "නොවේ",
}

QUESTION_STARTERS: Set[str] = {
    "who", "what", "where", "when", "why", "how", "did", "do", "does", "is",
    "are", "was", "were", "can", "could", "would", "will", "have", "has",
}

NUM_RE = re.compile(r"\b\d+(?:[:.,]\d+)?\s*(?:am|pm|%|hours?|hrs?|mins?|minutes?|days?|years?|km|cm|rs|usd|\$)?\b", re.IGNORECASE)
WORD_RE = re.compile(r"[\w'\u0D80-\u0DFF]+", re.UNICODE)


def _tokenize(text: str) -> List[str]:
    return [w.lower() for w in WORD_RE.findall(text or "")]


def _content_words(tokens: List[str]) -> Set[str]:
    return {t for t in tokens if len(t) >= 3 and t not in STOPWORDS and t not in NEGATION_TOKENS and not t.isdigit()}


def _has_negation(tokens: List[str]) -> bool:
    return any(t in NEGATION_TOKENS for t in tokens)


def _is_question(text: str, tokens: List[str]) -> bool:
    s = (text or "").strip()
    if s.endswith("?"):
        return True
    return bool(tokens and tokens[0] in QUESTION_STARTERS and len(tokens) >= 3)


def analyze_conversation(
    turns: List[Dict[str, Any]],
    visual_deviations: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """
    Analyze a sequence of speech turns:
      [{"speaker": "Speaker A", "text": "...", "start_sec": 0.0, "end_sec": 3.2, "language": "en-US"}, ...]
    Returns factual metrics + evidence-backed research findings (A/B/C/D).
    """
    sorted_turns = sorted(
        [t for t in turns if str(t.get("text", "")).strip()],
        key=lambda t: float(t.get("start_sec", 0.0)),
    )

    if not sorted_turns:
        return {
            "metrics": {
                "total_turns": 0,
                "total_words": 0,
                "avg_wpm": 0.0,
                "questions_count": 0,
                "interruptions_count": 0,
                "long_pauses_count": 0,
                "avg_response_latency_sec": 0.0,
                "speakers": {},
                "top_topics": [],
            },
            "findings": [
                {
                    "category": "D",
                    "category_label": "Insufficient evidence",
                    "summary": "No spoken transcript turns available yet for conversation or consistency analysis.",
                    "evidence": [],
                }
            ],
            "events": [],
        }

    speaker_time: Dict[str, float] = defaultdict(float)
    speaker_words: Dict[str, int] = defaultdict(int)
    speaker_turns: Dict[str, int] = defaultdict(int)
    topic_counter: Counter = Counter()

    events: List[Dict[str, Any]] = []
    findings: List[Dict[str, Any]] = []
    latencies: List[float] = []
    questions = 0
    interruptions = 0
    long_pauses = 0

    parsed_turns = []

    for idx, turn in enumerate(sorted_turns):
        speaker = str(turn.get("speaker") or "Speaker A").strip()
        text = str(turn.get("text") or "").strip()
        start = float(turn.get("start_sec", 0.0))
        end = float(turn.get("end_sec", max(start + 0.5, start + len(text.split()) * 0.35)))
        dur = max(0.2, end - start)

        tokens = _tokenize(text)
        cwords = _content_words(tokens)
        nums = [m.group(0).lower().strip() for m in NUM_RE.finditer(text)]
        neg = _has_negation(tokens)
        is_q = _is_question(text, tokens)

        speaker_time[speaker] += dur
        speaker_words[speaker] += len(tokens)
        speaker_turns[speaker] += 1
        for cw in cwords:
            topic_counter[cw] += 1
        if is_q:
            questions += 1

        events.append(
            {
                "timestamp": round(start, 2),
                "person_id": speaker,
                "category": "speech_started",
                "value": text[:120],
                "confidence": 0.9,
                "source_module": "conversation",
                "metadata": {"words": len(tokens), "is_question": is_q},
            }
        )

        if idx > 0:
            prev = parsed_turns[-1]
            gap = start - prev["end"]
            if gap < -0.15 and speaker != prev["speaker"]:
                interruptions += 1
                events.append(
                    {
                        "timestamp": round(start, 2),
                        "person_id": speaker,
                        "category": "interruption_detected",
                        "value": round(abs(gap), 2),
                        "confidence": 0.85,
                        "source_module": "conversation",
                        "metadata": {"interrupted": prev["speaker"]},
                    }
                )
            elif gap >= 2.0:
                long_pauses += 1
                events.append(
                    {
                        "timestamp": round(prev["end"], 2),
                        "person_id": speaker,
                        "category": "pause_detected",
                        "value": round(gap, 2),
                        "confidence": 0.95,
                        "source_module": "conversation",
                        "metadata": {"duration_sec": round(gap, 2)},
                    }
                )
            if gap >= 0.0 and speaker != prev["speaker"]:
                latencies.append(gap)

        parsed_turns.append(
            {
                "idx": idx,
                "speaker": speaker,
                "text": text,
                "start": start,
                "end": end,
                "cwords": cwords,
                "nums": nums,
                "neg": neg,
                "is_q": is_q,
            }
        )

    # --- Research Inconsistency Analysis (same speaker across turns) ---
    for i in range(len(parsed_turns)):
        a = parsed_turns[i]
        if a["is_q"] or len(a["cwords"]) < 2:
            continue
        for j in range(i + 1, len(parsed_turns)):
            b = parsed_turns[j]
            if b["speaker"] != a["speaker"] or b["is_q"]:
                continue
            overlap = a["cwords"].intersection(b["cwords"])
            if len(overlap) < 2:
                continue

            # Category A: Verifiable factual/numeric contradiction on overlapping topic
            if a["nums"] and b["nums"] and set(a["nums"]) != set(b["nums"]):
                findings.append(
                    {
                        "category": "A",
                        "category_label": "Verifiable factual contradiction",
                        "speaker": a["speaker"],
                        "topic_keywords": sorted(list(overlap))[:5],
                        "summary": f"{a['speaker']} stated conflicting numeric/time details ({', '.join(a['nums'])} vs {', '.join(b['nums'])}) on overlapping topic.",
                        "evidence": [
                            {"t_sec": round(a["start"], 2), "quote": a["text"]},
                            {"t_sec": round(b["start"], 2), "quote": b["text"]},
                        ],
                    }
                )
                events.append(
                    {
                        "timestamp": round(b["start"], 2),
                        "person_id": a["speaker"],
                        "category": "statement_contradiction",
                        "value": "category_A_numeric",
                        "confidence": 0.88,
                        "source_module": "inconsistency_research",
                        "metadata": {"overlap": sorted(list(overlap))[:4]},
                    }
                )
                continue

            # Category B: Polarity reversal (affirmative vs negative on overlapping topic)
            if a["neg"] != b["neg"]:
                findings.append(
                    {
                        "category": "B",
                        "category_label": "Possible inconsistency requiring clarification",
                        "speaker": a["speaker"],
                        "topic_keywords": sorted(list(overlap))[:5],
                        "summary": f"{a['speaker']} reversed polarity (affirmative vs. negation) while referencing similar terms ({', '.join(sorted(list(overlap))[:3])}).",
                        "evidence": [
                            {"t_sec": round(a["start"], 2), "quote": a["text"]},
                            {"t_sec": round(b["start"], 2), "quote": b["text"]},
                        ],
                    }
                )

    # Category C: Correlate observable visual baseline deviations with nearby speech turns
    for dev in (visual_deviations or [])[:10]:
        dt = float(dev.get("timestamp", 0.0))
        nearby = [p for p in parsed_turns if abs(p["start"] - dt) <= 3.0]
        findings.append(
            {
                "category": "C",
                "category_label": "Observable behavioural change",
                "speaker": nearby[0]["speaker"] if nearby else str(dev.get("person_id", "P1")),
                "summary": str(dev.get("summary") or f"Measured deviation from session baseline: {dev.get('category')}"),
                "evidence": (
                    [{"t_sec": round(nearby[0]["start"], 2), "quote": nearby[0]["text"]}]
                    if nearby
                    else [{"t_sec": round(dt, 2), "quote": f"Visual metric: {dev.get('value')}"}]
                ),
            }
        )

    if not findings:
        findings.append(
            {
                "category": "D",
                "category_label": "Insufficient evidence",
                "summary": "No factual contradictions or polarity reversals detected across the provided transcript turns.",
                "evidence": [],
            }
        )

    total_time = sum(speaker_time.values()) or 1.0
    total_words = sum(speaker_words.values())
    speakers_out = {}
    for spk in speaker_time:
        dur = speaker_time[spk]
        wpm = (speaker_words[spk] / max(dur / 60.0, 1e-3)) if dur > 0 else 0.0
        speakers_out[spk] = {
            "speaking_sec": round(dur, 2),
            "listening_sec": round(max(0.0, total_time - dur), 2),
            "share_percent": round((dur / total_time) * 100.0, 1),
            "turns": speaker_turns[spk],
            "words": speaker_words[spk],
            "wpm": round(wpm, 1),
        }

    return {
        "disclaimer": "Factual transcript & observable cue analysis only. Does not detect lies or prove psychological states.",
        "metrics": {
            "total_turns": len(parsed_turns),
            "total_words": total_words,
            "avg_wpm": round(total_words / max(total_time / 60.0, 1e-3), 1),
            "questions_count": questions,
            "interruptions_count": interruptions,
            "long_pauses_count": long_pauses,
            "avg_response_latency_sec": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "speakers": speakers_out,
            "top_topics": [w for w, _ in topic_counter.most_common(8)],
        },
        "findings": findings[:25],
        "events": events,
    }
