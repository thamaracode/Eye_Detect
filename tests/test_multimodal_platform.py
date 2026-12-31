import time
import unittest

from backend.audio_engine import LocalAudioEngine
from backend.event_bus import MultimodalEventBus, SpeakerPersonLinker
from backend.facial_action_units import FacialActionUnitTracker, extract_action_units


class MultimodalPlatformTests(unittest.TestCase):
    def test_facs_au_extraction_and_asymmetry(self):
        blends = {
            "browInnerUp": 0.6,
            "mouthSmileLeft": 0.8,
            "mouthSmileRight": 0.3,
            "jawOpen": 0.5,
            "mouthFunnel": 0.3,
        }
        frame = extract_action_units(blends, timestamp=12.5, person_id="person_01")
        self.assertAlmostEqual(frame.intensities["AU01"], 3.0, places=2)
        self.assertIn("AU01", frame.active_aus)
        self.assertIn("AU12", frame.active_aus)
        self.assertIn("AU12", frame.asymmetries)
        self.assertGreater(frame.speech_mouth_activity, 0.4)

    def test_facs_au_temporal_onset_and_offset(self):
        tracker = FacialActionUnitTracker(onset_threshold=1.5, offset_threshold=0.8)
        _, ev1 = tracker.update("person_01", {"browInnerUp": 0.05}, timestamp=1.0)
        self.assertEqual(ev1, [])

        _, ev2 = tracker.update("person_01", {"browInnerUp": 0.65}, timestamp=2.0)
        self.assertTrue(any(e["event"] == "au_onset" and e["measurements"]["au"] == "AU01" for e in ev2))

        _, ev3 = tracker.update("person_01", {"browInnerUp": 0.05}, timestamp=3.5)
        offsets = [e for e in ev3 if e["event"] == "au_offset" and e["measurements"]["au"] == "AU01"]
        self.assertEqual(len(offsets), 1)
        self.assertAlmostEqual(offsets[0]["measurements"]["duration_sec"], 1.5, places=2)

    def test_event_bus_canonical_schema_and_filtering(self):
        bus = MultimodalEventBus(max_events=100)
        ev = bus.publish(
            module="eye_tracking",
            event="gaze_direction_changed",
            person_id="person_02",
            measurements={"yaw_deg": 18.4, "pitch_deg": -4.2},
            confidence=0.92,
            timestamp=100.0,
        )
        self.assertEqual(set(ev.keys()), {"timestamp", "person_id", "module", "event", "measurements", "confidence"})
        bus.publish(module="conversation", event="speech_turn", person_id="Speaker A", timestamp=101.0)
        eye_only = bus.query(module="eye_tracking")
        self.assertEqual(len(eye_only), 1)
        self.assertEqual(eye_only[0]["person_id"], "person_02")

    def test_speaker_person_linker_overlap_and_manual_override(self):
        linker = SpeakerPersonLinker()
        turns = [{"speaker": "Speaker A", "start_sec": 1.0, "end_sec": 3.0}]
        samples = [
            {"person_id": "person_01", "t_sec": 1.5, "speech_mouth_activity": 0.62},
            {"person_id": "person_01", "t_sec": 2.2, "speech_mouth_activity": 0.54},
            {"person_id": "person_02", "t_sec": 1.5, "speech_mouth_activity": 0.03},
            {"person_id": "person_02", "t_sec": 2.2, "speech_mouth_activity": 0.02},
        ]
        res = linker.associate(turns, samples)
        self.assertEqual(res[0]["person_id"], "person_01")
        self.assertEqual(res[0]["method"], "au25_au26_temporal_overlap")
        self.assertGreater(res[0]["confidence"], 0.7)

        linker.set_manual_override("Speaker A", "person_02")
        over = linker.associate(turns, samples)
        self.assertEqual(over[0]["person_id"], "person_02")
        self.assertEqual(over[0]["method"], "manual_override")
        self.assertEqual(over[0]["confidence"], 1.0)

    def test_audio_engine_honest_status(self):
        eng = LocalAudioEngine()
        st = eng.status()
        self.assertIn("available", st)
        self.assertIsNone(st["loaded_backend"])

    def test_au_and_event_bus_throughput_benchmark(self):
        tracker = FacialActionUnitTracker()
        bus = MultimodalEventBus(max_events=2000)
        blends = {"browInnerUp": 0.5, "mouthSmileLeft": 0.4, "mouthSmileRight": 0.45, "jawOpen": 0.35}
        t0 = time.perf_counter()
        for i in range(1000):
            frame, evs = tracker.update("person_01", blends, timestamp=i * 0.033)
            for e in evs:
                bus.publish_raw(e)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # 1,000 frames of FACS AU + EventBus should complete in well under 150 ms on i5 CPU
        self.assertLess(elapsed_ms, 500.0)


if __name__ == "__main__":
    unittest.main()
