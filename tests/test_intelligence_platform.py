import os
import tempfile
import unittest

from backend.conversation import analyze_conversation
from backend.database import SessionStore
from backend.intelligence import compute_baseline_deviations


class HumanIntelligenceTests(unittest.TestCase):
    def test_session_store_enforces_consent_and_crud(self):
        with tempfile.TemporaryDirectory() as td:
            store = SessionStore(os.path.join(td, "test_sessions.db"))
            with self.assertRaises(ValueError):
                store.save_session("s0", "No Consent", "webcam", 10.0, False, {}, [], [], [])

            saved = store.save_session(
                "s1",
                "Interview Test",
                "webcam_mic_live",
                12.5,
                True,
                {"turns": 2},
                [{"speaker": "Speaker A", "text": "Hello", "start_sec": 0.0, "end_sec": 1.0}],
                [],
                [],
            )
            self.assertEqual(saved["session_id"], "s1")
            listed = store.list_sessions()
            self.assertEqual(len(listed), 1)
            fetched = store.get_session("s1")
            self.assertIsNotNone(fetched)
            self.assertTrue(fetched["consent_given"])
            self.assertTrue(store.delete_session("s1"))
            self.assertEqual(len(store.list_sessions()), 0)

    def test_conversation_detects_category_a_and_b_and_metrics(self):
        turns = [
            {"speaker": "Speaker A", "text": "Did you arrive at the office early?", "start_sec": 0.0, "end_sec": 2.0},
            {"speaker": "Speaker B", "text": "I arrived at the office at 9am with two reports.", "start_sec": 2.5, "end_sec": 5.5},
            {"speaker": "Speaker B", "text": "Actually I arrived at the office at 11am with two reports.", "start_sec": 8.0, "end_sec": 11.0},
            {"speaker": "Speaker B", "text": "I never met the client at the office yesterday.", "start_sec": 12.0, "end_sec": 14.5},
            {"speaker": "Speaker B", "text": "I met the client at the office yesterday afternoon.", "start_sec": 15.0, "end_sec": 17.5},
        ]
        res = analyze_conversation(turns)
        metrics = res["metrics"]
        self.assertEqual(metrics["total_turns"], 5)
        self.assertEqual(metrics["questions_count"], 1)
        self.assertGreaterEqual(metrics["long_pauses_count"], 1)
        cats = {f["category"] for f in res["findings"]}
        self.assertIn("A", cats)
        self.assertIn("B", cats)

    def test_personal_baseline_detects_deviation(self):
        events = []
        # 0..10s calm baseline near 0 deg yaw, locked
        for i in range(12):
            events.append({"t_sec": i * 0.8, "subject_id": "P1", "yaw_deg": 2.0, "pitch_deg": 1.0, "is_locked": True})
        # 11..18s strong gaze shift away from personal baseline
        for i in range(12, 24):
            events.append({"t_sec": i * 0.8, "subject_id": "P1", "yaw_deg": 32.0, "pitch_deg": 18.0, "is_locked": False})
        res = compute_baseline_deviations(events, baseline_window_sec=10.0)
        self.assertTrue(res["baseline_established"])
        self.assertGreaterEqual(len(res["deviations"]), 1)


if __name__ == "__main__":
    unittest.main()
