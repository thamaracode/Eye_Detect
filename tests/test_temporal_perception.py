import time
import unittest

from backend.temporal_perception import (
    GazeDynamicsAnalyzer,
    InteractionSequenceFuser,
    PersistentPersonTracker,
    TemporalSequenceDetector,
)


class TemporalPerceptionTests(unittest.TestCase):
    def test_persistent_tracker_recovers_id_after_occlusion(self):
        tracker = PersistentPersonTracker(max_occlusion_sec=5.0)
        # Person walks right across frames 0..3
        r0 = tracker.update([{"cx": 200, "cy": 200, "scale": 100, "confidence": 0.9}], timestamp=0.0)
        pid = r0[0]["person_id"]
        tracker.update([{"cx": 215, "cy": 200, "scale": 100, "confidence": 0.9}], timestamp=0.5)
        tracker.update([{"cx": 230, "cy": 200, "scale": 100, "confidence": 0.9}], timestamp=1.0)

        # Full occlusion for 1.5 seconds (0 detections)
        tracker.update([], timestamp=1.5)
        tracker.update([], timestamp=2.0)

        # Person reappears slightly further right -> MUST keep exact same ID with recovered=True!
        r_back = tracker.update([{"cx": 265, "cy": 202, "scale": 102, "confidence": 0.85}], timestamp=2.5)
        self.assertEqual(r_back[0]["person_id"], pid)
        self.assertTrue(r_back[0]["recovered"])
        self.assertEqual(tracker.total_recoveries, 1)

    def test_hungarian_assignment_prevents_swap_on_crossing_paths(self):
        tracker = PersistentPersonTracker(max_occlusion_sec=5.0)
        # Person A starts left moving right; Person B starts right moving left
        r0 = tracker.update(
            [
                {"cx": 100, "cy": 200, "scale": 90, "confidence": 0.95},
                {"cx": 300, "cy": 200, "scale": 90, "confidence": 0.95},
            ],
            timestamp=0.0,
        )
        id_a, id_b = r0[0]["person_id"], r0[1]["person_id"]
        # Step forward so Kalman learns opposite velocities (+100 px/s vs -100 px/s)
        tracker.update(
            [
                {"cx": 150, "cy": 200, "scale": 90, "confidence": 0.95},
                {"cx": 250, "cy": 200, "scale": 90, "confidence": 0.95},
            ],
            timestamp=0.5,
        )
        # After crossing: A is now at 255, B is now at 145
        r_cross = tracker.update(
            [
                {"cx": 145, "cy": 200, "scale": 90, "confidence": 0.95},
                {"cx": 255, "cy": 200, "scale": 90, "confidence": 0.95},
            ],
            timestamp=1.5,
        )
        by_x = {int(d["cx"]): d["person_id"] for d in r_cross}
        self.assertEqual(by_x[255], id_a)
        self.assertEqual(by_x[145], id_b)

    def test_ivt_gaze_dynamics_separates_fixations_and_saccades(self):
        gd = GazeDynamicsAnalyzer(fixation_vel_deg_s=30.0, saccade_vel_deg_s=100.0, min_fixation_sec=0.18)
        gd.update("person_01", 0.0, 0.0, timestamp=0.0, target="laptop")
        gd.update("person_01", 0.4, 0.2, timestamp=0.1, target="laptop")
        evs_fix = gd.update("person_01", 0.6, 0.3, timestamp=0.22, target="laptop")
        self.assertTrue(any(e["event"] == "fixation_established" for e in evs_fix))

        # Rapid 28-deg eye jump in 0.1s = 280 deg/s -> saccade + gaze transition
        evs_sac = gd.update("person_01", 28.6, 0.5, timestamp=0.32, target="person_02")
        self.assertTrue(any(e["event"] == "saccade_detected" for e in evs_sac))
        self.assertTrue(any(e["event"] == "gaze_transition" for e in evs_sac))

    def test_temporal_sequence_detects_head_turn_and_nod(self):
        det = TemporalSequenceDetector(window_sec=2.0)
        # Head turn right (+28 deg)
        turn_evs = []
        for i, yaw in enumerate([0, 6, 14, 22, 28]):
            turn_evs.extend(det.update("person_01", float(yaw), 0.0, 0.0, timestamp=i * 0.2))
        self.assertTrue(any(e["event"] == "head_turn_right" for e in turn_evs))

        # Head nod (up -> down -> up -> down)
        nod_evs = []
        for i, pitch in enumerate([0, -10, 4, -12, 3]):
            nod_evs.extend(det.update("person_02", 0.0, float(pitch), 0.0, timestamp=5.0 + i * 0.2))
        self.assertTrue(any(e["event"] == "head_nod" for e in nod_evs))

    def test_interaction_sequence_fuser_groups_connected_episodes(self):
        fuser = InteractionSequenceFuser(episode_gap_sec=4.0)
        events = [
            {"timestamp": 10.0, "person_id": "person_01", "module": "conversation", "event": "speech_turn"},
            {"timestamp": 11.2, "person_id": "person_01", "module": "head_kinematics", "event": "head_turn_right"},
            {"timestamp": 12.8, "person_id": "person_02", "module": "eye_tracking", "event": "fixation_established"},
            # 10s gap -> new episode
            {"timestamp": 25.0, "person_id": "person_02", "module": "conversation", "event": "speech_turn"},
        ]
        eps = fuser.build_episodes(events)
        self.assertEqual(len(eps), 2)
        self.assertEqual(eps[0]["event_count"], 3)
        self.assertEqual(eps[0]["participants"], ["person_01", "person_02"])
        self.assertIn("person_01:head_turn_right", eps[0]["sequence_summary"])

    def test_continuous_perception_latency_benchmark(self):
        tracker = PersistentPersonTracker()
        gd = GazeDynamicsAnalyzer()
        det = TemporalSequenceDetector()
        t0 = time.perf_counter()
        for i in range(500):
            ts = i * 0.033
            res = tracker.update([{"cx": 300 + i * 0.2, "cy": 200, "scale": 110, "confidence": 0.9}], timestamp=ts)
            pid = res[0]["person_id"]
            gd.update(pid, (i % 15) * 0.5, 0.0, timestamp=ts, target="screen")
            det.update(pid, (i % 10) * 1.0, 0.0, 0.0, timestamp=ts)
        ms_per_frame = ((time.perf_counter() - t0) * 1000.0) / 500.0
        self.assertLess(ms_per_frame, 2.0)


if __name__ == "__main__":
    unittest.main()
