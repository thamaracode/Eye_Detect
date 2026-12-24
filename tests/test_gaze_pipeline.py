import math
import os
import tempfile
import unittest

import cv2
import numpy as np

from backend.gaze_engine import GazeEngine, TrackedFaceGaze, project_gaze
from backend.object_detector import _ray_aabb_intersect
from backend.video_processor import _VideoEncoder


class ProjectionTests(unittest.TestCase):
    def test_camera_direction_projects_to_center(self):
        width, height = 1280, 720
        ox, oy = 920, 240
        focal = 0.9 * max(width, height)
        gaze = np.array([-(ox - width / 2) / focal, (oy - height / 2) / focal, 1.0])
        gaze /= np.linalg.norm(gaze)
        dx, dy, alignment = project_gaze(gaze, (ox, oy), width, height)
        self.assertAlmostEqual(dx, 0)
        self.assertAlmostEqual(dy, 0)
        self.assertAlmostEqual(alignment, 1)

    def test_rightward_gaze_and_box(self):
        dx, dy, _ = project_gaze((0.5, 0, math.sqrt(0.75)), (640, 360), 1280, 720)
        self.assertGreater(dx, 0)
        self.assertAlmostEqual(dy, 0)
        hit = _ray_aabb_intersect(0, 10, 1, 0, (20, 5, 40, 15), 1)
        self.assertIsNotNone(hit)
        self.assertIsNone(_ray_aabb_intersect(0, 20, 1, 0, (20, 5, 40, 15), 1))

    def test_track_cannot_match_twice_in_one_frame(self):
        engine = GazeEngine.__new__(GazeEngine)
        from backend.gaze_engine import GazeConfig
        engine.config = GazeConfig()
        engine._tracks = {}
        engine._next_track_id = 1
        first = engine._match_track(np.array([10.0, 10.0]), 20)
        second = engine._match_track(np.array([11.0, 10.0]), 20, {first.track_id})
        self.assertNotEqual(first.track_id, second.track_id)

    def test_intermediate_frame_tracks_translation(self):
        rng = np.random.default_rng(4)
        prev = rng.integers(0, 256, (120, 160), dtype=np.uint8)
        moved = cv2.warpAffine(prev, np.float32([[1, 0, 3], [0, 1, 2]]), (160, 120))
        face = TrackedFaceGaze(
            track_id=1, left_eye=(55, 43), right_eye=(76, 43), eye_mid=(65, 43),
            face_center=(65, 55), face_bbox=(30, 20, 100, 90), iod_px=21,
            cm_per_px=0.3, gaze_3d=(0, 0, 1), yaw_deg=0, pitch_deg=0,
            blink_score=0, eye_crop_box=(42, 33, 88, 54))
        engine = GazeEngine.__new__(GazeEngine)
        engine._flow_gray, engine._flow_faces = prev, [face]
        result = engine._intermediate_faces(moved, 160, 120)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result[0].face_center[0], 68, delta=0.5)
        self.assertAlmostEqual(result[0].face_center[1], 57, delta=0.5)


class EncoderTests(unittest.TestCase):
    def test_silent_source_encodes_all_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "source.mp4")
            output = os.path.join(folder, "output.mp4")
            writer = cv2.VideoWriter(source, cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
            self.assertTrue(writer.isOpened())
            frames = [np.full((48, 64, 3), i * 35, dtype=np.uint8) for i in range(5)]
            for frame in frames:
                writer.write(frame)
            writer.release()
            encoder = _VideoEncoder(output, source, 64, 48, 25)
            for frame in frames:
                encoder.write(frame)
            encoder.finish(True)
            cap = cv2.VideoCapture(output)
            self.assertTrue(cap.isOpened())
            self.assertEqual(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(frames))
            cap.release()
            self.assertFalse(os.path.exists(output + ".partial.mp4"))


if __name__ == "__main__":
    unittest.main()
