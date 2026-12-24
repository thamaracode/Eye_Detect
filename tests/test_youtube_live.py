import asyncio
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from backend.app import youtube_live_stream
from backend.youtube_service import _pick_stream_format, _video_only_formats, _stream_error
import io


class LiveStreamTests(unittest.TestCase):
    def request(self):
        return youtube_live_stream(
            url="https://www.youtube.com/watch?v=example123", start_sec=0,
            max_faces=4, smoothing=0.5, eye_sensitivity=1.2, glow_intensity=0.9,
            beam_style="astra", show_all_faces=True, show_eye_inset=True,
            show_hud=True, show_depth_rings=True, show_reticle=True,
            enable_objects=False, show_heatmap=False,
        )

    def test_first_frame_is_checked_and_stream_is_closed(self):
        closed = []
        def frames(**kwargs):
            try:
                self.assertFalse(kwargs["config"].enable_objects)
                yield b"first"
                yield b"second"
            finally:
                closed.append(True)
        with patch("backend.app.stream_youtube_gaze_mjpeg", frames):
            response = self.request()
            async def collect():
                return [part async for part in response.body_iterator]
            self.assertEqual(asyncio.run(collect()), [b"first", b"second"])
        self.assertEqual(closed, [True])

    def test_startup_failure_returns_502(self):
        def failing(**kwargs):
            raise RuntimeError("Decoder unavailable")
            yield b""
        with patch("backend.app.stream_youtube_gaze_mjpeg", failing):
            with self.assertRaises(HTTPException) as error:
                self.request()
        self.assertEqual(error.exception.status_code, 502)
        self.assertIn("Decoder unavailable", error.exception.detail)

    def test_live_prefers_video_only(self):
        info = {"formats": [
            {"url": "https://example.com/mux", "protocol": "https", "vcodec": "avc1",
             "acodec": "aac", "ext": "mp4", "width": 1280, "height": 720},
            {"url": "https://example.com/video", "protocol": "https", "vcodec": "avc1",
             "acodec": "none", "ext": "mp4", "width": 1280, "height": 720},
        ]}
        self.assertEqual(_pick_stream_format(info)[0], "https://example.com/video")

    def test_native_formats_exclude_audio_and_errors_hide_urls(self):
        info = {"formats": [
            {"format_id": "mux", "url": "https://example.com/mux", "protocol": "https",
             "vcodec": "avc1", "acodec": "aac", "width": 1280, "height": 720},
            {"format_id": "video", "url": "https://example.com/video", "protocol": "https",
             "vcodec": "avc1", "acodec": "none", "width": 1280, "height": 720},
        ]}
        self.assertEqual([f["format_id"] for f in _video_only_formats(info)], ["video"])
        message = _stream_error([io.BytesIO(b"403 Forbidden https://example.com/signed?sig=secret")])
        self.assertIn("403", message)
        self.assertNotIn("secret", message)


if __name__ == "__main__":
    unittest.main()
