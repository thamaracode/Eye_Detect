"""
YouTube Video Metadata, Clip Download & Instant Live 3D-Gaze Streaming Service.

Supports any YouTube URL (watch, shorts, youtu.be) using yt-dlp + bundled
imageio-ffmpeg so users can either:
  1. Watch Live Stream immediately (real-time 3D gaze MJPEG stream from any timestamp)
  2. Render & Watch HQ MP4 with original audio, interactive gaze timeline, and download
"""

from __future__ import annotations

import os
import re
import json
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Generator, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
import yt_dlp

from .gaze_engine import GazeConfig, GazeEngine
from .hud_renderer import render_gaze_overlay
from .analytics import SessionAnalytics
from .object_detector import SceneObjectDetector, associate_gaze_with_objects

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFMPEG_BIN_DIR = os.path.join(BASE_DIR, "bin")


def get_ffmpeg_dir_and_exe() -> Tuple[str, str]:
    """Ensure a standard 'ffmpeg.exe' exists so yt-dlp always detects it for partial downloads & muxing."""
    src_exe = imageio_ffmpeg.get_ffmpeg_exe()
    os.makedirs(FFMPEG_BIN_DIR, exist_ok=True)
    target_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    target_exe = os.path.join(FFMPEG_BIN_DIR, target_name)
    if not os.path.isfile(target_exe) or os.path.getsize(target_exe) != os.path.getsize(src_exe):
        shutil.copy2(src_exe, target_exe)
    if FFMPEG_BIN_DIR not in os.environ.get("PATH", ""):
        os.environ["PATH"] = FFMPEG_BIN_DIR + os.pathsep + os.environ.get("PATH", "")
    return FFMPEG_BIN_DIR, target_exe

YOUTUBE_RE = re.compile(
    r"^(https?://)?(www\.|m\.|music\.)?(youtube\.com/(watch\?v=|shorts/|live/|embed/)|youtu\.be/)[\w\-]+",
    re.IGNORECASE,
)


def is_youtube_url(url: str) -> bool:
    return bool(url and YOUTUBE_RE.match(url.strip()))


def _pick_stream_format(info: Dict[str, Any], max_height: int = 720) -> Tuple[str, int, int, float]:
    """Select the best direct HTTPS video stream URL (<= max_height) for live processing."""
    formats = info.get("formats") or []
    candidates = []
    for f in formats:
        url = f.get("url")
        vcodec = f.get("vcodec") or "none"
        proto = f.get("protocol") or ""
        if not url or vcodec == "none":
            continue
        if proto not in ("https", "http", "m3u8", "m3u8_native"):
            continue
        h = int(f.get("height") or 0)
        w = int(f.get("width") or 0)
        if h <= 0 or w <= 0:
            continue
        ext = f.get("ext") or ""
        acodec = f.get("acodec") or "none"
        # Prefer <= max_height, mp4/h264, https direct over m3u8
        within = 1 if h <= max_height else 0
        is_https = 1 if proto in ("https", "http") else 0
        is_mp4 = 1 if ext == "mp4" else 0
        has_audio = 1 if acodec != "none" else 0
        # Live processing needs video only. Prefer a video-only stream when
        # available to avoid transferring an unused audio track.
        score = (within, is_https, not has_audio, is_mp4, h if within else -h)
        candidates.append((score, url, w, h, float(f.get("fps") or 30.0)))

    if not candidates:
        fallback_url = info.get("url")
        if not fallback_url:
            raise RuntimeError("No playable video stream found for this YouTube URL.")
        return (
            fallback_url,
            int(info.get("width") or 1280),
            int(info.get("height") or 720),
            float(info.get("fps") or 30.0),
        )

    candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_url, w, h, fps = candidates[0]
    return best_url, w, h, fps


def _video_only_formats(info: Dict[str, Any], max_height: int = 720):
    """Rank downloadable video-only formats for the native streaming reader."""
    formats = []
    for fmt in info.get("formats") or []:
        height = int(fmt.get("height") or 0)
        width = int(fmt.get("width") or 0)
        if (not fmt.get("url") or not fmt.get("format_id") or not width or not height
                or (fmt.get("vcodec") or "none") == "none"
                or (fmt.get("acodec") or "none") != "none"
                or fmt.get("protocol") not in ("https", "http", "m3u8", "m3u8_native")):
            continue
        codec = str(fmt.get("vcodec") or "")
        score = (height <= max_height, height if height <= max_height else -height,
                 fmt.get("ext") == "mp4", codec.startswith(("avc1", "h264")))
        formats.append((score, fmt))
    formats.sort(key=lambda item: item[0], reverse=True)
    return [fmt for _, fmt in formats]


def _stream_error(logs):
    """Summarize failures without returning signed media URLs."""
    text = ""
    for log in logs:
        log.seek(0)
        text += log.read().decode("utf-8", "replace")
    if "403" in text or "Forbidden" in text:
        return "YouTube rejected the video stream (HTTP 403). Try a local video or retry later."
    if "timed out" in text.lower() or "timeout" in text.lower():
        return "The video connection timed out. Check your connection and retry."
    return "The video could not be decoded. Try a local video or retry later."


class _VideoPipe:
    """Feed yt-dlp's native video downloader into FFmpeg's decoder."""

    def __init__(self, info, fmt, width, height, fps, start_sec):
        self.logs = [tempfile.TemporaryFile(), tempfile.TemporaryFile()]
        self.download = None
        self.decode = None
        try:
            selected = dict(info)
            selected["formats"] = [fmt]
            selected.pop("requested_formats", None)
            selected.pop("requested_downloads", None)
            payload = json.dumps(yt_dlp.YoutubeDL.sanitize_info(selected)).encode("utf-8")
            cmd = [
                sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
                "--quiet", "--no-warnings", "--no-progress", "--no-part", "--fixup", "never",
                "--downloader", "native", "--http-chunk-size", "8M",
                "--socket-timeout", "15", "--retries", "2", "--fragment-retries", "2",
                "-f", "bestvideo", "-o", "-", "--load-info-json", "-",
            ]
            self.download = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=self.logs[0])
            self.download.stdin.write(payload)
            self.download.stdin.close()
            decode_cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", "pipe:0"]
            if start_sec > 0:
                decode_cmd += ["-ss", f"{float(start_sec):.2f}"]
            decode_cmd += [
                "-map", "0:v:0", "-an", "-sn", "-dn",
                "-vf", f"fps={fps},scale={width}:{height}",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
            ]
            self.decode = subprocess.Popen(decode_cmd, stdin=self.download.stdout,
                                           stdout=subprocess.PIPE, stderr=self.logs[1],
                                           bufsize=width * height * 3 * 2)
            self.download.stdout.close()
        except Exception:
            self.close()
            raise

    def read(self, size):
        return self.decode.stdout.read(size)

    def error(self):
        return _stream_error(self.logs)

    def close(self):
        for proc in (self.decode, self.download):
            if proc is None:
                continue
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            for stream in (proc.stdin, proc.stdout):
                if stream and not stream.closed:
                    stream.close()
        for log in self.logs:
            log.close()


def get_youtube_info(url: str) -> Dict[str, Any]:
    """Fetch YouTube video metadata (title, thumbnail, channel, duration) without downloading."""
    clean_url = url.strip()
    if not is_youtube_url(clean_url):
        raise ValueError("Please enter a valid YouTube URL (youtube.com/watch, youtu.be, or youtube.com/shorts).")

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "socket_timeout": 15,
        "retries": 2,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean_url, download=False)

    return {
        "id": info.get("id", ""),
        "title": info.get("title", "YouTube Video"),
        "uploader": info.get("uploader") or info.get("channel") or "",
        "duration": int(info.get("duration") or 0),
        "thumbnail": info.get("thumbnail") or "",
        "webpage_url": info.get("webpage_url") or clean_url,
        "width": int(info.get("width") or 1280),
        "height": int(info.get("height") or 720),
    }


def download_youtube_clip(
    url: str,
    output_path: str,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None,
    max_height: int = 720,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Download a YouTube video (or time-trimmed clip) to output_path as MP4 with audio."""
    clean_url = url.strip()
    if not is_youtube_url(clean_url):
        raise ValueError("Invalid YouTube URL.")

    ffmpeg_dir, _ = get_ffmpeg_dir_and_exe()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    stem = os.path.splitext(output_path)[0]
    outtmpl = stem + ".%(ext)s"

    def _hook(d: Dict[str, Any]) -> None:
        if not progress_cb:
            return
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes") or 0
            pct = (downloaded / total * 100.0) if total > 0 else 0.0
            progress_cb(min(99.0, pct), "downloading")
        elif d.get("status") == "finished":
            progress_cb(100.0, "downloading")

    fmt = (
        f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
        f"bestvideo[height<={max_height}]+bestaudio/"
        f"best[height<={max_height}]/best"
    )

    ydl_opts: Dict[str, Any] = {
        "format": fmt,
        "outtmpl": outtmpl,
        "merge_output_format": "mp4",
        "ffmpeg_location": ffmpeg_dir,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "progress_hooks": [_hook],
    }

    if start_sec > 0 or (duration_sec is not None and duration_sec > 0):
        s = max(0.0, float(start_sec))
        e = (s + float(duration_sec)) if (duration_sec and duration_sec > 0) else float("inf")
        ydl_opts["download_ranges"] = yt_dlp.utils.download_range_func(None, [(s, e)])
        ydl_opts["force_keyframes_at_cuts"] = True

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean_url, download=True)

    # Locate the resulting downloaded file
    final_path = stem + ".mp4"
    if not os.path.isfile(final_path):
        # Fallback: find any file matching stem.*
        parent = os.path.dirname(stem)
        base = os.path.basename(stem)
        for fname in os.listdir(parent):
            if fname.startswith(base + ".") and not fname.endswith(".part"):
                final_path = os.path.join(parent, fname)
                break

    if not os.path.isfile(final_path):
        raise RuntimeError("YouTube download completed but output file was not found.")

    meta = {
        "id": info.get("id", ""),
        "title": info.get("title", "YouTube Video"),
        "uploader": info.get("uploader") or info.get("channel") or "",
        "duration": int(info.get("duration") or 0),
    }
    return final_path, meta


def stream_youtube_gaze_mjpeg(
    url: str,
    config: GazeConfig,
    start_sec: float = 0.0,
    max_width: int = 854,
    target_fps: int = 15,
) -> Generator[bytes, None, None]:
    """
    Generator yielding multipart MJPEG frames with live 3D eye-gaze tracking
    directly from any YouTube URL — watch immediately without waiting for full render.
    """
    clean_url = url.strip()
    if not is_youtube_url(clean_url):
        raise ValueError("Invalid YouTube URL.")

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "socket_timeout": 15,
        "retries": 2,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean_url, download=False)

    formats = _video_only_formats(info, max_height=720)
    if not formats:
        raise RuntimeError("No compatible video-only stream is available. Try a local video.")
    pipe = None
    first_frame = None
    failure = "The video could not be decoded. Try a local video or retry later."
    engine = None
    objects = None
    frame_idx = 0

    try:
        # Some formats can be listed yet fail when downloaded. Try a small
        # number of alternatives before committing the HTTP response.
        for fmt in formats[:4]:
            src_w, src_h = int(fmt["width"]), int(fmt["height"])
            scale = min(1.0, max_width / float(src_w))
            out_w = max(2, int(round(src_w * scale)) & ~1)
            out_h = max(2, int(round(src_h * scale)) & ~1)
            frame_bytes = out_w * out_h * 3
            pipe = _VideoPipe(info, fmt, out_w, out_h, target_fps, start_sec)
            first_frame = pipe.read(frame_bytes)
            if len(first_frame) == frame_bytes:
                break
            failure = pipe.error()
            pipe.close()
            pipe = None
        if pipe is None or first_frame is None:
            raise RuntimeError(failure)
        analytics = SessionAnalytics(out_w, out_h) if config.show_heatmap else None
        engine = GazeEngine(config=config)
        objects = SceneObjectDetector() if config.enable_objects else None
        t0 = time.monotonic()
        while True:
            raw = first_frame if frame_idx == 0 else pipe.read(frame_bytes)
            if len(raw) < frame_bytes:
                break

            frame = np.frombuffer(raw, dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
            ts_ms = int((frame_idx / float(target_fps)) * 1000.0)
            faces = engine.process_frame(frame, ts_ms)
            detections = objects.detect(frame) if objects and faces else []
            if detections:
                associate_gaze_with_objects(faces, detections, out_w, out_h)
            if analytics:
                analytics.record_frame(frame_idx, frame_idx / float(target_fps), faces, record_event=False)
            base = analytics.render_heatmap_overlay(frame) if analytics else frame
            rendered = render_gaze_overlay(base, faces, config, objects=detections)

            # Live timestamp badge in bottom-right corner
            cur_sec = start_sec + (frame_idx / float(target_fps))
            mins, secs = divmod(int(cur_sec), 60)
            live_tag = f"LIVE 3D GAZE  {mins:02d}:{secs:02d}"
            cv2.putText(
                rendered,
                live_tag,
                (out_w - 152, out_h - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (140, 235, 255),
                1,
                cv2.LINE_AA,
            )

            ok, jpg = cv2.imencode(".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                payload = jpg.tobytes()
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(payload)).encode("ascii") + b"\r\n\r\n"
                    + payload
                    + b"\r\n"
                )

            frame_idx += 1
            # Gentle pacing so stream doesn't race ahead of real-time
            expected = frame_idx / float(target_fps)
            elapsed = time.monotonic() - t0
            if expected > elapsed:
                time.sleep(min(0.08, expected - elapsed))
    finally:
        if engine is not None:
            engine.close()
        if objects is not None:
            objects.close()
        if pipe is not None:
            pipe.close()
