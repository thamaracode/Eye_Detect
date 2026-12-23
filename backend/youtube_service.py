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
import shutil
import subprocess
import time
from typing import Any, Callable, Dict, Generator, Optional, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
import yt_dlp

from .gaze_engine import GazeConfig, GazeEngine
from .hud_renderer import render_gaze_overlay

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
        score = (within, is_https, is_mp4, has_audio, h if within else -h)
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
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(clean_url, download=False)

    stream_url, src_w, src_h, _ = _pick_stream_format(info, max_height=720)

    scale = min(1.0, max_width / float(max(src_w, 1)))
    out_w = max(2, int(round(src_w * scale)) & ~1)
    out_h = max(2, int(round(src_h * scale)) & ~1)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg_exe, "-loglevel", "error"]
    if start_sec > 0:
        cmd += ["-ss", f"{float(start_sec):.2f}"]
    cmd += [
        "-i", stream_url,
        "-vf", f"fps={target_fps},scale={out_w}:{out_h}",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-",
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=out_w * out_h * 3 * 2)
    engine = GazeEngine(config=config)
    frame_bytes = out_w * out_h * 3
    frame_idx = 0
    t0 = time.monotonic()

    try:
        while True:
            if proc.stdout is None:
                break
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break

            frame = np.frombuffer(raw, dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
            ts_ms = int((frame_idx / float(target_fps)) * 1000.0)
            faces = engine.process_frame(frame, ts_ms)
            rendered = render_gaze_overlay(frame, faces, config)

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
        engine.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
