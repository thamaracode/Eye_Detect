"""
Streaming JSON-lines CLI worker invoked by the Rust/Axum server (rust-backend)
for MediaPipe LiteRT inference, video rendering, and YouTube live MJPEG streaming.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Ensure repo root is importable
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.gaze_engine import GazeConfig, ensure_model
from backend.object_detector import ensure_object_model
from backend.video_processor import process_video
from backend.youtube_service import (
    download_youtube_clip,
    get_youtube_info,
    stream_youtube_gaze_mjpeg,
)


def _emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _cfg_from_dict(d: dict) -> GazeConfig:
    return GazeConfig(
        max_faces=max(1, min(12, int(d.get("max_faces", 10)))),
        smoothing=max(0.0, min(0.9, float(d.get("smoothing", 0.55)))),
        eye_sensitivity=max(0.3, min(2.0, float(d.get("eye_sensitivity", 1.15)))),
        glow_intensity=max(0.2, min(2.0, float(d.get("glow_intensity", 0.9)))),
        beam_style=str(d.get("beam_style", "astra")),
        show_all_faces=bool(d.get("show_all_faces", True)),
        show_eye_inset=bool(d.get("show_eye_inset", True)),
        show_hud=bool(d.get("show_hud", True)),
        show_depth_rings=bool(d.get("show_depth_rings", True)),
        show_reticle=bool(d.get("show_reticle", True)),
        enable_objects=bool(d.get("enable_objects", True)),
        show_heatmap=bool(d.get("show_heatmap", False)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="GAZE 3D MediaPipe CLI Worker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze")
    p_an.add_argument("--input", required=True)
    p_an.add_argument("--output", required=True)
    p_an.add_argument("--config-json", required=True)

    p_yi = sub.add_parser("youtube-info")
    p_yi.add_argument("--url", required=True)

    p_ya = sub.add_parser("youtube-analyze")
    p_ya.add_argument("--url", required=True)
    p_ya.add_argument("--start-sec", type=float, default=0.0)
    p_ya.add_argument("--duration-sec", type=float, default=30.0)
    p_ya.add_argument("--download-path", required=True)
    p_ya.add_argument("--output", required=True)
    p_ya.add_argument("--config-json", required=True)

    p_yl = sub.add_parser("youtube-live")
    p_yl.add_argument("--url", required=True)
    p_yl.add_argument("--start-sec", type=float, default=0.0)
    p_yl.add_argument("--config-json", required=True)

    sub.add_parser("ensure-models")

    args = parser.parse_args()

    try:
        if args.cmd == "ensure-models":
            ensure_model()
            ensure_object_model()
            _emit({"ok": True})
            return 0

        if args.cmd == "youtube-info":
            info = get_youtube_info(args.url)
            _emit({"ok": True, "info": info})
            return 0

        if args.cmd == "analyze":
            raw_cfg = json.loads(args.config_json)
            cfg = _cfg_from_dict(raw_cfg)
            max_dim = max(480, min(1920, int(raw_cfg.get("max_dimension", 1280))))

            def on_prog(cur: int, total: int, stage: str) -> None:
                pct = min(99.0, (cur / max(1, total)) * 92.0) if stage == "analyzing" else (96.0 if stage == "encoding" else 100.0)
                _emit({"type": "progress", "frame": cur, "total_frames": total, "stage": stage, "progress": round(pct, 1)})

            stats = process_video(args.input, args.output, config=cfg, max_dimension=max_dim, progress_cb=on_prog)
            _emit({"type": "done", "stats": stats})
            return 0

        if args.cmd == "youtube-analyze":
            raw_cfg = json.loads(args.config_json)
            cfg = _cfg_from_dict(raw_cfg)
            max_dim = max(480, min(1920, int(raw_cfg.get("max_dimension", 720))))
            dur = args.duration_sec if args.duration_sec and args.duration_sec > 0 else None

            def on_dl(dl_pct: float, _stage: str) -> None:
                _emit({"type": "progress", "frame": 0, "total_frames": 0, "stage": "downloading", "progress": round(dl_pct * 0.25, 1)})

            def on_proc(cur: int, total: int, stage: str) -> None:
                pct = (25.0 + (cur / max(1, total)) * 67.0) if stage == "analyzing" else (96.0 if stage == "encoding" else 100.0)
                _emit({"type": "progress", "frame": cur, "total_frames": total, "stage": stage, "progress": round(min(99.5, pct), 1)})

            dl_path, meta = download_youtube_clip(
                url=args.url,
                output_path=args.download_path,
                start_sec=max(0.0, args.start_sec),
                duration_sec=dur,
                max_height=min(1080, max(480, max_dim)),
                progress_cb=on_dl,
            )
            _emit({"type": "meta", "filename": f"{meta.get('title', 'youtube_video')}.mp4", "input_path": dl_path})
            stats = process_video(dl_path, args.output, config=cfg, max_dimension=max_dim, progress_cb=on_proc)
            _emit({"type": "done", "stats": stats})
            return 0

        if args.cmd == "youtube-live":
            raw_cfg = json.loads(args.config_json)
            cfg = _cfg_from_dict(raw_cfg)
            out = sys.stdout.buffer
            for chunk in stream_youtube_gaze_mjpeg(
                url=args.url,
                config=cfg,
                start_sec=max(0.0, args.start_sec),
                max_width=854,
                target_fps=15,
            ):
                out.write(chunk)
                out.flush()
            return 0
    except Exception as exc:
        _emit({"type": "error", "ok": False, "error": str(exc)})
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
