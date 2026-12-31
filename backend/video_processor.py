"""
End-to-end Video Processing Pipeline:
- Reads any uploaded video frame-by-frame
- Runs GazeEngine + cinematic HUD overlay renderer
- Encodes browser-ready H.264 MP4 and muxes original audio via imageio-ffmpeg
- Produces gaze analytics & timeline summary JSON
"""

from __future__ import annotations

import base64
import math
import os
import subprocess
import tempfile
import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional

import cv2
import imageio_ffmpeg

from .analytics import SessionAnalytics
from .body_language import BodyLanguageEngine
from .gaze_engine import GazeConfig, GazeEngine
from .hud_renderer import render_gaze_overlay
from .object_detector import SceneObjectDetector, associate_gaze_with_objects


ProgressCallback = Callable[[int, int, str], None]


class _VideoEncoder:
    """Encode rendered frames once and mux the source audio in the same pass."""

    def __init__(self, output_path, source_path, width, height, fps):
        self.output_path = output_path
        self.partial_path = output_path + ".partial.mp4"
        self.log = tempfile.TemporaryFile()
        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s:v", f"{width}x{height}",
            "-r", str(fps), "-i", "pipe:0", "-i", source_path,
            "-map", "0:v:0", "-map", "1:a?", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart",
            self.partial_path,
        ]
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log)
        except Exception:
            self.log.close()
            raise

    def write(self, frame):
        self.proc.stdin.write(memoryview(frame).cast("B"))

    def finish(self, success):
        try:
            if success:
                self.proc.stdin.close()
                code = self.proc.wait()
                if code:
                    self.log.seek(0)
                    raise RuntimeError("FFmpeg encoding failed. " + self.log.read().decode("utf-8", "replace")[-700:])
                os.replace(self.partial_path, self.output_path)
            else:
                self.proc.kill()
                self.proc.wait()
                self.proc.stdin.close()
        finally:
            self.log.close()
            if os.path.isfile(self.partial_path):
                os.remove(self.partial_path)


def process_video(
    input_path: str,
    output_path: str,
    config: Optional[GazeConfig] = None,
    max_dimension: int = 1280,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """Process an uploaded video and return analytics metadata."""
    cfg = config or GazeConfig()
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Could not open uploaded video file.")

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0 or fps > 120:
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Optional proportional downscale for very high-res videos (keeps even dimensions for H.264)
    scale = 1.0
    if max_dimension > 0 and max(orig_w, orig_h) > max_dimension:
        scale = max_dimension / float(max(orig_w, orig_h))

    out_w = max(2, int(round(orig_w * scale)) & ~1)
    out_h = max(2, int(round(orig_h * scale)) & ~1)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    engine = None
    obj_detector = None
    body_lang = None
    try:
        engine = GazeEngine(config=cfg)
        obj_detector = SceneObjectDetector() if cfg.enable_objects else None
        body_lang = BodyLanguageEngine(pose_stride=3, max_poses=min(4, cfg.max_faces))
        writer = _VideoEncoder(output_path, input_path, out_w, out_h, fps)
    except Exception:
        cap.release()
        if engine is not None:
            engine.close()
        if obj_detector is not None:
            obj_detector.close()
        if body_lang is not None:
            body_lang.close()
        raise
    analytics = SessionAnalytics(width=out_w, height=out_h, min_fixation_ms=250)
    t_start = time.time()

    zone_counts: Counter = Counter()
    person_ids_seen = set()
    timeline: List[Dict[str, Any]] = []
    # Keep high-resolution curve points (~15 Hz, capped at ~600 points) + 10 filmstrip thumbnails
    est_total = max(1, total_frames)
    timeline_stride = max(1, int(round(fps / 15.0)), math.ceil(est_total / 18000))
    filmstrip_stride = max(1, est_total // 10)
    filmstrip: List[str] = []

    frame_idx = 0
    faces_detected_frames = 0
    person_hit_frames = 0

    completed = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if out_w != orig_w or out_h != orig_h:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

            # Capture 10 clean filmstrip thumbnails for the Astra scrubber bar
            if len(filmstrip) < 10 and (frame_idx % filmstrip_stride == 0):
                th_h = 44
                th_w = max(24, int(round((out_w / max(1, out_h)) * th_h)))
                thumb = cv2.resize(frame, (th_w, th_h), interpolation=cv2.INTER_AREA)
                ok_jpg, jpg = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                if ok_jpg:
                    filmstrip.append("data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode("ascii"))

            t_sec = frame_idx / fps
            timestamp_ms = int(round(t_sec * 1000.0))
            faces = engine.process_frame(frame, timestamp_ms)
            objects = obj_detector.detect(frame) if obj_detector and faces else []
            if objects and faces:
                associate_gaze_with_objects(faces, objects, out_w, out_h)

            bl_readings = body_lang.analyze_frame(frame, t_sec, faces) if body_lang and faces else {}

            analytics.record_frame(frame_idx, t_sec, faces, record_event=True)

            if faces:
                faces_detected_frames += 1
                any_hit = False
                for f in faces:
                    person_ids_seen.add(f.track_id)
                    if f.target:
                        zone_counts[f.target.zone] += 1
                        if f.target.is_person_hit:
                            any_hit = True
                if any_hit:
                    person_hit_frames += 1

            base_frame = analytics.render_heatmap_overlay(frame) if cfg.show_heatmap else frame
            rendered = render_gaze_overlay(base_frame, faces, cfg, objects=objects)
            writer.write(rendered)

            if frame_idx % timeline_stride == 0:
                timeline.append(
                    {
                        "f": frame_idx,
                        "t": round(t_sec, 3),
                        "faces": [
                            {
                                "id": f.track_id,
                                "yaw": f.yaw_deg,
                                "pitch": f.pitch_deg,
                                "zone": f.target.zone if f.target else "NONE",
                                "hit": bool(f.target and (f.target.is_person_hit or f.target.is_object_hit)),
                                "dist_cm": f.target.distance_to_face_cm if f.target else None,
                                "eye_crop": [
                                    round(f.eye_crop_box[0] / out_w, 4),
                                    round(f.eye_crop_box[1] / out_h, 4),
                                    round(f.eye_crop_box[2] / out_w, 4),
                                    round(f.eye_crop_box[3] / out_h, 4),
                                ],
                                "behavior": bl_readings.get(f.track_id),
                            }
                            for f in faces
                        ],
                    }
                )

            frame_idx += 1
            if progress_cb and (frame_idx % 5 == 0 or frame_idx == total_frames):
                progress_cb(frame_idx, max(total_frames, frame_idx), "analyzing")
        completed = True
    finally:
        cap.release()
        engine.close()
        if obj_detector is not None:
            obj_detector.close()
        if body_lang is not None:
            body_lang.close()
        if completed and progress_cb:
            progress_cb(frame_idx, max(total_frames, frame_idx), "encoding")
        writer.finish(completed)

    elapsed = round(time.time() - t_start, 2)
    duration_sec = round(frame_idx / fps, 2) if fps > 0 else 0.0

    # Top target zones
    total_zone_obs = sum(zone_counts.values()) or 1
    zone_breakdown = [
        {"zone": z, "percent": round((cnt / total_zone_obs) * 100.0, 1), "frames": cnt}
        for z, cnt in zone_counts.most_common(6)
    ]

    bl_summary = body_lang.summarize() if body_lang else {"disclaimer": "", "subjects": []}
    analytics.finalize()
    session_json = analytics.export_json(
        meta={
            "width": out_w,
            "height": out_h,
            "fps": round(fps, 2),
            "total_frames": frame_idx,
            "duration_sec": duration_sec,
        }
    )
    session_json["body_language"] = bl_summary
    session_csv = analytics.export_csv()

    # Save JSON and CSV sidecar files next to output_path for instant export
    json_path = os.path.splitext(output_path)[0] + "_events.json"
    csv_path = os.path.splitext(output_path)[0] + "_events.csv"
    import json as _json
    with open(json_path, "w", encoding="utf-8") as jf:
        _json.dump(session_json, jf, indent=2)
    with open(csv_path, "w", encoding="utf-8", newline="") as cf:
        cf.write(session_csv)

    if progress_cb:
        progress_cb(frame_idx, max(total_frames, frame_idx), "done")

    return {
        "width": out_w,
        "height": out_h,
        "fps": round(fps, 2),
        "total_frames": frame_idx,
        "duration_sec": duration_sec,
        "processing_sec": elapsed,
        "unique_people": len(person_ids_seen),
        "face_detection_rate": round((faces_detected_frames / max(1, frame_idx)) * 100.0, 1),
        "person_lock_rate": round((person_hit_frames / max(1, frame_idx)) * 100.0, 1),
        "confirmed_fixations": len(analytics.fixations),
        "fixations": analytics.fixations[:30],
        "zone_breakdown": zone_breakdown,
        "body_language": bl_summary,
        "timeline": timeline,
        "filmstrip": filmstrip,
        "json_path": json_path,
        "csv_path": csv_path,
    }
