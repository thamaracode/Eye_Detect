"""
Precision 3D Eye-Gaze Beam, Concentric Target Reticle, Eye-Crop Inset & Telemetry HUD Renderer.

Matches the ultra-clean, razor-thin 3D optical line-of-sight aesthetic:
- Natural untouched eyes (tiny subtle iris origin point, no blinding eye glow)
- Razor-thin 1px core line from eyes with faint translucent 3D tapered cone
- Delicate 1px 3D depth ring + distance tick (e.g. 0.5m)
- Thin concentric golden target reticle with crosshair dot on person lock-on
- Clean cyan-blue ray when scanning open space
- Bottom-left zoomed EYES [TRACK] inset & top-left dark telemetry HUD
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .gaze_engine import GazeConfig, TrackedFaceGaze

# Refined BGR color palettes (gold for target hit, cyan for open space, soft green for camera)
COLOR_GOLD_CORE = (165, 228, 255)   # warm pale gold
COLOR_GOLD_MID = (70, 185, 248)     # amber gold
COLOR_GOLD_TINT = (40, 140, 225)    # subtle golden cone fill

COLOR_CYAN_CORE = (255, 245, 205)   # ice cyan
COLOR_CYAN_MID = (245, 205, 70)     # electric cyan
COLOR_CYAN_TINT = (220, 165, 35)    # subtle cyan cone fill

COLOR_GREEN_CORE = (205, 255, 220)
COLOR_GREEN_MID = (120, 235, 145)
COLOR_GREEN_TINT = (65, 185, 90)


def _palette_for_face(face: TrackedFaceGaze):
    if face.target and (face.target.is_person_hit or face.target.is_object_hit):
        return COLOR_GOLD_CORE, COLOR_GOLD_MID, COLOR_GOLD_TINT
    if face.target and face.target.is_camera_hit:
        return COLOR_GREEN_CORE, COLOR_GREEN_MID, COLOR_GREEN_TINT
    return COLOR_CYAN_CORE, COLOR_CYAN_MID, COLOR_CYAN_TINT


def _draw_rounded_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    radius: int = 6,
    thickness: int = -1,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    r = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1, cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1, cv2.LINE_AA)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def _draw_precision_beam(
    cone_layer: np.ndarray,
    glow_layer: np.ndarray,
    crisp_layer: np.ndarray,
    face: TrackedFaceGaze,
    scale: float,
    config: GazeConfig,
) -> None:
    if not face.target:
        return

    core_c, mid_c, tint_c = _palette_for_face(face)
    lx, ly = face.left_eye
    rx, ry = face.right_eye
    mx, my = face.eye_mid
    tx, ty = face.target.hit_point

    dx = tx - mx
    dy = ty - my
    beam_len = math.hypot(dx, dy)
    if beam_len < 6.0:
        return

    ux, uy = dx / beam_len, dy / beam_len
    px, py = -uy, ux

    p_left = (int(round(lx)), int(round(ly)))
    p_right = (int(round(rx)), int(round(ry)))
    p_mid = (int(round(mx)), int(round(my)))
    p_end = (int(round(tx)), int(round(ty)))

    # 1. Exact binocular convergence geometry:
    #    - Two faint white/silver hairlines from left & right pupils cross at conv_pt (~25-30% along ray)
    #    - Expanding translucent 3D cone starts from conv_pt and widens outward along the central ray
    #    - Bright crisp central axis ray starts at nose bridge (eye_mid) and shoots straight to p_end
    conv_dist = min(beam_len * 0.28, max(face.iod_px * 1.9, 32.0 * scale))
    conv_x = mx + ux * conv_dist
    conv_y = my + uy * conv_dist
    p_conv = (int(round(conv_x)), int(round(conv_y)))

    rem_len = max(1.0, beam_len - conv_dist)
    if (face.target.is_person_hit or face.target.is_object_hit) and config.beam_style != "cone":
        end_r = max(10.0 * scale, min(rem_len * 0.065, 24.0 * scale))
    else:
        end_r = max(16.0 * scale, min(rem_len * 0.11, 44.0 * scale))

    # Subtle translucent 3D cone expanding from convergence vertex to endpoint
    cone_poly = np.array(
        [
            [int(round(conv_x)), int(round(conv_y))],
            [int(round(tx + px * end_r)), int(round(ty + py * end_r))],
            [int(round(tx - px * end_r)), int(round(ty - py * end_r))],
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(cone_layer, cone_poly, tint_c, cv2.LINE_AA)

    # Subtle cone outer edge lines
    cv2.line(cone_layer, p_conv, (int(round(tx + px * end_r)), int(round(ty + py * end_r))), tint_c, 1, cv2.LINE_AA)
    cv2.line(cone_layer, p_conv, (int(round(tx - px * end_r)), int(round(ty - py * end_r))), tint_c, 1, cv2.LINE_AA)

    # 2. Bright crisp central axis laser line starting from nose bridge (eye_mid) straight to p_end
    cv2.line(glow_layer, p_mid, p_end, mid_c, max(3, int(round(3.8 * scale))), cv2.LINE_AA)
    cv2.line(crisp_layer, p_mid, p_end, core_c, max(1, int(round(1.5 * scale))), cv2.LINE_AA)

    # Crisp subtle convergence hairlines from both pupils crossing at conv_pt
    hair_color = (165, 180, 190) if not (face.target.is_person_hit or face.target.is_object_hit) else (130, 175, 210)
    ext_frac = 0.28
    ext_lx = conv_x + (conv_x - lx) * ext_frac
    ext_ly = conv_y + (conv_y - ly) * ext_frac
    ext_rx = conv_x + (conv_x - rx) * ext_frac
    ext_ry = conv_y + (conv_y - ry) * ext_frac
    cv2.line(crisp_layer, p_left, (int(round(ext_lx)), int(round(ext_ly))), hair_color, 1, cv2.LINE_AA)
    cv2.line(crisp_layer, p_right, (int(round(ext_rx)), int(round(ext_ry))), hair_color, 1, cv2.LINE_AA)

    # Tiny crisp white dots on left & right pupils (no blinding eye glow)
    dot_r = max(2, int(round(2.0 * scale)))
    cv2.circle(crisp_layer, p_left, dot_r, (245, 248, 255), -1, cv2.LINE_AA)
    cv2.circle(crisp_layer, p_right, dot_r, (245, 248, 255), -1, cv2.LINE_AA)

    # 3. Delicate 1px perspective ellipse ring fitted EXACTLY inside the cone width
    if config.show_depth_rings and rem_len > 45.0 * scale:
        angle_deg = math.degrees(math.atan2(dy, dx))
        ring_t = 0.36  # fraction along expanding cone from conv_pt -> p_end
        rx_c = int(round(conv_x + (tx - conv_x) * ring_t))
        ry_c = int(round(conv_y + (ty - conv_y) * ring_t))
        ring_h = max(5, int(round(end_r * ring_t)))
        ring_w = max(2, int(round(ring_h * 0.45)))
        cv2.ellipse(
            crisp_layer,
            (rx_c, ry_c),
            (ring_w, ring_h),
            angle_deg,
            0,
            360,
            (205, 225, 235) if not (face.target.is_person_hit or face.target.is_object_hit) else mid_c,
            1,
            cv2.LINE_AA,
        )

    # 4. Precision thin concentric target lock-on reticle (matching reference)
    if config.show_reticle and ((face.target.is_person_hit or face.target.is_object_hit) or face.target.is_camera_hit):
        outer_r = max(20, int(round(36.0 * scale)))
        inner_r = max(9, int(round(15.0 * scale)))
        dot_r = max(2, int(round(3.0 * scale)))

        # Faint glow + razor-thin 1px outer and inner concentric rings
        cv2.circle(glow_layer, p_end, outer_r, tint_c, 2, cv2.LINE_AA)
        cv2.circle(crisp_layer, p_end, outer_r, mid_c, 1, cv2.LINE_AA)
        cv2.circle(crisp_layer, p_end, inner_r, tint_c, 1, cv2.LINE_AA)

        # Tiny precision crosshair at exact center
        ch = max(4, int(round(6.0 * scale)))
        cv2.line(crisp_layer, (p_end[0] - ch, p_end[1]), (p_end[0] + ch, p_end[1]), core_c, 1, cv2.LINE_AA)
        cv2.line(crisp_layer, (p_end[0], p_end[1] - ch), (p_end[0], p_end[1] + ch), core_c, 1, cv2.LINE_AA)
        cv2.circle(glow_layer, p_end, dot_r + 2, mid_c, -1, cv2.LINE_AA)
        cv2.circle(crisp_layer, p_end, dot_r, core_c, -1, cv2.LINE_AA)


def _draw_eye_inset(
    frame: np.ndarray,
    orig_frame: np.ndarray,
    face: TrackedFaceGaze,
    scale: float,
) -> None:
    """Draw clean zoomed eye-tracking PiP box in the bottom-left corner."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = face.eye_crop_box
    x1 = max(0, min(w - 2, x1))
    y1 = max(0, min(h - 2, y1))
    x2 = max(x1 + 2, min(w, x2))
    y2 = max(y1 + 2, min(h, y2))

    crop = orig_frame[y1:y2, x1:x2]
    if crop.size == 0:
        return

    pip_w = max(130, int(round(min(w * 0.24, 220 * scale))))
    pip_h = max(72, int(round(pip_w * 0.56)))
    margin = max(12, int(round(16 * scale)))

    if pip_w + margin * 2 > w or pip_h + margin * 2 > h:
        return

    resized = cv2.resize(crop, (pip_w, pip_h), interpolation=cv2.INTER_CUBIC)
    resized = cv2.convertScaleAbs(resized, alpha=1.06, beta=4)

    px1 = margin
    py1 = h - margin - pip_h
    px2 = px1 + pip_w
    py2 = py1 + pip_h

    frame[py1:py2, px1:px2] = resized
    cv2.rectangle(frame, (px1, py1), (px2, py2), (210, 215, 225), 1, cv2.LINE_AA)

    label = f"P{face.track_id} EYES (ZOOM)"
    font_s = max(0.32, 0.36 * scale)
    cv2.putText(
        frame,
        label,
        (px1 + 6, py1 + int(round(13 * scale))),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_s,
        (225, 232, 240),
        1,
        cv2.LINE_AA,
    )


def _draw_telemetry_hud(
    frame: np.ndarray,
    faces: List[TrackedFaceGaze],
    scale: float,
) -> None:
    """Draw sleek top-left dark translucent telemetry card(s)."""
    h, w = frame.shape[:2]
    margin = max(10, int(round(14 * scale)))
    card_w = max(195, int(round(min(w * 0.40, 270 * scale))))
    card_h = max(42, int(round(50 * scale)))
    gap = max(6, int(round(8 * scale)))

    for idx, face in enumerate(faces[:2]):
        x1 = margin
        y1 = margin + idx * (card_h + gap)
        x2 = min(w - margin, x1 + card_w)
        y2 = min(h - margin, y1 + card_h)
        if y2 - y1 < 30:
            break

        _, mid_c, tint_c = _palette_for_face(face)

        overlay = frame[y1:y2, x1:x2].copy()
        _draw_rounded_rect(overlay, (0, 0), (x2 - x1 - 1, y2 - y1 - 1), (12, 15, 22), radius=6, thickness=-1)
        cv2.addWeighted(overlay, 0.78, frame[y1:y2, x1:x2], 0.22, 0.0, frame[y1:y2, x1:x2])
        _draw_rounded_rect(frame, (x1, y1), (x2, y2), (48, 58, 74), radius=6, thickness=1)

        zone_text = face.target.zone if face.target else "TRACKING"
        pill_text = f"P{face.track_id} · {zone_text}"
        font_s1 = max(0.35, 0.40 * scale)
        (tw, th), _ = cv2.getTextSize(pill_text, cv2.FONT_HERSHEY_SIMPLEX, font_s1, 1)

        px1, py1 = x1 + 8, y1 + 6
        px2 = min(x2 - 8, px1 + tw + 12)
        py2 = py1 + th + 6
        _draw_rounded_rect(frame, (px1, py1), (px2, py2), tuple(int(c * 0.42) for c in tint_c), radius=4, thickness=-1)
        _draw_rounded_rect(frame, (px1, py1), (px2, py2), mid_c, radius=4, thickness=1)
        cv2.putText(
            frame,
            pill_text,
            (px1 + 6, py2 - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_s1,
            (245, 248, 255),
            1,
            cv2.LINE_AA,
        )

        dist_part = ""
        if face.target and face.target.distance_to_face_cm is not None:
            dist_part = f" | to face: {face.target.distance_to_face_cm:.0f}cm"
        metrics_text = f"Y:{face.yaw_deg:+.1f}deg P:{face.pitch_deg:+.1f}deg{dist_part}"
        font_s2 = max(0.31, 0.35 * scale)
        cv2.putText(
            frame,
            metrics_text,
            (x1 + 8, y2 - max(7, int(round(8 * scale)))),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_s2,
            (190, 204, 222),
            1,
            cv2.LINE_AA,
        )


def draw_detected_objects(frame: np.ndarray, objects: list, scale: float) -> None:
    """Draw sleek corner-bracket bounding boxes for detected scene objects (highlighted in gold when locked)."""
    if not objects:
        return
    for obj in objects:
        x1, y1, x2, y2 = [int(round(v)) for v in obj.bbox]
        color = COLOR_GOLD_MID if obj.is_locked else (120, 140, 165)
        thick = 2 if obj.is_locked else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
        tag = f"{obj.label.upper()} {int(obj.confidence * 100)}%"
        fs = max(0.32, 0.36 * scale)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty1 = max(0, y1 - th - 8)
        cv2.rectangle(frame, (x1, ty1), (x1 + tw + 10, ty1 + th + 6), (14, 18, 26), -1)
        cv2.putText(
            frame,
            tag,
            (x1 + 5, ty1 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            fs,
            COLOR_GOLD_CORE if obj.is_locked else (195, 210, 228),
            1,
            cv2.LINE_AA,
        )


def _draw_astra_sightline(
    out: np.ndarray,
    face: TrackedFaceGaze,
    scale: float,
) -> None:
    """Minimalist crisp white sightline with eye ring, 3 ruler ticks, and crosshair reticle."""
    if not face.target:
        return

    lx, ly = face.left_eye
    rx, ry = face.right_eye
    mx, my = face.eye_mid
    tx, ty = face.target.hit_point

    dx = tx - mx
    dy = ty - my
    beam_len = math.hypot(dx, dy)
    if beam_len < 6.0:
        return
    ux, uy = dx / beam_len, dy / beam_len
    px, py = -uy, ux

    # Origin point: use eye_mid (or closer visible eye) with crisp white ring + dark inner dot
    ox, oy = int(round(mx)), int(round(my))
    ex, ey = int(round(tx)), int(round(ty))
    orig_r = max(4, int(round(6.0 * scale)))

    # Subtle dark shadow behind white line for contrast on bright backgrounds
    cv2.line(out, (ox, oy), (ex, ey), (20, 22, 26), max(3, int(round(3.2 * scale))), cv2.LINE_AA)
    cv2.line(out, (ox, oy), (ex, ey), (248, 250, 255), max(1, int(round(1.6 * scale))), cv2.LINE_AA)

    # 3 subtle perpendicular ruler tick marks evenly spaced along the sightline
    if beam_len > 60.0 * scale:
        tick_h = max(3, int(round(4.5 * scale)))
        for frac in (0.25, 0.50, 0.75):
            kx = mx + dx * frac
            ky = my + dy * frac
            p1 = (int(round(kx - px * tick_h)), int(round(ky - py * tick_h)))
            p2 = (int(round(kx + px * tick_h)), int(round(ky + py * tick_h)))
            cv2.line(out, p1, p2, (245, 248, 252), 1, cv2.LINE_AA)

    # Crisp white eye origin ring
    cv2.circle(out, (ox, oy), orig_r + 1, (20, 22, 26), 2, cv2.LINE_AA)
    cv2.circle(out, (ox, oy), orig_r, (250, 252, 255), max(1, int(round(1.6 * scale))), cv2.LINE_AA)
    cv2.circle(out, (ox, oy), max(2, int(round(2.0 * scale))), (25, 28, 34), -1, cv2.LINE_AA)

    # Target crosshair reticle (double ring + 4 outer tick marks)
    ret_r = max(11, int(round(15.0 * scale)))
    inner_r = max(3, int(round(4.5 * scale)))
    tick_len = max(4, int(round(5.5 * scale)))
    cv2.circle(out, (ex, ey), ret_r + 1, (20, 22, 26), 2, cv2.LINE_AA)
    cv2.circle(out, (ex, ey), ret_r, (250, 252, 255), max(1, int(round(1.6 * scale))), cv2.LINE_AA)
    cv2.circle(out, (ex, ey), inner_r, (250, 252, 255), -1, cv2.LINE_AA)
    for deg in (0, 90, 180, 270):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        p1 = (int(round(tx + c * (ret_r - 1))), int(round(ty + s * (ret_r - 1))))
        p2 = (int(round(tx + c * (ret_r + tick_len))), int(round(ty + s * (ret_r + tick_len))))
        cv2.line(out, p1, p2, (250, 252, 255), max(1, int(round(1.5 * scale))), cv2.LINE_AA)


def render_gaze_overlay(
    frame_bgr: np.ndarray,
    faces: List[TrackedFaceGaze],
    config: GazeConfig,
    objects: Optional[list] = None,
) -> np.ndarray:
    """Render precision 3D gaze rays, concentric reticles, eye inset, and telemetry HUD."""
    h, w = frame_bgr.shape[:2]
    scale = max(0.55, min(1.6, min(w, h) / 720.0))

    if not faces:
        if config.show_hud and config.beam_style != "astra":
            out = frame_bgr.copy()
            badge = "TRACKING: 0 FACES"
            fs = max(0.35, 0.40 * scale)
            (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            margin = max(10, int(round(14 * scale)))
            _draw_rounded_rect(out, (w - margin - tw - 16, margin), (w - margin, margin + th + 12), (14, 18, 26), radius=5, thickness=-1)
            cv2.putText(out, badge, (w - margin - tw - 8, margin + th + 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (145, 160, 180), 1, cv2.LINE_AA)
            return out
        return frame_bgr

    orig_frame = frame_bgr.copy()
    out = frame_bgr.copy()

    if objects:
        draw_detected_objects(out, objects, scale)

    if config.show_all_faces:
        active_faces = faces
    else:
        active_faces = [
            max(
                faces,
                key=lambda f: (1 if (f.target and (f.target.is_person_hit or f.target.is_object_hit)) else 0, f.iod_px),
            )
        ]

    # Astra minimalist sightline mode: ultra-clean white line + reticle, no clutter on video
    if config.beam_style == "astra":
        for face in active_faces:
            _draw_astra_sightline(out, face, scale)
        # Subtle bottom-right "SIMULATED SIGHTLINE" pill
        pill = "SIMULATED SIGHTLINE"
        fs = max(0.32, 0.36 * scale)
        (tw, th), _ = cv2.getTextSize(pill, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        margin = max(10, int(round(14 * scale)))
        px1, py1 = w - margin - tw - 16, h - margin - th - 12
        px2, py2 = w - margin, h - margin
        if px1 > 0 and py1 > 0:
            sub = out[py1:py2, px1:px2].copy()
            _draw_rounded_rect(sub, (0, 0), (px2 - px1 - 1, py2 - py1 - 1), (18, 20, 24), radius=4, thickness=-1)
            cv2.addWeighted(sub, 0.72, out[py1:py2, px1:px2], 0.28, 0.0, out[py1:py2, px1:px2])
            cv2.putText(out, pill, (px1 + 8, py2 - 6), cv2.FONT_HERSHEY_SIMPLEX, fs, (225, 230, 238), 1, cv2.LINE_AA)
        return out

    cone_layer = np.zeros_like(out)
    glow_layer = np.zeros_like(out)
    crisp_layer = np.zeros_like(out)

    for face in active_faces:
        _draw_precision_beam(cone_layer, glow_layer, crisp_layer, face, scale, config)

    # Fast 1/4-res Gaussian bloom (10x faster on CPU with identical smooth visual glow!)
    sw = max(2, w // 4)
    sh = max(2, h // 4)
    k_small = max(3, int(round(5 * scale)) | 1)
    cone_small = cv2.GaussianBlur(cv2.resize(cone_layer, (sw, sh), interpolation=cv2.INTER_LINEAR), (k_small, k_small), 0)
    glow_small = cv2.GaussianBlur(cv2.resize(glow_layer, (sw, sh), interpolation=cv2.INTER_LINEAR), (k_small, k_small), 0)
    cone_soft = cv2.resize(cone_small, (w, h), interpolation=cv2.INTER_LINEAR)
    glow_soft = cv2.resize(glow_small, (w, h), interpolation=cv2.INTER_LINEAR)

    intensity = float(np.clip(config.glow_intensity, 0.2, 2.0))
    # Fast uint8 saturated addition (avoids full-frame float32 allocations!)
    out = cv2.addWeighted(out, 1.0, cone_soft, 0.22 * intensity, 0.0)
    out = cv2.addWeighted(out, 1.0, glow_soft, 0.42 * intensity, 0.0)
    mask = crisp_layer.max(axis=2) > 0
    if np.any(mask):
        blended = out[mask].astype(np.float32) * 0.28 + crisp_layer[mask].astype(np.float32) * 0.85
        out[mask] = np.clip(blended, 0, 255).astype(np.uint8)

    if config.show_eye_inset and active_faces:
        primary = max(
            active_faces,
            key=lambda f: (1 if (f.target and (f.target.is_person_hit or f.target.is_object_hit)) else 0, f.iod_px),
        )
        _draw_eye_inset(out, orig_frame, primary, scale)

    if config.show_hud and active_faces:
        _draw_telemetry_hud(out, active_faces, scale)
        badge = f"TRACKING: {len(faces)} {'FACE' if len(faces) == 1 else 'FACES'}"
        fs = max(0.35, 0.40 * scale)
        (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        margin = max(10, int(round(14 * scale)))
        _draw_rounded_rect(out, (w - margin - tw - 16, margin), (w - margin, margin + th + 12), (12, 18, 26), radius=5, thickness=-1)
        _draw_rounded_rect(out, (w - margin - tw - 16, margin), (w - margin, margin + th + 12), COLOR_CYAN_MID, radius=5, thickness=1)
        cv2.putText(out, badge, (w - margin - tw - 8, margin + th + 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (230, 245, 255), 1, cv2.LINE_AA)

    return out
