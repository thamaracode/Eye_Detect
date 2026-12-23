/**
 * GAZE 3D — Fast, Zero-Lag Universal Video Scanner & 60 FPS Interpolated 3D Overlay
 * Uses persistent Port IPC + compact 320px capture + 60 FPS smooth interpolation
 * and blink/flicker grace persistence so overlays never lag or break.
 */

(() => {
  if (window.__GAZE3D_EXT_LOADED__) return;
  window.__GAZE3D_EXT_LOADED__ = true;

  const AVG_IOD_CM = 6.3;

  const DEFAULT_SETTINGS = {
    enabled: true,
    maxFaces: 6,
    smoothing: 0.35,
    eyeSensitivity: 1.6,
    glowIntensity: 0.9,
    showAllFaces: true,
    showDepthRings: true,
    showReticle: true,
    showHud: true,
    showEyeInset: false,
  };

  let settings = { ...DEFAULT_SETTINGS };

  // Persistent Port to background worker
  let port = null;
  let reqSeq = 0;

  function ensurePort() {
    if (port) return port;
    try {
      port = chrome.runtime.connect({ name: "gaze3d-content" });
      port.onMessage.addListener((res) => {
        detectInFlight = false;
        if (!res || !res.ok) return;
        if (res.backend) backendLabel = res.backend;
        if (overlayCanvas && overlayCanvas.width > 0) {
          ingestDetections(res.faces || [], overlayCanvas.width, overlayCanvas.height, performance.now());
        }
      });
      port.onDisconnect.addListener(() => {
        port = null;
        detectInFlight = false;
      });
    } catch {
      port = null;
    }
    return port;
  }

  let overlayCanvas = null;
  let overlayCtx = null;
  let captureCanvas = null;
  let captureCtx = null;
  let activeVideo = null;
  let rafId = null;
  let detectInFlight = false;
  let lastDetectAt = 0;
  let lastFrameTs = 0;
  let lastVideoTime = -1;
  let corsBlocked = false;
  let backendLabel = "GPU";

  // Smoothly interpolated per-person tracks (zero snapping / zero breaking on brief misses!)
  const tracks = new Map();
  let nextTrackId = 1;

  function ensureOverlay() {
    if (!overlayCanvas) {
      overlayCanvas = document.createElement("canvas");
      overlayCanvas.id = "gaze3d-ext-overlay";
      overlayCanvas.style.cssText =
        "position:fixed;pointer-events:none;z-index:2147483646;top:0;left:0;width:0;height:0;display:none;";
      overlayCtx = overlayCanvas.getContext("2d");
    }
    const targetParent = document.fullscreenElement || document.documentElement;
    if (overlayCanvas.parentNode !== targetParent) {
      targetParent.appendChild(overlayCanvas);
    }
    if (!captureCanvas) {
      captureCanvas = document.createElement("canvas");
      captureCtx = captureCanvas.getContext("2d", { willReadFrequently: false });
    }
  }

  function hideOverlay() {
    if (overlayCanvas) {
      overlayCanvas.style.display = "none";
      if (overlayCtx) overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }
  }

  function getRenderedVideoRect(video) {
    const rect = video.getBoundingClientRect();
    if (rect.width < 80 || rect.height < 60 || !video.videoWidth || !video.videoHeight) {
      return null;
    }
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const elemRatio = rect.width / rect.height;
    const vidRatio = vw / vh;
    const style = window.getComputedStyle(video);
    const fit = style.objectFit || "contain";

    let left = rect.left;
    let top = rect.top;
    let width = rect.width;
    let height = rect.height;

    if (fit === "contain" || fit === "scale-down") {
      if (vidRatio > elemRatio) {
        height = rect.width / vidRatio;
        top = rect.top + (rect.height - height) * 0.5;
      } else {
        width = rect.height * vidRatio;
        left = rect.left + (rect.width - width) * 0.5;
      }
    }
    return { left, top, width, height };
  }

  function findBestVideo() {
    const videos = Array.from(document.querySelectorAll("video"));
    let best = null;
    let bestScore = -1;
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    for (const v of videos) {
      if (v.readyState < 2 || v.videoWidth < 100 || v.videoHeight < 80) continue;
      const r = v.getBoundingClientRect();
      if (r.width < 120 || r.height < 90) continue;
      const visW = Math.max(0, Math.min(r.right, vw) - Math.max(r.left, 0));
      const visH = Math.max(0, Math.min(r.bottom, vh) - Math.max(r.top, 0));
      const area = visW * visH;
      if (area < 10000) continue;

      const playingBonus = !v.paused && !v.ended ? 1_000_000 : 0;
      const score = playingBonus + area;
      if (score > bestScore) {
        bestScore = score;
        best = v;
      }
    }
    return best;
  }

  function ingestDetections(rawFaces, w, h, nowMs) {
    const seen = new Set();

    for (const rf of rawFaces) {
      const lx = rf.lx * w, ly = rf.ly * h;
      const rx = rf.rx * w, ry = rf.ry * h;
      const x1 = rf.x1 * w, y1 = rf.y1 * h, x2 = rf.x2 * w, y2 = rf.y2 * h;
      const fcx = 0.5 * (x1 + x2), fcy = 0.5 * (y1 + y2);
      const iod = Math.max(12, Math.hypot(lx - rx, ly - ry));

      // Match nearest existing track
      let bestId = null;
      let bestDist = Infinity;
      const maxDist = Math.max(iod * 3.0, 110);
      for (const [tid, st] of tracks.entries()) {
        if (seen.has(tid)) continue;
        const d = Math.hypot(fcx - st.tFcx, fcy - st.tFcy);
        if (d < maxDist && d < bestDist) {
          bestDist = d;
          bestId = tid;
        }
      }

      if (bestId !== null) {
        const st = tracks.get(bestId);
        st.tLeft = [lx, ly];
        st.tRight = [rx, ry];
        st.tGaze = rf.gaze.slice();
        st.tBbox = [x1, y1, x2, y2];
        st.tFcx = fcx;
        st.tFcy = fcy;
        st.iod = iod;
        st.visL = rf.visL ?? 1;
        st.visR = rf.visR ?? 1;
        st.lastSeenMs = nowMs;
        seen.add(bestId);
      } else {
        const tid = nextTrackId++;
        tracks.set(tid, {
          id: tid,
          // Rendered (interpolated) state
          left: [lx, ly],
          right: [rx, ry],
          gaze: rf.gaze.slice(),
          bbox: [x1, y1, x2, y2],
          fcx,
          fcy,
          // Target (latest detected) state
          tLeft: [lx, ly],
          tRight: [rx, ry],
          tGaze: rf.gaze.slice(),
          tBbox: [x1, y1, x2, y2],
          tFcx: fcx,
          tFcy: fcy,
          iod,
          visL: rf.visL ?? 1,
          visR: rf.visR ?? 1,
          lastSeenMs: nowMs,
        });
        seen.add(tid);
      }
    }

    // Expire tracks not seen for > 280ms (grace period prevents blink/cut flicker!)
    for (const [tid, st] of tracks.entries()) {
      if (nowMs - st.lastSeenMs > 280) {
        tracks.delete(tid);
      }
    }
  }

  function stepInterpolatedFaces(w, h, dtSec) {
    // Exponential smoothing factor independent of monitor refresh rate (60Hz/120Hz/144Hz)
    const s = Math.max(0.0, Math.min(0.88, settings.smoothing));
    const speedGaze = 24.0 * (1.0 - s * 0.78); // fast & snappy on eye darts!
    const speedPos = 28.0 * (1.0 - s * 0.65);
    const aG = 1.0 - Math.exp(-speedGaze * dtSec);
    const aP = 1.0 - Math.exp(-speedPos * dtSec);

    const faces = [];
    for (const st of tracks.values()) {
      st.left[0] += (st.tLeft[0] - st.left[0]) * aP;
      st.left[1] += (st.tLeft[1] - st.left[1]) * aP;
      st.right[0] += (st.tRight[0] - st.right[0]) * aP;
      st.right[1] += (st.tRight[1] - st.right[1]) * aP;
      st.fcx += (st.tFcx - st.fcx) * aP;
      st.fcy += (st.tFcy - st.fcy) * aP;
      for (let i = 0; i < 4; i++) st.bbox[i] += (st.tBbox[i] - st.bbox[i]) * aP;

      let gx = st.gaze[0] + (st.tGaze[0] - st.gaze[0]) * aG;
      let gy = st.gaze[1] + (st.tGaze[1] - st.gaze[1]) * aG;
      let gz = st.gaze[2] + (st.tGaze[2] - st.gaze[2]) * aG;
      const gn = Math.hypot(gx, gy, gz) || 1;
      st.gaze = [gx / gn, gy / gn, gz / gn];

      const yawDeg = Math.atan2(st.gaze[0], Math.max(Math.abs(st.gaze[2]), 1e-4)) * (180 / Math.PI);
      const pitchDeg = Math.asin(Math.max(-1, Math.min(1, st.gaze[1]))) * (180 / Math.PI);

      // In side-profile (1-eye view), originate ray cleanly from the visible eye!
      const singleLeft = st.visR < 0.45 && st.visL >= 0.45;
      const singleRight = st.visL < 0.45 && st.visR >= 0.45;
      const midX = singleLeft ? st.left[0] : singleRight ? st.right[0] : 0.5 * (st.left[0] + st.right[0]);
      const midY = singleLeft ? st.left[1] : singleRight ? st.right[1] : 0.5 * (st.left[1] + st.right[1]);
      const halfW = Math.max(st.iod * 1.15, 42);
      const halfH = halfW * 0.56;

      faces.push({
        id: st.id,
        leftEye: st.left,
        rightEye: st.right,
        eyeMid: [midX, midY],
        visL: st.visL,
        visR: st.visR,
        faceCenter: [st.fcx, st.fcy],
        bbox: st.bbox,
        iod: st.iod,
        cmPerPx: AVG_IOD_CM / st.iod,
        gaze: st.gaze,
        yawDeg,
        pitchDeg,
        crop: [
          Math.max(0, midX - halfW),
          Math.max(0, midY - halfH),
          Math.min(w, midX + halfW),
          Math.min(h, midY + halfH),
        ],
        target: null,
      });
    }

    faces.sort((a, b) => a.id - b.id);
    raycastTargets(faces, w, h);
    return faces;
  }

  function raycastTargets(faces, w, h) {
    const diag = Math.hypot(w, h);
    for (const p of faces) {
      const [ox, oy] = p.eyeMid;
      const [gx, gy, gz] = p.gaze;
      const dx = gx, dy = -gy;
      const d2d = Math.hypot(dx, dy);

      if (d2d < 0.09 && gz > 0.985) {
        const ux = d2d > 1e-4 ? dx / d2d : 0;
        const uy = d2d > 1e-4 ? dy / d2d : 0.15;
        const len = Math.max(p.iod * 2.4, Math.min(w, h) * 0.15);
        p.target = { zone: "CAMERA LOCK", hit: [ox + ux * len, oy + uy * len], distCm: null, isPerson: false, isCam: true };
        continue;
      }

      const ux = d2d >= 1e-5 ? dx / d2d : 0;
      const uy = d2d >= 1e-5 ? dy / d2d : 0;
      let bestHit = null;
      let bestT = Infinity;

      for (const o of faces) {
        if (o.id === p.id) continue;
        const [fx1, fy1, fx2, fy2] = o.bbox;
        const [fcx, fcy] = o.faceCenter;
        const fw = Math.max(fx2 - fx1, 20), fh = Math.max(fy2 - fy1, 24);
        const tF = (fcx - ox) * ux + (fcy - oy) * uy;
        if (tF <= p.iod * 0.6) continue;

        const px = ox + tF * ux, py = oy + tF * uy;
        const perp = Math.hypot(px - fcx, py - fcy);
        if (perp <= Math.max(fw, fh) * 0.68 && tF < bestT) {
          bestT = tF;
          bestHit = { zone: `P${o.id} FACE HIT`, hit: [px, py], distCm: perp * o.cmPerPx, isPerson: true, isCam: false };
          continue;
        }

        const ubTop = fy2 - fh * 0.05;
        const ubBot = Math.min(h, fy2 + fh * 2.5);
        const ubHalfW = fw * 1.35;
        const tUb = (fcx - ox) * ux + (0.5 * (ubTop + ubBot) - oy) * uy;
        if (tUb <= p.iod * 0.6) continue;
        for (const frac of [0.85, 0.92, 1.0, 1.08, 1.15]) {
          const tc = tUb * frac;
          const rx = ox + tc * ux, ry = oy + tc * uy;
          if (rx >= fcx - ubHalfW && rx <= fcx + ubHalfW && ry >= ubTop && ry <= ubBot && tc < bestT) {
            bestT = tc;
            bestHit = {
              zone: `P${o.id} UPPER BODY`,
              hit: [rx, ry],
              distCm: Math.hypot(rx - fcx, ry - fcy) * o.cmPerPx,
              isPerson: true,
              isCam: false,
            };
            break;
          }
        }
      }

      if (bestHit) {
        p.target = bestHit;
      } else {
        const fore = Math.max(0.28, Math.min(1.0, d2d * 1.4));
        const len = diag * 0.95 * fore;
        const hDir = p.yawDeg > 10 ? "RIGHT" : p.yawDeg < -10 ? "LEFT" : "";
        const vDir = p.pitchDeg > 10 ? "UP" : p.pitchDeg < -10 ? "DOWN" : "";
        const zone = (hDir || vDir) ? `LOOKING ${[vDir, hDir].filter(Boolean).join(" ")}` : "FORWARD";
        p.target = { zone, hit: [ox + ux * len, oy + uy * len], distCm: null, isPerson: false, isCam: false };
      }
    }
  }

  function renderOverlay(faces, w, h) {
    const ctx = overlayCtx;
    const scale = Math.max(0.55, Math.min(1.5, Math.min(w, h) / 720));
    ctx.clearRect(0, 0, w, h);

    if (corsBlocked) {
      if (settings.showHud) {
        ctx.save();
        ctx.fillStyle = "rgba(10, 14, 22, 0.82)";
        ctx.strokeStyle = "#ff6b7a";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(12, 12, 270, 28, 6);
        ctx.fill();
        ctx.stroke();
        ctx.font = "600 11px monospace";
        ctx.fillStyle = "#ffc2c8";
        ctx.fillText("GAZE 3D: Video protected by site CORS", 22, 30);
        ctx.restore();
      }
      return;
    }

    const active = settings.showAllFaces
      ? faces
      : faces.length
        ? [faces.reduce((a, b) => ((b.target?.isPerson ? 1 : 0) > (a.target?.isPerson ? 1 : 0) || b.iod > a.iod ? b : a))]
        : [];

    for (const f of active) {
      if (!f.target) continue;
      const isGold = f.target.isPerson;
      const isGreen = f.target.isCam;
      const core = isGold ? "#ffe4a5" : isGreen ? "#c8ffdc" : "#cdf5ff";
      const mid = isGold ? "#f8b946" : isGreen ? "#78eb91" : "#46cdf5";
      const tint = isGold ? "rgba(245, 180, 60, 0.14)" : isGreen ? "rgba(105, 235, 140, 0.14)" : "rgba(65, 205, 248, 0.14)";

      const [lx, ly] = f.leftEye;
      const [rx, ry] = f.rightEye;
      const [mx, my] = f.eyeMid;
      const [tx, ty] = f.target.hit;
      const dx = tx - mx, dy = ty - my;
      const len = Math.hypot(dx, dy);
      if (len < 6) continue;
      const ux = dx / len, uy = dy / len;
      const px = -uy, py = ux;

      // Binocular or Single-Eye (side-profile) convergence geometry
      const showL = (f.visL ?? 1) >= 0.45;
      const showR = (f.visR ?? 1) >= 0.45;
      const bothVisible = showL && showR;

      const convDist = bothVisible
        ? Math.min(len * 0.28, Math.max(f.iod * 1.9, 30 * scale))
        : Math.min(len * 0.14, 18 * scale);
      const convX = mx + ux * convDist;
      const convY = my + uy * convDist;
      const remLen = Math.max(1, len - convDist);
      const endR = isGold
        ? Math.max(10 * scale, Math.min(remLen * 0.065, 24 * scale))
        : Math.max(16 * scale, Math.min(remLen * 0.11, 44 * scale));

      ctx.save();
      ctx.fillStyle = tint;
      ctx.beginPath();
      ctx.moveTo(convX, convY);
      ctx.lineTo(tx + px * endR, ty + py * endR);
      ctx.lineTo(tx - px * endR, ty - py * endR);
      ctx.closePath();
      ctx.fill();

      if (bothVisible) {
        ctx.strokeStyle = isGold ? "rgba(245, 210, 150, 0.48)" : "rgba(215, 232, 245, 0.48)";
        ctx.lineWidth = 1;
        const extF = 0.28;
        ctx.beginPath();
        ctx.moveTo(lx, ly);
        ctx.lineTo(convX + (convX - lx) * extF, convY + (convY - ly) * extF);
        ctx.moveTo(rx, ry);
        ctx.lineTo(convX + (convX - rx) * extF, convY + (convY - ry) * extF);
        ctx.stroke();
      }

      ctx.strokeStyle = isGold ? "rgba(248, 185, 70, 0.22)" : "rgba(70, 205, 245, 0.22)";
      ctx.beginPath();
      ctx.moveTo(convX, convY); ctx.lineTo(tx + px * endR, ty + py * endR);
      ctx.moveTo(convX, convY); ctx.lineTo(tx - px * endR, ty - py * endR);
      ctx.stroke();

      ctx.shadowColor = mid;
      ctx.shadowBlur = 9 * settings.glowIntensity;
      ctx.strokeStyle = core;
      ctx.lineWidth = Math.max(1.4, 1.8 * scale);
      ctx.beginPath();
      ctx.moveTo(mx, my);
      ctx.lineTo(tx, ty);
      ctx.stroke();

      ctx.shadowBlur = 2;
      ctx.fillStyle = "#f5f8ff";
      ctx.beginPath();
      if (showL) ctx.arc(lx, ly, 2.0 * scale, 0, Math.PI * 2);
      if (showR) ctx.arc(rx, ry, 2.0 * scale, 0, Math.PI * 2);
      ctx.fill();

      if (settings.showDepthRings && remLen > 40 * scale) {
        const ang = Math.atan2(dy, dx);
        const ringT = 0.36;
        const rcx = convX + (tx - convX) * ringT;
        const rcy = convY + (ty - convY) * ringT;
        const rh = Math.max(5, endR * ringT);
        const rw = Math.max(2, rh * 0.45);
        ctx.shadowBlur = 0;
        ctx.strokeStyle = isGold ? "rgba(248, 200, 100, 0.72)" : "rgba(210, 232, 245, 0.72)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.ellipse(rcx, rcy, rw, rh, ang, 0, Math.PI * 2);
        ctx.stroke();
      }

      if (settings.showReticle && (isGold || isGreen)) {
        const outR = Math.max(18, 32 * scale);
        const inR = Math.max(8, 13 * scale);
        ctx.shadowColor = mid;
        ctx.shadowBlur = 8 * settings.glowIntensity;
        ctx.strokeStyle = mid;
        ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.arc(tx, ty, outR, 0, Math.PI * 2); ctx.stroke();
        ctx.shadowBlur = 0;
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.arc(tx, ty, inR, 0, Math.PI * 2); ctx.stroke();
        const ch = 6 * scale;
        ctx.strokeStyle = core;
        ctx.beginPath();
        ctx.moveTo(tx - ch, ty); ctx.lineTo(tx + ch, ty);
        ctx.moveTo(tx, ty - ch); ctx.lineTo(tx, ty + ch);
        ctx.stroke();
        ctx.fillStyle = core;
        ctx.beginPath(); ctx.arc(tx, ty, 2.3 * scale, 0, Math.PI * 2); ctx.fill();
      }
      ctx.restore();
    }

    if (settings.showEyeInset && active.length > 0 && activeVideo) {
      try {
        const primary = active.find((f) => f.target?.isPerson) || active[0];
        const sx = activeVideo.videoWidth / w;
        const sy = activeVideo.videoHeight / h;
        const [cx1, cy1, cx2, cy2] = primary.crop;
        const pipW = Math.max(115, Math.min(w * 0.22, 195 * scale));
        const pipH = pipW * 0.56;
        const m = Math.max(10, 14 * scale);
        ctx.save();
        ctx.drawImage(
          activeVideo,
          cx1 * sx, cy1 * sy, Math.max(4, (cx2 - cx1) * sx), Math.max(4, (cy2 - cy1) * sy),
          m, h - m - pipH - 36, pipW, pipH
        );
        ctx.strokeStyle = "rgba(215, 225, 238, 0.85)";
        ctx.lineWidth = 1;
        ctx.strokeRect(m, h - m - pipH - 36, pipW, pipH);
        ctx.font = `${Math.round(10 * scale)}px monospace`;
        ctx.fillStyle = "rgba(235, 242, 250, 0.9)";
        ctx.fillText(`P${primary.id} EYES`, m + 5, h - m - pipH - 36 + 13 * scale);
        ctx.restore();
      } catch {}
    }

    if (settings.showHud) {
      const m = Math.max(10, 14 * scale);
      const cardW = Math.max(185, Math.min(w * 0.38, 250 * scale));
      const cardH = Math.max(40, 48 * scale);
      active.slice(0, 2).forEach((f, idx) => {
        const y1 = m + idx * (cardH + 7);
        const accent = f.target?.isPerson ? "#f8b946" : f.target?.isCam ? "#78eb91" : "#46cdf5";
        ctx.save();
        ctx.fillStyle = "rgba(10, 14, 22, 0.78)";
        ctx.strokeStyle = "rgba(75, 92, 118, 0.7)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(m, y1, cardW, cardH, 6);
        ctx.fill();
        ctx.stroke();
        ctx.font = `600 ${Math.round(11 * scale)}px monospace`;
        ctx.fillStyle = accent;
        ctx.fillText(`P${f.id} · ${f.target?.zone || "TRACKING"}`, m + 9, y1 + 18 * scale);
        const dist = f.target?.distCm != null ? ` | ${f.target.distCm.toFixed(0)}cm` : "";
        ctx.font = `${Math.round(10 * scale)}px monospace`;
        ctx.fillStyle = "#c8d6e8";
        ctx.fillText(`Y:${f.yawDeg >= 0 ? "+" : ""}${f.yawDeg.toFixed(1)}° P:${f.pitchDeg >= 0 ? "+" : ""}${f.pitchDeg.toFixed(1)}°${dist}`, m + 9, y1 + 35 * scale);
        ctx.restore();
      });

      const badge = `GAZE 3D (${backendLabel}) · ${faces.length} ${faces.length === 1 ? "FACE" : "FACES"}`;
      ctx.save();
      ctx.font = `600 ${Math.round(11 * scale)}px monospace`;
      const tw = ctx.measureText(badge).width;
      const bx = w - m - tw - 16;
      ctx.fillStyle = "rgba(10, 16, 26, 0.80)";
      ctx.strokeStyle = faces.length ? "#46cdf5" : "rgba(140,155,175,0.5)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, m, tw + 16, 22 * scale, 5);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#e8f6ff";
      ctx.fillText(badge, bx + 8, m + 15 * scale);
      ctx.restore();
    }
  }

  function requestDetection(video) {
    const now = performance.now();
    // Safety watchdog: if an IPC frame ever stalls > 1.2s, unlock
    if (detectInFlight && now - lastDetectAt > 1200) {
      detectInFlight = false;
    }
    if (detectInFlight) return;
    // Target ~20 Hz detection (60 FPS smooth interpolation fills every frame between!)
    if (now - lastDetectAt < 48) return;
    if (video.currentTime === lastVideoTime && tracks.size > 0 && now - lastDetectAt < 350) return;

    const p = ensurePort();
    if (!p) return;

    // Compact 320px capture -> ~5-7 KB JPEG -> <0.8ms capture, zero video stutter!
    const maxCapW = 320;
    const scale = Math.min(1, maxCapW / Math.max(1, video.videoWidth));
    const cw = Math.max(64, Math.round(video.videoWidth * scale));
    const ch = Math.max(64, Math.round(video.videoHeight * scale));
    if (captureCanvas.width !== cw || captureCanvas.height !== ch) {
      captureCanvas.width = cw;
      captureCanvas.height = ch;
    }

    let dataUrl;
    try {
      captureCtx.drawImage(video, 0, 0, cw, ch);
      dataUrl = captureCanvas.toDataURL("image/jpeg", 0.58);
      corsBlocked = false;
    } catch {
      corsBlocked = true;
      tracks.clear();
      return;
    }

    detectInFlight = true;
    lastDetectAt = now;
    lastVideoTime = video.currentTime;

    try {
      p.postMessage({
        reqId: ++reqSeq,
        dataUrl,
        maxFaces: settings.maxFaces,
        eyeSensitivity: settings.eyeSensitivity,
      });
    } catch {
      detectInFlight = false;
      port = null;
    }
  }

  function tick(now) {
    if (!settings.enabled) {
      hideOverlay();
      rafId = null;
      return;
    }
    rafId = requestAnimationFrame(tick);

    const dtSec = lastFrameTs > 0 ? Math.min(0.1, Math.max(0.004, (now - lastFrameTs) / 1000)) : 0.016;
    lastFrameTs = now;

    const candidate = findBestVideo();
    if (!candidate) {
      activeVideo = null;
      tracks.clear();
      hideOverlay();
      return;
    }
    if (candidate !== activeVideo) {
      activeVideo = candidate;
      tracks.clear();
      nextTrackId = 1;
      corsBlocked = false;
      lastVideoTime = -1;
    }

    const vRect = getRenderedVideoRect(activeVideo);
    if (!vRect) {
      hideOverlay();
      return;
    }

    ensureOverlay();
    const w = Math.round(vRect.width);
    const h = Math.round(vRect.height);
    if (overlayCanvas.width !== w || overlayCanvas.height !== h) {
      overlayCanvas.width = w;
      overlayCanvas.height = h;
    }
    overlayCanvas.style.display = "block";
    overlayCanvas.style.left = `${Math.round(vRect.left)}px`;
    overlayCanvas.style.top = `${Math.round(vRect.top)}px`;
    overlayCanvas.style.width = `${w}px`;
    overlayCanvas.style.height = `${h}px`;

    requestDetection(activeVideo);
    const faces = stepInterpolatedFaces(w, h, dtSec);
    renderOverlay(faces, w, h);
  }

  function startLoop() {
    if (!rafId && settings.enabled) {
      lastFrameTs = performance.now();
      rafId = requestAnimationFrame(tick);
    }
  }

  function loadSettingsAndStart() {
    chrome.storage.sync.get(DEFAULT_SETTINGS, (stored) => {
      settings = { ...DEFAULT_SETTINGS, ...stored };
      if (settings.enabled) {
        startLoop();
      } else {
        hideOverlay();
      }
    });
  }

  chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== "sync") return;
    for (const [k, v] of Object.entries(changes)) {
      settings[k] = v.newValue;
    }
    if (settings.enabled) {
      startLoop();
    } else {
      hideOverlay();
    }
  });

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg && msg.type === "GET_STATUS") {
      sendResponse({
        hasVideo: Boolean(activeVideo),
        faces: tracks.size,
        corsBlocked,
        backend: backendLabel,
      });
      return true;
    }
    return false;
  });

  loadSettingsAndStart();
})();
