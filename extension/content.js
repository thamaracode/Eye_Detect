/**
 * GAZE 3D — Fast, Zero-Lag Universal Video Scanner & 60 FPS Interpolated 3D Overlay
 * Uses persistent Port IPC + compact 320px capture + 60 FPS smooth interpolation
 * and blink/flicker grace persistence so overlays never lag or break.
 */

(() => {
  if (window.__GAZE3D_EXT_LOADED__) return;
  window.__GAZE3D_EXT_LOADED__ = true;

  const AVG_IOD_CM = 6.3;
  const isStudio = typeof location !== "undefined" && location.protocol === "chrome-extension:" &&
    location.pathname.endsWith("/studio.html");
  let studioCalibration = null;
  let studioQuiet = false;

  const DEFAULT_SETTINGS = {
    enabled: true,
    maxFaces: 6,
    smoothing: 0.35,
    eyeSensitivity: 1.2,
    glowIntensity: 0.9,
    beamStyle: "astra",
    showAllFaces: true,
    showDepthRings: true,
    showReticle: true,
    showHud: true,
    showEyeInset: true,
    showMovementChart: true,
    showHeatmap: false,
    showBodyLanguage: true,
    anatomy: false,
    anatomyMode: "skeleton",
    anatomyXray: false,
    anatomyEnabled: false,
    anatomyLayer: "reveal",
    anatomyOpacity: 0.95,
    anatomyAppearance: "white",
    anatomyReveal: 0.5,
    anatomyAnimate: true,
    anatomyFocus: "body",
    showGaze: true,
  };

  let settings = { ...DEFAULT_SETTINGS };

  // Persistent Port to background worker
  let port = null;
  let reqSeq = 0;
  let pendingReqId = 0;
  let videoGeneration = 0;

  function ensurePort() {
    if (port) return port;
    try {
      port = chrome.runtime.connect({ name: "gaze3d-content" });
      port.onMessage.addListener((res) => {
        if (!res || res.generation !== videoGeneration || res.reqId !== pendingReqId) return;
        detectInFlight = false;
        if (!res.ok) {
          detectionError = res.error || "Detector unavailable";
          if (isStudio) window.dispatchEvent(new CustomEvent("gaze3d-studio-error", { detail: "Detector unavailable · retrying" }));
          lastVideoTime = -1;
          blockedRetryAt = performance.now() + 1500;
          return;
        }
        const receivedAt = performance.now();
        const elapsed = receivedAt - lastDetectAt;
        if (elapsed > 0 && elapsed < 1000) {
          detectLatency = detectLatency ? 0.8 * detectLatency + 0.2 * elapsed : elapsed;
          latencySamples++;
          if (latencySamples >= 8 && receivedAt - lastResolutionChange > 4000) {
            const desired = detectLatency < 65 ? 960 : detectLatency < 125 ? 800 : detectLatency < 220 ? 640 : 512;
            if (desired !== captureWidth) {
              captureWidth = desired;
              lastResolutionChange = receivedAt;
            }
          }
        }
        detectionError = "";
        if (res.backend) backendLabel = res.backend;
        if (settings.anatomyEnabled) {
          anatomyTracks.update(res.poses, res.worldPoses, res.anatomyHeads, receivedAt, res.anatomyMasks);
          anatomySteps = 3;
          anatomyPoseError = res.anatomyError || "";
        }
        if (overlayCanvas && overlayCanvas.width > 0) {
          ingestDetections(res.faces || [], overlayCanvas.width, overlayCanvas.height, performance.now());
        }
      });
      port.onDisconnect.addListener(() => {
        port = null;
        detectInFlight = false;
        lastVideoTime = -1;
        detectionError = "Detector disconnected";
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
  let detectLatency = 0;
  let latencySamples = 0;
  let captureWidth = 800;
  let lastResolutionChange = -Infinity;
  let lastFrameTs = 0;
  let lastVideoTime = -1;
  let corsBlocked = false;
  let detectionError = "";
  let backendLabel = "GPU";
  let lastScanAt = -Infinity;
  let blockedRetryAt = 0;
  let activeSourceRect = [0, 0, 1, 1];
  let sourceKey = "";
  let preferredVideo = null;
  let preferredAt = 0;
  let liveBar = null;
  let liveBarButtons = {};
  let liveBarStatus = null;
  const anatomyTracks = new AnatomyTracks();
  let anatomyRenderer = null;
  let anatomyDrawAt = 0, anatomyError = "", anatomyPoseError = "", anatomyAnimStart = null;
  let anatomyWidth = 0, anatomyHeight = 0, anatomySteps = 0, anatomyStyleKey = "";

  function drawAnatomy(ctx, w, h) {
    if (!settings.anatomyEnabled) return;
    if (!anatomyRenderer && !anatomyError) {
      try {
        anatomyRenderer = new Anatomy.AnatomyRenderer(chrome.runtime.getURL("anatomy/"));
        anatomyRenderer.ready.catch(err => { anatomyError = String(err); });
      } catch (err) { anatomyError = String(err); }
    }
    const now = performance.now();
    function badge(text) {
      if (!settings.showHud) return;
      ctx.save();
      ctx.font = "600 12px system-ui";
      const width = Math.min(w-16, ctx.measureText(text).width + 20);
      ctx.fillStyle = "rgba(10, 18, 28, .85)";
      ctx.fillRect(8, 8, Math.max(0,width), 25);
      ctx.fillStyle = "#d0f1ff";
      ctx.fillText(text, 18, 25, Math.max(1,width-16));
      ctx.restore();
    }
    if (anatomyError || anatomyPoseError) { badge("ANATOMY · unavailable"); return; }
    if (!anatomyRenderer?.loaded) { badge("ANATOMY · loading"); return; }
    const people=anatomyTracks.tracks;
    if (!people.length) { badge("ANATOMY · waiting for visible people"); return; }
    if (!activeVideo?.paused && people.every(p => now-p.seen > 800)) return;
    const scale = Math.min(1, 1280 / Math.max(w, h));
    const rw = Math.max(1, Math.round(w * scale)), rh = Math.max(1, Math.round(h * scale));
    const revealMode=settings.anatomyLayer === "reveal";
    const animated=revealMode && settings.anatomyAnimate;
    if (animated && anatomyAnimStart === null) anatomyAnimStart=now;
    if (!animated) anatomyAnimStart=null;
    const reveal=animated ? .5-.5*Math.cos((now-anatomyAnimStart)*Math.PI*2/7000) : Number(settings.anatomyReveal);
    const styleKey = [settings.anatomyLayer, settings.anatomyAppearance, settings.anatomyFocus, animated,
      revealMode ? settings.anatomyReveal : "", (w/h).toFixed(4)].join(":");
    const resized = rw !== anatomyWidth || rh !== anatomyHeight || styleKey !== anatomyStyleKey;
    if (resized || ((anatomySteps > 0 || animated) && now - anatomyDrawAt >= 33)) {
      const layers = {inside:["skeleton","organs"], skeleton:["skeleton"], reveal:["skeleton","deep","surface","eyes"],
        organs:["organs"], muscles:["surface","eyes"], deep:["deep","eyes"], all:["skeleton","organs","surface","eyes"]};
      const samples=anatomyTracks.sample(now,Boolean(activeVideo?.paused));
      if (!samples.length) return;
      samples.forEach((p,i) => {
        anatomyRenderer.render(rw,rh,Anatomy.liveProjection(w/h),Anatomy.fitPose(p.pose,w/h,p.head,p.world),
          {layers:layers[settings.anatomyLayer] || layers.inside,clear:i===0,
            appearance:settings.anatomyAppearance,xray:settings.anatomyAppearance === "blue",
            mask:p.mask, maskOffset:p.mask ? [p.pose[0].x-p.mask.x,p.pose[0].y-p.mask.y] : null,
            headOnly:settings.anatomyFocus === "head",reveal:revealMode ? Math.max(0,Math.min(1,reveal)) : -1});
      });
      anatomyDrawAt = now; anatomyWidth = rw; anatomyHeight = rh;
      anatomyStyleKey = styleKey;
      anatomySteps = Math.max(0, anatomySteps - 1);
    }
    ctx.save();
    ctx.globalAlpha = Math.max(.1, Math.min(1, Number(settings.anatomyOpacity) || .78));
    ctx.drawImage(anatomyRenderer.canvas, 0, 0, w, h);
    ctx.restore();
  }
  const history = new GazeHistory();
  const heatW = 64, heatH = 36;
  const heat = new Float32Array(heatW * heatH);
  let heatCanvas = null, heatCtx = null, heatReady = false;

  // Smoothly interpolated per-person tracks (zero snapping / zero breaking on brief misses!)
  const tracks = new Map();
  let nextTrackId = 1;

  function resetTracking() {
    videoGeneration++;
    anatomyAnimStart = null;
    detectInFlight = false;
    pendingReqId = 0;
    tracks.clear();
    anatomyTracks.clear();
    anatomySteps = 0;
    history.reset();
    if (isStudio) {
      history.select(null);
      window.dispatchEvent(new CustomEvent("gaze3d-studio-state-reset"));
    }
    nextTrackId = 1;
    lastVideoTime = -1;
    blockedRetryAt = 0;
    detectionError = "";
  }

  function onVideoSeeking(event) {
    if (event?.type === "loadedmetadata") clearHeatmap();
    resetTracking();
  }

  function calibratedGaze(gaze) {
    if (!studioCalibration || !activeVideo?.srcObject) return gaze.slice();
    const [x, y, z] = gaze;
    const yaw = Math.atan2(x, Math.max(Math.abs(z), 1e-4)) * 180 / Math.PI;
    const pitch = Math.asin(Math.max(-1, Math.min(1, y))) * 180 / Math.PI;
    const cy = (yaw * studioCalibration.yawGain + studioCalibration.yawOffset) * Math.PI / 180;
    const cp = (pitch * studioCalibration.pitchGain + studioCalibration.pitchOffset) * Math.PI / 180;
    return [Math.sin(cy) * Math.cos(cp), Math.sin(cp), Math.cos(cy) * Math.cos(cp)];
  }

  function filterGaze(track, raw, now) {
    const next = calibratedGaze(raw);
    const dt = Math.max(0.016, Math.min(0.2, (now - track.lastReliableMs) / 1000));
    const dot = Math.max(-1, Math.min(1, next.reduce((sum, v, i) => sum + v * track.tGaze[i], 0)));
    const speed = Math.acos(dot) * 180 / Math.PI / dt;
    const smoothing = Math.max(0, Math.min(0.88, settings.smoothing));
    const cutoff = 8 + 16 * (1 - smoothing) + Math.min(45, speed * 0.12);
    const alpha = 1 - Math.exp(-cutoff * dt);
    const v = track.tGaze.map((old, i) => old + alpha * (next[i] - old));
    const norm = Math.hypot(...v) || 1;
    return v.map((x) => x / norm);
  }

  function gazeIsFresh(track, now) {
    const windowMs = Math.max(130, Math.min(350, 55 + detectLatency * 2.5));
    const pausedAndReliable = activeVideo?.paused && track.quality >= 0.22;
    return track.blink <= 0.55 && Number.isFinite(track.lastReliableMs) &&
      (pausedAndReliable || now - track.lastReliableMs < windowMs);
  }

  if (isStudio) {
    window.addEventListener("gaze3d-studio-select", (event) => {
      const id = event.detail;
      history.select(Number.isInteger(id) && id > 0 ? id : null);
    });
    window.addEventListener("gaze3d-studio-calibration", (event) => {
      studioCalibration = event.detail || null;
      resetTracking();
    });
    window.addEventListener("gaze3d-studio-reset", resetTracking);
    window.addEventListener("gaze3d-studio-quiet", (event) => { studioQuiet = Boolean(event.detail); });
    window.addEventListener("gaze3d-studio-clear-heatmap", clearHeatmap);
  }

  function clearHeatmap() {
    heat.fill(0);
    heatReady = false;
  }

  function addHeat(faces, w, h) {
    for (const face of faces) {
      if (face.blink > 0.55 || !face.target) continue;
      const [x, y] = face.target.hit;
      const gx = Math.round(x / w * (heatW - 1)), gy = Math.round(y / h * (heatH - 1));
      if (gx < 0 || gy < 0 || gx >= heatW || gy >= heatH) continue;
      for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
        const px = gx + dx, py = gy + dy;
        if (px >= 0 && py >= 0 && px < heatW && py < heatH) {
          heat[py * heatW + px] += Math.exp(-(dx * dx + dy * dy) / 2);
          heatReady = true;
        }
      }
    }
    if (!heatReady) return;
    if (!heatCanvas) {
      heatCanvas = document.createElement("canvas");
      heatCanvas.width = heatW; heatCanvas.height = heatH;
      heatCtx = heatCanvas.getContext("2d");
    }
    const max = Math.max(...heat);
    const image = heatCtx.createImageData(heatW, heatH);
    for (let i = 0; i < heat.length; i++) {
      const v = Math.min(1, heat[i] / max);
      if (v < 0.06) continue;
      image.data[i * 4] = Math.min(255, Math.round(v * 510));
      image.data[i * 4 + 1] = Math.max(0, Math.round((v - 0.35) * 390));
      image.data[i * 4 + 2] = Math.max(0, Math.round(155 - v * 145));
      image.data[i * 4 + 3] = Math.round(v * 155);
    }
    heatCtx.putImageData(image, 0, 0);
  }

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
    if (liveBar) liveBar.style.display = "none";
  }

  function collectAllVideos(root, out = [], depth = 0) {
    if (!root || depth > 4) return out;
    try {
      const vids = root.querySelectorAll ? root.querySelectorAll("video") : [];
      for (const v of vids) out.push(v);
      if (root.querySelectorAll) {
        const all = root.querySelectorAll("*");
        for (let i = 0; i < all.length; i++) {
          const sr = all[i]?.shadowRoot;
          if (sr) collectAllVideos(sr, out, depth + 1);
        }
      }
    } catch {}
    return out;
  }

  function noteVideoInteraction(ev) {
    const path = typeof ev?.composedPath === "function" ? ev.composedPath() : [ev?.target];
    for (const node of path) {
      if (node && node.tagName === "VIDEO") {
        preferredVideo = node;
        preferredAt = performance.now();
        lastScanAt = -Infinity;
        try { window.__GAZE3D_PREFERRED_VIDEO__ = node; } catch {}
        break;
      }
    }
  }

  if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
    document.addEventListener("play", noteVideoInteraction, true);
    document.addEventListener("playing", noteVideoInteraction, true);
    document.addEventListener("pointerdown", noteVideoInteraction, true);
  }

  function syncLiveBarState() {
    if (!liveBar) return;
    const isXray = Boolean(settings.anatomy && (settings.anatomyMode === "xray" || settings.anatomyXray));
    const setBtn = (btn, active, accent) => {
      if (!btn) return;
      btn.style.background = active ? accent : "rgba(255,255,255,0.08)";
      btn.style.color = active ? "#080b12" : "#e5edf8";
      btn.style.borderColor = active ? accent : "rgba(255,255,255,0.18)";
    };
    setBtn(liveBarButtons.gaze, Boolean(settings.showGaze), "#46cdf5");
    setBtn(liveBarButtons.xray, isXray, "#c4b5fd");
    setBtn(liveBarButtons.cues, Boolean(settings.showBodyLanguage), "#f8b946");
    setBtn(liveBarButtons.heat, Boolean(settings.showHeatmap), "#fb7185");
    if (liveBarStatus) {
      const n = tracks.size;
      liveBarStatus.textContent = corsBlocked
        ? "CORS"
        : isXray
          ? "X-RAY"
          : n > 0
            ? `${n}P`
            : "LIVE";
    }
  }

  function ensureLiveBar(vRect) {
    if (isStudio || typeof document === "undefined" || !document.body || typeof chrome?.storage?.sync?.set !== "function") {
      return;
    }
    if (!liveBar) {
      liveBar = document.createElement("div");
      liveBar.id = "gaze3d-live-bar";
      liveBar.style.cssText =
        "position:fixed;z-index:2147483647;display:flex;align-items:center;gap:4px;padding:4px 6px;" +
        "border-radius:999px;background:rgba(10,14,24,0.78);backdrop-filter:blur(8px);" +
        "border:1px solid rgba(255,255,255,0.16);box-shadow:0 4px 16px rgba(0,0,0,0.45);" +
        "font:600 10px/1 ui-monospace,SFMono-Regular,Menlo,monospace;color:#e5edf8;" +
        "opacity:0.42;transition:opacity 160ms ease;user-select:none;pointer-events:auto;";
      liveBar.addEventListener("mouseenter", () => { liveBar.style.opacity = "1"; });
      liveBar.addEventListener("mouseleave", () => { liveBar.style.opacity = "0.42"; });

      const dot = document.createElement("span");
      dot.style.cssText = "width:6px;height:6px;border-radius:50%;background:#34d399;display:inline-block;margin-left:2px;";
      liveBarStatus = document.createElement("span");
      liveBarStatus.style.cssText = "color:#d6eaff;margin-right:3px;letter-spacing:0.04em;";
      liveBarStatus.textContent = "LIVE";
      liveBar.appendChild(dot);
      liveBar.appendChild(liveBarStatus);

      const mkBtn = (key, label, title, onClick) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = label;
        b.title = title;
        b.style.cssText =
          "cursor:pointer;border:1px solid rgba(255,255,255,0.18);border-radius:999px;padding:3px 7px;" +
          "font:700 10px/1 ui-monospace,SFMono-Regular,Menlo,monospace;background:rgba(255,255,255,0.08);" +
          "color:#e5edf8;transition:all 120ms ease;";
        b.addEventListener("click", (ev) => {
          ev.stopPropagation();
          ev.preventDefault();
          onClick();
        });
        liveBarButtons[key] = b;
        liveBar.appendChild(b);
      };

      mkBtn("gaze", "GAZE", "Toggle 3D Eye Gaze Lines", () => {
        const next = !settings.showGaze;
        settings.showGaze = next;
        chrome.storage.sync.set({ showGaze: next });
        syncLiveBarState();
      });
      mkBtn("xray", "X-RAY", "Toggle Full Radiographic X-Ray View", () => {
        const turningOn = !(settings.anatomy && (settings.anatomyMode === "xray" || settings.anatomyXray));
        const patch = turningOn
          ? { anatomy: true, anatomyMode: "xray", anatomyXray: true, anatomyOpacity: 0.95, anatomyEnabled: false }
          : { anatomy: false, anatomyXray: false, anatomyEnabled: false };
        Object.assign(settings, patch);
        chrome.storage.sync.set(patch);
        syncLiveBarState();
      });
      mkBtn("cues", "CUES", "Toggle Body Language & Behavioral Cues HUD", () => {
        const next = !settings.showBodyLanguage;
        settings.showBodyLanguage = next;
        chrome.storage.sync.set({ showBodyLanguage: next });
        syncLiveBarState();
      });
      mkBtn("heat", "HEAT", "Toggle Gaze Heatmap", () => {
        const next = !settings.showHeatmap;
        settings.showHeatmap = next;
        chrome.storage.sync.set({ showHeatmap: next });
        syncLiveBarState();
      });
      mkBtn("off", "✕", "Turn Off GAZE 3D Overlay", () => {
        settings.enabled = false;
        chrome.storage.sync.set({ enabled: false, anatomy: false });
        hideOverlay();
      });
    }

    const targetParent = document.fullscreenElement || document.documentElement;
    if (liveBar.parentNode !== targetParent) targetParent.appendChild(liveBar);
    liveBar.style.display = "flex";
    const right = Math.max(8, Math.round(window.innerWidth - (vRect.left + vRect.width) + 10));
    const top = Math.max(8, Math.round(vRect.top + 10));
    liveBar.style.right = `${right}px`;
    liveBar.style.top = `${top}px`;
    liveBar.style.left = "auto";
    syncLiveBarState();
  }

  function getRenderedVideoRect(video) {
    const rect = video.getBoundingClientRect();
    if (rect.width < 80 || rect.height < 60 || !video.videoWidth || !video.videoHeight) {
      return null;
    }
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const style = window.getComputedStyle(video);
    const fit = style.objectFit || "contain";

    let left = rect.left;
    let top = rect.top;
    let width = rect.width;
    let height = rect.height;

    let source = [0, 0, 1, 1];
    const position = (value) => {
      if (value === "left" || value === "top") return 0;
      if (value === "right" || value === "bottom") return 1;
      const n = parseFloat(value);
      return value?.endsWith("%") && Number.isFinite(n) ? Math.max(0, Math.min(1, n / 100)) : 0.5;
    };
    const [posX, posY] = (style.objectPosition || "50% 50%").split(/\s+/).map(position);
    if (fit === "contain" || fit === "scale-down") {
      const scale = Math.min(rect.width / vw, rect.height / vh, fit === "scale-down" ? 1 : Infinity);
      width = vw * scale;
      height = vh * scale;
      left += (rect.width - width) * (posX ?? 0.5);
      top += (rect.height - height) * (posY ?? 0.5);
    } else if (fit === "cover") {
      const scale = Math.max(rect.width / vw, rect.height / vh);
      const sw = rect.width / (vw * scale), sh = rect.height / (vh * scale);
      source = [(1 - sw) * (posX ?? 0.5), (1 - sh) * (posY ?? 0.5), sw, sh];
    }
    return { left, top, width, height, source };
  }

  function findBestVideo() {
    const videos = collectAllVideos(document);
    let best = null;
    let bestScore = -1;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const now = performance.now();

    for (const v of videos) {
      if (v.readyState < 2 || v.videoWidth < 100 || v.videoHeight < 80) continue;
      const r = v.getBoundingClientRect();
      if (r.width < 120 || r.height < 90) continue;
      const visW = Math.max(0, Math.min(r.right, vw) - Math.max(r.left, 0));
      const visH = Math.max(0, Math.min(r.bottom, vh) - Math.max(r.top, 0));
      const area = visW * visH;
      if (area < 10000) continue;

      const isPlaying = (!v.paused && !v.ended) || Boolean(v.srcObject);
      const playingBonus = isPlaying ? 1_000_000 : 0;
      const userBonus = v === preferredVideo && (isPlaying || now - preferredAt < 8000) ? 2_000_000 : 0;
      const score = userBonus + playingBonus + area;
      if (score > bestScore) {
        bestScore = score;
        best = v;
      }
    }
    try { window.__GAZE3D_ACTIVE_VIDEO__ = best; } catch {}
    return best;
  }

  function ingestDetections(rawFaces, w, h, nowMs) {
    const matches = new Map(), used = new Set(), candidates = [];
    const trackTimeout = Math.max(280, Math.min(650, detectLatency * 3));
    for (let i = 0; i < rawFaces.length; i++) {
      const rf = rawFaces[i];
      const x = (rf.x1 + rf.x2) * w / 2, y = (rf.y1 + rf.y2) * h / 2;
      const area = Math.max(1, (rf.x2 - rf.x1) * w * (rf.y2 - rf.y1) * h);
      const iod = Math.hypot((rf.lx - rf.rx) * w, (rf.ly - rf.ry) * h);
      for (const [id, st] of tracks) {
        if (nowMs - st.lastSeenMs > trackTimeout) continue;
        const oldArea = Math.max(1, (st.tBbox[2] - st.tBbox[0]) * (st.tBbox[3] - st.tBbox[1]));
        const ratio = area / oldArea;
        const distance = Math.hypot(x - st.tFcx, y - st.tFcy);
        const scale = Math.max(16, (iod + st.iod) / 2);
        const limit = Math.max(24, Math.min(Math.hypot(w, h) * 0.12, scale * 2.2));
        if (ratio < 0.35 || ratio > 2.85 || distance > limit) continue;
        candidates.push({ i, id, cost: distance / scale + 0.55 * Math.abs(Math.log(ratio)) });
      }
    }
    // Assign the strongest matches first so detector ordering cannot steal a nearby track.
    candidates.sort((a, b) => a.cost - b.cost);
    for (const { i, id } of candidates) {
      if (!matches.has(i) && !used.has(id)) { matches.set(i, id); used.add(id); }
    }

    for (const [index, rf] of rawFaces.entries()) {
      const lx = rf.lx * w, ly = rf.ly * h;
      const rx = rf.rx * w, ry = rf.ry * h;
      const x1 = rf.x1 * w, y1 = rf.y1 * h, x2 = rf.x2 * w, y2 = rf.y2 * h;
      const fcx = 0.5 * (x1 + x2), fcy = 0.5 * (y1 + y2);
      const iod = Math.max(12, Math.hypot(lx - rx, ly - ry));

      const bestId = matches.get(index) ?? null;

      if (bestId !== null) {
        const st = tracks.get(bestId);
        st.tLeft = [lx, ly];
        st.tRight = [rx, ry];
        st.quality = rf.quality ?? 1;
        if ((rf.blink ?? 0) <= 0.55 && st.quality >= 0.22) {
          st.tRawGaze = rf.gaze.slice();
          st.tGaze = Number.isFinite(st.lastReliableMs) && nowMs - st.lastReliableMs < 500
            ? filterGaze(st, rf.gaze, nowMs) : calibratedGaze(rf.gaze);
          st.lastReliableMs = nowMs;
        }
        st.blink = rf.blink ?? 0;
        if (rf.expr) st.expr = rf.expr;
        if (typeof rf.headRollDeg === "number") st.headRollDeg = rf.headRollDeg;
        st.tBbox = [x1, y1, x2, y2];
        st.tFcx = fcx;
        st.tFcy = fcy;
        st.iod = iod;
        st.visL = rf.visL ?? 1;
        st.visR = rf.visR ?? 1;
        st.eyeWeightL = rf.eyeWeightL ?? st.visL;
        st.eyeWeightR = rf.eyeWeightR ?? st.visR;
        st.lastSeenMs = nowMs;
      } else {
        const tid = nextTrackId++;
        tracks.set(tid, {
          id: tid,
          // Rendered (interpolated) state
          left: [lx, ly],
          right: [rx, ry],
          gaze: calibratedGaze(rf.gaze),
          bbox: [x1, y1, x2, y2],
          fcx,
          fcy,
          // Target (latest detected) state
          tLeft: [lx, ly],
          tRight: [rx, ry],
          tGaze: calibratedGaze(rf.gaze),
          tRawGaze: rf.gaze.slice(),
          tBbox: [x1, y1, x2, y2],
          tFcx: fcx,
          tFcy: fcy,
          iod,
          visL: rf.visL ?? 1,
          visR: rf.visR ?? 1,
          eyeWeightL: rf.eyeWeightL ?? rf.visL ?? 1,
          eyeWeightR: rf.eyeWeightR ?? rf.visR ?? 1,
          blink: rf.blink ?? 0,
          expr: rf.expr || null,
          headRollDeg: rf.headRollDeg || 0,
          quality: rf.quality ?? 1,
          lastReliableMs: (rf.blink ?? 0) <= 0.55 && (rf.quality ?? 1) >= 0.22 ? nowMs : -Infinity,
          lastSeenMs: nowMs,
        });
      }
    }

    // Expire stale tracks after a short grace period.
    for (const [tid, st] of tracks.entries()) {
      if (nowMs - st.lastSeenMs > trackTimeout) {
        tracks.delete(tid);
      }
    }
    history.update(tracks, nowMs);
    if (!isStudio && !settings.showHeatmap) return;
    const measured = [...tracks.values()].filter((t) => t.lastSeenMs === nowMs).map((t) => ({
      id: t.id, blink: t.blink, gazeValid: gazeIsFresh(t, nowMs),
      eyeMid: [(t.tLeft[0] + t.tRight[0]) / 2, (t.tLeft[1] + t.tRight[1]) / 2],
      gaze: t.tGaze, bbox: t.tBbox, faceCenter: [t.tFcx, t.tFcy], iod: t.iod, cmPerPx: AVG_IOD_CM / t.iod,
      yawDeg: Math.atan2(t.tGaze[0], Math.max(Math.abs(t.tGaze[2]), 1e-4)) * 180 / Math.PI,
      pitchDeg: Math.asin(Math.max(-1, Math.min(1, t.tGaze[1]))) * 180 / Math.PI,
    }));
    raycastTargets(measured, w, h);
    for (const face of measured) if (!face.gazeValid) face.target = null;
    if (settings.showHeatmap) addHeat(measured, w, h);
    if (isStudio) {
      const faces = [...tracks.values()].filter((t) => t.lastSeenMs === nowMs).map((t) => {
        const [lx, ly] = t.tLeft, [rx, ry] = t.tRight;
        const mx = (lx + rx) / 2, my = (ly + ry) / 2;
        const hw = Math.max(t.iod * 1.15, 42), hh = hw * 0.56;
        const angles = (g) => [Math.atan2(g[0], Math.max(Math.abs(g[2]), 1e-4)) * 180 / Math.PI,
          Math.asin(Math.max(-1, Math.min(1, g[1]))) * 180 / Math.PI];
        const target = measured.find((f) => f.id === t.id)?.target;
        return { id: t.id, angles: angles(t.tGaze), rawAngles: angles(t.tRawGaze), gaze: t.tGaze.slice(),
          target: target ? { zone: target.zone, isPerson: target.isPerson, isCam: target.isCam } : null,
          blink: t.blink, quality: t.quality, gazeValid: gazeIsFresh(t, nowMs),
          bbox: [t.tBbox[0] / w, t.tBbox[1] / h, t.tBbox[2] / w, t.tBbox[3] / h],
          crop: [Math.max(0, mx - hw) / w, Math.max(0, my - hh) / h,
            Math.min(w, mx + hw) / w, Math.min(h, my + hh) / h] };
      });
      window.dispatchEvent(new CustomEvent("gaze3d-studio-data", { detail: {
        faces, primaryId: history.primaryId, samples: history.samples.slice(), backend: backendLabel,
      } }));
    }
  }

  function stepInterpolatedFaces(w, h, dtSec) {
    // Exponential smoothing factor independent of monitor refresh rate (60Hz/120Hz/144Hz)
    const s = Math.max(0.0, Math.min(0.88, settings.smoothing));
    const speedGaze = 48;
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
        eyeWeightL: st.eyeWeightL,
        eyeWeightR: st.eyeWeightR,
        blink: st.blink,
        expr: st.expr || null,
        headRollDeg: st.headRollDeg || 0,
        gazeValid: gazeIsFresh(st, performance.now()),
        quality: st.quality,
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

  function rayToEdge(x, y, ux, uy, w, h) {
    const tx = ux > 1e-5 ? (w - x) / ux : ux < -1e-5 ? -x / ux : Infinity;
    const ty = uy > 1e-5 ? (h - y) / uy : uy < -1e-5 ? -y / uy : Infinity;
    const length = Math.max(0, Math.min(tx, ty, Math.hypot(w, h)));
    return [x + ux * length, y + uy * length];
  }

  function raycastTargets(faces, w, h) {
    for (const p of faces) {
      const [ox, oy] = p.eyeMid;
      const [gx, gy, gz] = p.gaze;
      const focal = 0.9 * Math.max(w, h);
      const dx = gx + (ox - w * 0.5) / focal * gz;
      const dy = -gy + (oy - h * 0.5) / focal * gz;
      const d2d = Math.hypot(dx, dy);

      const camX = -(ox - w * 0.5) / focal, camY = (oy - h * 0.5) / focal;
      const alignment = (gx * camX + gy * camY + gz) / Math.hypot(camX, camY, 1);
      if (alignment > Math.cos(5 * Math.PI / 180)) {
        // A camera-directed gaze has no reliable direction across the image.
        p.target = { zone: "CAMERA LOCK", hit: [ox, oy], distCm: null, isPerson: false, isCam: true };
        continue;
      }
      if (d2d < 1e-4) { p.target = null; continue; }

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
        const faceDistance = Math.hypot((px - fcx) / (fw * 0.5), (py - fcy) / (fh * 0.5));
        if (faceDistance <= 1 && tF < bestT) {
          bestT = tF;
          bestHit = { zone: `P${o.id} FACE HIT`, hit: [px, py], distCm: perp * o.cmPerPx, isPerson: true, isCam: false };
          continue;
        }

        const ubTop = fy2 - fh * 0.05;
        const ubBot = Math.min(h, fy2 + fh * 1.7);
        const ubHalfW = fw * 0.85;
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
        const hDir = p.yawDeg > 10 ? "RIGHT" : p.yawDeg < -10 ? "LEFT" : "";
        const vDir = p.pitchDeg > 10 ? "UP" : p.pitchDeg < -10 ? "DOWN" : "";
        const zone = (hDir || vDir) ? `LOOKING ${[vDir, hDir].filter(Boolean).join(" ")}` : "FORWARD";
        p.target = { zone, hit: rayToEdge(ox, oy, ux, uy, w, h), distCm: null, isPerson: false, isCam: false, isBoundary: true };
      }
    }
  }

  function renderOverlay(faces, w, h) {
    const ctx = overlayCtx;
    const scale = Math.max(0.55, Math.min(1.5, Math.min(w, h) / 720));
    ctx.clearRect(0, 0, w, h);
    drawAnatomy(ctx, w, h);
    const active = settings.showAllFaces ? faces : faces.length
      ? [faces.find((f) => f.id === history.primaryId) || faces[0]] : [];

    if (!settings.showGaze) {
      drawBodyLanguageCard(ctx, faces, active, w, h, scale);
      return;
    }
    if (settings.showHeatmap && heatReady && heatCanvas) {
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(heatCanvas, 0, 0, w, h);
      ctx.restore();
    }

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

    for (const f of active) {
      if (!f.target || !f.gazeValid) continue;
      const isGold = f.target.isPerson;
      const isGreen = f.target.isCam;
      const core = isGold ? "#ffe4a5" : isGreen ? "#c8ffdc" : "#cdf5ff";
      const mid = isGold ? "#f8b946" : isGreen ? "#78eb91" : "#46cdf5";
      const tint = isGold ? "rgba(245, 180, 60, 0.14)" : isGreen ? "rgba(105, 235, 140, 0.14)" : "rgba(65, 205, 248, 0.14)";

      const [lx, ly] = f.leftEye;
      const [rx, ry] = f.rightEye;
      const [mx, my] = f.eyeMid;
      const [tx, ty] = f.target.hit;
      if (isGreen) {
        const [ex, ey] = eyeAnchor(f, w / 2, h / 2);
        drawEyeMarker(ctx, ex, ey, scale);
        continue;
      }
      const dx = tx - mx, dy = ty - my;
      const len = Math.hypot(dx, dy);
      if (len < 6) continue;
      if (settings.beamStyle === "astra") {
        const [ex, ey] = eyeAnchor(f, tx, ty);
        const [endX, endY] = f.target.isBoundary
          ? rayToEdge(ex, ey, dx / len, dy / len, w, h) : [tx, ty];
        const vx = endX - ex, vy = endY - ey;
        const length = Math.hypot(vx, vy);
        if (length >= 6) drawWhiteSightline(ctx, f, ex, ey, endX, endY, vx, vy, length, scale);
        continue;
      }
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

    const primary = faces.find((f) => f.id === history.primaryId) || active[0];
    if (settings.beamStyle !== "astra" && !isStudio && primary && h >= 220 && w >= 360) {
      if (settings.showEyeInset && activeVideo) drawEyeInset(ctx, primary, w, h);
      if (settings.showMovementChart && w >= 520 && history.samples.length) drawMovementChart(ctx, primary.id, w, h);
    }

    if (settings.showHud && settings.beamStyle === "astra") {
      const label = faces.length && !faces.some((f) => f.gazeValid) ? "GAZE UNCERTAIN" : "SIMULATED SIGHTLINE";
      ctx.save();
      ctx.font = "600 10px monospace";
      const width = ctx.measureText(label).width + 16;
      ctx.fillStyle = "rgba(14, 18, 24, 0.72)";
      ctx.beginPath(); ctx.roundRect(w - width - 10, h - 27, width, 19, 4); ctx.fill();
      ctx.fillStyle = "#f8faff"; ctx.fillText(label, w - width - 2, h - 14);
      ctx.restore();
    } else if (settings.showHud) {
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
        ctx.fillText(f.blink > 0.55 ? "Eyes closed · holding gaze" :
          `Y:${f.yawDeg >= 0 ? "+" : ""}${f.yawDeg.toFixed(1)}° P:${f.pitchDeg >= 0 ? "+" : ""}${f.pitchDeg.toFixed(1)}°${dist}`, m + 9, y1 + 35 * scale);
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

    drawBodyLanguageCard(ctx, faces, active, w, h, scale);
  }

  let latestBodyLanguage = null;

  function drawBodyLanguageCard(ctx, faces, active, w, h, scale) {
    if (!settings.showBodyLanguage || typeof window === "undefined" || !window.GazeBodyLanguage || !active.length) {
      latestBodyLanguage = null;
      return;
    }
    const nowSec = performance.now() / 1000;
    const primary = active.find((f) => f.target?.isPerson) || active[0];
    if (!primary) return;

    const read = window.GazeBodyLanguage.analyze(primary, nowSec);
    window.GazeBodyLanguage.prune(new Set(faces.map((f) => f.id)));
    latestBodyLanguage = { subject: `P${primary.id}`, ...read };

    const m = Math.max(10, 12 * scale);
    const cardW = Math.max(220, Math.min(w * 0.46, 305 * scale));
    const cardH = Math.max(44, 50 * scale);
    // Avoid overlapping Eye Inset in 3D beam mode by placing at top-center; bottom-left in astra mode
    const x1 = settings.beamStyle === "astra" ? m : Math.max(m, (w - cardW) * 0.5);
    const y1 = settings.beamStyle === "astra" ? Math.max(m, h - cardH - 42) : m;

    ctx.save();
    ctx.fillStyle = "rgba(10, 14, 22, 0.82)";
    ctx.strokeStyle = "rgba(248, 185, 70, 0.65)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(x1, y1, cardW, cardH, 7);
    ctx.fill();
    ctx.stroke();
    ctx.font = `600 ${Math.round(11 * scale)}px monospace`;
    ctx.fillStyle = "#f8b946";
    ctx.fillText(`P${primary.id} · ${read.state} (${read.confidence}%)`, x1 + 9, y1 + 18 * scale);
    ctx.font = `${Math.round(9.5 * scale)}px monospace`;
    ctx.fillStyle = "#cfe0f5";
    const cueLine = `${read.cues.join(" · ")} · ${read.blinkBpm} bpm`;
    ctx.fillText(cueLine.slice(0, 46), x1 + 9, y1 + 36 * scale);
    ctx.restore();
  }

  function eyeAnchor(face, tx, ty) {
    const left = face.visL >= 0.45 && face.eyeWeightL >= 0.22;
    const right = face.visR >= 0.45 && face.eyeWeightR >= 0.22;
    if (left && !right) return face.leftEye;
    if (right && !left) return face.rightEye;
    if (face.eyeWeightL > face.eyeWeightR * 2) return face.leftEye;
    if (face.eyeWeightR > face.eyeWeightL * 2) return face.rightEye;
    const dl = Math.hypot(face.leftEye[0] - tx, face.leftEye[1] - ty);
    const dr = Math.hypot(face.rightEye[0] - tx, face.rightEye[1] - ty);
    return dl <= dr ? face.leftEye : face.rightEye;
  }

  function drawEyeMarker(ctx, x, y, scale) {
    const radius = Math.max(4, 6 * scale);
    ctx.save();
    ctx.fillStyle = "#191c22";
    ctx.beginPath(); ctx.arc(x, y, radius + 1, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#f8faff";
    ctx.lineWidth = Math.max(1.4, 1.6 * scale);
    ctx.beginPath(); ctx.arc(x, y, radius, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, Math.max(1.5, 2 * scale), 0, Math.PI * 2); ctx.fill();
    ctx.restore();
  }

  function drawWhiteSightline(ctx, face, mx, my, tx, ty, dx, dy, len, scale) {
    const px = -dy / len, py = dx / len;
    ctx.save();
    ctx.lineCap = "round";
    ctx.strokeStyle = "rgba(20, 22, 26, 0.75)";
    ctx.lineWidth = Math.max(3, 3.2 * scale);
    ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(tx, ty); ctx.stroke();
    ctx.strokeStyle = "#f8faff";
    ctx.lineWidth = Math.max(1.4, 1.6 * scale);
    ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(tx, ty); ctx.stroke();
    if (len > 60 * scale) {
      const tick = Math.max(3, 4.5 * scale);
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const fraction of [0.25, 0.5, 0.75]) {
        const x = mx + dx * fraction, y = my + dy * fraction;
        ctx.moveTo(x - px * tick, y - py * tick);
        ctx.lineTo(x + px * tick, y + py * tick);
      }
      ctx.stroke();
    }
    drawEyeMarker(ctx, mx, my, scale);
    if (settings.showReticle && !face.target.isBoundary) {
      const radius = Math.max(11, 15 * scale), tick = Math.max(4, 5.5 * scale);
      ctx.strokeStyle = "rgba(20, 22, 26, 0.75)";
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.arc(tx, ty, radius + 1, 0, Math.PI * 2); ctx.stroke();
      ctx.strokeStyle = "#f8faff"; ctx.lineWidth = Math.max(1.4, 1.6 * scale);
      ctx.beginPath(); ctx.arc(tx, ty, radius, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = "#f8faff";
      ctx.beginPath(); ctx.arc(tx, ty, Math.max(3, 4 * scale), 0, Math.PI * 2); ctx.fill();
      ctx.beginPath();
      for (let i = 0; i < 4; i++) {
        const x = Math.cos(i * Math.PI / 2), y = Math.sin(i * Math.PI / 2);
        ctx.moveTo(tx + x * (radius - 1), ty + y * (radius - 1));
        ctx.lineTo(tx + x * (radius + tick), ty + y * (radius + tick));
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawEyeInset(ctx, face, w, h) {
    const margin = 10;
    const pw = Math.min(200, w * 0.34), ph = pw * 0.56;
    const x = margin, y = h - margin - ph - 23;
    const [x1, y1, x2, y2] = face.crop;
    if (x2 <= x1 || y2 <= y1) return;
    ctx.save();
    ctx.fillStyle = "rgba(10, 16, 26, 0.91)";
    ctx.beginPath(); ctx.roundRect(x, y, pw, ph + 23, 6); ctx.fill();
    ctx.strokeStyle = "#466379"; ctx.stroke();
    ctx.save();
    ctx.beginPath(); ctx.rect(x + 2, y + 2, pw - 4, ph - 3); ctx.clip();
    const [sx0, sy0, sw, sh] = activeSourceRect;
    const sx = activeVideo.videoWidth * sw / w, sy = activeVideo.videoHeight * sh / h;
    try {
      ctx.drawImage(activeVideo, sx0 * activeVideo.videoWidth + x1 * sx,
        sy0 * activeVideo.videoHeight + y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy,
        x + 2, y + 2, pw - 4, ph - 3);
      ctx.fillStyle = "#8bf0ff";
      for (const [eye, visible] of [[face.leftEye, face.visL], [face.rightEye, face.visR]]) {
        if (visible < 0.45) continue;
        const ex = x + 2 + (eye[0] - x1) / (x2 - x1) * (pw - 4);
        const ey = y + 2 + (eye[1] - y1) / (y2 - y1) * (ph - 3);
        ctx.beginPath(); ctx.arc(ex, ey, 2, 0, Math.PI * 2); ctx.fill();
      }
    } catch {}
    ctx.restore();
    ctx.font = "600 10px monospace";
    ctx.fillStyle = "#d6eaff";
    ctx.fillText(`P${face.id}  ·  EYE DETAIL`, x + 7, y + ph + 15);
    ctx.restore();
  }

  function drawMovementChart(ctx, id, w, h) {
    const pw = Math.min(330, w * 0.45), ph = 112;
    const x = w - pw - 10, y = h - ph - 10;
    const left = x + 32, right = x + pw - 8, top = y + 27, bottom = y + ph - 13;
    const end = history.samples[history.samples.length - 1].time;
    const start = end - 8000;
    ctx.save();
    ctx.fillStyle = "rgba(10, 16, 26, 0.91)";
    ctx.strokeStyle = "#466379";
    ctx.beginPath(); ctx.roundRect(x, y, pw, ph, 6); ctx.fill(); ctx.stroke();
    ctx.font = "600 10px monospace";
    ctx.fillStyle = "#d6eaff"; ctx.fillText(`P${id}  ·  GAZE ANGLES`, x + 8, y + 15);
    for (const [label, color, offset] of [["H", "#46cdf5", 0], ["V", "#f8b946", 18]]) {
      ctx.fillStyle = color; ctx.fillText(label, x + pw - 34 + offset, y + 15);
    }
    ctx.font = "9px monospace";
    for (const deg of [-45, 0, 45]) {
      const gy = bottom - (deg + 45) / 90 * (bottom - top);
      ctx.strokeStyle = deg === 0 ? "#597183" : "#293847";
      ctx.beginPath(); ctx.moveTo(left, gy); ctx.lineTo(right, gy); ctx.stroke();
      ctx.fillStyle = "#aabed1"; ctx.fillText(`${deg}°`, x + 3, gy + 3);
    }
    for (const [key, color] of [["yaw", "#46cdf5"], ["pitch", "#f8b946"]]) {
      ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
      let prev = null;
      for (const sample of history.samples) {
        const px = left + (sample.time - start) / 8000 * (right - left);
        const py = bottom - (Math.max(-45, Math.min(45, sample[key])) + 45) / 90 * (bottom - top);
        if (!prev || sample.time - prev.time > 500) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
        prev = sample;
      }
      ctx.stroke();
    }
    ctx.fillStyle = "#aabed1"; ctx.fillText("−8s", left, y + ph - 3);
    ctx.fillText("now", right - 17, y + ph - 3);
    ctx.restore();
  }

  function requestDetection(video) {
    const now = performance.now();
    // First inference can take several seconds while the model loads.
    if (detectInFlight && now - lastDetectAt > 15000) {
      detectInFlight = false;
      detectionError = "Detector timed out";
    }
    if (detectInFlight) return;
    if (now < blockedRetryAt) return;
    // Target ~20 Hz detection (60 FPS smooth interpolation fills every frame between!)
    if (now - lastDetectAt < 48) return;
    const isLiveStream = Boolean(video.srcObject);
    if (!isLiveStream && video.currentTime === lastVideoTime) return;

    const p = ensurePort();
    if (!p) return;

    // Adapt image detail to measured inference latency, keeping one frame in flight.
    const maxCapW = settings.anatomyEnabled ? Math.max(960,captureWidth) : captureWidth;
    const [sx, sy, sw, sh] = activeSourceRect;
    const sourceW = video.videoWidth * sw, sourceH = video.videoHeight * sh;
    const scale = Math.min(1, maxCapW / Math.max(1, sourceW), 1152 / Math.max(1, sourceW, sourceH));
    const cw = Math.max(64, Math.round(sourceW * scale));
    const ch = Math.max(64, Math.round(sourceH * scale));
    if (captureCanvas.width !== cw || captureCanvas.height !== ch) {
      captureCanvas.width = cw;
      captureCanvas.height = ch;
    }

    let dataUrl;
    try {
      captureCtx.drawImage(video, sx * video.videoWidth, sy * video.videoHeight,
        sourceW, sourceH, 0, 0, cw, ch);
      dataUrl = captureCanvas.toDataURL("image/jpeg", 0.88);
      corsBlocked = false;
    } catch (err) {
      corsBlocked = err?.name === "SecurityError";
      detectionError = corsBlocked ? "Site does not allow video frame access" : "Video frame unavailable";
      if (isStudio) window.dispatchEvent(new CustomEvent("gaze3d-studio-error", { detail: detectionError }));
      blockedRetryAt = now + 2000;
      tracks.clear();
      history.reset();
      return;
    }

    detectInFlight = true;
    lastDetectAt = now;
    lastVideoTime = video.currentTime;
    pendingReqId = ++reqSeq;

    try {
      p.postMessage({
        reqId: pendingReqId,
        generation: videoGeneration,
        dataUrl,
        maxFaces: settings.maxFaces,
        eyeSensitivity: settings.eyeSensitivity,
        anatomy: settings.anatomyEnabled,
        gaze: settings.showGaze || settings.showBodyLanguage,
      });
    } catch {
      detectInFlight = false;
      lastVideoTime = -1;
      blockedRetryAt = now + 1000;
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

    // Video discovery forces layout reads, so avoid scanning on every paint.
    let candidate = activeVideo;
    if (now - lastScanAt >= 300 || !candidate?.isConnected) {
      candidate = findBestVideo();
      lastScanAt = now;
    }
    if (!candidate) {
      if (activeVideo) {
        activeVideo.removeEventListener("seeking", onVideoSeeking);
        activeVideo.removeEventListener("loadedmetadata", onVideoSeeking);
        resetTracking();
      }
      activeVideo = null;
      hideOverlay();
      return;
    }
    if (candidate !== activeVideo) {
      clearHeatmap();
      if (activeVideo) {
        activeVideo.removeEventListener("seeking", onVideoSeeking);
        activeVideo.removeEventListener("loadedmetadata", onVideoSeeking);
      }
      resetTracking();
      activeVideo = candidate;
      activeVideo.addEventListener("seeking", onVideoSeeking);
      activeVideo.addEventListener("loadedmetadata", onVideoSeeking);
      corsBlocked = false;
      blockedRetryAt = 0;
      // Resize the capture surface when changing videos, even at the same size.
      if (captureCanvas) captureCanvas.width = 1;
    }

    const vRect = getRenderedVideoRect(activeVideo);
    if (!vRect) {
      hideOverlay();
      return;
    }

    ensureOverlay();
    const nextSourceKey = vRect.source.map((n) => n.toFixed(4)).join(":");
    if (nextSourceKey !== sourceKey) {
      sourceKey = nextSourceKey;
      activeSourceRect = vRect.source;
      resetTracking();
    }
    const w = Math.round(vRect.width);
    const h = Math.round(vRect.height);
    if (overlayCanvas.width !== w || overlayCanvas.height !== h) {
      resetTracking();
      overlayCanvas.width = w;
      overlayCanvas.height = h;
    }
    overlayCanvas.style.display = "block";
    overlayCanvas.style.left = `${Math.round(vRect.left)}px`;
    overlayCanvas.style.top = `${Math.round(vRect.top)}px`;
    overlayCanvas.style.width = `${w}px`;
    overlayCanvas.style.height = `${h}px`;
    ensureLiveBar(vRect);

    requestDetection(activeVideo);
    const faces = stepInterpolatedFaces(w, h, dtSec);
    if (isStudio && studioQuiet) overlayCtx.clearRect(0, 0, w, h);
    else renderOverlay(faces, w, h);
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
      if (isStudio) settings.enabled = true;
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
    if (isStudio) settings.enabled = true;
    if (changes.anatomyAnimate || changes.anatomyLayer) anatomyAnimStart = null;
    if (changes.enabled || changes.maxFaces || changes.eyeSensitivity || changes.anatomyEnabled || changes.showGaze) {
      resetTracking();
      if (changes.anatomyEnabled) {
        if (anatomyError) anatomyRenderer = null;
        anatomyError = ""; anatomyPoseError = "";
      }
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
        enabled: settings.enabled,
        hasVideo: Boolean(activeVideo),
        faces: tracks.size,
        reliableFaces: [...tracks.values()].filter((track) => gazeIsFresh(track, performance.now())).length,
        corsBlocked,
        error: detectionError,
        backend: backendLabel,
        anatomyError: anatomyError || anatomyPoseError,
        anatomyEnabled: settings.anatomyEnabled,
        anatomyTracked: anatomyTracks.tracks.length,
      });
      return true;
    }
    return false;
  });

  loadSettingsAndStart();
})();
