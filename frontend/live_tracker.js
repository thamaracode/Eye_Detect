/**
 * Instant Real-Time Browser GPU 3D Eye-Gaze Tracker for Local Videos.
 * Runs MediaPipe FaceLandmarker on WebGL GPU directly over an HTML5 <video>
 * with full native audio, instant scrubbing, One-Euro smoothing, and razor-thin
 * 3D gaze hairlines, target reticles, depth rings, eye inset, and telemetry HUD.
 */

import { RadiographicXrayRenderer } from "./xray_renderer.js";

const VISION_ROOT = "/assets/vision";

const LEFT_IRIS = 468;
const RIGHT_IRIS = 473;
const L_OUT = 263, L_IN = 362, L_TOP = 386, L_BOT = 374;
const R_OUT = 33, R_IN = 133, R_TOP = 159, R_BOT = 145;
const AVG_IOD_CM = 6.3;

class OneEuroVec {
  constructor(minCutoff = 1.6, beta = 0.08, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.xPrev = null;
    this.dxPrev = null;
    this.tPrev = null;
  }
  _alpha(cutoff, dt) {
    const tau = 1.0 / (2.0 * Math.PI * Math.max(cutoff, 1e-4));
    return 1.0 / (1.0 + tau / Math.max(dt, 1e-4));
  }
  filter(x, tSec) {
    if (!this.xPrev) {
      this.xPrev = x.slice();
      this.dxPrev = x.map(() => 0);
      this.tPrev = tSec;
      return x.slice();
    }
    const dt = Math.max(0.004, Math.min(0.25, tSec - this.tPrev));
    const aD = this._alpha(this.dCutoff, dt);
    let speedSq = 0;
    const dxHat = x.map((v, i) => {
      const dx = (v - this.xPrev[i]) / dt;
      const dh = aD * dx + (1 - aD) * this.dxPrev[i];
      speedSq += dh * dh;
      return dh;
    });
    const cutoff = this.minCutoff + this.beta * Math.sqrt(speedSq);
    const a = this._alpha(cutoff, dt);
    const xHat = x.map((v, i) => a * v + (1 - a) * this.xPrev[i]);
    this.xPrev = xHat;
    this.dxPrev = dxHat;
    this.tPrev = tSec;
    return xHat;
  }
}

export class LocalGpuGazePlayer {
  constructor(videoEl, canvasEl, getConfigFn, onStatusFn) {
    this.video = videoEl;
    this.canvas = canvasEl;
    this.ctx = canvasEl.getContext("2d");
    this.getConfig = getConfigFn;
    this.onStatus = onStatusFn || (() => {});
    this.landmarker = null;
    this.objDetector = null;
    this.running = false;
    this.rafId = null;
    this.lastVideoTime = -1;
    this.tracks = new Map();
    this.nextTrackId = 1;
    this.fpsSamples = [];
    this.lastFrameAt = 0;
    this.frameCounter = 0;
    this.lastObjects = [];
    this.objectInit = null;
    this.objectRetryAt = 0;
    this.xrayRenderer = null;
    this.xrayInitAttempted = false;
    this.vision = null;
    this.fileset = null;
    this.lastObjectAt = -Infinity;
    this.videoCallback = false;

    // Planar calibration parameters (yaw/pitch bias & scale correction)
    this.calibration = {
      active: false,
      yawBias: 0,
      pitchBias: 0,
      yawGain: 1.0,
      pitchGain: 1.0,
      residualDeg: null,
      quality: "Uncalibrated",
    };

    // Live heatmap accumulator (64x36 normalized grid)
    this.hmW = 64;
    this.hmH = 36;
    this.heatmap = new Float32Array(this.hmW * this.hmH);
    this.hmCanvas = document.createElement("canvas");
    this.hmCanvas.width = this.hmW;
    this.hmCanvas.height = this.hmH;
    this.hmCtx = this.hmCanvas.getContext("2d");

    // Unified session event & fixation buffer (for JSON/CSV export)
    this.sessionEvents = [];
    this.fixations = [];
    this._activeFix = new Map();
    this.latestPrimaryRaw = null;
  }

  clearHeatmap() {
    this.heatmap.fill(0);
  }

  resetSession() {
    this.sessionEvents = [];
    this.fixations = [];
    this._activeFix.clear();
    this.clearHeatmap();
  }

  setCalibration(cal) {
    this.calibration = { ...this.calibration, ...cal };
  }

  getLatestRawAngles() {
    return this.latestPrimaryRaw;
  }

  exportSessionJson(sourceLabel = "live_session") {
    this._flushFixations();
    return {
      schema: "gaze3d-session-v1",
      metadata: {
        source: sourceLabel,
        exported_at: new Date().toISOString(),
        calibration: this.calibration,
      },
      summary: {
        total_events: this.sessionEvents.length,
        confirmed_fixations: this.fixations.length,
        min_fixation_ms: 250,
      },
      fixations: this.fixations,
      events: this.sessionEvents,
    };
  }

  exportSessionCsv() {
    this._flushFixations();
    const rows = [
      "frame,t_sec,subject_id,yaw_deg,pitch_deg,gaze_x,gaze_y,gaze_z,target,is_locked,hit_x,hit_y,distance_cm",
    ];
    for (const ev of this.sessionEvents) {
      const g = ev.gaze_3d;
      rows.push([
        ev.frame, ev.t_sec, ev.subject_id, ev.yaw_deg, ev.pitch_deg,
        g[0], g[1], g[2], `"${(ev.target || "").replace(/"/g, '""')}"`,
        ev.is_locked, ev.hit_x ?? "", ev.hit_y ?? "", ev.distance_cm ?? "",
      ].join(","));
    }
    return rows.join("\n");
  }

  _flushFixations() {
    for (const [sid, fx] of this._activeFix.entries()) {
      const dur = fx.lastSec - fx.startSec;
      if (dur >= 0.25) {
        this.fixations.push({
          subject_id: `P${sid}`,
          target: fx.zone,
          start_sec: Number(fx.startSec.toFixed(2)),
          end_sec: Number(fx.lastSec.toFixed(2)),
          duration_ms: Math.round(dur * 1000),
          frames: fx.frames,
        });
      }
      this._activeFix.delete(sid);
    }
  }

  async init() {
    if (this.landmarker) return;
    this.onStatus("Loading WebGL GPU FaceLandmarker…");
    const visionMod = await import(`${VISION_ROOT}/vision_bundle.mjs`);
    const fileset = await visionMod.FilesetResolver.forVisionTasks(`${VISION_ROOT}/wasm`);
    this.vision = visionMod;
    this.fileset = fileset;
    const cfg = this.getConfig();
    try {
      this.landmarker = await visionMod.FaceLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: "/api/model/face_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numFaces: Math.max(1, Math.min(12, cfg.maxFaces)),
        minFaceDetectionConfidence: 0.28,
        minFacePresenceConfidence: 0.28,
        minTrackingConfidence: 0.28,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
      });
      this.onStatus("GPU Real-Time Active");
    } catch {
      this.landmarker = await visionMod.FaceLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: "/api/model/face_landmarker.task",
          delegate: "CPU",
        },
        runningMode: "VIDEO",
        numFaces: Math.max(1, Math.min(12, cfg.maxFaces)),
        minFaceDetectionConfidence: 0.28,
        minFacePresenceConfidence: 0.28,
        minTrackingConfidence: 0.28,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
      });
      this.onStatus("WASM Real-Time Active");
    }

    if (cfg.enableObjects) this._initObjects();
  }

  _initObjects() {
    if (this.objDetector || this.objectInit || !this.vision || performance.now() < this.objectRetryAt) return;
    this.objectRetryAt = performance.now() + 10000;
    this.objectInit = (async () => {
      const { ObjectDetector } = this.vision;
      try {
        this.objDetector = await ObjectDetector.createFromOptions(this.fileset, {
          baseOptions: {
            modelAssetPath: "/api/model/efficientdet_lite0.tflite",
            delegate: "GPU",
          },
          runningMode: "VIDEO",
          scoreThreshold: 0.38,
          maxResults: 10,
        });
      } catch {
        try {
          this.objDetector = await ObjectDetector.createFromOptions(this.fileset, {
            baseOptions: {
              modelAssetPath: "/api/model/efficientdet_lite0.tflite",
              delegate: "CPU",
            },
            runningMode: "VIDEO",
            scoreThreshold: 0.38,
            maxResults: 10,
          });
        } catch {
          this.objDetector = null;
        }
      }
    })().finally(() => { this.objectInit = null; });
  }

  async start() {
    await this.init();
    this.tracks.clear();
    this.nextTrackId = 1;
    this.lastVideoTime = -1;
    this.lastFrameAt = 0;
    this.lastObjectAt = -Infinity;
    this.lastObjects = [];
    this.running = true;
    if (this.video.paused) {
      await this.video.play().catch(() => {});
    }
    this._loop();
  }

  stop() {
    this.running = false;
    if (this.rafId) {
      if (this.videoCallback) this.video.cancelVideoFrameCallback(this.rafId);
      else cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
  }

  _loop() {
    if (!this.running) return;
    this.videoCallback = typeof this.video.requestVideoFrameCallback === "function";
    this.rafId = this.videoCallback
      ? this.video.requestVideoFrameCallback(() => this._loop())
      : requestAnimationFrame(() => this._loop());

    if (this.video.readyState < 2 || this.video.videoWidth === 0) return;
    if (this.canvas.width !== this.video.videoWidth || this.canvas.height !== this.video.videoHeight) {
      this.canvas.width = this.video.videoWidth;
      this.canvas.height = this.video.videoHeight;
    }

    if (!this.video.srcObject && this.video.currentTime === this.lastVideoTime) return;
    if (!this.video.srcObject && this.lastVideoTime >= 0 && (this.video.currentTime < this.lastVideoTime ||
        this.video.currentTime - this.lastVideoTime > 0.5)) {
      this.tracks.clear();
      this.lastObjects = [];
      this.lastObjectAt = -Infinity;
    }
    this.lastVideoTime = this.video.currentTime;

    const now = performance.now();
    if (this.lastFrameAt > 0) {
      const fps = 1000 / Math.max(1, now - this.lastFrameAt);
      this.fpsSamples.push(fps);
      if (this.fpsSamples.length > 15) this.fpsSamples.shift();
    }
    this.lastFrameAt = now;
    this.frameCounter++;

    const result = this.landmarker.detectForVideo(this.video, now);
    const cfg = this.getConfig();
    const faces = this._processDetections(result, this.canvas.width, this.canvas.height, now / 1000, cfg);

    if (cfg.enableObjects && !this.objDetector) this._initObjects();
    // Object detection runs at a lower rate than face tracking.
    if (cfg.enableObjects && this.objDetector) {
      if (now - this.lastObjectAt >= 200) {
        this.lastObjectAt = now;
        const objRes = this.objDetector.detectForVideo(this.video, now);
        this.lastObjects = (objRes.detections || [])
          .filter((d) => d.categories?.[0] && d.categories[0].categoryName.toLowerCase() !== "person")
          .map((d, idx) => ({
            id: idx + 1,
            label: d.categories[0].categoryName,
            score: d.categories[0].score || 0,
            bbox: [
              d.boundingBox.originX,
              d.boundingBox.originY,
              d.boundingBox.originX + d.boundingBox.width,
              d.boundingBox.originY + d.boundingBox.height,
            ],
            locked: false,
          }));
      } else {
        for (const o of this.lastObjects) o.locked = false;
      }
      this._associateObjects(faces, this.lastObjects);
    } else {
      this.lastObjects = [];
    }

    this._recordUnifiedEvents(faces, now / 1000);
    if (cfg.showXray && !this.xrayRenderer && !this.xrayInitAttempted && this.vision && this.fileset) {
      this.xrayInitAttempted = true;
      const xr = new RadiographicXrayRenderer();
      this.xrayRenderer = xr;
      xr.init(this.vision, this.fileset).catch((err) => {
        console.warn("X-Ray renderer init warning:", err);
      });
    }
    this._render(faces, cfg, this.lastObjects, result, now);
  }

  _associateObjects(faces, objects) {
    if (!faces.length || !objects.length) return;
    for (const p of faces) {
      if (p.target && (p.target.isPerson || p.target.isCam)) continue;
      const [ox, oy] = p.eyeMid;
      const [gx, gy, gz] = p.gaze;
      const focal = 0.9 * Math.max(this.canvas.width, this.canvas.height);
      const dx = gx + (ox - this.canvas.width * 0.5) / focal * gz;
      const dy = -gy + (oy - this.canvas.height * 0.5) / focal * gz;
      const d2d = Math.hypot(dx, dy);
      if (d2d < 1e-4) continue;
      const ux = dx / d2d, uy = dy / d2d;

      let bestObj = null, bestT = Infinity, bestPt = null;
      for (const obj of objects) {
        const [x1, y1, x2, y2] = obj.bbox;
        let tmin = p.iod * 0.7, tmax = 1e9;
        if (Math.abs(ux) < 1e-6) { if (ox < x1 || ox > x2) continue; }
        else {
          const tx1 = (x1 - ox) / ux, tx2 = (x2 - ox) / ux;
          tmin = Math.max(tmin, Math.min(tx1, tx2));
          tmax = Math.min(tmax, Math.max(tx1, tx2));
        }
        if (Math.abs(uy) < 1e-6) { if (oy < y1 || oy > y2) continue; }
        else {
          const ty1 = (y1 - oy) / uy, ty2 = (y2 - oy) / uy;
          tmin = Math.max(tmin, Math.min(ty1, ty2));
          tmax = Math.min(tmax, Math.max(ty1, ty2));
        }
        if (tmax >= tmin && tmin >= p.iod * 0.7 && tmin < bestT) {
          const th = 0.5 * (tmin + Math.min(tmax, tmin + 120));
          bestT = th;
          bestObj = obj;
          bestPt = [ox + ux * th, oy + uy * th];
        }
      }
      if (bestObj && bestPt) {
        bestObj.locked = true;
        p.target = {
          zone: `OBJ: ${bestObj.label.toUpperCase()} (${Math.round(bestObj.score * 100)}%)`,
          hit: bestPt,
          distCm: null,
          isPerson: false,
          isObject: true,
          isCam: false,
        };
      }
    }
  }

  _recordUnifiedEvents(faces, tSec) {
    const w = this.canvas.width || 1, h = this.canvas.height || 1;
    if (faces.length > 0) {
      this.latestPrimaryRaw = { yaw: faces[0].rawYawDeg, pitch: faces[0].rawPitchDeg };
    }
    const seen = new Set();
    for (const f of faces) {
      seen.add(f.id);
      const zone = f.target?.zone || "NONE";
      const hit = f.target?.hit;
      if (hit) {
        const gx = Math.round((hit[0] / w) * (this.hmW - 1));
        const gy = Math.round((hit[1] / h) * (this.hmH - 1));
        if (gx >= 0 && gx < this.hmW && gy >= 0 && gy < this.hmH) {
          this.heatmap[gy * this.hmW + gx] += 1;
        }
      }
      const cur = this._activeFix.get(f.id);
      if (cur && cur.zone === zone && (tSec - cur.lastSec) <= 0.35) {
        cur.lastSec = tSec;
        cur.frames++;
      } else {
        if (cur) {
          const dur = cur.lastSec - cur.startSec;
          if (dur >= 0.25) {
            this.fixations.push({
              subject_id: `P${f.id}`,
              target: cur.zone,
              start_sec: Number(cur.startSec.toFixed(2)),
              end_sec: Number(cur.lastSec.toFixed(2)),
              duration_ms: Math.round(dur * 1000),
              frames: cur.frames,
            });
          }
        }
        this._activeFix.set(f.id, { zone, startSec: tSec, lastSec: tSec, frames: 1 });
      }
      if (this.sessionEvents.length < 15000) {
        this.sessionEvents.push({
          frame: this.frameCounter,
          t_sec: Number(tSec.toFixed(3)),
          subject_id: `P${f.id}`,
          yaw_deg: Number(f.yawDeg.toFixed(1)),
          pitch_deg: Number(f.pitchDeg.toFixed(1)),
          gaze_3d: f.gaze.map((v) => Number(v.toFixed(4))),
          target: zone,
          is_locked: Boolean(f.target?.isPerson || f.target?.isObject),
          hit_x: hit ? Number(hit[0].toFixed(1)) : null,
          hit_y: hit ? Number(hit[1].toFixed(1)) : null,
          distance_cm: f.target?.distCm != null ? Number(f.target.distCm.toFixed(1)) : null,
        });
      }
    }
  }

  _irisOffset(lms, w, h) {
    if (lms.length <= RIGHT_IRIS) return [0, 0];
    const p = (i) => [lms[i].x * w, lms[i].y * h];
    const hRatio = (iris, c1, c2) => {
      const [lc, rc] = c1[0] < c2[0] ? [c1, c2] : [c2, c1];
      const vx = rc[0] - lc[0], vy = rc[1] - lc[1];
      const lenSq = vx * vx + vy * vy;
      if (lenSq < 4) return 0;
      const proj = ((iris[0] - lc[0]) * vx + (iris[1] - lc[1]) * vy) / lenSq;
      return Math.max(-1, Math.min(1, (proj - 0.5) * 2));
    };
    const vRatio = (iris, tp, bp, a, b) => {
      const sign = a[0] <= b[0] ? 1 : -1;
      const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
      const ux = sign * (b[0] - a[0]) / len, uy = sign * (b[1] - a[1]) / len;
      const hh = Math.abs((bp[0] - tp[0]) * -uy + (bp[1] - tp[1]) * ux);
      if (hh < 1.5) return 0;
      const up = (iris[0] - (tp[0] + bp[0]) * 0.5) * uy -
        (iris[1] - (tp[1] + bp[1]) * 0.5) * ux;
      return Math.max(-1, Math.min(1, up / Math.max(hh * 0.5, 1) - 0.05));
    };
    const li = p(LEFT_IRIS), lIn = p(L_IN), lOut = p(L_OUT), lTop = p(L_TOP), lBot = p(L_BOT);
    const ri = p(RIGHT_IRIS), rIn = p(R_IN), rOut = p(R_OUT), rTop = p(R_TOP), rBot = p(R_BOT);
    const lw = Math.hypot(lOut[0] - lIn[0], lOut[1] - lIn[1]);
    const rw = Math.hypot(rOut[0] - rIn[0], rOut[1] - rIn[1]);
    const widest = Math.max(lw, rw, 1e-4);
    const wl = lw / widest >= 0.42 ? (lw / widest) ** 2 : 0;
    const wr = rw / widest >= 0.42 ? (rw / widest) ** 2 : 0;
    const wsum = Math.max(wl + wr, 1e-4);
    const hx = (wl * hRatio(li, lIn, lOut) + wr * hRatio(ri, rIn, rOut)) / wsum;
    const hy = (wl * vRatio(li, lTop, lBot, lIn, lOut) + wr * vRatio(ri, rTop, rBot, rIn, rOut)) / wsum;
    return [hx, hy];
  }

  _estimateGaze3d(lms, matObj, bsObj, w, h, sens) {
    const m = matObj && matObj.data ? matObj.data : [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
    // MediaPipe JS matrix is row-major 4x4
    const bmap = {};
    if (bsObj && bsObj.categories) {
      for (const c of bsObj.categories) bmap[c.categoryName] = c.score;
    }
    const eyeWidth = (a, b) => Math.hypot((lms[a].x - lms[b].x) * w, (lms[a].y - lms[b].y) * h);
    const lw = eyeWidth(L_IN, L_OUT), rw = eyeWidth(R_IN, R_OUT);
    const widest = Math.max(lw, rw, 1e-4);
    const wl = lw / widest >= 0.42 ? (lw / widest) ** 2 : 0;
    const wr = rw / widest >= 0.42 ? (rw / widest) ** 2 : 0;
    const score = (l, r) => (wl * (bmap[l] || 0) + wr * (bmap[r] || 0)) / Math.max(wl + wr, 1e-4);
    const lookR = score("eyeLookOutLeft", "eyeLookInRight");
    const lookL = score("eyeLookInLeft", "eyeLookOutRight");
    const lookU = score("eyeLookUpLeft", "eyeLookUpRight");
    const rawD = score("eyeLookDownLeft", "eyeLookDownRight");
    const lookD = Math.max(0, (rawD - 0.18) / 0.82);

    const [ihx, ihy] = this._irisOffset(lms, w, h);
    let eyeYaw = (0.55 * (lookR - lookL) * (30 * Math.PI / 180) + 0.45 * ihx * (26 * Math.PI / 180)) * sens;
    let eyePitch = (0.52 * (lookU - lookD) * (22 * Math.PI / 180) + 0.48 * ihy * (18 * Math.PI / 180)) * sens;
    eyeYaw = Math.max(-0.66, Math.min(0.66, eyeYaw));
    eyePitch = Math.max(-0.49, Math.min(0.49, eyePitch));

    const ex = Math.sin(eyeYaw) * Math.cos(eyePitch);
    const ey = Math.sin(eyePitch);
    const ez = Math.cos(eyeYaw) * Math.cos(eyePitch);

    // R * eye_local (row-major 4x4: row 0 = m[0..2], row 1 = m[4..6], row 2 = m[8..10])
    let gx = m[0] * ex + m[1] * ey + m[2] * ez;
    let gy = m[4] * ex + m[5] * ey + m[6] * ez;
    let gz = m[8] * ex + m[9] * ey + m[10] * ez;
    const norm = Math.hypot(gx, gy, gz) || 1;
    return [gx / norm, gy / norm, gz / norm];
  }

  _matchTrack(cx, cy, iod, smoothing, usedIds) {
    let bestId = null;
    let bestDist = Infinity;
    const maxDist = Math.max(iod * 2.8, 95);
    for (const [tid, st] of this.tracks.entries()) {
      if (usedIds.has(tid)) continue;
      const d = Math.hypot(cx - st.cx, cy - st.cy);
      if (d < maxDist && d < bestDist) {
        bestDist = d;
        bestId = tid;
      }
    }
    if (bestId !== null) return this.tracks.get(bestId);

    const s = Math.max(0, Math.min(0.88, smoothing));
    const minCut = 8.0 * (1 - s) + 0.7 * s;
    const beta = 0.20 * (1 - s * 0.6);
    const tid = this.nextTrackId++;
    const st = {
      id: tid,
      cx,
      cy,
      gazeF: new OneEuroVec(minCut, beta),
      leftF: new OneEuroVec(minCut * 1.6, 0.05),
      rightF: new OneEuroVec(minCut * 1.6, 0.05),
      cropF: new OneEuroVec(Math.max(0.6, minCut * 0.5), 0.02),
      missed: 0,
    };
    this.tracks.set(tid, st);
    return st;
  }

  _processDetections(result, w, h, tSec, cfg) {
    const lmsList = result.faceLandmarks || [];
    const mats = result.facialTransformationMatrixes || [];
    const bss = result.faceBlendshapes || [];
    const seen = new Set();
    const faces = [];

    for (let i = 0; i < lmsList.length; i++) {
      const lms = lmsList[i];
      const lRaw = lms.length > RIGHT_IRIS
        ? [lms[LEFT_IRIS].x * w, lms[LEFT_IRIS].y * h]
        : [0.5 * (lms[L_IN].x + lms[L_OUT].x) * w, 0.5 * (lms[L_IN].y + lms[L_OUT].y) * h];
      const rRaw = lms.length > RIGHT_IRIS
        ? [lms[RIGHT_IRIS].x * w, lms[RIGHT_IRIS].y * h]
        : [0.5 * (lms[R_IN].x + lms[R_OUT].x) * w, 0.5 * (lms[R_IN].y + lms[R_OUT].y) * h];

      const iod = Math.max(12, Math.hypot(lRaw[0] - rRaw[0], lRaw[1] - rRaw[1]));
      let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
      const n = Math.min(468, lms.length);
      for (let k = 0; k < n; k++) {
        const px = lms[k].x * w, py = lms[k].y * h;
        if (px < x1) x1 = px;
        if (px > x2) x2 = px;
        if (py < y1) y1 = py;
        if (py > y2) y2 = py;
      }
      const fcx = 0.5 * (x1 + x2), fcy = 0.5 * (y1 + y2);
      const rawGaze = this._estimateGaze3d(lms, mats[i], bss[i], w, h, cfg.eyeSensitivity);

      const midRawX = 0.5 * (lRaw[0] + rRaw[0]);
      const midRawY = 0.5 * (lRaw[1] + rRaw[1]);
      const halfW = Math.max(iod * 1.15, 42);
      const halfH = halfW * 0.56;
      const rawCrop = [
        Math.max(0, midRawX - halfW),
        Math.max(0, midRawY - halfH),
        Math.min(w, midRawX + halfW),
        Math.min(h, midRawY + halfH),
      ];

      const st = this._matchTrack(fcx, fcy, iod, cfg.smoothing, seen);
      seen.add(st.id);
      st.cx = fcx;
      st.cy = fcy;
      st.missed = 0;

      const blink = ((bss[i]?.categories || []).reduce((sum, c) =>
        sum + ((c.categoryName === "eyeBlinkLeft" || c.categoryName === "eyeBlinkRight") ? c.score * 0.5 : 0), 0));
      const sg = blink > 0.55 && st.gazeF.xPrev ? st.gazeF.xPrev.slice() : st.gazeF.filter(rawGaze, tSec);
      const sn = Math.hypot(sg[0], sg[1], sg[2]) || 1;
      let gx = sg[0] / sn, gy = sg[1] / sn, gz = sg[2] / sn;
      const sl = st.leftF.filter(lRaw, tSec);
      const sr = st.rightF.filter(rRaw, tSec);
      const sc = st.cropF.filter(rawCrop, tSec);

      const rawYawDeg = Math.atan2(gx, Math.max(Math.abs(gz), 1e-4)) * (180 / Math.PI);
      const rawPitchDeg = Math.asin(Math.max(-1, Math.min(1, gy))) * (180 / Math.PI);

      // Apply planar calibration correction if calibrated
      let yawDeg = rawYawDeg;
      let pitchDeg = rawPitchDeg;
      if (this.calibration.active) {
        yawDeg = (rawYawDeg - this.calibration.yawBias) * this.calibration.yawGain;
        pitchDeg = (rawPitchDeg - this.calibration.pitchBias) * this.calibration.pitchGain;
        const yr = yawDeg * (Math.PI / 180);
        const pr = pitchDeg * (Math.PI / 180);
        gx = Math.sin(yr) * Math.cos(pr);
        gy = Math.sin(pr);
        gz = Math.cos(yr) * Math.cos(pr);
      }

      faces.push({
        id: st.id,
        leftEye: sl,
        rightEye: sr,
        eyeMid: [0.5 * (sl[0] + sr[0]), 0.5 * (sl[1] + sr[1])],
        faceCenter: [fcx, fcy],
        bbox: [x1, y1, x2, y2],
        iod,
        cmPerPx: AVG_IOD_CM / iod,
        gaze: [gx, gy, gz],
        yawDeg,
        pitchDeg,
        rawYawDeg,
        rawPitchDeg,
        crop: sc,
        target: null,
      });
    }

    for (const [tid, st] of this.tracks.entries()) {
      if (!seen.has(tid)) {
        st.missed++;
        if (st.missed > 20) this.tracks.delete(tid);
      }
    }

    faces.sort((a, b) => a.id - b.id);
    this._raycast(faces, w, h);
    return faces;
  }

  _raycast(faces, w, h) {
    const diag = Math.hypot(w, h);
    for (const p of faces) {
      const [ox, oy] = p.eyeMid;
      const [gx, gy, gz] = p.gaze;
      const focal = 0.9 * Math.max(w, h);
      const dx = gx + (ox - w * 0.5) / focal * gz;
      const dy = -gy + (oy - h * 0.5) / focal * gz;
      const d2d = Math.hypot(dx, dy);
      const camX = -(ox - w * 0.5) / focal, camY = (oy - h * 0.5) / focal;
      const cameraAlignment = (gx * camX + gy * camY + gz) / Math.hypot(camX, camY, 1);
      if (cameraAlignment > Math.cos(8 * Math.PI / 180)) {
        const ux = d2d > 1e-4 ? dx / d2d : 0;
        const uy = d2d > 1e-4 ? dy / d2d : 0.15;
        const len = Math.max(p.iod * 2.2, Math.min(w, h) * 0.14);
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
        const fore = Math.max(0.25, Math.min(1.0, d2d * 1.35));
        const len = diag * 0.95 * fore;
        const hDir = p.yawDeg > 10 ? "RIGHT" : p.yawDeg < -10 ? "LEFT" : "";
        const vDir = p.pitchDeg > 10 ? "UP" : p.pitchDeg < -10 ? "DOWN" : "";
        const zone = (hDir || vDir) ? `LOOKING ${[vDir, hDir].filter(Boolean).join(" ")}` : "FORWARD";
        p.target = { zone, hit: [ox + ux * len, oy + uy * len], distCm: null, isPerson: false, isCam: false };
      }
    }
  }

  _renderHeatmap(ctx, w, h) {
    let maxV = 0;
    for (let i = 0; i < this.heatmap.length; i++) {
      if (this.heatmap[i] > maxV) maxV = this.heatmap[i];
    }
    if (maxV <= 0) return;
    const imgData = this.hmCtx.createImageData(this.hmW, this.hmH);
    const d = imgData.data;
    for (let i = 0; i < this.heatmap.length; i++) {
      const v = Math.min(1, this.heatmap[i] / maxV);
      if (v < 0.06) continue;
      // Thermal inferno palette (purple -> orange -> gold -> white)
      const r = Math.min(255, Math.round(v < 0.5 ? v * 2 * 240 : 240 + (v - 0.5) * 30));
      const g = Math.min(255, Math.round(v < 0.4 ? v * 120 : (v - 0.4) * 380));
      const b = Math.min(255, Math.round(v < 0.35 ? 140 + v * 220 : Math.max(0, 210 - (v - 0.35) * 320)));
      d[i * 4] = r;
      d[i * 4 + 1] = g;
      d[i * 4 + 2] = b;
      d[i * 4 + 3] = Math.round(v * 165);
    }
    this.hmCtx.putImageData(imgData, 0, 0);
    ctx.save();
    ctx.filter = "blur(14px)";
    ctx.drawImage(this.hmCanvas, 0, 0, w, h);
    ctx.restore();
  }

  _render(faces, cfg, objects = [], faceResult = null, now = performance.now()) {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const scale = Math.max(0.6, Math.min(1.5, Math.min(w, h) / 720));
    ctx.clearRect(0, 0, w, h);

    if (cfg.showXray && this.xrayRenderer) {
      this.xrayRenderer.renderToContext(ctx, this.video, faceResult, w, h, now);
    }

    if (cfg.showHeatmap) {
      this._renderHeatmap(ctx, w, h);
    }

    // Draw detected COCO objects (highlighted in amber when locked by gaze)
    for (const obj of objects) {
      const [x1, y1, x2, y2] = obj.bbox;
      ctx.save();
      ctx.strokeStyle = obj.locked ? "#f8b946" : "rgba(130, 150, 175, 0.55)";
      ctx.lineWidth = obj.locked ? 2 : 1;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      const label = `${obj.label.toUpperCase()} ${Math.round(obj.score * 100)}%`;
      ctx.font = `600 ${Math.round(10 * scale)}px "JetBrains Mono", monospace`;
      const tw = ctx.measureText(label).width;
      const ty = Math.max(14, y1 - 4);
      ctx.fillStyle = "rgba(10, 14, 22, 0.78)";
      ctx.fillRect(x1, ty - 12 * scale, tw + 8, 15 * scale);
      ctx.fillStyle = obj.locked ? "#ffe4a5" : "#b8c7dc";
      ctx.fillText(label, x1 + 4, ty);
      ctx.restore();
    }

    if (cfg.showGaze === false) return;

    const active = cfg.showAllFaces
      ? faces
      : faces.length
        ? [faces.reduce((a, b) => ((b.target?.isPerson ? 1 : 0) > (a.target?.isPerson ? 1 : 0) || b.iod > a.iod ? b : a))]
        : [];

    for (const f of active) {
      if (!f.target) continue;
      const isGold = f.target.isPerson || f.target.isObject;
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
      const px = -dy / len, py = dx / len;

      // Minimalist Astra Sightline style (crisp white line, 3 ruler ticks, eye ring, crosshair reticle)
      if (cfg.beamStyle === "astra") {
        ctx.save();
        ctx.strokeStyle = "rgba(18, 22, 28, 0.7)";
        ctx.lineWidth = Math.max(3, 3.2 * scale);
        ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(tx, ty); ctx.stroke();

        ctx.strokeStyle = "#f8faff";
        ctx.lineWidth = Math.max(1.4, 1.6 * scale);
        ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(tx, ty); ctx.stroke();

        if (len > 60 * scale) {
          const th = 4.5 * scale;
          ctx.lineWidth = 1;
          for (const frac of [0.25, 0.5, 0.75]) {
            const kx = mx + dx * frac, ky = my + dy * frac;
            ctx.beginPath();
            ctx.moveTo(kx - px * th, ky - py * th);
            ctx.lineTo(kx + px * th, ky + py * th);
            ctx.stroke();
          }
        }

        const or = Math.max(4, 6 * scale);
        ctx.strokeStyle = "#f8faff";
        ctx.lineWidth = 1.6 * scale;
        ctx.beginPath(); ctx.arc(mx, my, or, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = "#181c24";
        ctx.beginPath(); ctx.arc(mx, my, 2 * scale, 0, Math.PI * 2); ctx.fill();

        const rr = Math.max(11, 15 * scale);
        const tl = 5.5 * scale;
        ctx.strokeStyle = "rgba(18, 22, 28, 0.7)";
        ctx.lineWidth = 3 * scale;
        ctx.beginPath(); ctx.arc(tx, ty, rr, 0, Math.PI * 2); ctx.stroke();
        ctx.strokeStyle = "#f8faff";
        ctx.lineWidth = 1.6 * scale;
        ctx.beginPath(); ctx.arc(tx, ty, rr, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = "#f8faff";
        ctx.beginPath(); ctx.arc(tx, ty, 4 * scale, 0, Math.PI * 2); ctx.fill();
        for (const deg of [0, 90, 180, 270]) {
          const rad = (deg * Math.PI) / 180;
          ctx.beginPath();
          ctx.moveTo(tx + Math.cos(rad) * (rr - 1), ty + Math.sin(rad) * (rr - 1));
          ctx.lineTo(tx + Math.cos(rad) * (rr + tl), ty + Math.sin(rad) * (rr + tl));
          ctx.stroke();
        }
        ctx.restore();
        continue;
      }

      // 1. Exact binocular convergence geometry:
      //    Two faint hairlines from left & right pupils cross at convPt,
      //    translucent 3D cone expands outward from convPt,
      //    bright crisp central axis ray shoots from nose bridge (eyeMid) straight to target.
      const ux = dx / len, uy = dy / len;
      const convDist = Math.min(len * 0.28, Math.max(f.iod * 1.9, 32 * scale));
      const convX = mx + ux * convDist;
      const convY = my + uy * convDist;
      const remLen = Math.max(1, len - convDist);
      const endR = (isGold && cfg.beamStyle !== "cone")
        ? Math.max(10 * scale, Math.min(remLen * 0.065, 24 * scale))
        : Math.max(16 * scale, Math.min(remLen * 0.11, 44 * scale));

      ctx.save();
      // Translucent 3D cone expanding from convergence vertex
      ctx.fillStyle = tint;
      ctx.beginPath();
      ctx.moveTo(convX, convY);
      ctx.lineTo(tx + px * endR, ty + py * endR);
      ctx.lineTo(tx - px * endR, ty - py * endR);
      ctx.closePath();
      ctx.fill();

      // Faint convergence hairlines from both pupils crossing at convPt
      ctx.strokeStyle = isGold ? "rgba(245, 210, 150, 0.45)" : "rgba(215, 232, 245, 0.45)";
      ctx.lineWidth = 1;
      const extF = 0.26;
      ctx.beginPath();
      ctx.moveTo(lx, ly);
      ctx.lineTo(convX + (convX - lx) * extF, convY + (convY - ly) * extF);
      ctx.moveTo(rx, ry);
      ctx.lineTo(convX + (convX - rx) * extF, convY + (convY - ry) * extF);
      ctx.stroke();

      // Subtle cone outer edge lines
      ctx.strokeStyle = isGold ? "rgba(248, 185, 70, 0.22)" : "rgba(70, 205, 245, 0.22)";
      ctx.beginPath();
      ctx.moveTo(convX, convY); ctx.lineTo(tx + px * endR, ty + py * endR);
      ctx.moveTo(convX, convY); ctx.lineTo(tx - px * endR, ty - py * endR);
      ctx.stroke();

      // Central glowing axis laser line from nose bridge (eyeMid) straight to target
      ctx.shadowColor = mid;
      ctx.shadowBlur = 10 * cfg.glowIntensity;
      ctx.strokeStyle = core;
      ctx.lineWidth = Math.max(1.5, 1.8 * scale);
      ctx.beginPath();
      ctx.moveTo(mx, my);
      ctx.lineTo(tx, ty);
      ctx.stroke();

      // Crisp small white dots on both pupils
      ctx.shadowBlur = 2;
      ctx.fillStyle = "#f5f8ff";
      ctx.beginPath();
      ctx.arc(lx, ly, 2.0 * scale, 0, Math.PI * 2);
      ctx.arc(rx, ry, 2.0 * scale, 0, Math.PI * 2);
      ctx.fill();

      // Perspective 1px ellipse ring fitted cleanly inside the expanding cone
      if (cfg.showDepthRings && remLen > 45 * scale) {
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

      // Precision thin concentric target reticle
      if (cfg.showReticle && (isGold || isGreen)) {
        const outR = Math.max(18, 34 * scale);
        const inR = Math.max(8, 14 * scale);
        ctx.shadowColor = mid;
        ctx.shadowBlur = 8 * cfg.glowIntensity;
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
        ctx.beginPath(); ctx.arc(tx, ty, 2.5 * scale, 0, Math.PI * 2); ctx.fill();
      }
      ctx.restore();
    }

    // Bottom-left zoomed eye inset
    if (cfg.showEyeInset && active.length > 0) {
      const primary = active.find((f) => f.target?.isPerson) || active[0];
      const [cx1, cy1, cx2, cy2] = primary.crop;
      const cw = Math.max(4, cx2 - cx1), ch = Math.max(4, cy2 - cy1);
      const pipW = Math.max(130, Math.min(w * 0.24, 220 * scale));
      const pipH = pipW * 0.56;
      const m = Math.max(12, 16 * scale);
      ctx.save();
      ctx.drawImage(this.video, cx1, cy1, cw, ch, m, h - m - pipH, pipW, pipH);
      ctx.strokeStyle = "rgba(215, 225, 238, 0.85)";
      ctx.lineWidth = 1;
      ctx.strokeRect(m, h - m - pipH, pipW, pipH);
      ctx.font = `${Math.round(11 * scale)}px "JetBrains Mono", monospace`;
      ctx.fillStyle = "rgba(235, 242, 250, 0.9)";
      ctx.fillText(`P${primary.id} EYES (LIVE)`, m + 6, h - m - pipH + 14 * scale);
      ctx.restore();
    }

    // Top-left telemetry HUD + Top-right live FPS & face counter
    if (cfg.showHud) {
      const m = Math.max(10, 14 * scale);
      const cardW = Math.max(200, Math.min(w * 0.40, 275 * scale));
      const cardH = Math.max(44, 52 * scale);
      active.slice(0, 2).forEach((f, idx) => {
        const y1 = m + idx * (cardH + 8);
        const isGold = f.target?.isPerson || f.target?.isObject;
        const accent = isGold ? "#f8b946" : f.target?.isCam ? "#78eb91" : "#46cdf5";
        ctx.save();
        ctx.fillStyle = "rgba(10, 14, 22, 0.78)";
        ctx.strokeStyle = "rgba(75, 92, 118, 0.7)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(m, y1, cardW, cardH, 6);
        ctx.fill();
        ctx.stroke();

        ctx.font = `600 ${Math.round(11.5 * scale)}px "JetBrains Mono", monospace`;
        ctx.fillStyle = accent;
        ctx.fillText(`P${f.id} · ${f.target?.zone || "TRACKING"}`, m + 10, y1 + 19 * scale);

        const dist = f.target?.distCm != null ? ` | to face: ${f.target.distCm.toFixed(0)}cm` : "";
        ctx.font = `${Math.round(10.5 * scale)}px "JetBrains Mono", monospace`;
        ctx.fillStyle = "#c8d6e8";
        ctx.fillText(`Y:${f.yawDeg >= 0 ? "+" : ""}${f.yawDeg.toFixed(1)}° P:${f.pitchDeg >= 0 ? "+" : ""}${f.pitchDeg.toFixed(1)}°${dist}`, m + 10, y1 + 38 * scale);
        ctx.restore();
      });

      const avgFps = this.fpsSamples.length
        ? Math.round(this.fpsSamples.reduce((a, b) => a + b, 0) / this.fpsSamples.length)
        : 0;
      const badge = `GPU LIVE · ${faces.length} ${faces.length === 1 ? "FACE" : "FACES"}${avgFps ? ` · ${avgFps} FPS` : ""}`;
      ctx.save();
      ctx.font = `600 ${Math.round(11.5 * scale)}px "JetBrains Mono", monospace`;
      const tw = ctx.measureText(badge).width;
      const bx = w - m - tw - 18;
      ctx.fillStyle = "rgba(10, 16, 26, 0.82)";
      ctx.strokeStyle = "#46cdf5";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(bx, m, tw + 18, 24 * scale, 6);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#e8f6ff";
      ctx.fillText(badge, bx + 9, m + 16 * scale);
      ctx.restore();
    }
  }
}
