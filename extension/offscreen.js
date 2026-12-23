/**
 * GAZE 3D High-Speed WebGL GPU Offscreen Detector.
 * Uses persistent Port IPC + MediaPipe VIDEO mode for 3-4x faster inference
 * and high-sensitivity eyeball gaze estimation.
 */

import { FilesetResolver, FaceLandmarker } from "./vendor/vision_bundle.mjs";

const LEFT_IRIS = 468;
const RIGHT_IRIS = 473;
const L_OUT = 263, L_IN = 362, L_TOP = 386, L_BOT = 374;
const R_OUT = 33, R_IN = 133, R_TOP = 159, R_BOT = 145;

let landmarker = null;
let loadedMaxFaces = 0;
let initPromise = null;
let backendName = "GPU";
let lastTs = 0;

// Connect persistent port to background worker
let bgPort = null;
function connectBg() {
  bgPort = chrome.runtime.connect({ name: "gaze3d-offscreen" });
  bgPort.onMessage.addListener((msg) => {
    handleFrame(msg);
  });
  bgPort.onDisconnect.addListener(() => {
    setTimeout(connectBg, 250);
  });
}
connectBg();

async function getLandmarker(maxFaces) {
  const clamped = Math.max(1, Math.min(10, maxFaces || 6));
  if (landmarker && loadedMaxFaces >= clamped) return landmarker;
  if (initPromise) return initPromise;

  initPromise = (async () => {
    const wasmRoot = chrome.runtime.getURL("vendor/wasm");
    const modelPath = chrome.runtime.getURL("vendor/face_landmarker.task");
    const fileset = await FilesetResolver.forVisionTasks(wasmRoot);

    if (landmarker) {
      try { landmarker.close(); } catch {}
      landmarker = null;
    }

    const numFaces = Math.max(6, clamped);
    const commonOpts = {
      runningMode: "VIDEO",
      numFaces,
      minFaceDetectionConfidence: 0.28,
      minFacePresenceConfidence: 0.28,
      minTrackingConfidence: 0.28,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
    };

    try {
      landmarker = await FaceLandmarker.createFromOptions(fileset, {
        ...commonOpts,
        baseOptions: { modelAssetPath: modelPath, delegate: "GPU" },
      });
      backendName = "GPU";
    } catch {
      landmarker = await FaceLandmarker.createFromOptions(fileset, {
        ...commonOpts,
        baseOptions: { modelAssetPath: modelPath, delegate: "CPU" },
      });
      backendName = "CPU";
    }
    loadedMaxFaces = numFaces;
    lastTs = 0;
    return landmarker;
  })().finally(() => {
    initPromise = null;
  });

  return initPromise;
}

function boostCurve(v) {
  // Subtle power curve amplifies small natural eye glances without overshooting extremes
  const s = v < 0 ? -1 : 1;
  return s * Math.pow(Math.min(1, Math.abs(v)), 0.78);
}

function irisOffset(lms, w, h) {
  if (lms.length <= RIGHT_IRIS) return { hx: 0, hy: 0, visL: 1, visR: 1 };
  const p = (i) => [lms[i].x * w, lms[i].y * h];
  const hRatio = (iris, c1, c2) => {
    const [lc, rc] = c1[0] < c2[0] ? [c1, c2] : [c2, c1];
    const vx = rc[0] - lc[0], vy = rc[1] - lc[1];
    const lenSq = vx * vx + vy * vy;
    if (lenSq < 4) return 0;
    const proj = ((iris[0] - lc[0]) * vx + (iris[1] - lc[1]) * vy) / lenSq;
    return Math.max(-1, Math.min(1, (proj - 0.5) * 2.5));
  };
  const vRatio = (iris, tp, bp) => {
    const midY = 0.5 * (tp[1] + bp[1]);
    const hh = Math.hypot(bp[0] - tp[0], bp[1] - tp[1]);
    if (hh < 1.5) return 0;
    return Math.max(-1, Math.min(1, ((midY - iris[1]) / Math.max(hh * 0.5, 1) - 0.04) * 1.4));
  };

  const li = p(LEFT_IRIS), lIn = p(L_IN), lOut = p(L_OUT), lTop = p(L_TOP), lBot = p(L_BOT);
  const ri = p(RIGHT_IRIS), rIn = p(R_IN), rOut = p(R_OUT), rTop = p(R_TOP), rBot = p(R_BOT);
  const lw = Math.hypot(lOut[0] - lIn[0], lOut[1] - lIn[1]);
  const rw = Math.hypot(rOut[0] - rIn[0], rOut[1] - rIn[1]);
  const maxW = Math.max(lw, rw, 1e-4);
  const visL = lw / maxW;
  const visR = rw / maxW;

  // Squared-width weighting: in side-profile / 1-eye view, the visible eye drives 100% of iris gaze
  const wl = visL < 0.42 ? 0 : visL * visL;
  const wr = visR < 0.42 ? 0 : visR * visR;
  const wsum = Math.max(wl + wr, 1e-4);

  const hx = (wl * hRatio(li, lIn, lOut) + wr * hRatio(ri, rIn, rOut)) / wsum;
  const hy = (wl * vRatio(li, lTop, lBot) + wr * vRatio(ri, rTop, rBot)) / wsum;
  return { hx, hy, visL, visR };
}

function estimateGaze3d(lms, matObj, bsObj, w, h, sens) {
  const m = matObj && matObj.data ? matObj.data : [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
  const bmap = {};
  if (bsObj && bsObj.categories) {
    for (const c of bsObj.categories) bmap[c.categoryName] = c.score;
  }

  const { hx: ihx, hy: ihy, visL, visR } = irisOffset(lms, w, h);
  const wl = visL < 0.42 ? 0 : visL * visL;
  const wr = visR < 0.42 ? 0 : visR * visR;
  const wsum = Math.max(wl + wr, 1e-4);

  // Weight blendshapes by which eye(s) are actually visible (handles side-profile / 1-eye cleanly!)
  const lookR = (wl * (bmap.eyeLookOutLeft || 0) + wr * (bmap.eyeLookInRight || 0)) / wsum;
  const lookL = (wl * (bmap.eyeLookInLeft || 0) + wr * (bmap.eyeLookOutRight || 0)) / wsum;
  const lookU = (wl * (bmap.eyeLookUpLeft || 0) + wr * (bmap.eyeLookUpRight || 0)) / wsum;
  const rawD = (wl * (bmap.eyeLookDownLeft || 0) + wr * (bmap.eyeLookDownRight || 0)) / wsum;
  const lookD = Math.max(0, (rawD - 0.14) / 0.86);

  const bsYaw = boostCurve(lookR - lookL) * (48 * Math.PI / 180);
  const bsPitch = boostCurve(lookU - lookD) * (38 * Math.PI / 180);
  const irisYaw = boostCurve(ihx) * (42 * Math.PI / 180);
  const irisPitch = boostCurve(ihy) * (32 * Math.PI / 180);

  let eyeYaw = (0.54 * bsYaw + 0.46 * irisYaw) * sens;
  let eyePitch = (0.52 * bsPitch + 0.48 * irisPitch) * sens;
  eyeYaw = Math.max(-0.98, Math.min(0.98, eyeYaw));
  eyePitch = Math.max(-0.78, Math.min(0.78, eyePitch));

  const ex = Math.sin(eyeYaw) * Math.cos(eyePitch);
  const ey = Math.sin(eyePitch);
  const ez = Math.cos(eyeYaw) * Math.cos(eyePitch);

  const gx = m[0] * ex + m[1] * ey + m[2] * ez;
  const gy = m[4] * ex + m[5] * ey + m[6] * ez;
  const gz = m[8] * ex + m[9] * ey + m[10] * ez;
  const norm = Math.hypot(gx, gy, gz) || 1;
  return { gaze: [gx / norm, gy / norm, gz / norm], visL, visR };
}

async function handleFrame(msg) {
  try {
    const det = await getLandmarker(msg.maxFaces);
    const resp = await fetch(msg.dataUrl);
    const blob = await resp.blob();
    const bitmap = await createImageBitmap(blob);
    const w = bitmap.width;
    const h = bitmap.height;

    try {
      const nowTs = Math.max(lastTs + 1, Math.round(performance.now()));
      lastTs = nowTs;
      const result = det.detectForVideo(bitmap, nowTs);
      const lmsList = result.faceLandmarks || [];
      const mats = result.facialTransformationMatrixes || [];
      const bss = result.faceBlendshapes || [];
      const faces = [];

      for (let i = 0; i < lmsList.length; i++) {
        const lms = lmsList[i];
        const lx = lms.length > RIGHT_IRIS ? lms[LEFT_IRIS].x : 0.5 * (lms[L_IN].x + lms[L_OUT].x);
        const ly = lms.length > RIGHT_IRIS ? lms[LEFT_IRIS].y : 0.5 * (lms[L_IN].y + lms[L_OUT].y);
        const rx = lms.length > RIGHT_IRIS ? lms[RIGHT_IRIS].x : 0.5 * (lms[R_IN].x + lms[R_OUT].x);
        const ry = lms.length > RIGHT_IRIS ? lms[RIGHT_IRIS].y : 0.5 * (lms[R_IN].y + lms[R_OUT].y);

        let x1 = 1, y1 = 1, x2 = 0, y2 = 0;
        const n = Math.min(468, lms.length);
        for (let k = 0; k < n; k++) {
          const lm = lms[k];
          if (lm.x < x1) x1 = lm.x;
          if (lm.x > x2) x2 = lm.x;
          if (lm.y < y1) y1 = lm.y;
          if (lm.y > y2) y2 = lm.y;
        }

        const { gaze, visL, visR } = estimateGaze3d(lms, mats[i], bss[i], w, h, msg.eyeSensitivity || 1.6);
        faces.push({ lx, ly, rx, ry, x1, y1, x2, y2, gaze, visL, visR });
      }

      bgPort.postMessage({
        ok: true,
        clientId: msg.clientId,
        reqId: msg.reqId,
        backend: backendName,
        faces,
      });
    } finally {
      bitmap.close();
    }
  } catch (err) {
    try {
      bgPort.postMessage({
        ok: false,
        clientId: msg.clientId,
        reqId: msg.reqId,
        error: String(err),
        faces: [],
      });
    } catch {}
  }
}
