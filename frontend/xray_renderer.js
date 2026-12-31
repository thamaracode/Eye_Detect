/**
 * Radiographic X-Ray Skull Renderer wrapper for GAZE 3D Studio (live_tracker.js).
 * Uses the exact same 60 FPS skull-only WebGL2 additive Fresnel engine (no PoseLandmarker, no other anatomy filters).
 */

import { XraySkullEngine } from "./xray_skull_engine.js";

export class RadiographicXrayRenderer {
  constructor() {
    this.canvas = document.createElement("canvas");
    this.engine = new XraySkullEngine(this.canvas);
    this.ready = false;
    this.initPromise = null;
    this.sparkHistory = [];
  }

  async init() {
    if (this.ready) return;
    if (this.initPromise) return this.initPromise;
    this.initPromise = this.engine
      .init()
      .then(() => {
        this.ready = true;
      })
      .catch((err) => {
        this.initPromise = null;
        throw err;
      });
    return this.initPromise;
  }

  renderToContext(ctx, _video, faceResult, w, h) {
    const faces = faceResult?.faceLandmarks || [];
    const blends = faceResult?.faceBlendshapes || [];
    if (this.ready && faces.length) {
      this.engine.renderFaces(faces, blends, w, h, { mirror: false, intensity: 1.05 });
      ctx.drawImage(this.canvas, 0, 0, w, h);
    }
    this._drawFaceAxisAndHud(ctx, faceResult, w, h);
  }

  _drawFaceAxisAndHud(ctx, faceResult, w, h) {
    const faces = faceResult?.faceLandmarks || [];
    const mats = faceResult?.facialTransformationMatrixes || [];
    const blends = faceResult?.faceBlendshapes || [];
    const scale = Math.max(0.75, Math.min(1.5, Math.min(w, h) / 720));

    let primary = null;
    for (let i = 0; i < faces.length; i++) {
      const f = faces[i];
      if (!f || f.length < 455) continue;
      const pt = (idx) => [f[idx].x * w, f[idx].y * h];
      const fhP = pt(10), chP = pt(152), nP = pt(1);
      const lEye = pt(263), rEye = pt(33);
      const mL = pt(291), mR = pt(61);
      const cL = pt(454), cR = pt(234);

      ctx.save();
      const vx = fhP[0] - chP[0], vy = fhP[1] - chP[1];
      ctx.strokeStyle = "rgba(255, 255, 255, 0.30)";
      ctx.lineWidth = Math.max(1, 1.0 * scale);
      ctx.setLineDash([4 * scale, 4 * scale]);
      ctx.beginPath();
      ctx.moveTo(fhP[0] + vx * 0.35, fhP[1] + vy * 0.35); ctx.lineTo(fhP[0], fhP[1]);
      ctx.moveTo(chP[0], chP[1]); ctx.lineTo(chP[0] - vx * 0.35, chP[1] - vy * 0.35);
      ctx.stroke();

      ctx.setLineDash([]);
      ctx.strokeStyle = "rgba(248, 250, 255, 0.56)";
      ctx.lineWidth = Math.max(1, 1.15 * scale);
      ctx.beginPath();
      ctx.moveTo(fhP[0], fhP[1]); ctx.lineTo(nP[0], nP[1]); ctx.lineTo(chP[0], chP[1]);
      ctx.moveTo(rEye[0], rEye[1]); ctx.lineTo(lEye[0], lEye[1]);
      ctx.moveTo(mR[0], mR[1]); ctx.lineTo(mL[0], mL[1]);
      ctx.stroke();

      const sq = Math.max(5, Math.round(6 * scale));
      ctx.strokeStyle = "rgba(255, 255, 255, 0.94)";
      ctx.fillStyle = "rgba(12, 10, 24, 0.45)";
      for (const [x, y] of [fhP, chP, nP, lEye, rEye, mL, mR, cL, cR]) {
        ctx.fillRect(x - sq / 2, y - sq / 2, sq, sq);
        ctx.strokeRect(x - sq / 2, y - sq / 2, sq, sq);
      }
      ctx.restore();

      if (!primary) {
        let yaw = 0, pitch = 0, roll = 0, jawOpen = 0;
        const m = mats[i]?.data;
        if (m && m.length >= 11) {
          yaw = Math.atan2(m[2], m[10]) * (180 / Math.PI);
          pitch = Math.asin(Math.max(-1, Math.min(1, -m[6]))) * (180 / Math.PI);
          roll = Math.atan2(m[4], m[5]) * (180 / Math.PI);
        }
        const cats = blends[i]?.categories || [];
        const jc = cats.find((c) => c.categoryName === "jawOpen");
        if (jc) jawOpen = jc.score;
        const iod = Math.hypot(lEye[0] - rEye[0], lEye[1] - rEye[1]);
        const rangeCm = iod > 2 ? Math.round((6.3 * 0.9 * Math.max(w, h)) / iod) : 0;
        primary = { yaw, pitch, roll, jawOpen, rangeCm };
      }
    }

    if (primary) {
      this.sparkHistory.push(primary.jawOpen);
      if (this.sparkHistory.length > 48) this.sparkHistory.shift();
      const pad = Math.round(18 * scale), boxW = Math.round(138 * scale);
      const boxX = w - boxW - pad, boxY = Math.round(h * 0.16), lh = Math.round(18 * scale);

      ctx.save();
      if (this.sparkHistory.length > 2) {
        const sy = boxY - Math.round(24 * scale), sh = Math.round(15 * scale);
        ctx.strokeStyle = "rgba(235, 228, 255, 0.85)";
        ctx.lineWidth = Math.max(1, 1.2 * scale);
        ctx.beginPath();
        this.sparkHistory.forEach((val, idx) => {
          const x = boxX + (idx / (this.sparkHistory.length - 1)) * boxW;
          const wave = Math.sin(idx * 0.75 + performance.now() * 0.004) * (0.14 + val * 0.45);
          const y = sy + sh * 0.5 - wave * sh;
          if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }
      ctx.font = `600 ${Math.round(11 * scale)}px "JetBrains Mono", ui-monospace, monospace`;
      const rows = [
        ["YAW", `${primary.yaw >= 0 ? "+" : ""}${primary.yaw.toFixed(1)}`],
        ["PITCH", `${primary.pitch >= 0 ? "+" : ""}${primary.pitch.toFixed(1)}`],
        ["ROLL", `${primary.roll >= 0 ? "+" : ""}${primary.roll.toFixed(1)}`],
        ["JAW", `${Math.round(primary.jawOpen * 100)}%`],
        ["RANGE", primary.rangeCm ? `${primary.rangeCm} CM` : "—"],
      ];
      rows.forEach(([k, v], idx) => {
        const y = boxY + idx * lh;
        ctx.fillStyle = "rgba(220, 214, 245, 0.68)";
        ctx.textAlign = "left";
        ctx.fillText(k, boxX, y);
        ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
        ctx.textAlign = "right";
        ctx.fillText(v, boxX + boxW, y);
      });
      ctx.restore();
    }
  }
}
