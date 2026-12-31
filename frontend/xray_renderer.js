/**
 * Radiographic Full X-Ray Filter Renderer (WebGL2 BodyParts3D + Technical Face HUD).
 * Reuses /assets/anatomy/body.json + body.bin and /assets/vision/pose_landmarker_lite.task.
 * No hand gestures or window dragging — instant full-frame radiographic X-ray mode.
 */

const ANATOMY_ROOT = "/assets/anatomy";
const VISION_ROOT = "/assets/vision";

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
const len = (a) => Math.hypot(a[0], a[1], a[2]) || 1e-6;
const unit = (a) => {
  const l = len(a);
  return [a[0] / l, a[1] / l, a[2] / l];
};
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function frame(up, side) {
  const y = unit(up);
  const d = dot(side, y);
  const x = unit([side[0] - y[0] * d, side[1] - y[1] * d, side[2] - y[2] * d]);
  return [x, y, cross(x, y)];
}

function fit(S, so, T, to, scale) {
  const m = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      for (let k = 0; k < 3; k++) m[c * 4 + r] += T[k][r] * scale[k] * S[k][c];
    }
    m[12 + r] = to[r] - (m[r] * so[0] + m[4 + r] * so[1] + m[8 + r] * so[2]);
  }
  return m;
}

export class RadiographicXrayRenderer {
  constructor() {
    this.canvas = document.createElement("canvas");
    this.gl = null;
    this.prog = null;
    this.U = null;
    this.model = null;
    this.count = 0;
    this.maskTex = null;
    this.poseLandmarker = null;
    this.poseDelegate = "GPU";
    this.lastPoseTs = 0;
    this.ready = false;
    this.initPromise = null;
    this.sparkHistory = [];
    this.lastPeople = [];
    this.lastPoseAt = 0;
  }

  async init(visionMod, fileset) {
    if (this.ready) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      const [modelRes, binRes] = await Promise.all([
        fetch(`${ANATOMY_ROOT}/body.json`),
        fetch(`${ANATOMY_ROOT}/body.bin`),
      ]);
      if (!modelRes.ok || !binRes.ok) throw new Error("Anatomy mesh assets unavailable");
      this.model = await modelRes.json();
      const bin = await binRes.arrayBuffer();

      const gl = this.canvas.getContext("webgl2", {
        alpha: true,
        premultipliedAlpha: true,
        powerPreference: "high-performance",
      });
      if (!gl) throw new Error("WebGL2 unavailable");
      this.gl = gl;

      const prog = gl.createProgram();
      const addShader = (type, src) => {
        const s = gl.createShader(type);
        gl.shaderSource(s, "#version 300 es\nprecision highp float;\n" + src);
        gl.compileShader(s);
        gl.attachShader(prog, s);
      };
      addShader(
        gl.VERTEX_SHADER,
        `in vec3 pos, nrm, skin; in vec4 info; uniform mat4 B[14]; uniform float V[14]; uniform vec2 size;
         out vec3 n, src; out vec4 inf; out vec2 uv; out float vis; flat out int bone;
         void main(){
           int a=int(skin.x), b=int(skin.y);
           mat4 M = V[b]>.5 ? B[a]*skin.z + B[b]*(1.-skin.z) : B[a];
           vec3 w=(M*vec4(pos+nrm*info.w*2.,1.)).xyz;
           n=mat3(M)*nrm; src=pos; inf=info; bone=a; vis=V[a]; uv=w.xy/size;
           gl_Position=vec4(uv.x*2.-1., 1.-uv.y*2., w.z/(4.*size.x), 1.);
         }`
      );
      addShader(
        gl.FRAGMENT_SHADER,
        `in vec3 n, src; in vec4 inf; in vec2 uv; in float vis; flat in int bone;
         uniform sampler2D mask; out vec4 o;
         void main(){
           float m=smoothstep(.08,.45,texture(mask,uv).r);
           bool mus=inf.w>.5;
           if(vis<.5 || m<=0. || mus) discard;
           vec3 N=normalize(n); if(N.z>0.) N=-N;
           vec3 L=normalize(vec3(-.45,-.6,-.65));
           float d=clamp((dot(N,L)+.35)/1.35,0.,1.);
           float spec=pow(max(dot(N,normalize(L+vec3(0,0,-1))),0.), 50.);
           float fres=pow(1.+min(N.z,0.),1.65);
           float density=clamp(.22+.58*d*inf.x+.24*spec,0.,1.);
           vec3 deep=vec3(.50,.36,.84);
           vec3 core=vec3(.93,.89,1.);
           vec3 xc=mix(deep,core,clamp(fres*1.18+.36*d,0.,1.))*(.52+.96*fres+.42*d);
           float a=clamp((fres*.88+.24*density)*m,0.,0.95);
           o=vec4(xc*a, a);
         }`
      );
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        throw new Error(gl.getProgramInfoLog(prog) || "X-ray shader link failed");
      }
      gl.useProgram(prog);
      this.prog = prog;
      this.U = {
        B: gl.getUniformLocation(prog, "B"),
        V: gl.getUniformLocation(prog, "V"),
        size: gl.getUniformLocation(prog, "size"),
      };

      const vb = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, vb);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(bin, 0, this.model.nv * 13), gl.STATIC_DRAW);
      for (const [name, size, offset] of [["pos", 3, 0], ["nrm", 3, 3], ["info", 4, 6], ["skin", 3, 10]]) {
        const a = gl.getAttribLocation(prog, name);
        gl.enableVertexAttribArray(a);
        gl.vertexAttribPointer(a, size, gl.FLOAT, false, 52, offset * 4);
      }
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(bin, this.model.nv * 52, this.model.ni), gl.STATIC_DRAW);
      this.count = this.model.ni;

      this.maskTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.maskTex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

      await this._initPose(visionMod, fileset, "GPU");
      this.ready = true;
    })().catch((err) => {
      this.initPromise = null;
      throw err;
    });
    return this.initPromise;
  }

  async _initPose(visionMod, fileset, delegate) {
    const opts = (del) => ({
      baseOptions: {
        modelAssetPath: `${VISION_ROOT}/pose_landmarker_lite.task`,
        delegate: del,
      },
      runningMode: "VIDEO",
      numPoses: 4,
      outputSegmentationMasks: true,
    });
    try {
      this.poseLandmarker = await visionMod.PoseLandmarker.createFromOptions(fileset, opts(delegate));
      this.poseDelegate = delegate;
    } catch {
      this.poseLandmarker = await visionMod.PoseLandmarker.createFromOptions(fileset, opts("CPU"));
      this.poseDelegate = "CPU";
    }
  }

  _poseBones(lm) {
    const P = (i) => lm[i].p;
    const J = this.model.joints;
    const ok = (...i) => (i.every((k) => lm[k] && lm[k].v > 0.55) ? 1 : 0);
    const B = new Float32Array(224);
    const V = new Float32Array(14);
    const set = (i, m, v) => {
      B.set(m, i * 16);
      V[i] = v;
    };
    const rs = sub(J.shL, J.shR);
    const ru = sub(mid(J.shL, J.shR), mid(J.hpL, J.hpR));
    const side = sub(P(11), P(12));
    const up = sub(mid(P(11), P(12)), mid(P(23), P(24)));
    const kx = len(side) / len(rs);
    const ky = len(up) / len(ru);
    const r = (kx + ky) / 2;
    const T = frame(up, side);
    const fwd = T[2];
    const rfwd = [0, -1, 0];
    set(0, fit(frame(ru, rs), mid(J.hpL, J.hpR), T, mid(P(23), P(24)), [kx, ky, r]), ok(11, 12));
    const clamp = (k) => Math.min(1.15 * r, Math.max(0.85 * r, k));
    if (ok(33, 34, 35, 36)) {
      const s = sub(P(33), P(34));
      const u = sub(P(35), P(36));
      const ra = sub(J.top, J.chin);
      const k = clamp((len(s) / len(sub(J.earL, J.earR)) + len(u) / len(ra)) / 2);
      set(1, fit(frame(ra, [1, 0, 0]), mid(J.top, J.chin), frame(u, s), mid(P(35), P(36)), [k, k, k]), 1);
    } else if (ok(0, 7, 8)) {
      const se = mid(J.earL, J.earR);
      const te = mid(P(7), P(8));
      const sX = sub(J.earL, J.earR);
      const tX = sub(P(7), P(8));
      const k = clamp(len(tX) / len(sX));
      set(1, fit(frame(cross(sub(J.nose, se), sX), sX), se, frame(cross(sub(P(0), te), tX), tX), te, [k, k, k]), 1);
    }
    const limb = (i, a, b, p, q, v) => {
      const u = sub(J[b], J[a]);
      const w = sub(q, p);
      const ax = Math.min(1.4 * r, Math.max(0.7 * r, len(w) / len(u)));
      set(i, fit(frame(u, rfwd), J[a], frame(w, fwd), p, [r, ax, r]), v);
    };
    for (const [s, a, sh, el, wr, pk, ix, g, hp, kn, an, to] of [
      ["L", 2, 11, 13, 15, 17, 19, 8, 23, 25, 27, 31],
      ["R", 5, 12, 14, 16, 18, 20, 11, 24, 26, 28, 32],
    ]) {
      limb(a, "sh" + s, "el" + s, P(sh), P(el), ok(sh, el));
      limb(a + 1, "el" + s, "wr" + s, P(el), P(wr), ok(el, wr));
      limb(a + 2, "wr" + s, "ha" + s, P(wr), mid(P(pk), P(ix)), ok(wr, pk, ix));
      limb(g, "hp" + s, "kn" + s, P(hp), P(kn), ok(hp, kn));
      limb(g + 1, "kn" + s, "an" + s, P(kn), P(an), ok(kn, an));
      limb(g + 2, "an" + s, "to" + s, P(an), P(to), ok(an, to));
    }
    return { B, V };
  }

  renderToContext(ctx, video, faceResult, w, h, now) {
    if (!this.ready || !this.poseLandmarker) {
      this._drawFaceAxisAndHud(ctx, faceResult, w, h);
      return;
    }

    // Throttle pose detection slightly (~24 Hz) for smooth 60 FPS video playback
    if (now - this.lastPoseAt >= 40) {
      this.lastPoseAt = now;
      this.lastPoseTs = Math.max(this.lastPoseTs + 1, Math.round(now));
      const faces = faceResult?.faceLandmarks || [];
      const extracted = [];
      try {
        this.poseLandmarker.detectForVideo(video, this.lastPoseTs, (res) => {
          try {
            const masks = res.segmentationMasks || [];
            const lmsAll = res.landmarks || [];
            for (let i = 0; i < lmsAll.length; i++) {
              const lms = lmsAll[i];
              const mw = 160, mh = 160;
              const mask = new Uint8Array(mw * mh);
              const m = masks[i];
              if (m && typeof m.getAsFloat32Array === "function") {
                const src = m.getAsFloat32Array();
                for (let y = 0; y < mh; y++) {
                  const sy = Math.floor((y * m.height) / mh) * m.width;
                  for (let x = 0; x < mw; x++) {
                    mask[y * mw + x] = (src[sy + Math.floor((x * m.width) / mw)] * 255) | 0;
                  }
                }
              } else {
                mask.fill(255);
              }
              const wl = (res.worldLandmarks && res.worldLandmarks[i]) || lms;
              const aspect = h / Math.max(1, w);
              const torso = (p, ky) =>
                Math.hypot(p[11].x + p[12].x - p[23].x - p[24].x, (p[11].y + p[12].y - p[23].y - p[24].y) * ky);
              const zs = torso(lms, aspect) / (torso(wl, 1) || 1);
              const pts = lms.map((l, j) => ({
                p: [l.x * w, l.y * h, (wl[j]?.z ?? l.z ?? 0) * zs * w],
                v: l.visibility ?? 0,
              }));
              // Attach face-landmarker head corners for ultra-crisp skull lock
              const noseNorm = lms[0];
              const f = faces.find((q) => Math.hypot(q[1].x - noseNorm.x, q[1].y - noseNorm.y) < 0.085);
              for (const idx of [454, 234, 10, 152]) {
                pts.push(
                  f
                    ? { p: [f[idx].x * w, f[idx].y * h, pts[0].p[2] + (f[idx].z - f[1].z) * w], v: 1 }
                    : { p: pts[0].p, v: 0 }
                );
              }
              extracted.push({ lm: pts, mask, mw, mh });
            }
          } finally {
            try { res.close?.(); } catch {}
          }
        });
      } catch {
        // Keep lastPeople on transient WebGL frame errors
      }
      if (extracted.length) this.lastPeople = extracted;
    }

    if (this.lastPeople.length) {
      const gl = this.gl;
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(this.prog);
      gl.uniform2f(this.U.size, w, h);

      for (const person of this.lastPeople) {
        const { B, V } = this._poseBones(person.lm);
        gl.clear(gl.DEPTH_BUFFER_BIT);
        gl.bindTexture(gl.TEXTURE_2D, this.maskTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, person.mw, person.mh, 0, gl.RED, gl.UNSIGNED_BYTE, person.mask);
        gl.uniformMatrix4fv(this.U.B, false, B);
        gl.uniform1fv(this.U.V, V);
        gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_INT, 0);
      }
      ctx.drawImage(this.canvas, 0, 0, w, h);
    }

    this._drawFaceAxisAndHud(ctx, faceResult, w, h);
  }

  _drawFaceAxisAndHud(ctx, faceResult, w, h) {
    const faces = faceResult?.faceLandmarks || [];
    const mats = faceResult?.facialTransformationMatrixes || [];
    const blends = faceResult?.faceBlendshapes || [];
    const scale = Math.max(0.75, Math.min(1.5, Math.min(w, h) / 720));

    let primaryTelemetry = null;
    for (let i = 0; i < faces.length; i++) {
      const f = faces[i];
      if (!f || f.length < 455) continue;
      const pt = (idx) => [f[idx].x * w, f[idx].y * h];
      const fhP = pt(10), chP = pt(152), nP = pt(1);
      const lEye = pt(263), rEye = pt(33);
      const mL = pt(291), mR = pt(61);
      const cL = pt(454), cR = pt(234);

      ctx.save();
      ctx.strokeStyle = "rgba(245, 248, 255, 0.52)";
      ctx.lineWidth = Math.max(1, 1.1 * scale);
      ctx.beginPath();
      ctx.moveTo(fhP[0], fhP[1]); ctx.lineTo(nP[0], nP[1]); ctx.lineTo(chP[0], chP[1]);
      ctx.moveTo(cR[0], cR[1]); ctx.lineTo(rEye[0], rEye[1]); ctx.lineTo(lEye[0], lEye[1]); ctx.lineTo(cL[0], cL[1]);
      ctx.moveTo(mR[0], mR[1]); ctx.lineTo(mL[0], mL[1]);
      ctx.stroke();

      const sq = Math.max(4, Math.round(5 * scale));
      ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
      ctx.fillStyle = "rgba(18, 14, 34, 0.45)";
      for (const [x, y] of [fhP, chP, nP, lEye, rEye, mL, mR, cL, cR]) {
        ctx.fillRect(x - sq / 2, y - sq / 2, sq, sq);
        ctx.strokeRect(x - sq / 2, y - sq / 2, sq, sq);
      }
      ctx.restore();

      if (!primaryTelemetry) {
        let yaw = 0, pitch = 0, roll = 0, jawOpen = 0;
        const m = mats[i]?.data;
        if (m && m.length >= 11) {
          yaw = Math.atan2(m[2], m[10]) * (180 / Math.PI);
          pitch = Math.asin(Math.max(-1, Math.min(1, -m[6]))) * (180 / Math.PI);
          roll = Math.atan2(m[4], m[5]) * (180 / Math.PI);
        }
        const cats = blends[i]?.categories || [];
        const jawCat = cats.find((c) => c.categoryName === "jawOpen");
        if (jawCat) jawOpen = jawCat.score;
        const iod = Math.hypot(lEye[0] - rEye[0], lEye[1] - rEye[1]);
        const rangeCm = iod > 2 ? Math.round((6.3 * 0.9 * Math.max(w, h)) / iod) : 0;
        primaryTelemetry = { yaw, pitch, roll, jawOpen, rangeCm };
      }
    }

    if (primaryTelemetry) {
      this.sparkHistory.push(primaryTelemetry.jawOpen);
      if (this.sparkHistory.length > 48) this.sparkHistory.shift();

      const pad = Math.round(18 * scale);
      const boxW = Math.round(142 * scale);
      const boxX = w - boxW - pad;
      const boxY = Math.round(h * 0.16);
      const lh = Math.round(18 * scale);

      ctx.save();
      ctx.font = `600 ${Math.round(11 * scale)}px "JetBrains Mono", ui-monospace, monospace`;
      const rows = [
        ["YAW", `${primaryTelemetry.yaw >= 0 ? "+" : ""}${primaryTelemetry.yaw.toFixed(1)}°`],
        ["PITCH", `${primaryTelemetry.pitch >= 0 ? "+" : ""}${primaryTelemetry.pitch.toFixed(1)}°`],
        ["ROLL", `${primaryTelemetry.roll >= 0 ? "+" : ""}${primaryTelemetry.roll.toFixed(1)}°`],
        ["JAW", `${Math.round(primaryTelemetry.jawOpen * 100)}%`],
        ["RANGE", primaryTelemetry.rangeCm ? `${primaryTelemetry.rangeCm}cm` : "—"],
      ];
      rows.forEach(([k, v], idx) => {
        const y = boxY + idx * lh;
        ctx.fillStyle = "rgba(225, 220, 255, 0.7)";
        ctx.textAlign = "left";
        ctx.fillText(k, boxX, y);
        ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
        ctx.textAlign = "right";
        ctx.fillText(v, boxX + boxW, y);
      });

      if (this.sparkHistory.length > 2) {
        const sy = boxY + rows.length * lh + Math.round(12 * scale);
        const sh = Math.round(22 * scale);
        ctx.strokeStyle = "rgba(218, 205, 255, 0.85)";
        ctx.lineWidth = Math.max(1, 1.2 * scale);
        ctx.beginPath();
        this.sparkHistory.forEach((val, i) => {
          const x = boxX + (i / (this.sparkHistory.length - 1)) * boxW;
          const y = sy + sh - Math.min(1, val) * sh;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }
      ctx.restore();
    }
  }
}
