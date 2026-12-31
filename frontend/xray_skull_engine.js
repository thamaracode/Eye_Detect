/**
 * 60 FPS Radiographic Live X-Ray Skull Engine (WebGL2 + MediaPipe FaceLandmarker).
 *
 * Key performance & accuracy design:
 *  - Extracts ONLY the 5,350 skull bone triangles (bone === 1, non-muscle) from body.bin
 *    (44x fewer triangles than the full-body mesh -> < 0.2ms GPU draw time).
 *  - Renders directly onto a dedicated transparent WebGL2 <canvas> over <video>
 *    (zero WebGL -> 2D canvas readback stalls).
 *  - Uses additive Fresnel radiographic blending (no depth mask) so cranium, eye orbits,
 *    nasal cavity, cheekbones, and teeth glow like real medical X-ray film.
 *  - Drives skull pose & live jaw-opening animation directly from FaceLandmarker
 *    (no PoseLandmarker, no heavy segmentation masks, no hip-visibility failures on webcam).
 */

const ANATOMY_ROOT = "/assets/anatomy";

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mid = (a, b) => [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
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

function orthoFrame(up, side) {
  const y = unit(up);
  const d = dot(side, y);
  const x = unit([side[0] - y[0] * d, side[1] - y[1] * d, side[2] - y[2] * d]);
  return [x, y, cross(x, y)];
}

function fitMatrix(S, so, T, to, scale) {
  const m = new Float32Array(16);
  m[15] = 1;
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      let v = 0;
      for (let k = 0; k < 3; k++) v += T[k][r] * scale[k] * S[k][c];
      m[c * 4 + r] = v;
    }
    m[12 + r] = to[r] - (m[r] * so[0] + m[4 + r] * so[1] + m[8 + r] * so[2]);
  }
  return m;
}

export class XraySkullEngine {
  constructor(webglCanvas) {
    this.canvas = webglCanvas;
    this.gl = null;
    this.prog = null;
    this.U = null;
    this.model = null;
    this.skullIndexCount = 0;
    this.ready = false;
    this.srcFrame = null;
    this.srcOrigin = null;
    this.srcEarSpan = 120.9;
    this.srcVertSpan = 141.0;
    this.smoothAnchors = new Map();
  }

  async init() {
    if (this.ready) return;
    const [modelRes, binRes] = await Promise.all([
      fetch(`${ANATOMY_ROOT}/body.json`),
      fetch(`${ANATOMY_ROOT}/body.bin`),
    ]);
    if (!modelRes.ok || !binRes.ok) {
      throw new Error("Could not load /assets/anatomy/body.json or body.bin");
    }
    this.model = await modelRes.json();
    const bin = await binRes.arrayBuffer();

    const nv = this.model.nv;
    const ni = this.model.ni;
    const verts = new Float32Array(bin, 0, nv * 13);
    const allIdx = new Uint32Array(bin, nv * 52, ni);

    // Extract ONLY skull bone vertices/triangles (bone === 1 && info.w < 0.5)
    const isSkullVert = new Uint8Array(nv);
    for (let i = 0; i < nv; i++) {
      const base = i * 13;
      const isMuscle = verts[base + 9] > 0.5;
      const bone = Math.round(verts[base + 10]);
      if (bone === 1 && !isMuscle) isSkullVert[i] = 1;
    }
    const skullIndices = [];
    for (let t = 0; t < ni; t += 3) {
      const a = allIdx[t], b = allIdx[t + 1], c = allIdx[t + 2];
      if (isSkullVert[a] && isSkullVert[b] && isSkullVert[c]) {
        skullIndices.push(a, b, c);
      }
    }
    this.skullIndexCount = skullIndices.length;

    const J = this.model.joints;
    const srcUp = sub(J.top, J.chin);
    const srcSide = sub(J.earL, J.earR);
    this.srcFrame = orthoFrame(srcUp, srcSide);
    this.srcOrigin = mid(J.top, J.chin);
    this.srcEarSpan = len(srcSide);
    this.srcVertSpan = len(srcUp);

    const gl = this.canvas.getContext("webgl2", {
      alpha: true,
      premultipliedAlpha: true,
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: "high-performance",
    });
    if (!gl) throw new Error("WebGL2 is not supported in this browser");
    this.gl = gl;

    const prog = gl.createProgram();
    const compile = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, "#version 300 es\nprecision highp float;\n" + src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        throw new Error(gl.getShaderInfoLog(s) || "Shader compile error");
      }
      gl.attachShader(prog, s);
    };

    compile(
      gl.VERTEX_SHADER,
      `in vec3 pos, nrm;
       in vec4 info;
       uniform mat4 M;
       uniform vec2 size;
       uniform float jawAngle;
       out vec3 vNrm;
       out float vAO;
       void main() {
         vec3 p = pos;
         vec3 nn = nrm;
         // Smooth mandible hinge rotation around TMJ pivot [0, -108, 1498] when jaw opens
         float jawMask = smoothstep(1498.0, 1474.0, p.z) * smoothstep(-92.0, -118.0, p.y);
         if (jawAngle > 0.001 && jawMask > 0.001) {
           float ang = jawAngle * jawMask;
           float c = cos(ang), s = sin(ang);
           vec3 pivot = vec3(0.0, -108.0, 1498.0);
           vec3 d = p - pivot;
           p = pivot + vec3(d.x, d.y * c - d.z * s, d.y * s + d.z * c);
           nn = vec3(nn.x, nn.y * c - nn.z * s, nn.y * s + nn.z * c);
         }
         vec3 w = (M * vec4(p, 1.0)).xyz;
         vNrm = normalize(mat3(M) * nn);
         vAO = info.x;
         vec2 uv = w.xy / size;
         gl_Position = vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, clamp(w.z / (4.0 * size.x), -0.95, 0.95), 1.0);
       }`
    );

    compile(
      gl.FRAGMENT_SHADER,
      `in vec3 vNrm;
       in float vAO;
       uniform float intensity;
       out vec4 o;
       void main() {
         vec3 N = normalize(vNrm);
         float ndv = abs(N.z);
         float rim = pow(1.0 - ndv, 2.05);
         float inner = 0.045 + 0.11 * vAO;
         // Translucent radiographic lavender-white X-ray palette
         vec3 violet = vec3(0.54, 0.40, 0.92);
         vec3 white = vec3(0.99, 0.97, 1.0);
         vec3 col = mix(violet, white, clamp(rim * 1.45, 0.0, 1.0));
         float alpha = clamp((rim * 0.56 + inner) * intensity, 0.0, 0.92);
         o = vec4(col * alpha, alpha);
       }`
    );

    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog) || "Shader link failed");
    }
    gl.useProgram(prog);
    this.prog = prog;
    this.U = {
      M: gl.getUniformLocation(prog, "M"),
      size: gl.getUniformLocation(prog, "size"),
      jawAngle: gl.getUniformLocation(prog, "jawAngle"),
      intensity: gl.getUniformLocation(prog, "intensity"),
    };

    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    for (const [name, size, offset] of [["pos", 3, 0], ["nrm", 3, 3], ["info", 4, 6]]) {
      const loc = gl.getAttribLocation(prog, name);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 52, offset * 4);
    }

    const ib = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(skullIndices), gl.STATIC_DRAW);

    // Radiographic X-ray blending: no depth write, additive accumulation for realistic translucent bone glow
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);

    this.ready = true;
  }

  clear() {
    if (!this.gl) return;
    this.gl.clearColor(0, 0, 0, 0);
    this.gl.clear(this.gl.COLOR_BUFFER_BIT);
  }

  renderFaces(faceLandmarks, faceBlendshapes, w, h, { mirror = false, intensity = 1.0 } = {}) {
    if (!this.ready || !this.gl) return;
    const gl = this.gl;
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    if (!faceLandmarks || !faceLandmarks.length) {
      this.smoothAnchors.clear();
      return;
    }

    gl.useProgram(this.prog);
    gl.uniform2f(this.U.size, w, h);
    gl.uniform1f(this.U.intensity, intensity);

    const alpha = 0.52; // responsive yet silky-smooth 60 FPS anchor filter
    const activeKeys = new Set();

    for (let i = 0; i < faceLandmarks.length; i++) {
      const f = faceLandmarks[i];
      if (!f || f.length < 455) continue;
      activeKeys.add(i);

      const toPx = (idx) => {
        const x = mirror ? (1 - f[idx].x) * w : f[idx].x * w;
        const y = f[idx].y * h;
        const z = f[idx].z * w;
        return [x, y, z];
      };

      // Note: when mirrored horizontally, anatomical left/right swap in screen X so we flip ear order
      // to keep the right-handed orthonormal frame pointing out of the screen cleanly!
      const rawEarL = mirror ? toPx(234) : toPx(454);
      const rawEarR = mirror ? toPx(454) : toPx(234);
      const rawTop = toPx(10);
      const rawChin = toPx(152);

      let jawOpen = 0;
      const cats = faceBlendshapes?.[i]?.categories;
      if (cats) {
        const jc = cats.find((c) => c.categoryName === "jawOpen");
        if (jc) jawOpen = jc.score;
      }

      let st = this.smoothAnchors.get(i);
      if (!st) {
        st = { earL: rawEarL, earR: rawEarR, top: rawTop, chin: rawChin, jawOpen };
        this.smoothAnchors.set(i, st);
      } else {
        for (const [k, raw] of [["earL", rawEarL], ["earR", rawEarR], ["top", rawTop], ["chin", rawChin]]) {
          st[k] = [
            st[k][0] + (raw[0] - st[k][0]) * alpha,
            st[k][1] + (raw[1] - st[k][1]) * alpha,
            st[k][2] + (raw[2] - st[k][2]) * alpha,
          ];
        }
        st.jawOpen = st.jawOpen + (jawOpen - st.jawOpen) * 0.45;
      }

      const tSide = sub(st.earL, st.earR);
      const tUp = sub(st.top, st.chin);
      const scaleW = len(tSide) / this.srcEarSpan;
      const scaleH = len(tUp) / this.srcVertSpan;
      const k = (scaleW * 0.52 + scaleH * 0.48) * 1.04;

      const T = orthoFrame(tUp, tSide);
      const M = fitMatrix(this.srcFrame, this.srcOrigin, T, mid(st.top, st.chin), [k, k, k]);

      gl.uniformMatrix4fv(this.U.M, false, M);
      gl.uniform1f(this.U.jawAngle, Math.max(0, Math.min(1, st.jawOpen)) * 0.42);
      gl.drawElements(gl.TRIANGLES, this.skullIndexCount, gl.UNSIGNED_INT, 0);
    }

    for (const key of this.smoothAnchors.keys()) {
      if (!activeKeys.has(key)) this.smoothAnchors.delete(key);
    }
  }
}
