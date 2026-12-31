// 60 FPS Radiographic X-Ray Skull Overlay for any browser video (WebGL2 skull-only additive Fresnel shader).
(() => {
  const cfg = { anatomy: false, anatomyOpacity: 1.0, showHud: true };
  let port, gl, prog, canvas, hudCanvas, hudCtx, video, busy = false, sent = 0, gen = 0, lastT = 0;
  let skulls = [], status = "off", ready = false, loading = false;
  let U, skullIndexCount = 0, srcFrame, srcOrigin, srcEarSpan = 120.9, srcVertSpan = 141.0;
  const smoothSkulls = new Map();
  const sparkHistory = [];

  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const mid = (a, b) => [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
  const len = (a) => Math.hypot(a[0], a[1], a[2]) || 1e-6;
  const unit = (a) => { const l = len(a); return [a[0] / l, a[1] / l, a[2] / l]; };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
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

  async function init() {
    const model = await (await fetch(chrome.runtime.getURL("anatomy/body.json"))).json();
    const bin = await (await fetch(chrome.runtime.getURL("anatomy/body.bin"))).arrayBuffer();
    const nv = model.nv, ni = model.ni;
    const verts = new Float32Array(bin, 0, nv * 13);
    const allIdx = new Uint32Array(bin, nv * 52, ni);

    // Extract ONLY skull bone triangles (bone === 1 && non-muscle) -> 5,350 triangles (44x faster!)
    const isSkull = new Uint8Array(nv);
    for (let i = 0; i < nv; i++) {
      const b = i * 13;
      if (Math.round(verts[b + 10]) === 1 && verts[b + 9] < 0.5) isSkull[i] = 1;
    }
    const skullIdx = [];
    for (let t = 0; t < ni; t += 3) {
      const a = allIdx[t], b = allIdx[t + 1], c = allIdx[t + 2];
      if (isSkull[a] && isSkull[b] && isSkull[c]) skullIdx.push(a, b, c);
    }
    skullIndexCount = skullIdx.length;

    const J = model.joints;
    const srcUp = sub(J.top, J.chin), srcSide = sub(J.earL, J.earR);
    srcFrame = orthoFrame(srcUp, srcSide);
    srcOrigin = mid(J.top, J.chin);
    srcEarSpan = len(srcSide);
    srcVertSpan = len(srcUp);

    canvas = document.createElement("canvas");
    canvas.style.cssText = "position:fixed;pointer-events:none;z-index:2147483645";
    hudCanvas = document.createElement("canvas");
    hudCanvas.style.cssText = "position:fixed;pointer-events:none;z-index:2147483646";
    hudCtx = hudCanvas.getContext("2d");

    gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: true, powerPreference: "high-performance" });
    prog = gl.createProgram();
    const sh = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, "#version 300 es\nprecision highp float;\n" + src);
      gl.compileShader(s);
      gl.attachShader(prog, s);
    };
    sh(gl.VERTEX_SHADER, `in vec3 pos, nrm; in vec4 info; uniform mat4 M; uniform vec2 size; uniform float jawAngle;
      out vec3 vNrm; out float vAO;
      void main(){
        vec3 p=pos, nn=nrm;
        float jm=smoothstep(1498.,1474.,p.z)*smoothstep(-92.,-118.,p.y);
        if(jawAngle>.001 && jm>.001){
          float a=jawAngle*jm, c=cos(a), s=sin(a);
          vec3 piv=vec3(0.,-108.,1498.), d=p-piv;
          p=piv+vec3(d.x, d.y*c-d.z*s, d.y*s+d.z*c);
          nn=vec3(nn.x, nn.y*c-nn.z*s, nn.y*s+nn.z*c);
        }
        vec3 w=(M*vec4(p,1.)).xyz;
        vNrm=normalize(mat3(M)*nn); vAO=info.x;
        vec2 uv=w.xy/size;
        gl_Position=vec4(uv.x*2.-1., 1.-uv.y*2., clamp(w.z/(4.*size.x),-.95,.95), 1.);
      }`);
    sh(gl.FRAGMENT_SHADER, `in vec3 vNrm; in float vAO; uniform float intensity; out vec4 o;
      void main(){
        vec3 N=normalize(vNrm);
        float rim=pow(1.-abs(N.z),2.05);
        float inner=.045+.11*vAO;
        vec3 col=mix(vec3(.54,.40,.92),vec3(.99,.97,1.),clamp(rim*1.45,0.,1.));
        float a=clamp((rim*.56+inner)*intensity,0.,.92);
        o=vec4(col*a, a);
      }`);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) || "shader link failed");
    gl.useProgram(prog);
    U = {
      M: gl.getUniformLocation(prog, "M"),
      size: gl.getUniformLocation(prog, "size"),
      jawAngle: gl.getUniformLocation(prog, "jawAngle"),
      intensity: gl.getUniformLocation(prog, "intensity"),
    };

    const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    for (const [name, size, offset] of [["pos", 3, 0], ["nrm", 3, 3], ["info", 4, 6]]) {
      const loc = gl.getAttribLocation(prog, name);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 52, offset * 4);
    }
    const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(skullIdx), gl.STATIC_DRAW);

    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);
    ready = true;
  }

  function ingest(res) {
    busy = false;
    if (!res.ok) { status = "Error: " + res.error; return; }
    if (res.gen !== gen) return;
    skulls = res.skulls || [];
    status = skulls.length ? `X-Ray Skull · ${skulls.length} ${skulls.length === 1 ? "face" : "faces"}` : "Scanning for faces…";
  }

  function connect() {
    port = chrome.runtime.connect({ name: "gaze3d-content" });
    port.onMessage.addListener(ingest);
    port.onDisconnect.addListener(() => { port = null; busy = false; });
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

  function findBestVideo() {
    const active = window.__GAZE3D_ACTIVE_VIDEO__;
    if (active && active.isConnected && active.readyState >= 2 && active.clientWidth > 120) return active;
    const vids = collectAllVideos(document).filter((v) => v.readyState >= 2 && v.clientWidth > 120 && v.videoWidth > 0);
    const pref = window.__GAZE3D_PREFERRED_VIDEO__;
    return vids.sort((a, b) => {
      const sa = (a === pref ? 2_000_000 : 0) + ((!a.paused && !a.ended) || a.srcObject ? 1_000_000 : 0) + a.clientWidth * a.clientHeight;
      const sb = (b === pref ? 2_000_000 : 0) + ((!b.paused && !b.ended) || b.srcObject ? 1_000_000 : 0) + b.clientWidth * b.clientHeight;
      return sb - sa;
    })[0] || null;
  }

  function getVideoRect(v) {
    const r = v.getBoundingClientRect();
    const style = window.getComputedStyle(v);
    const fit = style.objectFit || "contain";
    let left = r.left, top = r.top, w = r.width, h = r.height;
    let sx = 0, sy = 0, sw = 1, sh = 1;
    if (fit === "contain" || fit === "scale-down") {
      const k = Math.min(r.width / v.videoWidth, r.height / v.videoHeight, fit === "scale-down" ? 1 : Infinity);
      w = v.videoWidth * k; h = v.videoHeight * k;
      left += (r.width - w) / 2; top += (r.height - h) / 2;
    } else if (fit === "cover") {
      const k = Math.max(r.width / v.videoWidth, r.height / v.videoHeight);
      sw = r.width / (v.videoWidth * k); sh = r.height / (v.videoHeight * k);
      sx = (1 - sw) / 2; sy = (1 - sh) / 2;
    }
    return { left, top, w, h, sx, sy, sw, sh };
  }

  function drawHud(W, H) {
    if (!hudCanvas || !hudCtx) return;
    if (!cfg.showHud) { hudCanvas.style.display = "none"; return; }
    const parent = document.fullscreenElement || document.documentElement;
    if (hudCanvas.parentNode !== parent) parent.appendChild(hudCanvas);
    Object.assign(hudCanvas.style, {
      display: "",
      left: canvas.style.left,
      top: canvas.style.top,
      width: canvas.style.width,
      height: canvas.style.height,
    });
    if (hudCanvas.width !== W || hudCanvas.height !== H) { hudCanvas.width = W; hudCanvas.height = H; }
    hudCtx.clearRect(0, 0, W, H);
    const scale = Math.max(0.75, Math.min(1.5, Math.min(W, H) / 720));

    let primary = null;
    for (const sk of skulls) {
      if (!sk.pts) continue;
      if (!primary) primary = sk;
      const pt = (k) => [sk.pts[k][0] * W, sk.pts[k][1] * H];
      const fhP = pt("forehead"), chP = pt("chin"), nP = pt("nose");
      const lEye = pt("leftEye"), rEye = pt("rightEye");
      const mL = pt("mouthL"), mR = pt("mouthR");
      const cL = pt("cheekL"), cR = pt("cheekR");

      hudCtx.save();
      const vx = fhP[0] - chP[0], vy = fhP[1] - chP[1];
      hudCtx.strokeStyle = "rgba(255, 255, 255, 0.30)";
      hudCtx.lineWidth = Math.max(1, 1.0 * scale);
      hudCtx.setLineDash([4 * scale, 4 * scale]);
      hudCtx.beginPath();
      hudCtx.moveTo(fhP[0] + vx * 0.35, fhP[1] + vy * 0.35); hudCtx.lineTo(fhP[0], fhP[1]);
      hudCtx.moveTo(chP[0], chP[1]); hudCtx.lineTo(chP[0] - vx * 0.35, chP[1] - vy * 0.35);
      hudCtx.stroke();

      hudCtx.setLineDash([]);
      hudCtx.strokeStyle = "rgba(248, 250, 255, 0.56)";
      hudCtx.lineWidth = Math.max(1, 1.15 * scale);
      hudCtx.beginPath();
      hudCtx.moveTo(fhP[0], fhP[1]); hudCtx.lineTo(nP[0], nP[1]); hudCtx.lineTo(chP[0], chP[1]);
      hudCtx.moveTo(rEye[0], rEye[1]); hudCtx.lineTo(lEye[0], lEye[1]);
      hudCtx.moveTo(mR[0], mR[1]); hudCtx.lineTo(mL[0], mL[1]);
      hudCtx.stroke();

      const sq = Math.max(5, Math.round(6 * scale));
      hudCtx.strokeStyle = "rgba(255, 255, 255, 0.94)";
      hudCtx.fillStyle = "rgba(12, 10, 24, 0.45)";
      for (const [x, y] of [fhP, chP, nP, lEye, rEye, mL, mR, cL, cR]) {
        hudCtx.fillRect(x - sq / 2, y - sq / 2, sq, sq);
        hudCtx.strokeRect(x - sq / 2, y - sq / 2, sq, sq);
      }
      hudCtx.restore();
    }

    if (primary) {
      sparkHistory.push(primary.jawOpen);
      if (sparkHistory.length > 48) sparkHistory.shift();
      const pad = Math.round(18 * scale), boxW = Math.round(138 * scale);
      const boxX = W - boxW - pad, boxY = Math.round(H * 0.16), lh = Math.round(18 * scale);

      hudCtx.save();
      if (sparkHistory.length > 2) {
        const sy = boxY - Math.round(24 * scale), sh = Math.round(15 * scale);
        hudCtx.strokeStyle = "rgba(235, 228, 255, 0.85)";
        hudCtx.lineWidth = Math.max(1, 1.2 * scale);
        hudCtx.beginPath();
        sparkHistory.forEach((val, idx) => {
          const x = boxX + (idx / (sparkHistory.length - 1)) * boxW;
          const wave = Math.sin(idx * 0.75 + performance.now() * 0.004) * (0.14 + val * 0.45);
          const y = sy + sh * 0.5 - wave * sh;
          if (idx === 0) hudCtx.moveTo(x, y); else hudCtx.lineTo(x, y);
        });
        hudCtx.stroke();
      }
      hudCtx.font = `600 ${Math.round(11 * scale)}px "JetBrains Mono", ui-monospace, monospace`;
      const rows = [
        ["YAW", `${primary.yaw >= 0 ? "+" : ""}${primary.yaw.toFixed(1)}`],
        ["PITCH", `${primary.pitch >= 0 ? "+" : ""}${primary.pitch.toFixed(1)}`],
        ["ROLL", `${primary.roll >= 0 ? "+" : ""}${primary.roll.toFixed(1)}`],
        ["JAW", `${Math.round(primary.jawOpen * 100)}%`],
        ["RANGE", primary.rangeCm ? `${primary.rangeCm} CM` : "—"],
      ];
      rows.forEach(([k, v], idx) => {
        const y = boxY + idx * lh;
        hudCtx.fillStyle = "rgba(220, 214, 245, 0.68)";
        hudCtx.textAlign = "left";
        hudCtx.fillText(k, boxX, y);
        hudCtx.fillStyle = "rgba(255, 255, 255, 0.96)";
        hudCtx.textAlign = "right";
        hudCtx.fillText(v, boxX + boxW, y);
      });
      hudCtx.restore();
    }
  }

  function draw() {
    const vr = getVideoRect(video);
    const parent = document.fullscreenElement || document.documentElement;
    if (canvas.parentNode !== parent) parent.appendChild(canvas);
    Object.assign(canvas.style, { display: "", left: `${vr.left}px`, top: `${vr.top}px`, width: `${vr.w}px`, height: `${vr.h}px` });
    const W = Math.round(vr.w * devicePixelRatio), H = Math.round(vr.h * devicePixelRatio);
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }

    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(prog);
    gl.uniform2f(U.size, W, H);
    gl.uniform1f(U.intensity, Math.max(0.4, Math.min(1.8, Number(cfg.anatomyOpacity) || 1.05)));

    const alpha = 0.5;
    const seen = new Set();
    for (let i = 0; i < skulls.length; i++) {
      const s = skulls[i];
      seen.add(i);
      const px = (p) => [p[0] * W, p[1] * H, p[2] * W];
      const rEarL = px(s.earL), rEarR = px(s.earR), rTop = px(s.top), rChin = px(s.chin);
      let st = smoothSkulls.get(i);
      if (!st) {
        st = { earL: rEarL, earR: rEarR, top: rTop, chin: rChin, jawOpen: s.jawOpen };
        smoothSkulls.set(i, st);
      } else {
        for (const [k, raw] of [["earL", rEarL], ["earR", rEarR], ["top", rTop], ["chin", rChin]]) {
          st[k] = [
            st[k][0] + (raw[0] - st[k][0]) * alpha,
            st[k][1] + (raw[1] - st[k][1]) * alpha,
            st[k][2] + (raw[2] - st[k][2]) * alpha,
          ];
        }
        st.jawOpen += (s.jawOpen - st.jawOpen) * 0.45;
      }
      const tSide = sub(st.earL, st.earR), tUp = sub(st.top, st.chin);
      const k = ((len(tSide) / srcEarSpan) * 0.52 + (len(tUp) / srcVertSpan) * 0.48) * 1.04;
      const M = fitMatrix(srcFrame, srcOrigin, orthoFrame(tUp, tSide), mid(st.top, st.chin), [k, k, k]);
      gl.uniformMatrix4fv(U.M, false, M);
      gl.uniform1f(U.jawAngle, Math.max(0, Math.min(1, st.jawOpen)) * 0.42);
      gl.drawElements(gl.TRIANGLES, skullIndexCount, gl.UNSIGNED_INT, 0);
    }
    for (const k of smoothSkulls.keys()) if (!seen.has(k)) smoothSkulls.delete(k);
    drawHud(W, H);
  }

  const grab = document.createElement("canvas");
  function tick(now) {
    requestAnimationFrame(tick);
    if (!ready) return;
    const nextVideo = findBestVideo();
    if (nextVideo !== video) { gen++; skulls = []; smoothSkulls.clear(); }
    video = nextVideo;
    if (!cfg.anatomy || !video) {
      canvas.style.display = "none";
      if (hudCanvas) hudCanvas.style.display = "none";
      skulls = [];
      smoothSkulls.clear();
      status = cfg.anatomy ? "No video" : "off";
      return;
    }
    if (!video.srcObject && (video.seeking || Math.abs(video.currentTime - lastT) > 1)) {
      gen++; skulls = []; smoothSkulls.clear();
    }
    lastT = video.currentTime;
    if ((!busy || now - sent > 2500) && now - sent > 33 && !video.seeking) {
      const vr = getVideoRect(video);
      const srcW = video.videoWidth * vr.sw, srcH = video.videoHeight * vr.sh;
      grab.width = 416;
      grab.height = Math.max(64, Math.round(416 * srcH / Math.max(1, srcW)));
      try {
        grab.getContext("2d").drawImage(video, vr.sx * video.videoWidth, vr.sy * video.videoHeight, srcW, srcH, 0, 0, grab.width, grab.height);
        if (!port) connect();
        port.postMessage({ type: "xray_skull", gen, dataUrl: grab.toDataURL("image/jpeg", 0.72) });
        busy = true; sent = now;
      } catch {
        status = "Video can't be read (cross-origin or protected)";
      }
    }
    draw();
  }

  function apply(c) {
    Object.assign(cfg, c);
    if (cfg.anatomy && !loading) {
      loading = true;
      init().catch((e) => (status = "Error: " + e));
    }
  }

  chrome.storage.sync.get(cfg, apply);
  chrome.storage.onChanged.addListener((ch) =>
    apply(Object.fromEntries(Object.entries(ch).filter(([k]) => k in cfg).map(([k, v]) => [k, v.newValue])))
  );
  chrome.runtime.onMessage.addListener((m, _s, reply) => {
    if (m.type === "ANATOMY_STATUS" && video) reply(status);
  });
  requestAnimationFrame(tick);
})();
