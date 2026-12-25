// Estimated anatomical overlay: pose landmarks -> fitted BodyParts3D bone meshes (WebGL2).
(() => {
  const cfg = { anatomy: false, anatomyMode: "skeleton", anatomyOpacity: 0.85, anatomyXray: false, anatomyReveal: 1, anatomyPlay: 0 };
  let playAt = 0;
  let port, gl, prog, canvas, data, meshes, maskTex, video, busy = false, sent = 0, gen = 0, lastT = 0;
  let people = [], status = "off", lastDraw = 0, ready = false;
  const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
  const mid = (a, b) => [(a[0]+b[0])/2, (a[1]+b[1])/2, (a[2]+b[2])/2];
  const len = (a) => Math.hypot(...a) || 1e-6;
  const unit = (a) => a.map((v) => v / len(a));
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const dot = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  // orthonormal frame from an up axis and a side hint
  function frame(up, side) {
    const y = unit(up), x = unit(side.map((v, i) => v - y[i] * dot(side, y)));
    return [x, y, cross(x, y)];
  }
  // column-major matrix mapping source frame S (origin so, scales ss) onto target T
  function fit(S, so, T, to, scale) {
    const m = [0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,1];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) m[c*4+r] += T[k][r] * scale[k] * S[k][c];
      m[12+r] = to[r] - (m[r]*so[0] + m[4+r]*so[1] + m[8+r]*so[2]);
    }
    return m;
  }
  let model, count = 0, U;
  // one rest-to-image matrix (and a reliability flag) per bone
  function pose(lm) {
    const P = (i) => lm[i].p, J = model.joints, ok = (...i) => (i.every((k) => lm[k] && lm[k].v > 0.55) ? 1 : 0);
    const B = new Float32Array(224), V = new Float32Array(14);
    const set = (i, m, v) => { B.set(m, i * 16); V[i] = v; };
    const rs = sub(J.shL, J.shR), ru = sub(mid(J.shL, J.shR), mid(J.hpL, J.hpR));
    const side = sub(P(11), P(12)), up = sub(mid(P(11), P(12)), mid(P(23), P(24)));
    const kx = len(side) / len(rs), ky = len(up) / len(ru), r = (kx + ky) / 2;
    const T = frame(up, side), fwd = T[2], rfwd = [0, -1, 0];
    set(0, fit(frame(ru, rs), mid(J.hpL, J.hpR), T, mid(P(23), P(24)), [kx, ky, r]), ok(11, 12));
    const clamp = (k) => Math.min(1.15 * r, Math.max(0.85 * r, k)); // keeps the head in proportion
    if (ok(33, 34, 35, 36)) {
      const s = sub(P(33), P(34)), u = sub(P(35), P(36)), ra = sub(J.top, J.chin);
      const k = clamp((len(s) / len(sub(J.earL, J.earR)) + len(u) / len(ra)) / 2);
      set(1, fit(frame(ra, [1, 0, 0]), mid(J.top, J.chin), frame(u, s), mid(P(35), P(36)), [k, k, k]), 1);
    } else if (ok(0, 7, 8)) {
      const se = mid(J.earL, J.earR), te = mid(P(7), P(8)), sX = sub(J.earL, J.earR), tX = sub(P(7), P(8));
      const k = clamp(len(tX) / len(sX));
      set(1, fit(frame(cross(sub(J.nose, se), sX), sX), se, frame(cross(sub(P(0), te), tX), tX), te, [k, k, k]), 1);
    }
    const limb = (i, a, b, p, q, v) => {
      const u = sub(J[b], J[a]), w = sub(q, p), ax = Math.min(1.4 * r, Math.max(0.7 * r, len(w) / len(u)));
      set(i, fit(frame(u, rfwd), J[a], frame(w, fwd), p, [r, ax, r]), v);
    };
    for (const [s, a, sh, el, wr, pk, ix, g, hp, kn, an, to] of [["L",2,11,13,15,17,19,8,23,25,27,31], ["R",5,12,14,16,18,20,11,24,26,28,32]]) {
      limb(a, "sh" + s, "el" + s, P(sh), P(el), ok(sh, el));
      limb(a + 1, "el" + s, "wr" + s, P(el), P(wr), ok(el, wr));
      limb(a + 2, "wr" + s, "ha" + s, P(wr), mid(P(pk), P(ix)), ok(wr, pk, ix));
      limb(g, "hp" + s, "kn" + s, P(hp), P(kn), ok(hp, kn));
      limb(g + 1, "kn" + s, "an" + s, P(kn), P(an), ok(kn, an));
      limb(g + 2, "an" + s, "to" + s, P(an), P(to), ok(an, to));
    }
    return { B, V };
  }
  async function init() {
    model = await (await fetch(chrome.runtime.getURL("anatomy/body.json"))).json();
    const bin = await (await fetch(chrome.runtime.getURL("anatomy/body.bin"))).arrayBuffer();
    canvas = document.createElement("canvas");
    canvas.style.cssText = "position:fixed;pointer-events:none;z-index:2147483645";
    gl = canvas.getContext("webgl2", { powerPreference: "high-performance" });
    prog = gl.createProgram();
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, "#version 300 es\nprecision highp float;\n" + src); gl.compileShader(s); gl.attachShader(prog, s); };
    sh(gl.VERTEX_SHADER, `in vec3 pos, nrm, skin; in vec4 info; uniform mat4 B[14]; uniform float V[14]; uniform vec2 size;
      out vec3 n, src; out vec4 inf; out vec2 uv; out float vis; flat out int bone;
      void main(){
        int a=int(skin.x), b=int(skin.y);
        mat4 M = V[b]>.5 ? B[a]*skin.z + B[b]*(1.-skin.z) : B[a];
        vec3 w=(M*vec4(pos+nrm*info.w*2.,1.)).xyz;
        n=mat3(M)*nrm; src=pos; inf=info; bone=a; vis=V[a]; uv=w.xy/size;
        gl_Position=vec4(uv.x*2.-1., 1.-uv.y*2., w.z/(4.*size.x), 1.);
      }`);
    sh(gl.FRAGMENT_SHADER, `in vec3 n, src; in vec4 inf; in vec2 uv; in float vis; flat in int bone;
      uniform sampler2D mask; uniform float cut, xray, muscles, headOnly; out vec4 o;
      void main(){
        float m=smoothstep(.08,.45,texture(mask,uv).r);
        bool mus=inf.w>.5;
        if(vis<.5 || m<=0. || (headOnly>.5 && bone!=1) || (mus && (muscles<.5 || src.z<cut))) discard;
        vec3 N=normalize(n); if(N.z>0.) N=-N;
        vec3 L=normalize(vec3(-.45,-.6,-.65));
        float d=clamp((dot(N,L)+.35)/1.35,0.,1.), fill=max(dot(N,normalize(vec3(.8,.1,-.5))),0.), rim=pow(1.+min(N.z,0.),3.);
        float spec=pow(max(dot(N,normalize(L+vec3(0,0,-1))),0.), mus?30.:50.);
        vec3 c=vec3(.94,.88,.74);
        if(mus){
          float q=inf.y*.85, f=mix(sin(q+sin(inf.z*14.)*1.1)*.5+.5, .5, smoothstep(.6,1.8,fwidth(q)));
          c=mix(vec3(.55,.11,.09),vec3(.74,.23,.18),f);
          c=mix(c,vec3(.90,.82,.72),smoothstep(.36,.5,abs(inf.z-.5))*.85);
        }
        c=c*mix(.4,1.,inf.x)*(.28+.85*d+.22*fill) + spec*(mus?.3:.22) + rim*vec3(.2,.13,.13);
        if(mus && cut>1.) c+=vec3(1.,.75,.45)*exp(-(src.z-cut)/14.);
        if(xray>.5) c=vec3(.3,.7,1.)*(rim+.2+.6*d*inf.x);
        o=vec4(c*m, m);
      }`);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) || "shader link failed");
    gl.useProgram(prog);
    U = Object.fromEntries(["B", "V", "size", "cut", "xray", "muscles", "headOnly"].map((u) => [u, gl.getUniformLocation(prog, u)]));
    const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(bin, 0, model.nv * 13), gl.STATIC_DRAW);
    for (const [name, size, offset] of [["pos", 3, 0], ["nrm", 3, 3], ["info", 4, 6], ["skin", 3, 10]]) {
      const a = gl.getAttribLocation(prog, name);
      gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, size, gl.FLOAT, false, 52, offset * 4);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(bin, model.nv * 52, model.ni), gl.STATIC_DRAW);
    count = model.ni;
    maskTex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, maskTex);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.LINEAR);
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.enable(gl.DEPTH_TEST);
    ready = true;
  }
  function ingest(res) {
    busy = false;
    if (!res.ok) { status = "Error: " + res.error; return; }
    if (res.gen !== gen) return; // stale after seek
    const old = people, t = sent;
    people = res.people.map((p) => {
      const c = mid(p.lm[11].p, p.lm[12].p);
      const prev = old.find((o) => len(sub(mid(o.lm[11].p, o.lm[12].p), c)) < 0.12);
      p.t = t;
      p.mask = Uint8Array.from(atob(p.mask), (ch) => ch.charCodeAt(0));
      p.vel = p.lm.map((l, i) => {
        const q = prev?.lm[i];
        if (!q || q.v < 0.6 || l.v < 0.6 || t <= prev.t) return [0, 0, 0];
        return sub(l.p, q.p).map((d, k) => 0.5 * prev.vel[i][k] + 0.5 * d / (t - prev.t));
      });
      p.show = p.lm.map((l, i) => (prev && prev.lm[i] && prev.lm[i].v >= 0.6 ? prev.show[i] : l.p));
      return p;
    });
    status = `Tracking ${people.length} ${people.length === 1 ? "person" : "people"}`;
  }
  function connect() {
    port = chrome.runtime.connect({ name: "gaze3d-content" });
    port.onMessage.addListener(ingest);
    port.onDisconnect.addListener(() => { port = null; busy = false; });
  }
  const grab = document.createElement("canvas");
  function draw() {
    const r = video.getBoundingClientRect();
    const k = Math.min(r.width / video.videoWidth, r.height / video.videoHeight);
    const w = video.videoWidth * k, h = video.videoHeight * k;
    const parent = document.fullscreenElement || document.documentElement;
    if (canvas.parentNode !== parent) parent.appendChild(canvas);
    Object.assign(canvas.style, { display: "", left: `${r.left + (r.width - w) / 2}px`, top: `${r.top + (r.height - h) / 2}px`, width: `${w}px`, height: `${h}px` });
    const W = Math.round(w * devicePixelRatio), H = Math.round(h * devicePixelRatio);
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    gl.viewport(0, 0, W, H); gl.clear(gl.COLOR_BUFFER_BIT);
    canvas.style.opacity = cfg.anatomyOpacity;
    const reveal = playAt ? Math.min(1, (performance.now() - playAt) / 4000) : cfg.anatomyReveal;
    gl.uniform2f(U.size, W, H); gl.uniform1f(U.cut, 1750 * (1 - reveal));
    gl.uniform1f(U.xray, cfg.anatomyXray ? 1 : 0); gl.uniform1f(U.headOnly, cfg.anatomyMode === "skull" ? 1 : 0);
    gl.uniform1f(U.muscles, cfg.anatomyMode === "bones" || cfg.anatomyXray || reveal <= 0 ? 0 : 1);
    const now = performance.now(), dt = Math.min(100, now - (lastDraw || now));
    lastDraw = now;
    for (const person of people) {
      // predict ahead to hide inference delay, then ease; fast motion eases faster, still joints stay steady
      const ahead = video.paused ? 0 : Math.min(120, now - person.t);
      person.show = person.show.map((s, i) => {
        const goal = person.lm[i].p.map((v, k) => v + person.vel[i][k] * ahead);
        const a = 1 - Math.exp(-dt / Math.max(12, 70 - len(sub(goal, s)) * 2500));
        return s.map((v, k) => v + (goal[k] - v) * a);
      });
      const { B, V } = pose(person.show.map((p, i) => ({ v: person.lm[i].v, p: [p[0] * W, p[1] * H, p[2] * W] })));
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, person.mw, person.mh, 0, gl.RED, gl.UNSIGNED_BYTE, person.mask);
      gl.uniformMatrix4fv(U.B, false, B); gl.uniform1fv(U.V, V);
      gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_INT, 0);
    }
    // required label, drawn as a DOM tooltip-free badge
    badge.style.cssText = `position:fixed;left:${r.left + 8}px;top:${r.top + 8}px;z-index:2147483646;pointer-events:none;background:#000a;color:#fff;font:12px sans-serif;padding:3px 7px`;
    if (badge.parentNode !== parent) parent.appendChild(badge);
  }
  const badge = Object.assign(document.createElement("div"), { textContent: "Estimated anatomical overlay" });
  function tick(now) {
    requestAnimationFrame(tick);
    if (!ready) return;
    const vids = [...document.querySelectorAll("video")].filter((v) => v.readyState >= 2 && v.clientWidth > 120);
    video = vids.sort((a, b) => b.clientWidth * b.clientHeight - a.clientWidth * a.clientHeight)[0];
    if (!cfg.anatomy || !video) { canvas.style.display = "none"; badge.remove(); people = []; status = cfg.anatomy ? "No video" : "off"; return; }
    if (video.seeking || Math.abs(video.currentTime - lastT) > 1) { gen++; people = []; }
    lastT = video.currentTime;
    if ((!busy || now - sent > 3000) && now - sent > 33 && !video.seeking) {
      grab.width = 384; grab.height = Math.round(384 * video.videoHeight / video.videoWidth);
      try {
        grab.getContext("2d").drawImage(video, 0, 0, grab.width, grab.height);
        if (!port) connect();
        port.postMessage({ type: "pose", gen, dataUrl: grab.toDataURL("image/jpeg", 0.7) });
        busy = true; sent = now;
      } catch { status = "Video can't be read (cross-origin or protected)"; }
    }
    draw();
  }
  let loading = false;
  function apply(c) {
    if ("anatomyPlay" in c && c.anatomyPlay && loading) playAt = performance.now();
    if ("anatomyReveal" in c) playAt = 0;
    Object.assign(cfg, c);
    if (cfg.anatomy && !loading) {
      loading = true;
      if (c.anatomyPlay) playAt = performance.now();
      init().catch((e) => (status = "Error: " + e));
    }
  }
  chrome.storage.sync.get(cfg, apply);
  chrome.storage.onChanged.addListener((ch) => apply(Object.fromEntries(Object.entries(ch).filter(([k]) => k in cfg).map(([k, v]) => [k, v.newValue]))));
  chrome.runtime.onMessage.addListener((m, _s, reply) => { if (m.type === "ANATOMY_STATUS" && video) reply(status); });
  requestAnimationFrame(tick);
})();
