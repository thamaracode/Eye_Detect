/* Full-body reference anatomy renderer and landmark-based pose fitting.
 * Coordinates are meters, Y up and +Z anterior. Matrices are column-major.
 */
(() => {
  "use strict";
  const REST = [
    [0, .93, -.03], [0, 1.50, 0],
    [.19, 1.405, 0], [.235, 1.105, 0], [.27, .88, .01],
    [.09, .93, -.03], [.09, .47, 0], [.075, .075, 0],
    [-.19, 1.405, 0], [-.235, 1.105, 0], [-.27, .88, .01],
    [-.09, .93, -.03], [-.09, .47, 0], [-.075, .075, 0],
  ];
  const HEAD_NOSE = [0, 1.568, .115];
  const FACE_ANCHORS = [HEAD_NOSE,[.053,1.599,.080],[-.053,1.599,.080],
    [0,1.690,.075],[0,1.500,.086]];
  const sub = (a, b) => a.map((v, i) => v - b[i]);
  const add = (a, b) => a.map((v, i) => v + b[i]);
  const mul = (a, s) => a.map(v => v * s);
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const length = a => Math.hypot(...a);
  const unit = a => mul(a, 1 / Math.max(1e-8, length(a)));
  const mid = (a, b) => mul(add(a, b), .5);
  const identity = () => new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  const hidden = () => new Float32Array([0,0,0,0, 0,0,0,0, 0,0,0,0, 10000,10000,10000,1]);
  const rotate = (m, v) => [0,1,2].map(i => m[i]*v[0]+m[4+i]*v[1]+m[8+i]*v[2]);
  function multiply(a, b) {
    const out = new Float32Array(16);
    for (let c=0;c<4;c++) for (let r=0;r<4;r++)
      for (let k=0;k<4;k++) out[c*4+r] += a[k*4+r]*b[c*4+k];
    return out;
  }
  function basis(x, y, z) {
    return new Float32Array([...x,0, ...y,0, ...z,0, 0,0,0,1]);
  }
  function align(a, b) {
    a = unit(a); b = unit(b);
    const c = Math.max(-1, Math.min(1, dot(a,b)));
    let axis = cross(a,b), w = 1+c;
    if (c < -.9999) {
      axis = unit(cross(a, Math.abs(a[0]) < .8 ? [1,0,0] : [0,1,0]));
      w = 0;
    }
    const n = Math.hypot(...axis, w) || 1;
    const [x,y,z] = mul(axis, 1/n); w /= n;
    return basis(
      [1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w)],
      [2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w)],
      [2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)]
    );
  }
  function placement(rotation, scale, rest, target) {
    const m = new Float32Array(rotation);
    for (let i=0;i<12;i++) m[i] *= scale;
    const p = rotate(m, rest);
    for (let i=0;i<3;i++) m[12+i] = target[i]-p[i];
    return m;
  }
  function limbPlacement(rotation, scale, ratio, direction, rest, target) {
    // Stretch along the bone only, keeping its thickness at the body scale.
    const d=unit(direction), stretch=identity();
    for (let c=0;c<3;c++) for (let r=0;r<3;r++)
      stretch[c*4+r] += (ratio-1)*d[c]*d[r];
    return placement(multiply(rotation,stretch),scale,rest,target);
  }
  function torsoPlacement(shoulder,hip,side,scale) {
    const x=mul(side,1/.38);
    const z=mul(unit(cross(x,sub(shoulder,hip))),scale);
    const y=mul(sub(sub(shoulder,hip),mul(z,.03)),1/.475);
    return placement(basis(x,y,z),1,REST[0],hip);
  }
  function poseHead(p,scale) {
    const x=unit(sub(p(7),p(8)));
    const earMid=mid(p(7),p(8)), nose=unit(sub(p(0),earMid));
    const forward=unit(sub(nose,mul(x,dot(nose,x))));
    if (length(x)<.5 || length(forward)<.5) return null;
    // The nose-to-ear direction carries pitch as well as yaw.
    const up=unit(cross(forward,x));
    const ref=unit([0,-.032,.14]), refUp=[0,ref[2],-ref[1]];
    const y=add(mul(up,refUp[1]),mul(forward,ref[1]));
    const z=add(mul(up,refUp[2]),mul(forward,ref[2]));
    return placement(basis(x,y,z),scale,HEAD_NOSE,p(0));
  }
  function faceHead(face, noseDepth, aspect, bodyScale) {
    if (!face || face.length !== 5 ||
        !face.every(p => p && [p.x,p.y,p.z].every(Number.isFinite))) return null;
    const p = i => [face[i].x*aspect, -face[i].y, -face[i].z*aspect];
    const x=unit(sub(p(1),p(2))), up=sub(p(3),p(4)), z=unit(cross(x,up));
    if (length(z)<.5) return null;
    const targetBasis=basis(x,unit(cross(z,x)),z);
    const sx=[1,0,0], sy=unit(sub(FACE_ANCHORS[3],FACE_ANCHORS[4]));
    const sz=unit(cross(sx,sy)), sy2=unit(cross(sz,sx));
    const sourceTranspose=basis([sx[0],sy2[0],sz[0]],[sx[1],sy2[1],sz[1]],[sx[2],sy2[2],sz[2]]);
    const rotation=multiply(targetBasis,sourceTranspose);
    const src=FACE_ANCHORS.map(v => rotate(rotation,v));
    const dst=face.map((_,i) => p(i));
    const weights=[4,1.3,1.3,.8,1.2];
    // Profile views make the far eye less reliable.
    if (Math.abs(x[2])>.5) weights[x[2]>0 ? 2 : 1] *= .35;
    let scale=0, tx=0, ty=0;
    for (let iteration=0;iteration<3;iteration++) {
      const total=weights.reduce((a,b) => a+b,0);
      let ax=0,ay=0,bx=0,by=0;
      for (let i=0;i<5;i++) {
        const w=weights[i]/total;
        ax+=w*src[i][0]; ay+=w*src[i][1]; bx+=w*dst[i][0]; by+=w*dst[i][1];
      }
      let numerator=0,denominator=0;
      for (let i=0;i<5;i++) {
        const dx=src[i][0]-ax, dy=src[i][1]-ay;
        numerator+=weights[i]*(dx*(dst[i][0]-bx)+dy*(dst[i][1]-by));
        denominator+=weights[i]*(dx*dx+dy*dy);
      }
      scale=numerator/Math.max(denominator,1e-8);
      if (!Number.isFinite(scale) || scale<.03 || scale>8 ||
          (bodyScale && (scale<bodyScale*.45 || scale>bodyScale*2.05))) return null;
      tx=bx-scale*ax; ty=by-scale*ay;
      for (let i=0;i<5;i++) {
        const error=Math.hypot(tx+scale*src[i][0]-dst[i][0],ty+scale*src[i][1]-dst[i][1]);
        const base=[4,1.3,1.3,.8,1.2][i]*(Math.abs(x[2])>.5 && i===(x[2]>0 ? 2 : 1) ? .35 : 1);
        weights[i]=base*Math.min(1,Math.max(.004,scale*.015)/Math.max(error,1e-6));
      }
    }
    const m=new Float32Array(rotation);
    for (let i=0;i<12;i++) m[i]*=scale;
    m[12]=tx; m[13]=ty; m[14]=noseDepth-scale*src[0][2];
    return m;
  }
  function fitPose(landmarks, aspect, face = null, world = null) {
    const bones = REST.map(hidden);
    if (!landmarks || landmarks.length < 33 || !Number.isFinite(aspect) || aspect <= 0) return bones;
    const valid = i => {
      const p = landmarks[i];
      return p && [p.x,p.y,p.z].every(Number.isFinite) && (p.visibility ?? 1) >= .58 &&
        p.x > -.15 && p.x < 1.15 && p.y > -.15 && p.y < 1.15;
    };
    // Image-landmark z is relative and can grow with the crop. Metric world
    // landmarks give a more stable depth for profiles and seated subjects.
    let worldScale = 0;
    if (world?.length >= 33) {
      const ratios=[];
      for (const [a,b] of [[11,12],[23,24],[11,23],[12,24],[11,13],[12,14],[13,15],[14,16]]) {
        if (!valid(a) || !valid(b)) continue;
        const wa=world[a], wb=world[b];
        if (!wa || !wb || ![wa.x,wa.y,wa.z,wb.x,wb.y,wb.z].every(Number.isFinite)) continue;
        const wd=Math.hypot(wa.x-wb.x,wa.y-wb.y);
        const sd=Math.hypot((landmarks[a].x-landmarks[b].x)*aspect,landmarks[a].y-landmarks[b].y);
        if (wd>.06 && sd>.025) ratios.push(sd/wd);
      }
      ratios.sort((a,b) => a-b);
      if (ratios.length) {
        const m=Math.floor(ratios.length/2);
        worldScale=ratios.length%2 ? ratios[m] : (ratios[m-1]+ratios[m])/2;
        if (worldScale < .03 || worldScale > 8) worldScale=0;
      }
    }
    const depth = i => worldScale && Number.isFinite(world?.[i]?.z)
      ? -world[i].z*worldScale : -landmarks[i].z*aspect;
    const p = i => [landmarks[i].x*aspect, -landmarks[i].y, depth(i)];
    const shouldersVisible = [11,12].every(valid), hipsVisible = [23,24].every(valid);
    const earsVisible = [0,7,8].every(valid);
    if (!shouldersVisible) {
      const faceFit = valid(0) ? faceHead(face,p(0)[2],aspect,0) : null;
      if (faceFit) { bones[1]=faceFit; return bones; }
      if (earsVisible) {
        const s=length(sub(p(7),p(8)))/.15;
        if (s > .03 && s < 8) bones[1]=poseHead(p,s) || hidden();
      }
      return bones;
    }
    const shoulder = mid(p(11),p(12));
    const hip = hipsVisible ? mid(p(23),p(24)) : null;
    const x = unit(sub(p(11),p(12)));
    let z = unit(cross(x,hip ? sub(shoulder,hip) : [0,1,0]));
    if (length(z) < .5) return bones;
    const y = unit(cross(z,x));
    const rotation = basis(x,y,z);
    const rawScale = hip ? length(sub(shoulder,hip)) / .475 : length(sub(p(11),p(12))) / .38;
    const scale = worldScale ? Math.max(worldScale*.75,Math.min(worldScale*1.25,rawScale)) : rawScale;
    if (!Number.isFinite(scale) || scale < .03 || scale > 8) return bones;
    bones[0] = hip ? torsoPlacement(shoulder,hip,sub(p(11),p(12)),scale)
      : placement(rotation, scale, [0,1.405,0], shoulder);
    const faceFit = valid(0) ? faceHead(face,p(0)[2],aspect,scale) : null;
    if (faceFit) bones[1]=faceFit;
    else if (earsVisible) bones[1]=poseHead(p,scale) || hidden();
    // Fit each visible limb segment independently. The hand and foot use
    // their nearest available landmarks to determine orientation.
    const segments = [
      [2,11,13,3], [3,13,15,4], [4,15,19,null],
      [5,23,25,6], [6,25,27,7], [7,27,31,null],
      [8,12,14,9], [9,14,16,10], [10,16,20,null],
      [11,24,26,12], [12,26,28,13], [13,28,32,null],
    ];
    for (const [bone, a, b, next] of segments) {
      if (!valid(a) || !valid(b)) continue;
      let restDir;
      if (next !== null) restDir = sub(REST[next], REST[bone]);
      else if (bone === 4 || bone === 10) restDir = [0,-.12,.02];
      else restDir = [0,-.05,.17];
      const targetDir = sub(p(b),p(a));
      if (length(targetDir) < .005) continue;
      const r = multiply(align(rotate(rotation,restDir),targetDir), rotation);
      const ratio = Math.max(.65, Math.min(1.4, length(targetDir)/(length(restDir)*scale)));
      bones[bone] = limbPlacement(r,scale,ratio,restDir,REST[bone],p(a));
    }
    return bones;
  }
  function liveProjection(aspect) {
    return new Float32Array([2/aspect,0,0,0, 0,2,0,0, 0,0,-.3,0, -1,1,0,1]);
  }
  function normalProjection(m) {
    const a=[m[0],m[1],m[2]], b=[m[4],m[5],m[6]], c=[m[8],m[9],m[10]];
    const bc=cross(b,c), ca=cross(c,a), ab=cross(a,b), det=dot(a,bc);
    if (Math.abs(det)<1e-8) return new Float32Array([1,0,0,0,1,0,0,0,1]);
    return new Float32Array([...mul(bc,1/det),...mul(ca,1/det),...mul(ab,1/det)]);
  }
  const VERT = `#version 300 es
    in vec3 aPosition; in vec3 aNormal; in vec3 aColor; in float aBone;
    uniform mat4 uBones[14]; uniform mat4 uProjection; uniform mat3 uNormalProjection;
    out vec3 vNormal; out vec3 vViewNormal; out vec3 vColor; out vec3 vRest;
    void main() {
      mat4 bone = uBones[int(aBone + 0.5)];
      gl_Position = uProjection * bone * vec4(aPosition, 1.0);
      vNormal = normalize(mat3(bone) * aNormal);
      vViewNormal = normalize(uNormalProjection * vNormal);
      vColor = aColor; vRest = aPosition;
    }`;
  const FRAG = `#version 300 es
    precision highp float;
    in vec3 vNormal; in vec3 vViewNormal; in vec3 vColor; in vec3 vRest;
    uniform float uAlpha; uniform float uCut; uniform bool uXray; uniform bool uHeadOnly;
    uniform bool uWhiteBone; uniform int uTissue; uniform float uReveal; out vec4 color;
    uniform bool uMasked; uniform sampler2D uMask; uniform vec2 uViewport; uniform vec2 uMaskOffset;
    void main() {
      float coverage = 1.0;
      if (uMasked) {
        vec2 uv = gl_FragCoord.xy / uViewport;
        uv = vec2(uv.x, 1.0-uv.y) - uMaskOffset;
        if (any(lessThan(uv,vec2(0))) || any(greaterThan(uv,vec2(1)))) discard;
        coverage = smoothstep(0.12,0.55,texture(uMask,uv).r);
        if (coverage < 0.04) discard;
      }
      if (vRest.x > uCut) discard;
      if (uHeadOnly && vRest.y < (uReveal >= 0.0 ? 1.43 : 1.49)) discard;
      if (uReveal >= 0.0 && uTissue >= 2) {
        float lead = uTissue == 2 ? 0.055 : 0.0;
        float boundary = 1.73 - uReveal * 1.78 - lead;
        if (uReveal <= 0.0 || vRest.y < boundary) discard;
      }
      vec3 n = normalize(vNormal);
      float light = 0.43 + 0.57 * abs(dot(n, normalize(vec3(-0.4,0.65,0.75))));
      if (uXray) {
        float rim = pow(max(0.0, 1.0 - abs(normalize(vViewNormal).z)), 2.2);
        vec3 glow = mix(vec3(0.12,0.63,0.86), vec3(0.82,0.97,1.0), rim);
        color = vec4(mix(glow, vColor, 0.10), uAlpha * (0.12 + 0.60 * rim));
      } else {
        vec3 vn = normalize(vViewNormal);
        if (vn.z > 0.0) vn = -vn;
        vec3 lamp = normalize(vec3(-0.38,0.62,-0.72));
        float diffuse = max(0.0, dot(vn,lamp));
        float edge = pow(max(0.0, 1.0-abs(vn.z)), 1.8);
        float shine = pow(max(0.0,dot(vn,normalize(lamp+vec3(0,0,-1)))), 22.0);
        if (uTissue == 4) {
          float iris = length(vec2(abs(vRest.x)-0.030,vRest.y-1.596));
          vec3 eye = vec3(0.91,0.91,0.84);
          if (vRest.z > 0.078) {
            eye = mix(eye,vec3(0.22,0.45,0.49),1.0-smoothstep(0.005,0.006,iris));
            eye = mix(eye,vec3(0.035,0.045,0.045),1.0-smoothstep(0.0021,0.0028,iris));
          }
          color = vec4(eye*(0.57+0.43*diffuse),uAlpha);
        } else if (uWhiteBone) {
          float shade = (0.53 + 0.43*diffuse + 0.08*shine) * (1.0-0.22*edge);
          color = vec4(vec3(0.99,0.98,0.95)*shade, uAlpha);
        } else if (uTissue >= 2) {
          float shade = (0.48 + 0.48*diffuse) * (1.0-0.17*edge);
          color = vec4(vColor*shade + vec3(0.10,0.055,0.045)*shine, uAlpha);
        } else {
          color = vec4(vColor * light, uAlpha);
        }
      }
      color.a *= coverage;
    }`;
  class AnatomyRenderer {
    constructor(baseUrl) {
      this.canvas = document.createElement("canvas");
      this.gl = this.canvas.getContext("webgl2", { alpha:true, antialias:true, preserveDrawingBuffer:true });
      if (!this.gl) throw new Error("WebGL 2 is required for anatomy");
      this.baseUrl = baseUrl;
      this.groups = {};
      this.ready = this.load();
    }
    async load() {
      const gl = this.gl;
      const shader = (type, src) => {
        const s = gl.createShader(type);
        gl.shaderSource(s, src); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        return s;
      };
      const prog = gl.createProgram();
      gl.attachShader(prog, shader(gl.VERTEX_SHADER, VERT));
      gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, FRAG));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
      this.program = prog;
      this.uniforms = Object.fromEntries(["uBones[0]","uProjection","uNormalProjection","uAlpha","uCut","uXray","uHeadOnly","uWhiteBone","uTissue","uReveal","uMasked","uMask","uViewport","uMaskOffset"]
        .map(n => [n,gl.getUniformLocation(prog,n)]));
      this.maskTexture=gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D,this.maskTexture);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,1,1,0,gl.RED,gl.UNSIGNED_BYTE,new Uint8Array([255]));
      this.maskBytes=new Map();
      const manifest = await fetch(this.baseUrl + "model.json").then(r => {
        if (!r.ok) throw new Error("Anatomy manifest unavailable");
        return r.json();
      });
      await Promise.all(manifest.groups.map(async name => {
        const response = await fetch(this.baseUrl + name + ".bin");
        if (!response.ok) throw new Error("Anatomy mesh unavailable");
        const buf = await response.arrayBuffer();
        const counts = new Uint32Array(buf,0,2);
        const vertices = new Float32Array(buf,8,counts[0]*10);
        const indices = new Uint32Array(buf,8+counts[0]*40,counts[1]);
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER,vb);
        gl.bufferData(gl.ARRAY_BUFFER,vertices,gl.STATIC_DRAW);
        for (const [attr,size,offset] of [["aPosition",3,0],["aNormal",3,12],["aColor",3,24],["aBone",1,36]]) {
          const loc = gl.getAttribLocation(prog,attr);
          gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc,size,gl.FLOAT,false,40,offset);
        }
        const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,ib);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW);
        this.groups[name] = {vao, count:indices.length, vb, ib};
      }));
      gl.bindVertexArray(null);
      this.loaded = true;
      return this;
    }
    render(width, height, projection, bones, options = {}) {
      if (!this.loaded || width < 1 || height < 1) return false;
      const gl = this.gl, canvas = this.canvas;
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width; canvas.height = height;
      }
      gl.viewport(0,0,width,height);
      gl.clearColor(0,0,0,0);
      gl.clear(options.clear === false ? gl.DEPTH_BUFFER_BIT : gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
      gl.enable(gl.BLEND); gl.blendFuncSeparate(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA,gl.ONE,gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.program);
      const u = this.uniforms;
      gl.uniformMatrix4fv(u["uBones[0]"],false,new Float32Array(bones.flatMap(m => Array.from(m))));
      gl.uniformMatrix4fv(u.uProjection,false,projection);
      gl.uniformMatrix3fv(u.uNormalProjection,false,normalProjection(projection));
      gl.uniform1f(u.uCut,options.cut ?? 10);
      gl.uniform1i(u.uXray,options.xray ? 1 : 0);
      gl.uniform1i(u.uHeadOnly,options.headOnly ? 1 : 0);
      gl.uniform1f(u.uReveal,options.reveal ?? -1);
      let masked=false;
      const mask=options.mask;
      if (mask && mask.width>0 && mask.height>0 && typeof mask.data==="string") {
        try {
          let bytes=this.maskBytes.get(mask.data);
          if (!bytes) {
            bytes=Uint8Array.from(atob(mask.data),c => c.charCodeAt(0));
            if (this.maskBytes.size>=8) this.maskBytes.delete(this.maskBytes.keys().next().value);
            this.maskBytes.set(mask.data,bytes);
          }
          if (bytes.length===mask.width*mask.height) {
            gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D,this.maskTexture);
            gl.pixelStorei(gl.UNPACK_ALIGNMENT,1);
            gl.texImage2D(gl.TEXTURE_2D,0,gl.R8,mask.width,mask.height,0,gl.RED,gl.UNSIGNED_BYTE,bytes);
            gl.pixelStorei(gl.UNPACK_ALIGNMENT,4);
            gl.uniform1i(u.uMask,0); masked=true;
          }
        } catch {}
      }
      gl.uniform1i(u.uMasked,masked ? 1 : 0);
      gl.uniform2f(u.uViewport,width,height);
      gl.uniform2f(u.uMaskOffset,...(options.maskOffset || [0,0]));
      // Transparent X-ray surfaces allow structures behind the front surface
      // to remain visible. Restore the depth state after the pass.
      if (options.xray) { gl.disable(gl.DEPTH_TEST); gl.depthMask(false); }
      const layers = options.layers || ["skeleton","organs"];
      for (const name of layers) {
        const group = this.groups[name];
        if (!group) continue;
        const tissue = name === "deep" ? 2 : name === "surface" ? 3 : name === "eyes" ? 4 : name === "organs" ? 1 : 0;
        gl.uniform1i(u.uTissue,tissue);
        gl.uniform1i(u.uWhiteBone,name === "skeleton" && (options.appearance ?? "white") === "white" ? 1 : 0);
        gl.uniform1f(u.uAlpha,Math.max(.05,Math.min(1,options.alpha ?? 1)));
        gl.bindVertexArray(group.vao);
        gl.drawElements(gl.TRIANGLES,group.count,gl.UNSIGNED_INT,0);
      }
      gl.bindVertexArray(null);
      gl.depthMask(true); gl.enable(gl.DEPTH_TEST);
      return true;
    }
  }
  const api = { AnatomyRenderer, fitPose, liveProjection, identity, multiply, basis, REST, HEAD_NOSE, FACE_ANCHORS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else globalThis.Anatomy = api;
})();
