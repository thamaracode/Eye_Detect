const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const A = require("../extension/anatomy_renderer.js");
const { AnatomyTracks } = require("../extension/anatomy_tracking.js");
const root = path.join(__dirname, "../extension/anatomy");

function pose(aspect=1.6) {
  const points = Array.from({length:33}, () => ({x:.5,y:.5,z:0,visibility:0}));
  const set = (i,p) => points[i] = {
    x:.5+p[0]*.45/aspect, y:.92-p[1]*.45, z:-p[2]*.45/aspect, visibility:1,
  };
  for (const [i,b] of [[11,2],[13,3],[15,4],[23,5],[25,6],[27,7],
    [12,8],[14,9],[16,10],[24,11],[26,12],[28,13]]) set(i,A.REST[b]);
  set(19,[.27,.76,.03]); set(20,[-.27,.76,.03]);
  set(31,[.075,.025,.17]); set(32,[-.075,.025,.17]);
  set(0,[0,1.63,.08]); set(7,[.075,1.63,0]); set(8,[-.075,1.63,0]);
  return points;
}
function transform(m,p) {
  return [0,1,2].map(i => m[i]*p[0]+m[4+i]*p[1]+m[8+i]*p[2]+m[12+i]);
}
function close(a,b) {
  assert.ok(Math.hypot(...a.map((v,i) => v-b[i])) < 1e-5, `${a} != ${b}`);
}
test("visible limbs are anchored to the detected joints", () => {
  const points=pose(), bones=A.fitPose(points,1.6);
  for (const [i,b] of [[11,2],[13,3],[15,4],[23,5],[25,6],[27,7],
    [12,8],[14,9],[16,10],[24,11],[26,12],[28,13]]) {
    const p=points[i];
    close(transform(bones[b],A.REST[b]),[p.x*1.6,-p.y,-p.z*1.6]);
  }
  const hip=points[23], hip2=points[24];
  close(transform(bones[0],A.REST[0]),[(hip.x+hip2.x)*.8,-(hip.y+hip2.y)/2,-(hip.z+hip2.z)*.8]);
});
test("missing limbs are hidden and a visible head can be fitted independently", () => {
  const points=pose();
  points[15].visibility=0;
  let bones=A.fitPose(points,1.6);
  assert.equal(bones[3][12],10000);
  for (const i of [11,12,23,24]) points[i].visibility=0;
  bones=A.fitPose(points,1.6);
  assert.equal(bones[0][12],10000);
  close(transform(bones[1],A.HEAD_NOSE),[points[0].x*1.6,-points[0].y,-points[0].z*1.6]);
  assert.ok(A.fitPose([],1).every(m => m[12] === 10000));
});
test("dense face landmarks refine the skull position", () => {
  const points=pose(), aspect=1.6;
  const face=A.FACE_ANCHORS.map(([x,y,z]) => ({x:.53+x*.45/aspect,y:.95-y*.45,z:-z*.45/aspect}));
  const bones=A.fitPose(points,aspect,face);
  close(transform(bones[1],A.HEAD_NOSE),[face[0].x*aspect,-face[0].y,-points[0].z*aspect]);
});
test("multiple people keep their identities when detections change order", () => {
  const tracks=new AnatomyTracks(), a=pose(), b=pose();
  for (const p of b) p.x-=.3;
  tracks.update([a,b],[null,null],[],100);
  const first=tracks.sample(100);
  assert.equal(first.length,2);
  tracks.update([b,a],[null,null],[],150);
  const second=tracks.sample(150);
  assert.deepEqual(second.map(p => p.id).sort(),first.map(p => p.id).sort());
  assert.equal(tracks.sample(1000).length,0);
  tracks.update([a],[],[],1050);
  assert.equal(tracks.sample(1050).length,1);
});
test("world landmarks prevent inflated depth and keep visible joints anchored", () => {
  const points=pose(), world=points.map(p => ({x:p.x*1.6,y:p.y,z:p.z}));
  // Image-space z can be arbitrarily large in a cropped view.
  for (const p of points) p.z*=100;
  const bones=A.fitPose(points,1.6,null,world);
  const p=points[11];
  close(transform(bones[2],A.REST[2]),[p.x*1.6,-p.y,-world[11].z]);
  assert.ok(Math.hypot(bones[0][0],bones[0][1],bones[0][2])<2);
});
test("bundled meshes have valid indices, finite vertices and body coverage", () => {
  const manifest=JSON.parse(fs.readFileSync(path.join(root,"model.json"),"utf8"));
  assert.equal(manifest.version,1);
  for (const group of manifest.groups) {
    const b=fs.readFileSync(path.join(root,group+".bin"));
    const n=b.readUInt32LE(0), k=b.readUInt32LE(4), indexOffset=8+n*40;
    assert.ok(n > 100 && k > 300 && k%3 === 0);
    assert.equal(b.length,indexOffset+k*4);
    let lo=Infinity,hi=-Infinity;
    for (let i=0;i<n;i++) {
      for (let j=0;j<10;j++) assert.ok(Number.isFinite(b.readFloatLE(8+i*40+j*4)));
      const bone=b.readFloatLE(8+i*40+36);
      assert.ok(Number.isInteger(bone) && bone>=0 && bone<14);
      const y=b.readFloatLE(8+i*40+4); lo=Math.min(lo,y); hi=Math.max(hi,y);
    }
    for (let i=0;i<k;i++) assert.ok(b.readUInt32LE(indexOffset+i*4)<n);
    if (group==="skeleton") { assert.ok(lo<.05); assert.ok(hi>1.65); }
  }
  assert.ok(manifest.organSources.includes("hra_brain.glb"));
  assert.ok(manifest.organSources.includes("hra_VH_M_Lung.glb"));
});
test("white bone, reveal, mask and skull focus configure the renderer", async () => {
  const calls=[];
  const gl=new Proxy({}, {get(target,key) {
    if (key in target) return target[key];
    if (/^[A-Z_0-9]+$/.test(key)) return key;
    return (...args) => {
      calls.push([key,...args]);
      if (key.startsWith("create")) return {};
      if (key==="getShaderParameter" || key==="getProgramParameter") return true;
      if (key==="getUniformLocation") return args[1];
      if (key==="getAttribLocation") return ["aPosition","aNormal","aColor","aBone"].indexOf(args[1]);
    };
  }});
  const oldDoc=global.document, oldFetch=global.fetch;
  global.document={createElement:() => ({width:300,height:150,getContext:() => gl})};
  global.fetch=async url => {
    const b=fs.readFileSync(path.join(root,url.split("/").pop()));
    return {ok:true,json:async () => JSON.parse(b.toString("utf8")),
      arrayBuffer:async () => b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength)};
  };
  try {
    const r=new A.AnatomyRenderer("local/");
    await r.ready;
    assert.equal(r.render(640,480,A.liveProjection(4/3),Array.from({length:14},A.identity),
      {layers:["skeleton","deep","surface"],appearance:"white",reveal:.5,headOnly:true,
        mask:{width:2,height:2,data:"/////w==",x:.5,y:.5}}),true);
    assert.ok(calls.some(c => c[0]==="uniform1i" && c[1]==="uWhiteBone" && c[2]===1));
    assert.ok(calls.some(c => c[0]==="uniform1f" && c[1]==="uReveal" && c[2]===.5));
    assert.ok(calls.some(c => c[0]==="uniform1i" && c[1]==="uMasked" && c[2]===1));
    assert.ok(calls.some(c => c[0]==="uniform1i" && c[1]==="uHeadOnly" && c[2]===1));
    assert.equal(calls.filter(c => c[0]==="drawElements").length,3);
    assert.ok(calls.some(c => c[0]==="depthMask" && c[1]===true));
    assert.ok(calls.some(c => c[0]==="uniformMatrix3fv" && c[1]==="uNormalProjection"));
  } finally { global.document=oldDoc; global.fetch=oldFetch; }
});
