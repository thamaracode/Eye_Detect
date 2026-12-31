/**
 * GAZE 3D High-Speed WebGL GPU Offscreen Detector.
 * Uses persistent Port IPC + MediaPipe VIDEO mode for 3-4x faster inference
 * and high-sensitivity eyeball gaze estimation.
 */

import { FilesetResolver, FaceLandmarker, PoseLandmarker } from "./vendor/vision_bundle.mjs";

// MediaPipe's anatomical left eye is on the right side of an unmirrored image.
const LEFT_IRIS = 473;
const RIGHT_IRIS = 468;
const IRIS_MAX = 473;
const L_OUT = 263, L_IN = 362, L_TOP = 386, L_BOT = 374;
const R_OUT = 33, R_IN = 133, R_TOP = 159, R_BOT = 145;

let landmarker = null;
let loadedMaxFaces = 0;
let initPromise = null;
let backendName = "GPU";
let lastTs = 0;
let posePromise = null;
let tilePosePromise = null;
let tileFacePromise = null;
const tileCache = new Map();
let thumbCanvas=null, thumbContext=null;

function frameThumbnail(bitmap) {
  if (!thumbCanvas) {
    thumbCanvas=document.createElement("canvas");
    thumbContext=thumbCanvas.getContext("2d",{willReadFrequently:true});
  }
  const width=192, height=Math.max(32,Math.min(160,Math.round(width*bitmap.height/bitmap.width)));
  thumbCanvas.width=width; thumbCanvas.height=height;
  thumbContext.drawImage(bitmap,0,0,width,height);
  const rgba=thumbContext.getImageData(0,0,width,height).data, gray=new Uint8Array(width*height);
  for (let i=0;i<gray.length;i++) gray[i]=(rgba[4*i]*77+rgba[4*i+1]*150+rgba[4*i+2]*29)>>8;
  return {width,height,gray};
}

function estimateTileShift(before,after,pose) {
  if (!before || before.width!==after.width || before.height!==after.height) return null;
  const {width:w,height:h}=before, patches=[pose[0],{
    x:(pose[11].x+pose[12].x)/2,y:(pose[11].y+pose[12].y)/2,
  }];
  let best=Infinity, bx=0, by=0;
  for (let dy=-8;dy<=8;dy++) for (let dx=-8;dx<=8;dx++) {
    let sum=0, count=0;
    for (const p of patches) {
      const x=Math.round(p.x*w), y=Math.round(p.y*h);
      for (let oy=-4;oy<=4;oy+=2) for (let ox=-4;ox<=4;ox+=2) {
        const ax=x+ox, ay=y+oy, xx=ax+dx, yy=ay+dy;
        if (ax<0 || ax>=w || ay<0 || ay>=h || xx<0 || xx>=w || yy<0 || yy>=h) continue;
        sum+=Math.abs(before.gray[ay*w+ax]-after.gray[yy*w+xx]); count++;
      }
    }
    const score=count>12 ? sum/count + .35*Math.hypot(dx,dy) : Infinity;
    if (score<best) { best=score; bx=dx; by=dy; }
  }
  if (best>35 || Math.abs(bx)===8 || Math.abs(by)===8) return null;
  return [bx/w,by/h];
}

function advanceTileCache(cached,bitmap) {
  const current=frameThumbnail(bitmap), moved=[];
  for (const p of cached.people) {
    const shift=estimateTileShift(cached.thumb,current,p.pose);
    if (!shift) return null;
    const [dx,dy]=shift, move=points => points.map(q => ({...q,x:q.x+dx,y:q.y+dy}));
    moved.push({...p,pose:move(p.pose)});
  }
  const faces=cached.faces.map(face => {
    const nearest=cached.people.map((p,i) => ({i,d:Math.hypot(p.pose[0].x-face[0].x,p.pose[0].y-face[0].y)}))
      .sort((a,b) => a.d-b.d)[0];
    if (!nearest || nearest.d>.13) return null;
    const old=cached.people[nearest.i].pose[0], next=moved[nearest.i].pose[0];
    return face.map(p => ({...p,x:p.x+next.x-old.x,y:p.y+next.y-old.y}));
  }).filter(Boolean);
  return {people:moved,faces};
}

function getPoseLandmarker() {
  if (!posePromise) {
    posePromise = (async () => {
      const fileset = await FilesetResolver.forVisionTasks(chrome.runtime.getURL("vendor/wasm"));
      const modelAssetPath = chrome.runtime.getURL("vendor/pose_landmarker_lite.task");
      const options = {
        runningMode: "VIDEO", numPoses: 4, outputSegmentationMasks: false,
        minPoseDetectionConfidence: 0.45, minPosePresenceConfidence: 0.50,
        minTrackingConfidence: 0.55,
      };
      try {
        return await PoseLandmarker.createFromOptions(fileset, {
          ...options, baseOptions: { modelAssetPath, delegate: "GPU" },
        });
      } catch {
        return PoseLandmarker.createFromOptions(fileset, {
          ...options, baseOptions: { modelAssetPath, delegate: "CPU" },
        });
      }
    })().catch(err => { posePromise = null; throw err; });
  }
  return posePromise;
}

function getTilePoseLandmarker() {
  if (!tilePosePromise) {
    tilePosePromise = (async () => {
      const fileset = await FilesetResolver.forVisionTasks(chrome.runtime.getURL("vendor/wasm"));
      const modelAssetPath = chrome.runtime.getURL("vendor/pose_landmarker_lite.task");
      const options = { runningMode:"IMAGE", numPoses:4, outputSegmentationMasks:true,
        minPoseDetectionConfidence:.40, minPosePresenceConfidence:.48 };
      try {
        return await PoseLandmarker.createFromOptions(fileset, {
          ...options, baseOptions:{modelAssetPath, delegate:"GPU"},
        });
      } catch {
        return PoseLandmarker.createFromOptions(fileset, {
          ...options, baseOptions:{modelAssetPath, delegate:"CPU"},
        });
      }
    })().catch(err => { tilePosePromise = null; throw err; });
  }
  return tilePosePromise;
}

function getTileFaceLandmarker() {
  if (!tileFacePromise) {
    tileFacePromise=(async () => {
      const fileset=await FilesetResolver.forVisionTasks(chrome.runtime.getURL("vendor/wasm"));
      const options={runningMode:"IMAGE",numFaces:4,minFaceDetectionConfidence:.4,
        minFacePresenceConfidence:.4,outputFaceBlendshapes:false,outputFacialTransformationMatrixes:false};
      const modelAssetPath=chrome.runtime.getURL("vendor/face_landmarker.task");
      try {
        return await FaceLandmarker.createFromOptions(fileset,{...options,baseOptions:{modelAssetPath,delegate:"GPU"}});
      } catch {
        return FaceLandmarker.createFromOptions(fileset,{...options,baseOptions:{modelAssetPath,delegate:"CPU"}});
      }
    })().catch(err => { tileFacePromise=null; throw err; });
  }
  return tileFacePromise;
}

function remapTile(points, x, width, fullWidth) {
  return points.map(p => ({x:(x+p.x*width)/fullWidth, y:p.y,
    z:p.z*width/fullWidth, visibility:p.visibility}));
}
function compactMask(mask, x, tileWidth, fullWidth, height, nose) {
  if (!mask || !nose) return null;
  const source=mask.getAsFloat32Array(), sw=mask.width, sh=mask.height;
  const width=160, rows=Math.max(32,Math.min(160,Math.round(width*height/fullWidth)));
  const bytes=new Uint8Array(width*rows);
  // A small maximum filter gives the projected bones a margin at the silhouette.
  for (let y=0;y<rows;y++) for (let col=0;col<width;col++) {
    const u=((col+.5)/width*fullWidth-x)/tileWidth, v=(y+.5)/rows;
    if (u<0 || u>=1) continue;
    const sx=Math.floor(u*sw), sy=Math.floor(v*sh);
    let value=0;
    for (const dy of [-1,0,1]) for (const dx of [-1,0,1]) {
      const px=sx+Math.round(dx*sw/tileWidth*fullWidth/width);
      const py=sy+Math.round(dy*sh/rows);
      if (px>=0 && px<sw && py>=0 && py<sh) value=Math.max(value,source[py*sw+px] || 0);
    }
    bytes[y*width+col]=Math.round(Math.min(1,value)*255);
  }
  return {data:btoa(String.fromCharCode(...bytes)),width,height:rows,x:nose.x,y:nose.y};
}

async function scanPoseTiles(bitmap, msg, now) {
  const key = msg.clientId + ":" + msg.generation;
  let cached = tileCache.get(key);
  if (cached && now - cached.at < 240) {
    try {
      const advanced=advanceTileCache(cached,bitmap);
      if (advanced) return advanced;
    } catch {}
  }
  const detector = await getTilePoseLandmarker();
  const people = [], faces=[], w=bitmap.width, h=bitmap.height;
  let faceDetector=null;
  try { faceDetector=await getTileFaceLandmarker(); } catch {}
  // Overlapping crops help find smaller and partially occluded people.
  for (const left of [0, .38]) {
    const x=Math.round(w*left), width=Math.min(w-x,Math.round(w*.62));
    const scale=Math.min(1.6, 800/Math.max(width,h));
    const tile=await createImageBitmap(bitmap,x,0,width,h,{
      resizeWidth:Math.max(64,Math.round(width*scale)),
      resizeHeight:Math.max(64,Math.round(h*scale)), resizeQuality:"high",
    });
    try {
      const result=detector.detect(tile);
      try {
        (result.landmarks || []).forEach((pose,i) => {
          const mapped=remapTile(pose,x,width,w);
          const visible= mapped.filter(p => (p.visibility ?? 1)>.6);
          const outside=visible.filter(p => p.x<x/w+.015 || p.x>(x+width)/w-.015).length;
          let mask=null;
          if (visible.length && outside/visible.length<.15) {
            try { mask=compactMask(result.segmentationMasks?.[i],x,width,w,h,mapped[0]); } catch {}
          }
          people.push({pose:mapped,world:result.worldLandmarks?.[i] || null,mask});
        });
      } finally { result.close?.(); }
      if (faceDetector) {
        try {
          const faceResult=faceDetector.detect(tile);
          for (const lm of faceResult.faceLandmarks || []) {
            if (lm.length < 264) continue;
            faces.push(remapTile([1,263,33,10,152].map(i => lm[i]),x,width,w));
          }
        } catch {}
      }
    } finally { tile.close(); }
  }
  const result={people,faces};
  let thumb=null;
  try { thumb=frameThumbnail(bitmap); } catch {}
  tileCache.set(key,{at:now,...result,thumb});
  if (tileCache.size > 12) tileCache.delete(tileCache.keys().next().value);
  return result;
}

function mergePeople(full, tiled) {
  const people = [...full];
  const noseDistance = (a,b) => Math.hypot(a.pose[0].x-b.pose[0].x,a.pose[0].y-b.pose[0].y);
  for (const candidate of tiled) {
    if (!candidate.pose?.[0]) continue;
    const duplicate=people.find(p => noseDistance(p,candidate) < .085);
    if (duplicate) { if (!duplicate.mask && candidate.mask) duplicate.mask=candidate.mask; }
    else people.push(candidate);
    if (people.length >= 4) break;
  }
  return people.slice(0,4);
}

// Connect persistent port to background worker
let bgPort = null;
function connectBg() {
  bgPort = chrome.runtime.connect({ name: "gaze3d-offscreen" });
  bgPort.onMessage.addListener((msg) => {
    if (msg && msg.type === "xray_skull") handleXraySkull(msg);
    else if (msg && msg.type === "pose") handlePoseV5(msg);
    else handleFrame(msg);
  });
  bgPort.onDisconnect.addListener(() => {
    setTimeout(connectBg, 250);
  });
}
connectBg();

async function getLandmarker(maxFaces) {
  const clamped = Math.max(1, Math.min(10, maxFaces || 6));
  if (landmarker && loadedMaxFaces === clamped) return landmarker;
  if (initPromise) {
    await initPromise;
    return getLandmarker(clamped);
  }

  initPromise = (async () => {
    const wasmRoot = chrome.runtime.getURL("vendor/wasm");
    const modelPath = chrome.runtime.getURL("vendor/face_landmarker.task");
    const fileset = await FilesetResolver.forVisionTasks(wasmRoot);

    if (landmarker) {
      try { landmarker.close(); } catch {}
      landmarker = null;
    }

    const numFaces = clamped;
    const commonOpts = {
      runningMode: "VIDEO",
      numFaces,
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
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

function headRotation(data) {
  // Remove scale and shear from the pose matrix before rotating the gaze vector.
  if (!data || data.length < 11) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  // MatrixData defaults to column-major. Return a row-major 3x3 rotation.
  const a = [data[0], data[1], data[2]], b = [data[4], data[5], data[6]];
  const an = Math.hypot(...a);
  if (!Number.isFinite(an) || an < 1e-6) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const x = a.map((v) => v / an);
  const dot = x[0] * b[0] + x[1] * b[1] + x[2] * b[2];
  const orth = b.map((v, i) => v - dot * x[i]);
  const bn = Math.hypot(...orth);
  if (!Number.isFinite(bn) || bn < 1e-6) return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const y = orth.map((v) => v / bn);
  const z = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
  return [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]];
}

const clamp01 = (v) => Math.max(0, Math.min(1, v));

function irisOffset(lms, w, h) {
  if (lms.length <= IRIS_MAX) return { hx: 0, hy: 0, visL: 0, visR: 0, qualityL: 0, qualityR: 0 };
  const p = (i) => [lms[i].x * w, lms[i].y * h];
  const hRatio = (iris, c1, c2) => {
    const [lc, rc] = c1[0] < c2[0] ? [c1, c2] : [c2, c1];
    const vx = rc[0] - lc[0], vy = rc[1] - lc[1];
    const lenSq = vx * vx + vy * vy;
    if (lenSq < 4) return 0;
    const proj = ((iris[0] - lc[0]) * vx + (iris[1] - lc[1]) * vy) / lenSq;
    return Math.max(-1, Math.min(1, (proj - 0.5) * 2.0));
  };
  const vRatio = (iris, tp, bp, a, b) => {
    const sign = a[0] <= b[0] ? 1 : -1;
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    const ux = sign * (b[0] - a[0]) / len, uy = sign * (b[1] - a[1]) / len;
    const hh = Math.abs((bp[0] - tp[0]) * -uy + (bp[1] - tp[1]) * ux);
    if (hh < 1.5) return 0;
    const up = (iris[0] - (tp[0] + bp[0]) * 0.5) * uy -
      (iris[1] - (tp[1] + bp[1]) * 0.5) * ux;
    return Math.max(-1, Math.min(1, up / Math.max(hh * 0.5, 1)));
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
  // The iris becomes unreliable when the eye is tiny, closed, or outside its socket.
  const quality = (iris, top, bottom, inner, outer, width) => {
    if (!Number.isFinite(width) || width < 2) return 0;
    const ux = (outer[0] - inner[0]) / width, uy = (outer[1] - inner[1]) / width;
    const aperture = Math.abs((bottom[0] - top[0]) * -uy + (bottom[1] - top[1]) * ux);
    const along = ((iris[0] - inner[0]) * ux + (iris[1] - inner[1]) * uy) / width;
    const socket = clamp01((along + 0.2) / 0.2) * clamp01((1.2 - along) / 0.2);
    return clamp01((width - 4) / 12) * clamp01((aperture / width - 0.06) / 0.12) * socket;
  };
  const qualityL = quality(li, lTop, lBot, lIn, lOut, lw);
  const qualityR = quality(ri, rTop, rBot, rIn, rOut, rw);
  const hxL = hRatio(li, lIn, lOut), hxR = hRatio(ri, rIn, rOut);
  const hyL = vRatio(li, lTop, lBot, lIn, lOut), hyR = vRatio(ri, rTop, rBot, rIn, rOut);
  return { hxL, hxR, hyL, hyR, visL, visR, qualityL: qualityL * wl, qualityR: qualityR * wr };
}

function estimateGaze3d(lms, matObj, bsObj, w, h, sens) {
  const m = headRotation(matObj?.data);
  const bmap = {};
  if (bsObj && bsObj.categories) {
    for (const c of bsObj.categories) bmap[c.categoryName] = c.score;
  }

  const iris = irisOffset(lms, w, h);
  const { visL, visR } = iris;
  const openL = 1 - clamp01(((bmap.eyeBlinkLeft || 0) - 0.25) / 0.55);
  const openR = 1 - clamp01(((bmap.eyeBlinkRight || 0) - 0.25) / 0.55);
  const wl = (iris.qualityL || 0) * openL;
  const wr = (iris.qualityR || 0) * openR;
  const wsum = Math.max(wl + wr, 1e-4);
  const ihx = (wl * (iris.hxL || 0) + wr * (iris.hxR || 0)) / wsum;
  const ihy = (wl * (iris.hyL || 0) + wr * (iris.hyR || 0)) / wsum;
  const disagreement = wl > 0.35 && wr > 0.35
    ? Math.hypot(iris.hxL - iris.hxR, iris.hyL - iris.hyR) : 0;
  const facing = clamp01((m[8] + 0.1) / 0.55);
  const quality = Math.max(wl, wr) * (1 - 0.45 * clamp01((disagreement - 0.65) / 1.1)) * facing;

  // Weight blendshapes by which eye(s) are actually visible (handles side-profile / 1-eye cleanly!)
  const lookR = (wl * (bmap.eyeLookOutLeft || 0) + wr * (bmap.eyeLookInRight || 0)) / wsum;
  const lookL = (wl * (bmap.eyeLookInLeft || 0) + wr * (bmap.eyeLookOutRight || 0)) / wsum;
  const lookU = (wl * (bmap.eyeLookUpLeft || 0) + wr * (bmap.eyeLookUpRight || 0)) / wsum;
  const rawD = (wl * (bmap.eyeLookDownLeft || 0) + wr * (bmap.eyeLookDownRight || 0)) / wsum;
  const lookD = Math.max(0, (rawD - 0.18) / 0.82);

  const bsYaw = (lookR - lookL) * (30 * Math.PI / 180);
  const bsPitch = (lookU - lookD) * (22 * Math.PI / 180);
  const irisYaw = ihx * (26 * Math.PI / 180);
  const irisPitch = ihy * (18 * Math.PI / 180);
  sens = Math.max(0.3, Math.min(2, sens));

  let eyeYaw = (0.55 * bsYaw + 0.45 * irisYaw) * sens;
  let eyePitch = (0.52 * bsPitch + 0.48 * irisPitch) * sens;
  eyeYaw = Math.max(-38 * Math.PI / 180, Math.min(38 * Math.PI / 180, eyeYaw));
  eyePitch = Math.max(-28 * Math.PI / 180, Math.min(28 * Math.PI / 180, eyePitch));

  const ex = Math.sin(eyeYaw) * Math.cos(eyePitch);
  const ey = Math.sin(eyePitch);
  const ez = Math.cos(eyeYaw) * Math.cos(eyePitch);

  const gx = m[0] * ex + m[1] * ey + m[2] * ez;
  const gy = m[3] * ex + m[4] * ey + m[5] * ez;
  const gz = m[6] * ex + m[7] * ey + m[8] * ez;
  const norm = Math.hypot(gx, gy, gz) || 1;
  return { gaze: [gx / norm, gy / norm, gz / norm], visL, visR, quality, eyeWeightL: wl, eyeWeightR: wr };
}

async function handleFrame(msg) {
  try {
    const det = msg.gaze === false && !msg.anatomy ? null :
      await getLandmarker(msg.gaze === false ? 1 : msg.maxFaces);
    let pose = null, anatomyError = "";
    if (msg.anatomy) {
      try { pose = await getPoseLandmarker(); }
      catch (err) { anatomyError = String(err); }
    }
    const resp = await fetch(msg.dataUrl);
    const blob = await resp.blob();
    const bitmap = await createImageBitmap(blob);
    const w = bitmap.width;
    const h = bitmap.height;

    try {
      const nowTs = Math.max(lastTs + 1, Math.round(performance.now()));
      lastTs = nowTs;
      const result = det ? det.detectForVideo(bitmap, nowTs) : {};
      let people = [], tileFaces=[];
      if (pose) {
        try {
          const result=pose.detectForVideo(bitmap,nowTs);
          people=(result.landmarks || []).map((p,i) => ({pose:p,world:result.worldLandmarks?.[i] || null}));
          if (bitmap.width > bitmap.height * 1.15) {
            try {
              const tiled=await scanPoseTiles(bitmap,msg,nowTs);
              people=mergePeople(people,tiled.people); tileFaces=tiled.faces;
            }
            catch { /* Full-frame tracking remains available if a crop fails. */ }
          }
        }
        catch (err) { anatomyError = String(err); }
      }
      const lmsList = result.faceLandmarks || [];
      const mats = result.facialTransformationMatrixes || [];
      const bss = result.faceBlendshapes || [];
      const faces = [];
      const anatomyHeads = people.map(person => {
        const nose = person.pose?.[0];
        if (!nose) return null;
        let nearest = .13;
        let head = null;
        const consider = points => {
          const distance=Math.hypot(points[0].x-nose.x,points[0].y-nose.y);
          const eyeSpan=Math.hypot(points[1].x-points[2].x,points[1].y-points[2].y);
          if (distance < nearest && distance < Math.max(.035,eyeSpan*1.5)) {
            nearest=distance; head=points;
          }
        };
        for (const lms of lmsList) {
          if (lms.length < 264) continue;
          consider([1,263,33,10,152].map(i => ({x:lms[i].x,y:lms[i].y,z:lms[i].z})));
        }
        for (const points of tileFaces) consider(points);
        return head;
      });

      for (let i = 0; msg.gaze !== false && i < lmsList.length; i++) {
        const lms = lmsList[i];
        const lx = lms.length > IRIS_MAX ? lms[LEFT_IRIS].x : 0.5 * (lms[L_IN].x + lms[L_OUT].x);
        const ly = lms.length > IRIS_MAX ? lms[LEFT_IRIS].y : 0.5 * (lms[L_IN].y + lms[L_OUT].y);
        const rx = lms.length > IRIS_MAX ? lms[RIGHT_IRIS].x : 0.5 * (lms[R_IN].x + lms[R_OUT].x);
        const ry = lms.length > IRIS_MAX ? lms[RIGHT_IRIS].y : 0.5 * (lms[R_IN].y + lms[R_OUT].y);

        let x1 = 1, y1 = 1, x2 = 0, y2 = 0;
        const n = Math.min(468, lms.length);
        for (let k = 0; k < n; k++) {
          const lm = lms[k];
          if (lm.x < x1) x1 = lm.x;
          if (lm.x > x2) x2 = lm.x;
          if (lm.y < y1) y1 = lm.y;
          if (lm.y > y2) y2 = lm.y;
        }

        const { gaze, visL, visR, quality, eyeWeightL, eyeWeightR } =
          estimateGaze3d(lms, mats[i], bss[i], w, h, msg.eyeSensitivity || 1);
        const categories = bss[i]?.categories || [];
        const bmap = {};
        for (const c of categories) bmap[c.categoryName] = c.score;
        const blink = 0.5 * ((bmap.eyeBlinkLeft || 0) + (bmap.eyeBlinkRight || 0));
        const expr = {
          smileL: bmap.mouthSmileLeft || 0,
          smileR: bmap.mouthSmileRight || 0,
          cheek: 0.5 * ((bmap.cheekSquintLeft || 0) + (bmap.cheekSquintRight || 0)),
          browDown: 0.5 * ((bmap.browDownLeft || 0) + (bmap.browDownRight || 0)),
          browInnerUp: bmap.browInnerUp || 0,
          browOuterUp: 0.5 * ((bmap.browOuterUpLeft || 0) + (bmap.browOuterUpRight || 0)),
          eyeWide: 0.5 * ((bmap.eyeWideLeft || 0) + (bmap.eyeWideRight || 0)),
          lipPress: 0.5 * ((bmap.mouthPressLeft || 0) + (bmap.mouthPressRight || 0)),
          frown: 0.5 * ((bmap.mouthFrownLeft || 0) + (bmap.mouthFrownRight || 0)),
          sneer: 0.5 * ((bmap.noseSneerLeft || 0) + (bmap.noseSneerRight || 0)),
          jawOpen: bmap.jawOpen || 0,
        };
        const dxEye = (lx - rx) * w;
        const dyEye = (ly - ry) * h;
        const headRollDeg = dxEye >= 0
          ? Math.atan2(dyEye, Math.max(1, dxEye)) * (180 / Math.PI)
          : Math.atan2(-dyEye, Math.max(1, -dxEye)) * (180 / Math.PI);
        faces.push({ lx, ly, rx, ry, x1, y1, x2, y2, gaze, visL, visR, blink, quality, eyeWeightL, eyeWeightR, expr, headRollDeg });
      }

      bgPort.postMessage({
        ok: true,
        clientId: msg.clientId,
        reqId: msg.reqId,
        generation: msg.generation,
        backend: backendName,
        faces,
        poses:people.map(p => p.pose),
        worldPoses:people.map(p => p.world),
        anatomyMasks:people.map(p => p.mask || null),
        anatomyHeads,
        anatomyError,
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
        generation: msg.generation,
        error: String(err),
        faces: [],
      });
    } catch {}
  }
}

async function handleXraySkull(msg) {
  const reply = { clientId: msg.clientId, gen: msg.gen, skulls: [] };
  let bmp = null;
  try {
    const faceDet = await getLandmarker(4);
    bmp = await createImageBitmap(await (await fetch(msg.dataUrl)).blob());
    lastTs = Math.max(lastTs + 1, Math.round(performance.now()));
    const fRes = faceDet.detectForVideo(bmp, lastTs);
    const faces = fRes.faceLandmarks || [];
    const mats = fRes.facialTransformationMatrixes || [];
    const blends = fRes.faceBlendshapes || [];
    for (let i = 0; i < faces.length; i++) {
      const f = faces[i];
      if (!f || f.length < 455) continue;
      let yaw = 0, pitch = 0, roll = 0, jawOpen = 0;
      const mat = mats[i]?.data;
      if (mat && mat.length >= 11) {
        const R = headRotation(mat);
        yaw = Math.atan2(R[2], R[8]) * 180 / Math.PI;
        pitch = Math.asin(Math.max(-1, Math.min(1, -R[5]))) * 180 / Math.PI;
        roll = Math.atan2(R[3], R[4]) * 180 / Math.PI;
      }
      const cats = blends[i]?.categories || [];
      const jc = cats.find((c) => c.categoryName === "jawOpen");
      if (jc) jawOpen = jc.score;
      const iod = Math.hypot((f[263].x - f[33].x) * bmp.width, (f[263].y - f[33].y) * bmp.height);
      const rangeCm = iod > 2 ? Math.round((6.3 * 0.9 * Math.max(bmp.width, bmp.height)) / iod) : 0;
      reply.skulls.push({
        earL: [f[454].x, f[454].y, f[454].z],
        earR: [f[234].x, f[234].y, f[234].z],
        top: [f[10].x, f[10].y, f[10].z],
        chin: [f[152].x, f[152].y, f[152].z],
        jawOpen: Number(jawOpen.toFixed(3)),
        yaw: Number(yaw.toFixed(1)),
        pitch: Number(pitch.toFixed(1)),
        roll: Number(roll.toFixed(1)),
        rangeCm,
        pts: {
          forehead: [f[10].x, f[10].y],
          chin: [f[152].x, f[152].y],
          nose: [f[1].x, f[1].y],
          leftEye: [f[263].x, f[263].y],
          rightEye: [f[33].x, f[33].y],
          mouthL: [f[291].x, f[291].y],
          mouthR: [f[61].x, f[61].y],
          cheekL: [f[454].x, f[454].y],
          cheekR: [f[234].x, f[234].y],
        },
      });
    }
    bgPort.postMessage({ ...reply, ok: true });
  } catch (e) {
    bgPort.postMessage({ ...reply, ok: false, error: String(e), skulls: [] });
  } finally {
    if (bmp) { try { bmp.close(); } catch {} }
  }
}

// BodyParts3D v5 pose + segmentation mask handler for extension/anatomy.js
let poseV5Promise = null;
let poseV5Delegate = "GPU";
let lastPoseV5Ts = 0;

function uint8ToBase64(bytes) {
  let bin = "";
  const chunk = 4096;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

function getPoseV5() {
  poseV5Promise ||= (async () => {
    const files = await FilesetResolver.forVisionTasks(chrome.runtime.getURL("vendor/wasm"));
    const opts = (delegate) => ({
      baseOptions: { modelAssetPath: chrome.runtime.getURL("vendor/pose_landmarker_lite.task"), delegate },
      runningMode: "VIDEO",
      numPoses: 5,
      outputSegmentationMasks: true,
    });
    return PoseLandmarker.createFromOptions(files, opts(poseV5Delegate)).catch(() =>
      PoseLandmarker.createFromOptions(files, opts("CPU"))
    );
  })().catch((e) => {
    poseV5Promise = null;
    throw e;
  });
  return poseV5Promise;
}

async function handlePoseV5(msg) {
  const reply = { clientId: msg.clientId, gen: msg.gen, people: [] };
  let bmp = null;
  try {
    const det = await getPoseV5();
    const faceDet = await getLandmarker(6).catch(() => null);
    bmp = await createImageBitmap(await (await fetch(msg.dataUrl)).blob());
    lastPoseV5Ts = Math.max(lastPoseV5Ts + 1, Math.round(performance.now()));
    det.detectForVideo(bmp, lastPoseV5Ts, (res) => {
      try {
        const masks = res.segmentationMasks || [];
        reply.people = (res.landmarks || []).map((lms, i) => {
          const mw = 192, mh = 192;
          const mask = new Uint8Array(mw * mh);
          const m = masks[i];
          let empty = false;
          if (m && typeof m.getAsFloat32Array === "function") {
            const src = m.getAsFloat32Array();
            let nonZero = false;
            for (let y = 0; y < mh; y++) {
              const sy = Math.floor((y * m.height) / mh) * m.width;
              for (let x = 0; x < mw; x++) {
                const v = (src[sy + Math.floor((x * m.width) / mw)] * 255) | 0;
                mask[y * mw + x] = v;
                if (v > 127) nonZero = true;
              }
            }
            empty = !nonZero;
          } else {
            mask.fill(255);
          }
          const wl = (res.worldLandmarks && res.worldLandmarks[i]) || lms;
          const aspect = (m && m.width) ? (m.height / m.width) : (bmp.height / Math.max(1, bmp.width));
          const torso = (p, ky) =>
            Math.hypot(p[11].x + p[12].x - p[23].x - p[24].x, (p[11].y + p[12].y - p[23].y - p[24].y) * ky);
          const zs = torso(lms, aspect) / (torso(wl, 1) || 1);
          return {
            empty,
            mw,
            mh,
            mask: uint8ToBase64(mask),
            lm: lms.map((l, j) => ({ p: [l.x, l.y, (wl[j]?.z ?? l.z ?? 0) * zs], v: l.visibility ?? 0 })),
          };
        });
      } finally {
        try { res.close?.(); } catch {}
      }
    });
    // Fallback to CPU if GPU returns all-zero masks
    if (poseV5Delegate === "GPU" && reply.people.length && reply.people.every((p) => p.empty)) {
      poseV5Delegate = "CPU";
      poseV5Promise = null;
      lastPoseV5Ts = 0;
      try { det.close(); } catch {}
      bmp.close();
      bmp = null;
      return handlePoseV5(msg);
    }
    if (faceDet && reply.people.length) {
      try {
        lastTs = Math.max(lastTs + 1, Math.round(performance.now()));
        const fRes = faceDet.detectForVideo(bmp, lastTs);
        const faces = fRes.faceLandmarks || [];
        const mats = fRes.facialTransformationMatrixes || [];
        const blends = fRes.faceBlendshapes || [];
        for (const p of reply.people) {
          const nose = p.lm[0].p;
          const fi = faces.findIndex((q) => Math.hypot(q[1].x - nose[0], q[1].y - nose[1]) < 0.085);
          const f = fi >= 0 ? faces[fi] : null;
          for (const i of [454, 234, 10, 152]) {
            p.lm.push(f ? { p: [f[i].x, f[i].y, nose[2] + f[i].z - f[1].z], v: 1 } : { p: nose, v: 0 });
          }
          if (f) {
            let yaw = 0, pitch = 0, roll = 0, jawOpen = 0;
            const mat = mats[fi]?.data;
            if (mat && mat.length >= 11) {
              const R = headRotation(mat);
              yaw = Math.atan2(R[2], R[8]) * 180 / Math.PI;
              pitch = Math.asin(Math.max(-1, Math.min(1, -R[5]))) * 180 / Math.PI;
              roll = Math.atan2(R[3], R[4]) * 180 / Math.PI;
            }
            const cats = blends[fi]?.categories || [];
            const jawCat = cats.find((c) => c.categoryName === "jawOpen");
            if (jawCat) jawOpen = jawCat.score;
            const iod = Math.hypot((f[263].x - f[33].x) * bmp.width, (f[263].y - f[33].y) * bmp.height);
            const rangeCm = iod > 2 ? Math.round((6.3 * 0.9 * Math.max(bmp.width, bmp.height)) / iod) : 0;
            p.faceHud = {
              yaw: Number(yaw.toFixed(1)),
              pitch: Number(pitch.toFixed(1)),
              roll: Number(roll.toFixed(1)),
              jawOpen: Number(jawOpen.toFixed(3)),
              rangeCm,
              pts: {
                forehead: [f[10].x, f[10].y],
                chin: [f[152].x, f[152].y],
                nose: [f[1].x, f[1].y],
                leftEye: [f[263].x, f[263].y],
                rightEye: [f[33].x, f[33].y],
                mouthL: [f[291].x, f[291].y],
                mouthR: [f[61].x, f[61].y],
                cheekL: [f[454].x, f[454].y],
                cheekR: [f[234].x, f[234].y],
              },
            };
          }
        }
      } catch {
        for (const p of reply.people) {
          const nose = p.lm[0].p;
          for (let k = 0; k < 4; k++) p.lm.push({ p: nose, v: 0 });
        }
      }
    }
    bgPort.postMessage({ ...reply, ok: true });
  } catch (e) {
    bgPort.postMessage({ ...reply, ok: false, error: String(e), people: [] });
  } finally {
    if (bmp) {
      try { bmp.close(); } catch {}
    }
  }
}
