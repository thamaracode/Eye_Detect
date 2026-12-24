const test=require("node:test");
const assert=require("node:assert/strict");
const fs=require("node:fs");
const path=require("node:path");
const vm=require("node:vm");

function helpers() {
  const source=fs.readFileSync(path.join(__dirname,"../extension/offscreen.js"),"utf8")
    .replace(/^import .*;\s*$/m,"");
  const sandbox={chrome:{runtime:{connect:() => ({
    onMessage:{addListener(){}},onDisconnect:{addListener(){}},
  })}},btoa,Uint8Array,Math,setTimeout};
  vm.createContext(sandbox);
  vm.runInContext(source+"\nglobalThis.result={remapTile,mergePeople,compactMask,estimateTileShift};",sandbox);
  return sandbox.result;
}
test("tile coordinates and masks map back into the full frame", () => {
  const {remapTile,compactMask}=helpers();
  const p=remapTile([{x:.5,y:.3,z:-.2}],200,400,1000)[0];
  assert.equal(p.x,.4); assert.equal(p.y,.3); assert.equal(p.z,-.08);
  const mask=compactMask({width:4,height:4,getAsFloat32Array:() => new Float32Array(16).fill(1)},
    200,400,1000,400,p);
  const bytes=Buffer.from(mask.data,"base64");
  assert.equal(bytes.length,mask.width*mask.height);
  assert.equal(bytes[0],0);
  assert.equal(bytes[Math.floor(mask.width*.4)],255);
});
test("tile merging deduplicates people and retains their masks", () => {
  const {mergePeople}=helpers(), full=[{pose:[{x:.2,y:.3}]}];
  const mask={data:"x"};
  const merged=mergePeople(full,[{pose:[{x:.21,y:.3}],mask},{pose:[{x:.75,y:.3}]}]);
  assert.equal(merged.length,2); assert.equal(merged[0].mask,mask);
});
test("cached tile poses follow image motion between scans", () => {
  const {estimateTileShift}=helpers(), width=192,height=108;
  const gray=new Uint8Array(width*height), moved=new Uint8Array(width*height);
  for (let y=0;y<height;y++) for (let x=0;x<width;x++) gray[y*width+x]=(x*37+y*71+x*y*13)%256;
  for (let y=1;y<height;y++) for (let x=0;x<width-2;x++) moved[(y-1)*width+x+2]=gray[y*width+x];
  const pose=Array.from({length:33},() => ({x:.5,y:.5}));
  const shift=estimateTileShift({width,height,gray},{width,height,gray:moved},pose);
  assert.ok(Math.abs(shift[0]-2/width)<1e-6);
  assert.ok(Math.abs(shift[1]+1/height)<1e-6);
});
