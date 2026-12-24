(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const viewport = $("viewport"), canvas = $("model"), message = $("message");
  let yaw = 0, pitch = 0, zoom = 1, pointer = null, renderer = null, frame = 0, animStart = null;
  const bones = Array.from({length:14}, () => Anatomy.identity());
  function projection(aspect) {
    const cy=Math.cos(yaw), sy=Math.sin(yaw), cx=Math.cos(pitch), sx=Math.sin(pitch);
    const ry=Anatomy.basis([cy,0,-sy],[0,1,0],[sy,0,cy]);
    const rx=Anatomy.basis([1,0,0],[0,cx,sx],[0,-sx,cx]);
    const head = $("focus").value === "head";
    const center=Anatomy.identity(); center[13] = head ? -1.61 : -.875;
    const s=zoom * Math.min(1.04, aspect * 1.65);
    const proj=new Float32Array([s/aspect,0,0,0, 0,s,0,0, 0,0,-s*.65,0, 0,0,0,1]);
    return Anatomy.multiply(proj,Anatomy.multiply(rx,Anatomy.multiply(ry,center)));
  }
  function draw(now) {
    frame = 0;
    if (!renderer?.loaded) return;
    const rect=viewport.getBoundingClientRect(), dpr=Math.min(1.5,window.devicePixelRatio || 1);
    const w=Math.max(1,Math.round(rect.width*dpr)), h=Math.max(1,Math.round(rect.height*dpr));
    const reveal=$("reveal").checked;
    const playing=reveal && $("animate").checked;
    if (playing && animStart === null) animStart=now;
    if (!playing) animStart=null;
    const amount=playing ? .5-.5*Math.cos((now-animStart)*Math.PI*2/7000) : Number($("amount").value);
    if (reveal && $("animate").checked) $("amount").value=amount;
    const layers=reveal ? ["skeleton","deep","surface","eyes"] : ["skeleton","organs","deep","surface"].filter(id => $(id).checked);
    if (!reveal && ($("deep").checked || $("surface").checked)) layers.push("eyes");
    renderer.render(w,h,projection(w/h),bones,{layers,cut:$("cutaway").checked ? Number($("cut").value) : 10,
      xray:$("xray").checked,appearance:"white",reveal:reveal ? amount : -1,headOnly:$("focus").value === "head"});
    if (canvas.width !== w || canvas.height !== h) { canvas.width=w; canvas.height=h; }
    const ctx=canvas.getContext("2d");
    ctx.clearRect(0,0,w,h); ctx.drawImage(renderer.canvas,0,0);
    if (reveal && $("animate").checked) schedule();
  }
  function schedule() { if (!frame) frame=requestAnimationFrame(draw); }
  function setZoom(value) {
    zoom=Math.max(.6,Math.min(7,value)); $("zoom").value=zoom; schedule();
  }
  function view(name) {
    yaw=name === "side" ? Math.PI/2 : name === "back" ? Math.PI : 0;
    pitch=0; schedule();
  }
  for (const id of ["skeleton","organs","deep","surface","cutaway","cut","xray","reveal","animate"]) $(id).addEventListener("input",schedule);
  $("amount").addEventListener("input",() => { $("animate").checked=false; schedule(); });
  $("focus").addEventListener("change",() => {
    const head=$("focus").value === "head";
    if (head) {
      $("skeleton").checked=true; $("organs").checked=true;
      $("deep").checked=false; $("surface").checked=false;
    }
    setZoom(head ? 5 : 1);
  });
  $("zoom").addEventListener("input",e => setZoom(Number(e.target.value)));
  document.querySelectorAll("[data-view]").forEach(b => b.addEventListener("click",() => view(b.dataset.view)));
  $("reset").addEventListener("click",() => {
    view("front"); setZoom(1); $("cutaway").checked=false; $("cut").value=0;
    $("focus").value="body"; $("xray").checked=false;
    $("reveal").checked=false; $("animate").checked=false; $("amount").value=.5;
    for (const id of ["skeleton","organs"]) $(id).checked=true;
    for (const id of ["deep","surface"]) $(id).checked=false;
    schedule();
  });
  viewport.addEventListener("pointerdown",e => {
    pointer={id:e.pointerId,x:e.clientX,y:e.clientY}; viewport.setPointerCapture(e.pointerId);
  });
  viewport.addEventListener("pointermove",e => {
    if (!pointer || pointer.id !== e.pointerId) return;
    yaw += (e.clientX-pointer.x)*.008;
    pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-pointer.y)*.008));
    pointer.x=e.clientX; pointer.y=e.clientY; schedule();
  });
  for (const type of ["pointerup","pointercancel","lostpointercapture"])
    viewport.addEventListener(type,() => { pointer=null; });
  viewport.addEventListener("wheel",e => { e.preventDefault(); setZoom(zoom*Math.exp(-e.deltaY*.001)); },{passive:false});
  viewport.addEventListener("keydown",e => {
    if (!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    if (e.key==="ArrowLeft") yaw-=.12;
    if (e.key==="ArrowRight") yaw+=.12;
    if (e.key==="ArrowUp") pitch=Math.max(-1.5,pitch-.12);
    if (e.key==="ArrowDown") pitch=Math.min(1.5,pitch+.12);
    schedule();
  });
  new ResizeObserver(schedule).observe(viewport);
  try {
    renderer=new Anatomy.AnatomyRenderer(new URL("anatomy/",location.href).href);
    renderer.ready.then(() => { message.hidden=true; schedule(); })
      .catch(err => { message.textContent="Could not load anatomy: " + err.message; });
  } catch (err) { message.textContent=err.message; }
})();
