/* Smooth and associate up to four visible pose tracks across inference frames. */
(() => {
  "use strict";
  const center = p => {
    const a=p?.[11], b=p?.[12];
    if (a && b && (a.visibility ?? 1)>.45 && (b.visibility ?? 1)>.45)
      return [(a.x+b.x)/2,(a.y+b.y)/2];
    return p?.[0] ? [p[0].x,p[0].y] : null;
  };
  const distance = (a,b) => a && b ? Math.hypot(a[0]-b[0],a[1]-b[1]) : Infinity;
  const copy = a => a ? a.map(p => ({...p})) : null;
  function blend(a,b,t) {
    if (!b) return null;
    if (!a || a.length!==b.length) return copy(b);
    return b.map((p,i) => {
      const old=a[i] || p, out={...p};
      for (const k of ["x","y","z"]) if (Number.isFinite(p[k]) && Number.isFinite(old[k]))
        out[k]=old[k]+t*(p[k]-old[k]);
      return out;
    });
  }
  class AnatomyTracks {
    constructor() { this.tracks=[]; this.nextId=1; }
    clear() { this.tracks=[]; }
    update(poses, worlds, heads, now, masks = []) {
      const incoming=(poses || []).slice(0,4).map((pose,i) => ({
        pose, world:worlds?.[i] || null, head:heads?.[i] || null, mask:masks?.[i] || null, at:center(pose),
      })).filter(p => p.at && p.at.every(Number.isFinite));
      const candidates=[];
      this.tracks.forEach((t,i) => incoming.forEach((p,j) => {
        const d=distance(t.at,p.at);
        if (d<.20) candidates.push({i,j,d});
      }));
      candidates.sort((a,b) => a.d-b.d);
      const usedOld=new Set(), usedNew=new Set(), next=[];
      for (const {i,j} of candidates) {
        if (usedOld.has(i) || usedNew.has(j)) continue;
        usedOld.add(i); usedNew.add(j);
        const t=this.tracks[i], p=incoming[j];
        t.target=p; t.at=p.at; t.seen=now; next.push(t);
      }
      incoming.forEach((p,j) => {
        if (usedNew.has(j)) return;
        next.push({id:this.nextId++, at:p.at, target:p, current:null, seen:now});
      });
      this.tracks=next;
    }
    sample(now, paused=false) {
      return this.tracks.filter(t => paused || now-t.seen<800).map(t => {
        const p=t.target, old=t.current;
        t.current={pose:blend(old?.pose,p.pose,.72),world:blend(old?.world,p.world,.65),
          head:blend(old?.head,p.head,.72)};
        // Smaller people are drawn first when two overlays overlap.
        const lm=t.current.pose, d=lm?.[11] && lm?.[12]
          ? Math.hypot(lm[11].x-lm[12].x,lm[11].y-lm[12].y) : 0;
        return {...t.current,mask:p.mask,id:t.id,size:d};
      }).sort((a,b) => a.size-b.size);
    }
  }
  if (typeof module !== "undefined" && module.exports) module.exports={AnatomyTracks};
  else globalThis.AnatomyTracks=AnatomyTracks;
})();
