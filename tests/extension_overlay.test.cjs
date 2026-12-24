const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function makePage({ blocked = false, fit = 'contain', videoHeight = 720, studio = false, beamStyle } = {}) {
  let now = 1000, nextFrame, reply, statusListener;
  const sent = [], drawings = [], events = {}, studioEvents = [], windowListeners = {};
  const video = {
    isConnected: true, readyState: 4, videoWidth: 1280, videoHeight,
    currentTime: 1, paused: false, ended: false,
    getBoundingClientRect: () => ({ left: 0, top: 0, right: 800, bottom: 450, width: 800, height: 450 }),
    addEventListener: (name, fn) => { events[name] = fn; },
    removeEventListener: (name) => { delete events[name]; },
  };
  function canvas() {
    const context = new Proxy({
      measureText: () => ({ width: 100 }),
      drawImage: () => {},
      createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
    }, {
      get(target, key) {
        if (key in target) return target[key];
        return (...args) => { drawings.push([key, ...args]); };
      },
      set(target, key, value) {
        target[key] = value;
        drawings.push(['set', key, value]);
        return true;
      },
    });
    return {
      width: 0, height: 0, style: {}, getContext: () => context,
      toDataURL: () => {
        if (blocked) throw Object.assign(new Error('Frame access denied'), { name: 'SecurityError' });
        return 'data:image/jpeg;base64,test';
      },
    };
  }
  const root = { appendChild: (el) => { el.parentNode = root; } };
  const port = {
    onMessage: { addListener: (fn) => { reply = fn; } },
    onDisconnect: { addListener: () => {} },
    postMessage: (msg) => sent.push(msg),
  };
  const sandbox = {
    window: {
      innerWidth: 1000, innerHeight: 700, getComputedStyle: () => ({ objectFit: fit }),
      addEventListener: (name, fn) => { (windowListeners[name] ||= []).push(fn); },
      dispatchEvent: (event) => {
        studioEvents.push(event);
        for (const fn of windowListeners[event.type] || []) fn(event);
      },
    },
    location: studio ? { protocol: 'chrome-extension:', pathname: '/studio.html' } : undefined,
    CustomEvent: class { constructor(type, options = {}) { this.type = type; this.detail = options.detail; } },
    document: { documentElement: root, createElement: canvas, querySelectorAll: () => [video] },
    performance: { now: () => now },
    requestAnimationFrame: (fn) => { nextFrame = fn; return 1; },
    chrome: {
      runtime: {
        connect: () => port,
        onMessage: { addListener: (fn) => { statusListener = fn; } },
      },
      storage: {
        sync: { get: (defaults, cb) => cb({ ...defaults, ...(beamStyle ? { beamStyle } : {}) }) },
        onChanged: { addListener: () => {} },
      },
    },
  };
  vm.createContext(sandbox);
  for (const file of ['gaze_history.js', 'anatomy_renderer.js', 'anatomy_tracking.js', 'content.js']) {
    vm.runInContext(fs.readFileSync(path.join(__dirname, '..', 'extension', file), 'utf8'), sandbox);
  }
  return {
    video, sent, drawings, events, studioEvents,
    emit: (type, detail) => sandbox.window.dispatchEvent({ type, detail }),
    frame: () => { now += 50; nextFrame(now); },
    reply: (msg) => reply(msg),
    status: () => { let result; statusListener({ type: 'GET_STATUS' }, {}, (r) => { result = r; }); return result; },
  };
}

test('renders eye detail and angle chart and discards responses from before a seek', () => {
  const page = makePage({ beamStyle: 'beam' });
  page.frame();
  const request = page.sent[0];
  assert.ok(request);
  const face = { lx: 0.45, ly: 0.4, rx: 0.55, ry: 0.4, x1: 0.35, y1: 0.2,
    x2: 0.65, y2: 0.7, gaze: [0.2, 0.1, 0.975], visL: 1, visR: 1, blink: 0 };
  page.reply({ ...request, ok: true, backend: 'CPU', faces: [face] });
  page.frame();
  assert.equal(page.status().faces, 1);
  assert.ok(page.drawings.some(([op, text]) => op === 'fillText' && String(text).includes('GAZE ANGLES')));
  assert.ok(page.drawings.some(([op, text]) => op === 'fillText' && String(text).includes('EYE DETAIL')));
  page.events.seeking();
  page.reply({ ...request, ok: true, faces: [face] });
  assert.equal(page.status().faces, 0);
});

test('defaults to a white sightline with a minimal label', () => {
  const page = makePage();
  page.frame();
  const request = page.sent[0];
  page.reply({ ...request, ok: true, faces: [{ lx: .45, ly: .4, rx: .55, ry: .4,
    x1: .35, y1: .2, x2: .65, y2: .7, gaze: [.2, .1, .975], visL: 1, visR: 1, blink: 0 }] });
  page.frame();
  assert.ok(page.drawings.some(([op, key, value]) => op === 'set' && key === 'strokeStyle' && value === '#f8faff'));
  assert.ok(page.drawings.some(([op, text]) => op === 'fillText' && text === 'SIMULATED SIGHTLINE'));
});

test('does not invent a sideways ray for camera-directed gaze', () => {
  const page = makePage();
  page.frame();
  page.reply({ ...page.sent[0], ok: true, faces: [{ lx: .45, ly: .5, rx: .55, ry: .5,
    x1: .35, y1: .2, x2: .65, y2: .8, gaze: [0, 0, 1], visL: 1, visR: 1, blink: 0, quality: 1 }] });
  page.frame();
  assert.ok(page.drawings.some(([op]) => op === 'arc'));
  assert.ok(!page.drawings.some(([op]) => op === 'lineTo'));
});

test('hides uncertain gaze and keeps a reliable paused frame visible', () => {
  const face = { lx: .45, ly: .4, rx: .55, ry: .4, x1: .35, y1: .2, x2: .65, y2: .7,
    gaze: [.2, .1, .975], visL: 1, visR: 1, blink: 0 };
  const uncertain = makePage();
  uncertain.frame();
  uncertain.reply({ ...uncertain.sent[0], ok: true, faces: [{ ...face, quality: 0 }] });
  uncertain.frame();
  assert.equal(uncertain.status().reliableFaces, 0);
  assert.ok(uncertain.drawings.some(([op, text]) => op === 'fillText' && text === 'GAZE UNCERTAIN'));
  const paused = makePage();
  paused.video.paused = true;
  paused.frame();
  paused.reply({ ...paused.sent[0], ok: true, faces: [{ ...face, quality: 1 }] });
  for (let i = 0; i < 15; i++) paused.frame();
  assert.equal(paused.status().reliableFaces, 1);
});

test('studio receives measured targets and supports subject selection and calibration reset', () => {
  const page = makePage({ studio: true });
  page.frame();
  const request = page.sent[0];
  const face = { lx: .45, ly: .4, rx: .55, ry: .4, x1: .35, y1: .2,
    x2: .65, y2: .7, gaze: [.2, .1, .975], visL: 1, visR: 1, blink: 0 };
  page.reply({ ...request, ok: true, backend: 'CPU', faces: [face] });
  const data = page.studioEvents.find((e) => e.type === 'gaze3d-studio-data').detail;
  assert.equal(data.faces.length, 1);
  assert.ok(data.faces[0].target.zone);
  assert.equal(data.primaryId, data.faces[0].id);
  page.emit('gaze3d-studio-calibration', { yawGain: 1, yawOffset: 2, pitchGain: 1, pitchOffset: 0 });
  assert.equal(page.status().faces, 0);
});

test('reports inaccessible video frames without repeatedly sending them', () => {
  const page = makePage({ blocked: true });
  page.frame();
  assert.equal(page.status().corsBlocked, true);
  for (let i = 0; i < 10; i++) page.frame();
  assert.equal(page.sent.length, 0);
});

test('does not repeatedly infer an unchanged paused frame', () => {
  const page = makePage();
  page.video.paused = true;
  page.frame();
  const request = page.sent[0];
  page.reply({ ...request, ok: true, faces: [] });
  for (let i = 0; i < 20; i++) page.frame();
  assert.equal(page.sent.length, 1);
});
