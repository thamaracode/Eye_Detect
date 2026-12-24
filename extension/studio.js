const $ = (id) => document.getElementById(id);
const emit = (name, detail) => window.dispatchEvent(new CustomEvent("gaze3d-studio-" + name, { detail }));
const video = $("video");
const eye = $("eyeCanvas");
const chart = $("chart");
const seek = $("seek");
const subject = $("subject");
let mode = "local", objectUrl = "", stream = null, sourceVersion = 0;
let latest = null, session = [], lastSessionUpdate = 0, calibrating = false;
let recorder = null, recordingFrame = 0, recordingStream = null;
let calIndex = 0, calPoints = [], recent = [], calStarted = 0;
const targets = [[0.5, 0.5], [0.15, 0.2], [0.85, 0.2], [0.15, 0.8], [0.85, 0.8]];
const defaults = {
  maxFaces: 6, smoothing: 0.35, eyeSensitivity: 1.2, glowIntensity: 0.9,
  beamStyle: "astra",
  showAllFaces: true, showDepthRings: true, showReticle: true, showHud: true, showHeatmap: false,
  anatomyEnabled: false, anatomyLayer: "reveal", anatomyOpacity: .95, showGaze: true,
  anatomyAppearance: "white", anatomyReveal: .5, anatomyAnimate: true, anatomyFocus: "body",
};
const ranges = ["maxFaces", "smoothing", "eyeSensitivity", "glowIntensity", "anatomyOpacity", "anatomyReveal"];
const toggles = ["showAllFaces", "showDepthRings", "showReticle", "showHud", "showHeatmap", "anatomyEnabled", "anatomyAnimate", "showGaze"];

function updateLabels() {
  $("anatomyRevealVal").value = Math.round(Number($("anatomyReveal").value)*100) + "%";
  $("anatomyOpacityVal").value = Math.round(Number($("anatomyOpacity").value)*100) + "%";
  $("maxFacesVal").value = $("maxFaces").value;
  $("smoothingVal").value = Math.round(Number($("smoothing").value) * 100) + "%";
  for (const id of ["eyeSensitivity", "glowIntensity"]) $(id + "Val").value = Number($(id).value).toFixed(1) + "×";
}
chrome.storage.sync.get(defaults, (cfg) => {
  $("beamStyle").value = cfg.beamStyle;
  $("anatomyLayer").value = cfg.anatomyLayer;
  $("anatomyFocus").value = cfg.anatomyFocus;
  $("anatomyAppearance").value = cfg.anatomyAppearance;
  for (const id of ranges) $(id).value = cfg[id];
  for (const id of toggles) $(id).checked = cfg[id];
  updateLabels();
});
let saveTimer;
function saveSettings() {
  const cfg = { beamStyle: $("beamStyle").value, anatomyLayer: $("anatomyLayer").value,
    anatomyFocus: $("anatomyFocus").value, anatomyAppearance: $("anatomyAppearance").value };
  for (const id of ranges) cfg[id] = Number($(id).value);
  for (const id of toggles) cfg[id] = $(id).checked;
  chrome.storage.sync.set(cfg);
}
$("beamStyle").addEventListener("change", saveSettings);
$("anatomyLayer").addEventListener("change", saveSettings);
$("anatomyFocus").addEventListener("change", saveSettings);
$("anatomyAppearance").addEventListener("change", saveSettings);
$("anatomyReveal").addEventListener("input", () => { $("anatomyAnimate").checked=false; });
$("playAnatomy").addEventListener("click", () => {
  $("anatomyEnabled").checked=true; $("anatomyAnimate").checked=true; $("showGaze").checked=false;
  $("anatomyLayer").value="reveal"; $("anatomyAppearance").value="white"; $("anatomyFocus").value="body";
  $("anatomyOpacity").value=.95; updateLabels(); saveSettings();
});
for (const id of [...ranges, ...toggles]) {
  $(id).addEventListener("input", () => {
    updateLabels();
    clearTimeout(saveTimer);
    saveTimer = setTimeout(saveSettings, 250);
  });
  $(id).addEventListener("change", () => { clearTimeout(saveTimer); saveSettings(); });
}

function setStatus(text) { $("status").textContent = text; }
function setPlaceholder(text) {
  $("placeholderText").textContent = text;
  $("placeholder").hidden = false;
}
function showVideo() { $("placeholder").hidden = true; $("stage").classList.add("has-video"); }
function clearSession() {
  session = [];
  lastSessionUpdate = 0;
  updateSession();
  $("lockTimeline").replaceChildren();
}
function updateSession() {
  $("sessionStatus").textContent = session.length ? session.length.toLocaleString() + " face samples recorded" +
    (session.length >= 30000 ? " · Buffer full" : "") : "No samples recorded";
  $("exportJson").disabled = $("exportCsv").disabled = !session.length;
}
function stopCalibration() {
  calibrating = false;
  $("calOverlay").hidden = true;
  emit("quiet", false);
}
function stopSource() {
  sourceVersion++;
  if (recorder?.state === "recording") recorder.stop();
  stopCalibration();
  emit("calibration", null);
  emit("reset");
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  video.pause();
  video.srcObject = null;
  video.removeAttribute("src");
  video.load();
  $("stage").classList.remove("has-video");
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = "";
  latest = null;
  recent = [];
  $("filmstrip").replaceChildren();
  $("calStatus").textContent = "Uncalibrated";
  $("calibrate").disabled = $("clearCal").disabled = true;
  $("startWebcam").textContent = "Start webcam";
  video.controls = true;
  video.muted = false;
  seek.disabled = true;
  updateTransport();
  $("lockTimeline").replaceChildren();
}
function setMode(next) {
  if (next === mode) return;
  stopSource();
  mode = next;
  for (const button of document.querySelectorAll("[data-mode]")) {
    button.classList.toggle("active", button.dataset.mode === mode);
  }
  $("localControls").hidden = mode !== "local";
  $("webcamControls").hidden = mode !== "webcam";
  $("youtubeControls").hidden = mode !== "youtube";
  setPlaceholder(mode === "webcam" ? "Start your webcam to begin calibration." :
    mode === "youtube" ? "Open a YouTube video in a new tab to use the page overlay." : "Choose a local video to start tracking.");
  setStatus("Ready · Waiting for video");
  $("backend").textContent = "Detector idle";
  drawEye(null);
  drawChart([]);
  updateTime();
}
for (const button of document.querySelectorAll("[data-mode]")) {
  button.addEventListener("click", () => setMode(button.dataset.mode));
}
$("chooseFile").addEventListener("click", () => $("fileInput").click());
$("fileInput").addEventListener("change", () => {
  const file = $("fileInput").files[0];
  if (!file) return;
  stopSource();
  objectUrl = URL.createObjectURL(file);
  $("fileName").textContent = file.name;
  video.src = objectUrl;
  showVideo();
  setStatus("Loading video…");
  const version = sourceVersion;
  video.play().catch(() => {});
  buildFilmstrip(objectUrl, version);
  $("fileInput").value = "";
});
$("startWebcam").addEventListener("click", async () => {
  if (stream) {
    stopSource();
    setPlaceholder("Start your webcam to begin calibration.");
    setStatus("Webcam stopped");
    return;
  }
  const version = ++sourceVersion;
  $("startWebcam").disabled = true;
  try {
    const incoming = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 }, audio: false });
    if (version !== sourceVersion || mode !== "webcam") {
      incoming.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = incoming;
    video.muted = true;
    video.controls = false;
    video.srcObject = stream;
    await video.play();
    showVideo();
    $("startWebcam").textContent = "Stop webcam";
    $("calibrate").disabled = false;
    setStatus("Webcam live · Uncalibrated");
  } catch (err) {
    if (version === sourceVersion) {
      stopSource();
      setPlaceholder("Start your webcam to begin calibration.");
      setStatus("Webcam unavailable · " + (err.message || "Check camera permission"));
    }
  } finally {
    $("startWebcam").disabled = false;
  }
});
$("youtubeControls").addEventListener("submit", (event) => {
  event.preventDefault();
  let url;
  try { url = new URL($("youtubeUrl").value); } catch { setStatus("Enter a valid YouTube URL"); return; }
  const hosts = ["youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"];
  if (url.protocol !== "https:" || !hosts.includes(url.hostname) ||
      !(url.hostname === "youtu.be" ? url.pathname.length > 1 :
        (url.pathname === "/watch" && url.searchParams.has("v")) || /^\/(shorts|live)\/[^/]+/.test(url.pathname))) {
    setStatus("Enter a YouTube watch, Shorts, or live video URL");
    return;
  }
  chrome.tabs.create({ url: url.href });
  setStatus("Video opened · Use the GAZE 3D page overlay in that tab");
});

function timeText(seconds) {
  if (!Number.isFinite(seconds)) return "0:00";
  const s = Math.max(0, Math.floor(seconds));
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}
function updateTime() {
  const duration = mode === "local" && Number.isFinite(video.duration) ? video.duration : 0;
  seek.disabled = !duration;
  seek.value = duration ? Math.round(video.currentTime / duration * 1000) : 0;
  $("timeLabel").textContent = timeText(video.currentTime) + " / " + timeText(duration);
  const buttons = $("filmstrip").children;
  for (let i = 0; i < buttons.length; i++) {
    buttons[i].classList.toggle("selected", duration > 0 && i === Math.min(7, Math.floor(video.currentTime / duration * 8)));
  }
  updateTransport();
}
function updateTransport() {
  const playable = mode === "local" && Boolean(objectUrl) && Number.isFinite(video.duration);
  for (const id of ["stepBack", "playPause", "stepForward"]) $(id).disabled = !playable;
  $("playPause").textContent = video.paused ? "▶ Play" : "Ⅱ Pause";
  $("recordVideo").disabled = !video.srcObject && !objectUrl;
}
video.addEventListener("timeupdate", updateTime);
video.addEventListener("loadedmetadata", updateTime);
video.addEventListener("play", updateTransport);
video.addEventListener("pause", updateTransport);
video.addEventListener("ended", () => {
  updateTransport();
  if (recorder?.state === "recording") recorder.stop();
});
$("playPause").addEventListener("click", () => { if (video.paused) video.play().catch(() => {}); else video.pause(); });
for (const [id, direction] of [["stepBack", -1], ["stepForward", 1]]) {
  $(id).addEventListener("click", () => {
    video.pause();
    video.currentTime = Math.max(0, Math.min(video.duration, video.currentTime + direction / 30));
    updateTime();
  });
}
video.addEventListener("error", () => { setStatus("This video format could not be played"); });
seek.addEventListener("input", () => {
  if (Number.isFinite(video.duration)) video.currentTime = Number(seek.value) / 1000 * video.duration;
  updateTime();
});
function waitForMedia(el, event, action) {
  return new Promise((resolve, reject) => {
    const finish = (error) => {
      clearTimeout(timer);
      el.removeEventListener(event, ok);
      el.removeEventListener("error", fail);
      error ? reject(error) : resolve();
    };
    const ok = () => finish();
    const fail = () => finish(new Error("Media unavailable"));
    const timer = setTimeout(() => finish(new Error("Media timeout")), 10000);
    el.addEventListener(event, ok, { once: true });
    el.addEventListener("error", fail, { once: true });
    action();
  });
}
async function buildFilmstrip(url, version) {
  const probe = document.createElement("video");
  probe.muted = true;
  probe.preload = "auto";
  const canvas = document.createElement("canvas");
  canvas.width = 160; canvas.height = 90;
  const ctx = canvas.getContext("2d");
  try {
    await waitForMedia(probe, "loadeddata", () => { probe.src = url; });
    if (!Number.isFinite(probe.duration) || probe.duration <= 0) return;
    for (let i = 0; i < 8 && version === sourceVersion; i++) {
      const time = Math.min(Math.max(0, probe.duration - 0.05), (i + 0.5) * probe.duration / 8);
      if (Math.abs(probe.currentTime - time) > 0.001) {
        await waitForMedia(probe, "seeked", () => { probe.currentTime = time; });
      }
      if (version !== sourceVersion) return;
      ctx.drawImage(probe, 0, 0, 160, 90);
      const button = document.createElement("button");
      const img = document.createElement("img");
      img.src = canvas.toDataURL("image/jpeg", 0.75);
      img.alt = "";
      button.title = "Seek to " + timeText(time);
      button.append(img);
      button.addEventListener("click", () => { video.currentTime = time; updateTime(); });
      $("filmstrip").append(button);
    }
    updateTime();
  } catch {} finally {
    probe.removeAttribute("src");
    probe.load();
  }
}

function drawEye(face) {
  const ctx = eye.getContext("2d");
  ctx.fillStyle = "#080e17";
  ctx.fillRect(0, 0, eye.width, eye.height);
  if (!face || video.readyState < 2) {
    ctx.fillStyle = "#94a7c1"; ctx.font = "16px system-ui"; ctx.fillText("Waiting for a face", 18, 34);
    $("eyeStatus").textContent = "Waiting for a face";
    return;
  }
  const [x1, y1, x2, y2] = face.crop;
  const sw = (x2 - x1) * video.videoWidth, sh = (y2 - y1) * video.videoHeight;
  if (sw > 0 && sh > 0) {
    const scale = Math.min(eye.width / sw, eye.height / sh);
    const dw = sw * scale, dh = sh * scale;
    try { ctx.drawImage(video, x1 * video.videoWidth, y1 * video.videoHeight, sw, sh,
      (eye.width - dw) / 2, (eye.height - dh) / 2, dw, dh); } catch {}
  }
  $("eyeStatus").textContent = "P" + face.id + " · " + (!face.gazeValid ? "Gaze uncertain" :
    "H " + face.angles[0].toFixed(1) + "° · V " + face.angles[1].toFixed(1) + "°");
}
function drawChart(samples) {
  const ctx = chart.getContext("2d"), w = chart.width, h = chart.height;
  ctx.fillStyle = "#080e17"; ctx.fillRect(0, 0, w, h);
  const l = 48, r = w - 15, t = 15, b = h - 26;
  ctx.font = "14px monospace";
  for (const deg of [-45, -30, -15, 0, 15, 30, 45]) {
    const y = b - (deg + 45) / 90 * (b - t);
    ctx.strokeStyle = deg === 0 ? "#526b80" : "#263445";
    ctx.beginPath(); ctx.moveTo(l, y); ctx.lineTo(r, y); ctx.stroke();
    ctx.fillStyle = "#94a7c1"; ctx.fillText(deg + "°", 3, y + 4);
  }
  ctx.fillStyle = "#94a7c1"; ctx.fillText("−8s", l, h - 5); ctx.fillText("now", r - 26, h - 5);
  if (!samples.length) return;
  const end = samples[samples.length - 1].time;
  for (const [key, color] of [["yaw", "#4bd9f6"], ["pitch", "#f5c14f"]]) {
    ctx.strokeStyle = color; ctx.lineWidth = 2.5; ctx.beginPath();
    let previous = null;
    for (const sample of samples) {
      const x = r - (end - sample.time) / 8000 * (r - l);
      const y = b - (Math.max(-45, Math.min(45, sample[key])) + 45) / 90 * (b - t);
      if (!previous || sample.time - previous.time > 500) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      previous = sample;
    }
    ctx.stroke(); ctx.lineWidth = 1;
  }
}
function updateSubjects(faces) {
  const chosen = subject.value;
  const ids = faces.map((face) => face.id).sort((a, b) => a - b);
  const key = ids.join(",");
  if (subject.dataset.ids === key) return;
  subject.dataset.ids = key;
  subject.replaceChildren(new Option("Auto subject", "auto"), ...ids.map((id) => new Option("P" + id, String(id))));
  if (ids.includes(Number(chosen))) subject.value = chosen;
  else if (chosen !== "auto") emit("select", null);
}
subject.addEventListener("change", () => emit("select", subject.value === "auto" ? null : Number(subject.value)));
window.addEventListener("gaze3d-studio-state-reset", () => {
  latest = null;
  subject.dataset.ids = "";
  subject.replaceChildren(new Option("Auto subject", "auto"));
  drawEye(null); drawChart([]);
  for (const id of ["statPeople", "statYaw", "statPitch", "statTarget"]) $(id).textContent = "—";
});
window.addEventListener("gaze3d-studio-error", (event) => setStatus(event.detail));
window.addEventListener("gaze3d-studio-data", ({ detail }) => {
  latest = detail;
  updateSubjects(detail.faces);
  const face = detail.faces.find((f) => f.id === detail.primaryId);
  drawEye(face);
  drawChart(detail.samples);
  $("backend").textContent = detail.backend + " · " + detail.faces.length + " faces";
  $("statPeople").textContent = detail.faces.length;
  $("statYaw").textContent = face?.gazeValid ? face.angles[0].toFixed(1) + "°" : "—";
  $("statPitch").textContent = face?.gazeValid ? face.angles[1].toFixed(1) + "°" : "—";
  $("statTarget").textContent = face?.target?.zone || "—";
  if (!calibrating) setStatus(face?.gazeValid ? "Tracking live" :
    detail.faces.length ? "Gaze uncertain · eyes unclear" : "No face detected");
  if (face?.gazeValid && face.blink <= 0.55) {
    recent.push({ at: performance.now(), angles: face.rawAngles });
    recent = recent.filter((sample) => performance.now() - sample.at < 700);
  } else recent = [];
  if (!calibrating) {
    for (const f of detail.faces) {
      if (!f.gazeValid) continue;
      if (session.length >= 30000) break;
      session.push({ source: sourceVersion, time: video.currentTime, subject: f.id, yaw: f.angles[0], pitch: f.angles[1], blink: f.blink,
        target: f.target?.zone || "NONE", lock: f.target?.isPerson ? "person" : f.target?.isCam ? "camera" : "scan" });
    }
    if (performance.now() - lastSessionUpdate > 1000) {
      updateSession(); drawLockTimeline(); lastSessionUpdate = performance.now();
    }
  }
});

function drawLockTimeline() {
  const bar = $("lockTimeline");
  const duration = mode === "local" && Number.isFinite(video.duration) ? video.duration :
    Math.max(1, ...session.slice(-1).map((s) => s.time));
  if (!duration || !session.length) return;
  const bins = Array(80).fill(null);
  const primaryId = latest?.primaryId;
  for (const sample of session) {
    if (sample.source !== sourceVersion || sample.subject !== primaryId) continue;
    const i = Math.max(0, Math.min(79, Math.floor(sample.time / duration * 80)));
    if (!bins[i] || sample.lock === "person" || (sample.lock === "camera" && bins[i] === "scan")) bins[i] = sample.lock;
  }
  const buttons = bins.map((lock, i) => {
    const button = document.createElement("button");
    button.className = lock || "";
    button.title = timeText(i * duration / 80) + " · " + (lock || "No sample");
    button.disabled = mode !== "local";
    if (mode === "local") button.addEventListener("click", () => { video.currentTime = i * duration / 80; updateTime(); });
    return button;
  });
  bar.replaceChildren(...buttons);
}
$("clearHeatmap").addEventListener("click", () => emit("clear-heatmap"));

function showTarget() {
  const [x, y] = targets[calIndex];
  $("calDot").style.left = x * 100 + "%";
  $("calDot").style.top = y * 100 + "%";
  $("calPrompt").textContent = "Look at the dot and click it · " + (calIndex + 1) + " / 5";
  recent = [];
  calStarted = performance.now();
}
$("calibrate").addEventListener("click", () => {
  calibrating = true; calIndex = 0; calPoints = [];
  $("calOverlay").hidden = false;
  emit("quiet", true);
  showTarget();
});
$("cancelCal").addEventListener("click", stopCalibration);
function fitAxis(points, axis) {
  const xs = points.map((p) => p.raw[axis]), ys = points.map((p) => p.target[axis]);
  const mean = (a) => a.reduce((sum, x) => sum + x, 0) / a.length;
  const mx = mean(xs), my = mean(ys);
  const variance = xs.reduce((sum, x) => sum + (x - mx) ** 2, 0);
  if (variance < 3) return null;
  const gain = xs.reduce((sum, x, i) => sum + (x - mx) * (ys[i] - my), 0) / variance;
  if (!Number.isFinite(gain) || Math.abs(gain) < 0.25 || Math.abs(gain) > 3) return null;
  return { gain, offset: my - gain * mx };
}
$("calDot").addEventListener("click", () => {
  if (!calibrating || performance.now() - calStarted < 500 || recent.length < 3) {
    $("calPrompt").textContent = "Keep your face visible and look at the dot, then click again";
    return;
  }
  const raw = [0, 1].map((axis) => recent.reduce((sum, s) => sum + s.angles[axis], 0) / recent.length);
  const [x, y] = targets[calIndex];
  calPoints.push({ raw, target: [(x - 0.5) * 40, (0.5 - y) * 28] });
  if (++calIndex < targets.length) { showTarget(); return; }
  const yaw = fitAxis(calPoints, 0), pitch = fitAxis(calPoints, 1);
  stopCalibration();
  if (!yaw || !pitch) {
    $("calStatus").textContent = "Calibration inconclusive";
    setStatus("Calibration inconclusive · Try again with good lighting");
    return;
  }
  emit("calibration", { yawGain: yaw.gain, yawOffset: yaw.offset, pitchGain: pitch.gain, pitchOffset: pitch.offset });
  $("calStatus").textContent = "Calibrated";
  $("clearCal").disabled = false;
  setStatus("Webcam calibrated");
});
$("clearCal").addEventListener("click", () => {
  emit("calibration", null);
  $("calStatus").textContent = "Uncalibrated";
  $("clearCal").disabled = true;
});
function download(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement("a");
  a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("exportJson").addEventListener("click", () => download("gaze-session.json", JSON.stringify(session, null, 2), "application/json"));
$("exportCsv").addEventListener("click", () => download("gaze-session.csv",
  "source,time_sec,subject,yaw_deg,pitch_deg,blink,target,lock\n" + session.map((s) =>
    [s.source, s.time.toFixed(3), s.subject, s.yaw.toFixed(3), s.pitch.toFixed(3), s.blink.toFixed(3),
      '"' + s.target.replaceAll('"', '""') + '"', s.lock].join(",")).join("\n"), "text/csv"));
$("clearSession").addEventListener("click", clearSession);
$("recordVideo").addEventListener("click", () => {
  if (recorder?.state === "recording") {
    recorder.stop();
    return;
  }
  if (!video.videoWidth || !window.MediaRecorder) {
    setStatus("Video recording is unavailable");
    return;
  }
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, 1920 / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  const ctx = canvas.getContext("2d");
  const paint = () => {
    if (video.readyState >= 2) {
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const overlay = document.getElementById("gaze3d-ext-overlay");
      if (overlay?.style.display === "block" && overlay.width && overlay.height) {
        ctx.drawImage(overlay, 0, 0, canvas.width, canvas.height);
      }
    }
    recordingFrame = requestAnimationFrame(paint);
  };
  try {
    recordingStream = canvas.captureStream(30);
    const type = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"]
      .find((t) => MediaRecorder.isTypeSupported(t));
    if (!type) throw new Error("WebM unavailable");
    const chunks = [];
    recorder = new MediaRecorder(recordingStream, { mimeType: type });
    recorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data); };
    recorder.onstop = () => {
      cancelAnimationFrame(recordingFrame);
      recordingStream?.getTracks().forEach((track) => track.stop());
      recordingStream = null;
      recorder = null;
      $("recordVideo").textContent = "Record annotated WebM";
      if (chunks.length) {
        const url = URL.createObjectURL(new Blob(chunks, { type: "video/webm" }));
        const a = document.createElement("a");
        a.href = url; a.download = "gaze-annotated.webm"; a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      }
    };
    recorder.start(1000);
    $("recordVideo").textContent = "Stop recording";
    paint();
    setStatus("Recording silent annotated video");
  } catch {
    recordingStream?.getTracks().forEach((track) => track.stop());
    recordingStream = null;
    recorder = null;
    setStatus("WebM recording could not start");
  }
});
window.addEventListener("beforeunload", () => {
  if (stream) stream.getTracks().forEach((track) => track.stop());
  if (objectUrl) URL.revokeObjectURL(objectUrl);
});
drawEye(null);
drawChart([]);
updateTime();
