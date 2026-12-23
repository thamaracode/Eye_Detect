import { LocalGpuGazePlayer } from "./live_tracker.js";

const tabWebcam = document.getElementById("tabWebcam");
const tabYoutube = document.getElementById("tabYoutube");
const tabUpload = document.getElementById("tabUpload");
const webcamPanel = document.getElementById("webcamPanel");
const webcamVideo = document.getElementById("webcamVideo");
const webcamCanvas = document.getElementById("webcamCanvas");
const startWebcamBtn = document.getElementById("startWebcamBtn");
const calibrateBtn = document.getElementById("calibrateBtn");
const clearHeatmapBtn = document.getElementById("clearHeatmapBtn");
const exportLiveJsonBtn = document.getElementById("exportLiveJsonBtn");
const exportLiveCsvBtn = document.getElementById("exportLiveCsvBtn");
const webcamStatusText = document.getElementById("webcamStatusText");
const calBadge = document.getElementById("calBadge");
const calibrationOverlay = document.getElementById("calibrationOverlay");
const calPrompt = document.getElementById("calPrompt");
const calDot = document.getElementById("calDot");
const youtubePanel = document.getElementById("youtubePanel");
const youtubeUrlInput = document.getElementById("youtubeUrlInput");
const loadYoutubeBtn = document.getElementById("loadYoutubeBtn");
const ytMetaCard = document.getElementById("ytMetaCard");
const ytThumb = document.getElementById("ytThumb");
const ytTitle = document.getElementById("ytTitle");
const ytChannel = document.getElementById("ytChannel");
const ytStartTime = document.getElementById("ytStartTime");
const ytDuration = document.getElementById("ytDuration");
const watchLiveBtn = document.getElementById("watchLiveBtn");
const renderYoutubeBtn = document.getElementById("renderYoutubeBtn");

const liveStreamCard = document.getElementById("liveStreamCard");
const liveVideoTitle = document.getElementById("liveVideoTitle");
const liveStreamImg = document.getElementById("liveStreamImg");
const liveLoadingOverlay = document.getElementById("liveLoadingOverlay");
const liveJumpTime = document.getElementById("liveJumpTime");
const liveJumpBtn = document.getElementById("liveJumpBtn");
const stopLiveBtn = document.getElementById("stopLiveBtn");

const uploadZone = document.getElementById("uploadZone");
const videoInput = document.getElementById("videoInput");
const browseBtn = document.getElementById("browseBtn");
const previewCard = document.getElementById("previewCard");
const previewVideo = document.getElementById("previewVideo");
const liveCanvas = document.getElementById("liveCanvas");
const liveLocalBtn = document.getElementById("liveLocalBtn");
const gpuStatusText = document.getElementById("gpuStatusText");
const selectedFileName = document.getElementById("selectedFileName");
const selectedFileSize = document.getElementById("selectedFileSize");
const changeFileBtn = document.getElementById("changeFileBtn");
const analyzeBtn = document.getElementById("analyzeBtn");

const processingCard = document.getElementById("processingCard");
const procTitle = document.getElementById("procTitle");
const procSubtitle = document.getElementById("procSubtitle");
const progressFill = document.getElementById("progressFill");
const progressFrames = document.getElementById("progressFrames");
const progressPct = document.getElementById("progressPct");

const resultCard = document.getElementById("resultCard");
const resultFileName = document.getElementById("resultFileName");
const outputVideo = document.getElementById("outputVideo");
const downloadBtn = document.getElementById("downloadBtn");
const downloadJsonBtn = document.getElementById("downloadJsonBtn");
const downloadCsvBtn = document.getElementById("downloadCsvBtn");
const newVideoBtn = document.getElementById("newVideoBtn");
const timelineBar = document.getElementById("timelineBar");
const zoneBreakdown = document.getElementById("zoneBreakdown");

const statPeople = document.getElementById("statPeople");
const statDetect = document.getElementById("statDetect");
const statLock = document.getElementById("statLock");
const statTime = document.getElementById("statTime");

const errorBanner = document.getElementById("errorBanner");
const errorText = document.getElementById("errorText");
const dismissErrorBtn = document.getElementById("dismissErrorBtn");

// Controls
const beamStyleEl = document.getElementById("beamStyle");
const maxFacesEl = document.getElementById("maxFaces");
const smoothingEl = document.getElementById("smoothing");
const eyeSensitivityEl = document.getElementById("eyeSensitivity");
const glowIntensityEl = document.getElementById("glowIntensity");
const maxDimensionEl = document.getElementById("maxDimension");
const showAllFacesEl = document.getElementById("showAllFaces");
const showEyeInsetEl = document.getElementById("showEyeInset");
const showHudEl = document.getElementById("showHud");
const showDepthRingsEl = document.getElementById("showDepthRings");
const showReticleEl = document.getElementById("showReticle");
const enableObjectsEl = document.getElementById("enableObjects");
const showHeatmapEl = document.getElementById("showHeatmap");

let selectedFile = null;
let previewObjectUrl = null;
let pollTimer = null;
let liveCheckTimer = null;
let activeMode = "upload";
let currentYoutubeMeta = null;
let localGpuPlayer = null;
let localLiveActive = false;
let webcamStream = null;
let webcamGpuPlayer = null;
let calStep = -1;
let calSamples = [];

const CAL_POINTS = [
  { xPct: 50, yPct: 50, expYaw: 0, expPitch: 0, name: "Center" },
  { xPct: 14, yPct: 18, expYaw: -18, expPitch: 12, name: "Top-Left" },
  { xPct: 86, yPct: 18, expYaw: 18, expPitch: 12, name: "Top-Right" },
  { xPct: 86, yPct: 82, expYaw: 18, expPitch: -12, name: "Bottom-Right" },
  { xPct: 14, yPct: 82, expYaw: -18, expPitch: -12, name: "Bottom-Left" },
];

function getLiveConfig() {
  return {
    beamStyle: beamStyleEl.value,
    maxFaces: parseInt(maxFacesEl.value, 10) || 10,
    smoothing: parseFloat(smoothingEl.value) || 0.55,
    eyeSensitivity: parseFloat(eyeSensitivityEl.value) || 1.15,
    glowIntensity: parseFloat(glowIntensityEl.value) || 0.9,
    showAllFaces: showAllFacesEl.checked,
    showEyeInset: showEyeInsetEl.checked,
    showHud: showHudEl.checked,
    showDepthRings: showDepthRingsEl.checked,
    showReticle: showReticleEl.checked,
    enableObjects: enableObjectsEl.checked,
    showHeatmap: showHeatmapEl.checked,
  };
}

function stopWebcam() {
  if (webcamGpuPlayer) webcamGpuPlayer.stop();
  if (webcamStream) {
    webcamStream.getTracks().forEach((t) => t.stop());
    webcamStream = null;
  }
  webcamVideo.srcObject = null;
  calibrationOverlay.classList.add("hidden");
  startWebcamBtn.textContent = "Start Webcam";
  calibrateBtn.disabled = true;
  clearHeatmapBtn.disabled = true;
  webcamStatusText.textContent = "Webcam stopped";
}

function triggerDownload(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function stopLocalGpuPlayer() {
  if (localGpuPlayer) {
    localGpuPlayer.stop();
  }
  localLiveActive = false;
  liveLocalBtn.textContent = "⚡ Play Live (GPU + Audio)";
  gpuStatusText.textContent = "Ready · Instant GPU tracking or HQ MP4 export";
}

function parseTimeToSec(str) {
  const s = (str || "").trim();
  if (!s) return 0;
  const parts = s.split(":").map((p) => parseFloat(p));
  if (parts.some((n) => Number.isNaN(n))) return 0;
  if (parts.length === 1) return Math.max(0, parts[0]);
  if (parts.length === 2) return Math.max(0, parts[0] * 60 + parts[1]);
  return Math.max(0, parts[0] * 3600 + parts[1] * 60 + parts[2]);
}

function formatDuration(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  return h > 0
    ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`
    : `${m}:${String(r).padStart(2, "0")}`;
}

function stopLiveStream() {
  if (liveCheckTimer) {
    clearInterval(liveCheckTimer);
    liveCheckTimer = null;
  }
  liveStreamImg.removeAttribute("src");
  liveStreamCard.classList.add("hidden");
}

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function showError(msg) {
  errorText.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function hideError() {
  errorBanner.classList.add("hidden");
}

function showView(view) {
  if (view !== "live") stopLiveStream();
  if (view !== "preview") stopLocalGpuPlayer();
  if (view !== "webcam") stopWebcam();
  webcamPanel.classList.toggle("hidden", view !== "webcam");
  youtubePanel.classList.toggle("hidden", view !== "youtube");
  liveStreamCard.classList.toggle("hidden", view !== "live");
  uploadZone.classList.toggle("hidden", view !== "upload");
  previewCard.classList.toggle("hidden", view !== "preview");
  processingCard.classList.toggle("hidden", view !== "processing");
  resultCard.classList.toggle("hidden", view !== "result");
}

function setMode(mode) {
  activeMode = mode;
  hideError();
  tabWebcam.classList.toggle("active", mode === "webcam");
  tabYoutube.classList.toggle("active", mode === "youtube");
  tabUpload.classList.toggle("active", mode === "upload");
  if (mode === "webcam") {
    showView("webcam");
  } else if (mode === "youtube") {
    showView("youtube");
  } else {
    showView(selectedFile ? "preview" : "upload");
  }
}

tabWebcam.addEventListener("click", () => setMode("webcam"));
tabYoutube.addEventListener("click", () => setMode("youtube"));
tabUpload.addEventListener("click", () => setMode("upload"));

// Live Webcam + 5-Point Planar Calibration + Export
startWebcamBtn.addEventListener("click", async () => {
  if (webcamStream) {
    stopWebcam();
    return;
  }
  hideError();
  startWebcamBtn.disabled = true;
  startWebcamBtn.textContent = "Starting…";
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    webcamVideo.srcObject = webcamStream;
    await webcamVideo.play();
    if (!webcamGpuPlayer) {
      webcamGpuPlayer = new LocalGpuGazePlayer(
        webcamVideo,
        webcamCanvas,
        getLiveConfig,
        (msg) => { webcamStatusText.textContent = msg; }
      );
    }
    webcamGpuPlayer.resetSession();
    await webcamGpuPlayer.start();
    startWebcamBtn.textContent = "Stop Webcam";
    calibrateBtn.disabled = false;
    clearHeatmapBtn.disabled = false;
    exportLiveJsonBtn.disabled = false;
    exportLiveCsvBtn.disabled = false;
  } catch (err) {
    showError(err.message || "Could not access webcam.");
    stopWebcam();
  } finally {
    startWebcamBtn.disabled = false;
  }
});

function showCalPoint(idx) {
  const pt = CAL_POINTS[idx];
  calPrompt.textContent = `Look directly at the ${pt.name} dot and click it (${idx + 1} / ${CAL_POINTS.length})`;
  calDot.style.left = `${pt.xPct}%`;
  calDot.style.top = `${pt.yPct}%`;
}

calibrateBtn.addEventListener("click", () => {
  if (!webcamGpuPlayer || !webcamStream) return;
  calStep = 0;
  calSamples = [];
  calibrationOverlay.classList.remove("hidden");
  showCalPoint(0);
});

calDot.addEventListener("click", () => {
  if (!webcamGpuPlayer || calStep < 0) return;
  const raw = webcamGpuPlayer.getLatestRawAngles();
  if (!raw) {
    calPrompt.textContent = "No face detected — look at the dot and click again";
    return;
  }
  const pt = CAL_POINTS[calStep];
  calSamples.push({ rawYaw: raw.yaw, rawPitch: raw.pitch, expYaw: pt.expYaw, expPitch: pt.expPitch });
  calStep++;

  if (calStep < CAL_POINTS.length) {
    showCalPoint(calStep);
    return;
  }

  // Solve planar bias & scale calibration + compute residual error
  const center = calSamples[0];
  const yawBias = center.rawYaw;
  const pitchBias = center.rawPitch;

  let yNum = 0, yDen = 0, pNum = 0, pDen = 0;
  for (let i = 1; i < calSamples.length; i++) {
    const dy = calSamples[i].rawYaw - yawBias;
    const dp = calSamples[i].rawPitch - pitchBias;
    yNum += dy * calSamples[i].expYaw;
    yDen += dy * dy;
    pNum += dp * calSamples[i].expPitch;
    pDen += dp * dp;
  }
  const yawGain = yDen > 4 ? Math.max(0.5, Math.min(2.2, yNum / yDen)) : 1.0;
  const pitchGain = pDen > 4 ? Math.max(0.5, Math.min(2.2, pNum / pDen)) : 1.0;

  let errSum = 0;
  for (const s of calSamples) {
    const py = (s.rawYaw - yawBias) * yawGain;
    const pp = (s.rawPitch - pitchBias) * pitchGain;
    errSum += Math.hypot(py - s.expYaw, pp - s.expPitch);
  }
  const residualDeg = Number((errSum / calSamples.length).toFixed(1));
  const quality = residualDeg <= 4.5 ? "HIGH" : residualDeg <= 8.5 ? "MEDIUM" : "LOW";

  webcamGpuPlayer.setCalibration({
    active: true,
    yawBias: Number(yawBias.toFixed(2)),
    pitchBias: Number(pitchBias.toFixed(2)),
    yawGain: Number(yawGain.toFixed(2)),
    pitchGain: Number(pitchGain.toFixed(2)),
    residualDeg,
    quality,
  });

  calBadge.textContent = `Calibrated · ±${residualDeg}° (${quality})`;
  calBadge.classList.add("good");
  calibrationOverlay.classList.add("hidden");
  calStep = -1;
});

clearHeatmapBtn.addEventListener("click", () => {
  if (webcamGpuPlayer) webcamGpuPlayer.clearHeatmap();
});

exportLiveJsonBtn.addEventListener("click", () => {
  if (!webcamGpuPlayer) return;
  const payload = webcamGpuPlayer.exportSessionJson("webcam_live");
  triggerDownload("gaze3d_webcam_session.json", JSON.stringify(payload, null, 2), "application/json");
});

exportLiveCsvBtn.addEventListener("click", () => {
  if (!webcamGpuPlayer) return;
  triggerDownload("gaze3d_webcam_session.csv", webcamGpuPlayer.exportSessionCsv(), "text/csv");
});

function bindSlider(input, labelId, fmt) {
  const label = document.getElementById(labelId);
  const update = () => { label.textContent = fmt(input.value); };
  input.addEventListener("input", update);
  update();
}

bindSlider(maxFacesEl, "valMaxFaces", (v) => v);
bindSlider(smoothingEl, "valSmoothing", (v) => `${Math.round(parseFloat(v) * 100)}%`);
bindSlider(eyeSensitivityEl, "valSensitivity", (v) => `${parseFloat(v).toFixed(1)}×`);
bindSlider(glowIntensityEl, "valGlow", (v) => `${parseFloat(v).toFixed(1)}×`);

function handleFileSelection(file) {
  if (!file) return;
  hideError();
  stopLocalGpuPlayer();
  selectedFile = file;
  selectedFileName.textContent = file.name;
  selectedFileSize.textContent = formatBytes(file.size);

  if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
  previewObjectUrl = URL.createObjectURL(file);
  previewVideo.src = previewObjectUrl;
  showView("preview");
}

liveLocalBtn.addEventListener("click", async () => {
  if (localLiveActive) {
    stopLocalGpuPlayer();
    previewVideo.pause();
    return;
  }
  hideError();
  liveLocalBtn.disabled = true;
  liveLocalBtn.textContent = "Loading GPU Tracker…";
  try {
    if (!localGpuPlayer) {
      localGpuPlayer = new LocalGpuGazePlayer(
        previewVideo,
        liveCanvas,
        getLiveConfig,
        (msg) => { gpuStatusText.textContent = msg; }
      );
    }
    await localGpuPlayer.start();
    localLiveActive = true;
    liveLocalBtn.textContent = "⏹ Stop Live Tracker";
  } catch (err) {
    showError(err.message || "Could not start browser GPU eye tracker.");
    stopLocalGpuPlayer();
  } finally {
    liveLocalBtn.disabled = false;
  }
});

browseBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  videoInput.click();
});

uploadZone.addEventListener("click", () => videoInput.click());

videoInput.addEventListener("change", () => {
  if (videoInput.files && videoInput.files[0]) {
    handleFileSelection(videoInput.files[0]);
  }
});

uploadZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadZone.classList.add("drag-over");
});

uploadZone.addEventListener("dragleave", () => {
  uploadZone.classList.remove("drag-over");
});

uploadZone.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadZone.classList.remove("drag-over");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    handleFileSelection(e.dataTransfer.files[0]);
  }
});

changeFileBtn.addEventListener("click", () => {
  videoInput.value = "";
  videoInput.click();
});

newVideoBtn.addEventListener("click", () => {
  outputVideo.pause();
  outputVideo.removeAttribute("src");
  selectedFile = null;
  videoInput.value = "";
  showView(activeMode === "youtube" ? "youtube" : "upload");
});

// YouTube Metadata Fetch
async function loadYoutubeVideo() {
  const url = youtubeUrlInput.value.trim();
  if (!url) {
    showError("Paste a YouTube video link first.");
    return;
  }
  hideError();
  loadYoutubeBtn.disabled = true;
  loadYoutubeBtn.textContent = "Loading…";
  try {
    const res = await fetch(`/api/youtube/info?url=${encodeURIComponent(url)}`);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || "Could not load YouTube video.");
    currentYoutubeMeta = data;
    ytThumb.src = data.thumbnail || "";
    ytTitle.textContent = data.title || "YouTube Video";
    ytChannel.textContent = `${data.uploader || "YouTube"} · Duration ${formatDuration(data.duration)}`;
    ytMetaCard.classList.remove("hidden");
  } catch (err) {
    showError(err.message || "Failed to load YouTube metadata.");
  } finally {
    loadYoutubeBtn.disabled = false;
    loadYoutubeBtn.textContent = "Load Video";
  }
}

loadYoutubeBtn.addEventListener("click", loadYoutubeVideo);
youtubeUrlInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") loadYoutubeVideo();
});

function startLiveStream(startSec) {
  const url = youtubeUrlInput.value.trim();
  if (!url) return;
  hideError();
  const params = new URLSearchParams({
    url,
    start_sec: String(startSec),
    beam_style: beamStyleEl.value,
    max_faces: maxFacesEl.value,
    smoothing: smoothingEl.value,
    eye_sensitivity: eyeSensitivityEl.value,
    glow_intensity: glowIntensityEl.value,
    show_all_faces: showAllFacesEl.checked ? "true" : "false",
    show_eye_inset: showEyeInsetEl.checked ? "true" : "false",
    show_hud: showHudEl.checked ? "true" : "false",
    show_depth_rings: showDepthRingsEl.checked ? "true" : "false",
    show_reticle: showReticleEl.checked ? "true" : "false",
    _t: String(Date.now()),
  });

  liveVideoTitle.textContent = currentYoutubeMeta?.title || "YouTube Live 3D Gaze";
  liveJumpTime.value = formatDuration(startSec);
  liveLoadingOverlay.classList.remove("hidden");
  showView("live");

  const hideLoading = () => {
    liveLoadingOverlay.classList.add("hidden");
    if (liveCheckTimer) {
      clearInterval(liveCheckTimer);
      liveCheckTimer = null;
    }
  };
  liveStreamImg.onload = hideLoading;
  liveStreamImg.onerror = hideLoading;
  liveStreamImg.src = `/api/youtube/live?${params.toString()}`;

  // Failsafe for Chromium MJPEG streams where onload may not fire on multipart
  liveCheckTimer = setInterval(() => {
    if (liveStreamImg.naturalWidth > 0) hideLoading();
  }, 200);
}

watchLiveBtn.addEventListener("click", () => {
  startLiveStream(parseTimeToSec(ytStartTime.value));
});

liveJumpBtn.addEventListener("click", () => {
  startLiveStream(parseTimeToSec(liveJumpTime.value));
});

stopLiveBtn.addEventListener("click", () => {
  showView("youtube");
});

renderYoutubeBtn.addEventListener("click", async () => {
  const url = youtubeUrlInput.value.trim();
  if (!url) return;
  hideError();

  const form = new FormData();
  form.append("url", url);
  form.append("start_sec", String(parseTimeToSec(ytStartTime.value)));
  form.append("duration_sec", ytDuration.value);
  form.append("beam_style", beamStyleEl.value);
  form.append("max_faces", maxFacesEl.value);
  form.append("smoothing", smoothingEl.value);
  form.append("eye_sensitivity", eyeSensitivityEl.value);
  form.append("glow_intensity", glowIntensityEl.value);
  form.append("max_dimension", maxDimensionEl.value);
  form.append("show_all_faces", showAllFacesEl.checked ? "true" : "false");
  form.append("show_eye_inset", showEyeInsetEl.checked ? "true" : "false");
  form.append("show_hud", showHudEl.checked ? "true" : "false");
  form.append("show_depth_rings", showDepthRingsEl.checked ? "true" : "false");
  form.append("show_reticle", showReticleEl.checked ? "true" : "false");
  form.append("enable_objects", enableObjectsEl.checked ? "true" : "false");
  form.append("show_heatmap", showHeatmapEl.checked ? "true" : "false");

  progressFill.style.width = "2%";
  progressPct.textContent = "0%";
  progressFrames.textContent = "Fetching YouTube stream…";
  procTitle.textContent = "Downloading YouTube Clip…";
  procSubtitle.textContent = currentYoutubeMeta?.title || url;
  showView("processing");

  try {
    const res = await fetch("/api/youtube/analyze", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `YouTube job failed (${res.status})`);
    }
    const { job_id } = await res.json();
    pollJob(job_id);
  } catch (err) {
    showView("youtube");
    showError(err.message || "Failed to process YouTube video.");
  }
});

dismissErrorBtn.addEventListener("click", hideError);

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  hideError();
  previewVideo.pause();

  const form = new FormData();
  form.append("file", selectedFile);
  form.append("beam_style", beamStyleEl.value);
  form.append("max_faces", maxFacesEl.value);
  form.append("smoothing", smoothingEl.value);
  form.append("eye_sensitivity", eyeSensitivityEl.value);
  form.append("glow_intensity", glowIntensityEl.value);
  form.append("max_dimension", maxDimensionEl.value);
  form.append("show_all_faces", showAllFacesEl.checked ? "true" : "false");
  form.append("show_eye_inset", showEyeInsetEl.checked ? "true" : "false");
  form.append("show_hud", showHudEl.checked ? "true" : "false");
  form.append("show_depth_rings", showDepthRingsEl.checked ? "true" : "false");
  form.append("show_reticle", showReticleEl.checked ? "true" : "false");
  form.append("enable_objects", enableObjectsEl.checked ? "true" : "false");
  form.append("show_heatmap", showHeatmapEl.checked ? "true" : "false");

  progressFill.style.width = "2%";
  progressPct.textContent = "0%";
  progressFrames.textContent = "Uploading video…";
  procTitle.textContent = "Uploading & Initializing 3D Gaze Tracker…";
  procSubtitle.textContent = selectedFile.name;
  showView("processing");

  try {
    const res = await fetch("/api/analyze", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Upload failed (${res.status})`);
    }
    const { job_id } = await res.json();
    pollJob(job_id);
  } catch (err) {
    showView("preview");
    showError(err.message || "Failed to start analysis.");
  }
});

function pollJob(jobId) {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    try {
      const res = await fetch(`/api/jobs/${jobId}`);
      if (!res.ok) throw new Error("Lost connection to processing job.");
      const data = await res.json();

      if (data.status === "failed") {
        clearInterval(pollTimer);
        showView("preview");
        showError(data.error || "Video processing failed.");
        return;
      }

      const pct = Math.max(2, Math.min(100, data.progress || 0));
      progressFill.style.width = `${pct}%`;
      progressPct.textContent = `${pct.toFixed(0)}%`;

      if (data.stage === "downloading") {
        procTitle.textContent = "Downloading YouTube Video Clip…";
        procSubtitle.textContent = "Fetching video & audio via yt-dlp";
      } else if (data.stage === "encoding") {
        procTitle.textContent = "Encoding H.264 Video & Muxing Audio…";
        procSubtitle.textContent = "Finalizing browser-ready MP4";
      } else {
        procTitle.textContent = "Analyzing Eye Movements Frame-by-Frame…";
        procSubtitle.textContent = "Estimating 3D head pose, iris gaze vectors & target intersections";
      }
      progressFrames.textContent = data.total_frames
        ? `Frame ${data.frame} / ${data.total_frames}`
        : "Reading frames…";

      if (data.status === "completed") {
        clearInterval(pollTimer);
        renderResults(data);
      }
    } catch (err) {
      clearInterval(pollTimer);
      showView("preview");
      showError(err.message || "Error polling job status.");
    }
  }, 600);
}

function renderResults(data) {
  const stats = data.stats || {};
  resultFileName.textContent = `${data.filename.replace(/\.[^.]+$/, "")}_gaze3d.mp4`;
  outputVideo.src = `${data.video_url}?t=${Date.now()}`;
  downloadBtn.href = data.download_url;
  if (data.json_url) {
    downloadJsonBtn.href = data.json_url;
    downloadJsonBtn.classList.remove("hidden");
  }
  if (data.csv_url) {
    downloadCsvBtn.href = data.csv_url;
    downloadCsvBtn.classList.remove("hidden");
  }

  statPeople.textContent = stats.unique_people ?? "0";
  statDetect.textContent = `${stats.face_detection_rate ?? 0}%`;
  statLock.textContent = `${stats.person_lock_rate ?? 0}%`;
  statTime.textContent = `${stats.processing_sec ?? 0}s`;

  // Render interactive timeline (cap to ~120 buckets for clean visual bars)
  timelineBar.innerHTML = "";
  const tl = stats.timeline || [];
  const step = Math.max(1, Math.ceil(tl.length / 120));
  for (let i = 0; i < tl.length; i += step) {
    const sample = tl[i];
    const seg = document.createElement("div");
    const hasHit = sample.faces && sample.faces.some((f) => f.hit);
    const hasFace = sample.faces && sample.faces.length > 0;
    seg.className = `timeline-seg ${hasHit ? "hit" : hasFace ? "scan" : "empty"}`;
    const zones = (sample.faces || []).map((f) => `P${f.id}: ${f.zone}`).join(" | ") || "No face";
    seg.title = `${sample.t}s — ${zones}`;
    seg.addEventListener("click", () => {
      outputVideo.currentTime = sample.t;
      outputVideo.play().catch(() => {});
    });
    timelineBar.appendChild(seg);
  }

  // Render target zone distribution
  zoneBreakdown.innerHTML = "";
  (stats.zone_breakdown || []).forEach((item) => {
    const row = document.createElement("div");
    row.className = "zone-row";
    row.innerHTML = `
      <span class="mono">${item.zone}</span>
      <div class="zone-bar-bg"><div class="zone-bar-fill" style="width:${item.percent}%"></div></div>
      <span class="mono" style="text-align:right">${item.percent}%</span>
    `;
    zoneBreakdown.appendChild(row);
  });

  showView("result");
}
