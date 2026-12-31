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
const speedToggleBtn = document.getElementById("speedToggleBtn");
const eyeDetailCanvas = document.getElementById("eyeDetailCanvas");
const eyeCurveCanvas = document.getElementById("eyeCurveCanvas");
const inspectorSubject = document.getElementById("inspectorSubject");
const stepBackBtn = document.getElementById("stepBackBtn");
const playPauseBtn = document.getElementById("playPauseBtn");
const stepFwdBtn = document.getElementById("stepFwdBtn");
const astraTimeLabel = document.getElementById("astraTimeLabel");
const astraFrameLabel = document.getElementById("astraFrameLabel");
const filmstripScrubber = document.getElementById("filmstripScrubber");
const filmstripThumbs = document.getElementById("filmstripThumbs");
const filmstripPlayhead = document.getElementById("filmstripPlayhead");
const downloadBtn = document.getElementById("downloadBtn");
const downloadJsonBtn = document.getElementById("downloadJsonBtn");
const downloadCsvBtn = document.getElementById("downloadCsvBtn");
const newVideoBtn = document.getElementById("newVideoBtn");
const timelineBar = document.getElementById("timelineBar");
const zoneBreakdown = document.getElementById("zoneBreakdown");
const bodyLangSection = document.getElementById("bodyLangSection");
const liveBehaviorState = document.getElementById("liveBehaviorState");
const liveBehaviorConf = document.getElementById("liveBehaviorConf");
const liveBehaviorText = document.getElementById("liveBehaviorText");
const liveBehaviorCues = document.getElementById("liveBehaviorCues");
const bodyLangSubjects = document.getElementById("bodyLangSubjects");
const bodyLangDisclaimer = document.getElementById("bodyLangDisclaimer");
const micLangSelect = document.getElementById("micLangSelect");
const speakerSelect = document.getElementById("speakerSelect");
const startMicBtn = document.getElementById("startMicBtn");
const analyzeIntelBtn = document.getElementById("analyzeIntelBtn");
const micStatusLabel = document.getElementById("micStatusLabel");
const transcriptLog = document.getElementById("transcriptLog");
const manualTurnInput = document.getElementById("manualTurnInput");
const addTurnBtn = document.getElementById("addTurnBtn");
const convStatsBadge = document.getElementById("convStatsBadge");
const intelFindingsList = document.getElementById("intelFindingsList");
const sessionConsentCheck = document.getElementById("sessionConsentCheck");
const saveSessionBtn = document.getElementById("saveSessionBtn");
const refreshSessionsBtn = document.getElementById("refreshSessionsBtn");
const savedSessionsList = document.getElementById("savedSessionsList");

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
const analysisRateEl = document.getElementById("analysisRate");
const showAllFacesEl = document.getElementById("showAllFaces");
const showEyeInsetEl = document.getElementById("showEyeInset");
const showHudEl = document.getElementById("showHud");
const showDepthRingsEl = document.getElementById("showDepthRings");
const showReticleEl = document.getElementById("showReticle");
const enableObjectsEl = document.getElementById("enableObjects");
const showHeatmapEl = document.getElementById("showHeatmap");
const showXrayEl = document.getElementById("showXray");

let selectedFile = null;
let previewObjectUrl = null;
let pollTimer = null;
let liveCheckTimer = null;
let liveStreamController = null;
let liveFrameUrl = null;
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
    smoothing: Number.isFinite(parseFloat(smoothingEl.value)) ? parseFloat(smoothingEl.value) : 0.55,
    eyeSensitivity: parseFloat(eyeSensitivityEl.value) || 1.15,
    glowIntensity: parseFloat(glowIntensityEl.value) || 0.9,
    showAllFaces: showAllFacesEl.checked,
    showEyeInset: showEyeInsetEl.checked,
    showHud: showHudEl.checked,
    showDepthRings: showDepthRingsEl.checked,
    showReticle: showReticleEl.checked,
    enableObjects: enableObjectsEl.checked,
    showHeatmap: showHeatmapEl.checked,
    showXray: showXrayEl ? showXrayEl.checked : false,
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
  if (liveStreamController) {
    liveStreamController.abort();
    liveStreamController = null;
  }
  liveStreamImg.onload = null;
  liveStreamImg.onerror = null;
  if (liveFrameUrl) {
    URL.revokeObjectURL(liveFrameUrl);
    liveFrameUrl = null;
  }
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

// --- Conversation Intelligence, Live Microphone & SQLite Sessions ---
let speechRec = null;
let micActive = false;
let sessionStartMs = Date.now();
let transcriptTurns = [];
let latestIntelResult = null;

function renderTranscript() {
  if (!transcriptTurns.length) {
    transcriptLog.textContent = "Start Live Mic (or type a statement below) to record conversation turns…";
    return;
  }
  transcriptLog.innerHTML = transcriptTurns
    .map((t) => `<div><span style="color:var(--gold)">[${t.start_sec.toFixed(1)}s ${t.speaker}]</span> ${t.text}</div>`)
    .join("");
  transcriptLog.scrollTop = transcriptLog.scrollHeight;
}

function appendTurn(text) {
  const clean = (text || "").trim();
  if (!clean) return;
  const nowSec = Math.max(0, (Date.now() - sessionStartMs) / 1000);
  const estDur = Math.max(0.8, clean.split(/\s+/).length * 0.35);
  transcriptTurns.push({
    speaker: speakerSelect.value || "Speaker A",
    text: clean,
    start_sec: Number(Math.max(0, nowSec - estDur).toFixed(2)),
    end_sec: Number(nowSec.toFixed(2)),
    language: micLangSelect.value,
  });
  renderTranscript();
}

addTurnBtn.addEventListener("click", () => {
  appendTurn(manualTurnInput.value);
  manualTurnInput.value = "";
});
manualTurnInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    appendTurn(manualTurnInput.value);
    manualTurnInput.value = "";
  }
});

startMicBtn.addEventListener("click", () => {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    showError("Live browser Speech Recognition requires Chrome or Edge. You can still type transcript turns manually below.");
    return;
  }
  if (micActive && speechRec) {
    micActive = false;
    speechRec.stop();
    startMicBtn.textContent = "🎤 Start Live Mic";
    micStatusLabel.textContent = "Mic stopped";
    return;
  }
  if (!transcriptTurns.length) sessionStartMs = Date.now();
  speechRec = new SpeechRecognition();
  speechRec.lang = micLangSelect.value || "en-US";
  speechRec.continuous = true;
  speechRec.interimResults = false;
  speechRec.onresult = (ev) => {
    for (let i = ev.resultIndex; i < ev.results.length; i++) {
      if (ev.results[i].isFinal) {
        appendTurn(ev.results[i][0].transcript);
      }
    }
  };
  speechRec.onerror = (ev) => {
    micStatusLabel.textContent = `Mic: ${ev.error}`;
  };
  speechRec.onend = () => {
    if (micActive) {
      try { speechRec.start(); } catch {}
    }
  };
  micActive = true;
  speechRec.start();
  startMicBtn.textContent = "⏹ Stop Live Mic";
  micStatusLabel.textContent = `Listening (${speechRec.lang})…`;
});

analyzeIntelBtn.addEventListener("click", async () => {
  hideError();
  const events = webcamGpuPlayer ? webcamGpuPlayer.exportSessionJson("webcam_live").events : [];
  try {
    const res = await fetch("/api/intelligence/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ transcript: transcriptTurns, events }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Intelligence analysis failed.");
    latestIntelResult = data;
    const m = data.conversation?.metrics || {};
    convStatsBadge.textContent = `${m.total_turns || 0} turns · ${m.avg_wpm || 0} WPM · ${m.questions_count || 0} Qs · ${m.long_pauses_count || 0} pauses`;
    const findings = data.conversation?.findings || [];
    intelFindingsList.innerHTML = findings
      .map((f) => {
        const quotes = (f.evidence || [])
          .map((e) => `<div class="mono" style="font-size:0.7rem;color:var(--muted);margin-top:3px">[${e.t_sec}s] "${e.quote}"</div>`)
          .join("");
        return `<div class="finding-item cat-${f.category}"><strong>[${f.category}] ${f.category_label}</strong><div style="margin-top:3px">${f.summary}</div>${quotes}</div>`;
      })
      .join("");
  } catch (err) {
    showError(err.message || "Failed to analyze conversation intelligence.");
  }
});

sessionConsentCheck.addEventListener("change", () => {
  saveSessionBtn.disabled = !sessionConsentCheck.checked;
});

async function loadSavedSessions() {
  try {
    const res = await fetch("/api/sessions");
    const data = await res.json();
    const list = data.sessions || [];
    if (!list.length) {
      savedSessionsList.innerHTML = `<span class="hint">No saved sessions yet.</span>`;
      return;
    }
    savedSessionsList.innerHTML = list
      .map((s) => `
        <div class="session-row">
          <div>
            <strong>${s.title}</strong>
            <span class="mono hint"> · ${s.transcript_turns} turns · ${s.findings_count} findings · ${s.duration_sec}s</span>
          </div>
          <button type="button" class="btn btn-danger btn-sm del-sess-btn" data-id="${s.session_id}">Delete</button>
        </div>
      `)
      .join("");
    savedSessionsList.querySelectorAll(".del-sess-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch(`/api/sessions/${btn.dataset.id}`, { method: "DELETE" });
        loadSavedSessions();
      });
    });
  } catch {}
}

saveSessionBtn.addEventListener("click", async () => {
  if (!sessionConsentCheck.checked) return;
  const liveExport = webcamGpuPlayer ? webcamGpuPlayer.exportSessionJson("webcam_live") : { events: [], summary: {} };
  const dur = transcriptTurns.length ? transcriptTurns[transcriptTurns.length - 1].end_sec : 0;
  try {
    const res = await fetch("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: `Live Session ${new Date().toLocaleTimeString()}`,
        source: "webcam_mic_live",
        duration_sec: dur,
        consent_given: true,
        summary: { ...(liveExport.summary || {}), conversation: latestIntelResult?.conversation?.metrics || {} },
        transcript: transcriptTurns,
        findings: latestIntelResult?.conversation?.findings || [],
        events: liveExport.events || [],
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Failed to save session.");
    }
    loadSavedSessions();
  } catch (err) {
    showError(err.message);
  }
});

refreshSessionsBtn.addEventListener("click", loadSavedSessions);
loadSavedSessions();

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
    enable_objects: enableObjectsEl.checked ? "true" : "false",
    show_heatmap: showHeatmapEl.checked ? "true" : "false",
    _t: String(Date.now()),
  });

  liveVideoTitle.textContent = currentYoutubeMeta?.title || "YouTube Live 3D Gaze";
  liveJumpTime.value = formatDuration(startSec);
  liveLoadingOverlay.classList.remove("hidden");
  showView("live");

  if (liveStreamController) liveStreamController.abort();
  const controller = new AbortController();
  liveStreamController = controller;
  readLiveFrames(`/api/youtube/live?${params.toString()}`, controller);
}

async function readLiveFrames(url, controller) {
  const decoder = new TextDecoder();
  let buffer = new Uint8Array(0);
  try {
    const response = await fetch(url, { signal: controller.signal, cache: "no-store" });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(typeof body.detail === "string" ? body.detail : `Live stream failed (HTTP ${response.status}).`);
    }
    if (!response.body) throw new Error("Streaming is unavailable in this browser.");
    const reader = response.body.getReader();
    let received = false;
    while (!controller.signal.aborted) {
      const { value, done } = await reader.read();
      if (done) break;
      const joined = new Uint8Array(buffer.length + value.length);
      joined.set(buffer);
      joined.set(value, buffer.length);
      buffer = joined;
      while (true) {
        let headerEnd = -1;
        for (let i = 0; i + 3 < buffer.length; i++) {
          if (buffer[i] === 13 && buffer[i+1] === 10 && buffer[i+2] === 13 && buffer[i+3] === 10) {
            headerEnd = i; break;
          }
        }
        if (headerEnd < 0) break;
        const header = decoder.decode(buffer.subarray(0, headerEnd));
        const match = /Content-Length:\s*(\d+)/i.exec(header);
        if (!match) throw new Error("The live stream returned an invalid frame.");
        const length = Number(match[1]);
        if (length <= 0 || length > 20000000) throw new Error("The live stream returned an invalid frame size.");
        const end = headerEnd + 4 + length;
        if (buffer.length < end) break;
        const frame = new Blob([buffer.slice(headerEnd + 4, end)], { type: "image/jpeg" });
        const previous = liveFrameUrl;
        liveFrameUrl = URL.createObjectURL(frame);
        liveStreamImg.src = liveFrameUrl;
        if (previous) URL.revokeObjectURL(previous);
        liveLoadingOverlay.classList.add("hidden");
        received = true;
        buffer = buffer.subarray(end);
      }
      if (buffer.length > 21000000) throw new Error("The live stream frame exceeded the size limit.");
    }
    if (!received && !controller.signal.aborted) throw new Error("The stream ended before a frame was received.");
  } catch (err) {
    if (!controller.signal.aborted && liveStreamController === controller) {
      liveLoadingOverlay.classList.add("hidden");
      showError(err.message || "Could not open the live stream.");
    }
  }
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
  form.append("inference_fps", analysisRateEl.value);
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
  form.append("inference_fps", analysisRateEl.value);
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

let currentResultStats = null;
let astraRafId = null;
let slowMoActive = false;

function stopAstraInspector() {
  if (astraRafId) {
    cancelAnimationFrame(astraRafId);
    astraRafId = null;
  }
}

function getTimelineSampleAt(tSec) {
  const tl = currentResultStats?.timeline;
  if (!tl || !tl.length) return null;
  let lo = 0, hi = tl.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (tl[mid].t < tSec) lo = mid + 1;
    else hi = mid;
  }
  return lo > 0 && tSec - tl[lo - 1].t < tl[lo].t - tSec ? tl[lo - 1] : tl[lo];
}

function inspectorFace(sample) {
  const faces = sample?.faces || [];
  const id = inspectorSubject.value;
  return id === "auto" ? faces[0] : faces.find((f) => String(f.id) === id);
}

function drawAstraEyeDetail(sample) {
  if (!eyeDetailCanvas || outputVideo.readyState < 2 || !outputVideo.videoWidth) return;
  const ctx = eyeDetailCanvas.getContext("2d");
  const cw = eyeDetailCanvas.width, ch = eyeDetailCanvas.height;
  ctx.fillStyle = "#11141a";
  ctx.fillRect(0, 0, cw, ch);

  const primary = inspectorFace(sample);
  if (!primary || !primary.eye_crop) return;

  const vw = outputVideo.videoWidth, vh = outputVideo.videoHeight;
  const [nx1, ny1, nx2, ny2] = primary.eye_crop;
  const sx = Math.max(0, nx1 * vw);
  const sy = Math.max(0, ny1 * vh);
  const sw = Math.max(16, (nx2 - nx1) * vw);
  const sh = Math.max(10, (ny2 - ny1) * vh);
  ctx.drawImage(outputVideo, sx, sy, sw, sh, 0, 0, cw, ch);

  // Two crisp tiny white reference triangles above & below the eye (matching Astra 6.3)
  const cx = cw * 0.5, cy = ch * 0.5;
  ctx.fillStyle = "#ffffff";
  ctx.beginPath();
  ctx.moveTo(cx, cy - 12); ctx.lineTo(cx - 5, cy - 18); ctx.lineTo(cx + 5, cy - 18); ctx.closePath();
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(cx, cy + 12); ctx.lineTo(cx - 5, cy + 18); ctx.lineTo(cx + 5, cy + 18); ctx.closePath();
  ctx.fill();
}

let inspectorChartCache = null;

function drawAstraMovementChart(curSec) {
  const ctx = eyeCurveCanvas.getContext("2d");
  const w = eyeCurveCanvas.width, h = eyeCurveCanvas.height;
  const dur = Math.max(0.01, currentResultStats?.duration_sec || outputVideo.duration || 1);
  const padL = 10, padR = 10, padT = 14, padB = 14;
  const gw = w - padL - padR, gh = h - padT - padB;
  const mapX = (t) => padL + Math.max(0, Math.min(1, t / dur)) * gw;
  const mapY = (v) => padT + (0.5 - Math.max(-45, Math.min(45, v)) / 95) * gh;
  if (!inspectorChartCache || inspectorChartCache.stats !== currentResultStats ||
      inspectorChartCache.subject !== inspectorSubject.value ||
      inspectorChartCache.w !== w || inspectorChartCache.h !== h) {
    const base = document.createElement("canvas");
    const solid = document.createElement("canvas");
    base.width = solid.width = w;
    base.height = solid.height = h;
    const b = base.getContext("2d"), c = solid.getContext("2d");
    b.strokeStyle = "#e5e7eb";
    b.lineWidth = 1;
    b.beginPath();
    for (let i = 0; i <= 4; i++) {
      const y = padT + gh * i / 4;
      b.moveTo(padL, y); b.lineTo(w - padR, y);
    }
    for (let i = 0; i <= 6; i++) {
      const x = padL + gw * i / 6;
      b.moveTo(x, padT); b.lineTo(x, h - padB);
    }
    b.stroke();
    const tl = currentResultStats?.timeline || [];
    const paths = [new Path2D(), new Path2D()];
    const points = [];
    let last = null;
    for (const sample of tl) {
      const face = inspectorFace(sample);
      if (!face) { last = null; continue; }
      const x = mapX(sample.t);
      const ys = [mapY(face.yaw), mapY(face.pitch)];
      const continuous = last && last.id === face.id;
      paths.forEach((path, i) => {
        if (continuous) path.lineTo(x, ys[i]);
        else path.moveTo(x, ys[i]);
      });
      points.push({t: sample.t, x, ys});
      last = {id: face.id};
    }
    const colors = ["#2563eb", "#ea580c"];
    paths.forEach((path, i) => {
      b.strokeStyle = colors[i]; b.globalAlpha = 0.25; b.lineWidth = 2.2; b.stroke(path);
      c.strokeStyle = colors[i]; c.lineWidth = 2.6; c.stroke(path);
    });
    inspectorChartCache = {stats: currentResultStats, subject: inspectorSubject.value, w, h, base, solid, points};
  }
  const cache = inspectorChartCache;
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(cache.base, 0, 0);
  const playX = mapX(curSec);
  ctx.save();
  ctx.beginPath(); ctx.rect(0, 0, playX, h); ctx.clip();
  ctx.drawImage(cache.solid, 0, 0);
  ctx.restore();
  ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1.4;
  ctx.beginPath(); ctx.moveTo(playX, padT); ctx.lineTo(playX, h - padB); ctx.stroke();
  let lo = 0, hi = cache.points.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (cache.points[mid].t <= curSec) lo = mid + 1;
    else hi = mid;
  }
  const point = cache.points[lo - 1];
  if (point) {
    ["#2563eb", "#ea580c"].forEach((color, i) => {
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(point.x, point.ys[i], 4.5, 0, Math.PI * 2); ctx.fill();
    });
  }
}

function updateAstraInspectorFrame() {
  if (!currentResultStats) return;
  const cur = outputVideo.currentTime || 0;
  const dur = Math.max(0.01, outputVideo.duration || currentResultStats.duration_sec || 1);
  const fps = currentResultStats.fps || 30;
  const totalF = currentResultStats.total_frames || Math.round(dur * fps);
  const curF = Math.min(totalF, Math.max(0, Math.round(cur * fps)));

  astraTimeLabel.textContent = `${cur.toFixed(2)}s`;
  astraFrameLabel.textContent = `F ${String(curF).padStart(3, "0")} / ${totalF}`;
  filmstripPlayhead.style.left = `${Math.max(0, Math.min(100, (cur / dur) * 100))}%`;
  playPauseBtn.textContent = outputVideo.paused ? "▶" : "⏸";
  speedToggleBtn.textContent = outputVideo.paused ? "⏸ Paused" : (slowMoActive ? "↻ ⅓x" : "▶ 1x");

  const sample = getTimelineSampleAt(cur);
  drawAstraEyeDetail(sample);
  drawAstraMovementChart(cur);
  updateLiveBehaviorCard(sample);
}

function updateLiveBehaviorCard(sample) {
  if (!liveBehaviorState || !sample) return;
  const faces = sample.faces || [];
  const primary = faces.find((f) => f.hit && f.behavior) || faces.find((f) => f.behavior);
  if (!primary || !primary.behavior) return;
  const b = primary.behavior;
  liveBehaviorState.textContent = `P${primary.id} · ${b.state}`;
  liveBehaviorConf.textContent = `${b.confidence}% confidence · ${b.blink_bpm} blinks/min`;
  liveBehaviorText.textContent = b.interpretation || "";
  liveBehaviorCues.innerHTML = "";
  (b.cues || []).forEach((c) => {
    const chip = document.createElement("span");
    chip.className = "cue-chip";
    chip.textContent = c;
    liveBehaviorCues.appendChild(chip);
  });
}

function renderBodyLanguageSummary(bl) {
  if (!bodyLangSection) return;
  if (!bl || !bl.subjects || !bl.subjects.length) {
    bodyLangSection.classList.add("hidden");
    return;
  }
  bodyLangSection.classList.remove("hidden");
  bodyLangDisclaimer.textContent = bl.disclaimer || "";
  bodyLangSubjects.innerHTML = "";

  bl.subjects.forEach((subj) => {
    const card = document.createElement("div");
    card.className = "subject-card";

    const ch = subj.channels || {};
    const momentsHtml = (subj.key_moments || [])
      .slice(0, 6)
      .map((m) => `<button type="button" class="moment-btn" data-t="${m.t}">${m.t}s · ${m.state.split(" ")[0]}</button>`)
      .join("");

    card.innerHTML = `
      <div class="subject-card-head">
        <span class="badge-mono badge-gold">${subj.subject_id}</span>
        <span class="mono" style="font-size:0.78rem;color:var(--gold)">${subj.dominant_state} (${subj.dominant_percent}%)</span>
      </div>
      <p style="font-size:0.8rem;color:var(--muted);line-height:1.4">${subj.interpretation || ""}</p>
      <div class="zone-list" style="margin-top:4px;gap:5px">
        <div class="zone-row" style="grid-template-columns:86px 1fr 38px"><span>Eyes</span><div class="zone-bar-bg"><div class="zone-bar-fill" style="width:${ch.eyes || 0}%"></div></div><span class="mono">${Math.round(ch.eyes || 0)}%</span></div>
        <div class="zone-row" style="grid-template-columns:86px 1fr 38px"><span>Face</span><div class="zone-bar-bg"><div class="zone-bar-fill" style="width:${ch.face || 0}%"></div></div><span class="mono">${Math.round(ch.face || 0)}%</span></div>
        <div class="zone-row" style="grid-template-columns:86px 1fr 38px"><span>Head</span><div class="zone-bar-bg"><div class="zone-bar-fill" style="width:${ch.head || 0}%"></div></div><span class="mono">${Math.round(ch.head || 0)}%</span></div>
        <div class="zone-row" style="grid-template-columns:86px 1fr 38px"><span>Body/Hands</span><div class="zone-bar-bg"><div class="zone-bar-fill" style="width:${ch.posture || 0}%"></div></div><span class="mono">${Math.round(ch.posture || 0)}%</span></div>
      </div>
      <div class="cue-chips">${(subj.top_cues || []).slice(0, 4).map((c) => `<span class="cue-chip">${c}</span>`).join("")}</div>
      ${momentsHtml ? `<div class="subject-moments">${momentsHtml}</div>` : ""}
    `;
    card.querySelectorAll(".moment-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        outputVideo.currentTime = parseFloat(btn.dataset.t || "0");
        outputVideo.play().catch(() => {});
      });
    });
    bodyLangSubjects.appendChild(card);
  });
}

function startAstraInspectorLoop() {
  stopAstraInspector();
  updateAstraInspectorFrame();
  if (outputVideo.paused) return;
  let lastTime = -1;
  const loop = () => {
    if (outputVideo.paused) { astraRafId = null; return; }
    if (outputVideo.currentTime !== lastTime) {
      lastTime = outputVideo.currentTime;
      updateAstraInspectorFrame();
    }
    astraRafId = requestAnimationFrame(loop);
  };
  astraRafId = requestAnimationFrame(loop);
}

outputVideo.addEventListener("play", startAstraInspectorLoop);
outputVideo.addEventListener("pause", () => { stopAstraInspector(); updateAstraInspectorFrame(); });
outputVideo.addEventListener("seeked", updateAstraInspectorFrame);
outputVideo.addEventListener("loadeddata", updateAstraInspectorFrame);
inspectorSubject.addEventListener("change", updateAstraInspectorFrame);

playPauseBtn.addEventListener("click", () => {
  if (outputVideo.paused) outputVideo.play().catch(() => {});
  else outputVideo.pause();
});

speedToggleBtn.addEventListener("click", () => {
  slowMoActive = !slowMoActive;
  outputVideo.playbackRate = slowMoActive ? 0.33 : 1.0;
  updateAstraInspectorFrame();
});

stepBackBtn.addEventListener("click", () => {
  outputVideo.pause();
  const dt = 1 / (currentResultStats?.fps || 30);
  outputVideo.currentTime = Math.max(0, outputVideo.currentTime - dt);
});

stepFwdBtn.addEventListener("click", () => {
  outputVideo.pause();
  const dt = 1 / (currentResultStats?.fps || 30);
  outputVideo.currentTime = Math.min(outputVideo.duration || 9999, outputVideo.currentTime + dt);
});

function scrubFromEvent(el, e) {
  const rect = el.getBoundingClientRect();
  const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
  const dur = outputVideo.duration || currentResultStats?.duration_sec || 0;
  if (dur > 0) outputVideo.currentTime = frac * dur;
}

filmstripScrubber.addEventListener("click", (e) => scrubFromEvent(filmstripScrubber, e));
eyeCurveCanvas.addEventListener("click", (e) => scrubFromEvent(eyeCurveCanvas, e));

function renderResults(data) {
  const stats = data.stats || {};
  currentResultStats = stats;
  inspectorChartCache = null;
  inspectorSubject.replaceChildren(new Option("Auto subject", "auto"));
  const subjectIds = new Set();
  for (const sample of stats.timeline || []) {
    for (const face of sample.faces || []) subjectIds.add(face.id);
  }
  for (const id of [...subjectIds].sort((a, b) => a - b)) {
    inspectorSubject.add(new Option(`Person ${id}`, String(id)));
  }
  slowMoActive = false;
  outputVideo.playbackRate = 1.0;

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

  // Populate visual filmstrip thumbnails
  filmstripThumbs.innerHTML = "";
  (stats.filmstrip || []).forEach((src) => {
    const img = document.createElement("img");
    img.src = src;
    img.alt = "";
    filmstripThumbs.appendChild(img);
  });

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

  renderBodyLanguageSummary(stats.body_language);
  showView("result");
  startAstraInspectorLoop();
}
