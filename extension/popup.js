const DEFAULTS = {
  enabled: true,
  maxFaces: 6,
  smoothing: 0.35,
  eyeSensitivity: 1.2,
  glowIntensity: 0.9,
  beamStyle: "astra",
  showAllFaces: true,
  showDepthRings: true,
  showReticle: true,
  showHud: true,
  showEyeInset: true,
  showMovementChart: true,
  showHeatmap: false,
  showBodyLanguage: true,
  showGaze: true,
  // v5 BodyParts3D anatomy settings
  anatomy: false,
  anatomyMode: "skeleton",
  anatomyXray: false,
  anatomyOpacity: 0.85,
  anatomyReveal: 1,
  // keep legacy overlay off so it doesn't double-render
  anatomyEnabled: false,
};

const statusBar = document.getElementById("statusBar");
const anatomyStatus = document.getElementById("anatomyStatus");

document.getElementById("openLiveCamera").addEventListener("click", () => {
  chrome.tabs.create({ url: "http://127.0.0.1:8085/live_camera.html" });
});
document.getElementById("openStudio").addEventListener("click", () => {
  chrome.tabs.create({ url: chrome.runtime.getURL("studio.html") });
});
document.getElementById("openAnatomy").addEventListener("click", () => {
  chrome.tabs.create({ url: chrome.runtime.getURL("anatomy.html") });
});
document.getElementById("anatomyPlay").addEventListener("click", () => {
  fields.anatomy.checked = true;
  chrome.storage.sync.set({
    anatomy: true,
    anatomyEnabled: false,
    anatomyPlay: Date.now(),
  });
});
document.getElementById("fullXrayBtn").addEventListener("click", () => {
  const turningOn = !(fields.anatomy.checked && (fields.anatomyMode.value === "xray" || fields.anatomyXray.checked));
  fields.anatomy.checked = turningOn;
  if (turningOn) {
    fields.anatomyMode.value = "xray";
    fields.anatomyXray.checked = true;
    fields.anatomyOpacity.value = "0.95";
  } else {
    fields.anatomyXray.checked = false;
  }
  saveSettings();
});

const fields = {
  enabled: document.getElementById("enabled"),
  maxFaces: document.getElementById("maxFaces"),
  smoothing: document.getElementById("smoothing"),
  eyeSensitivity: document.getElementById("eyeSensitivity"),
  glowIntensity: document.getElementById("glowIntensity"),
  beamStyle: document.getElementById("beamStyle"),
  showAllFaces: document.getElementById("showAllFaces"),
  showDepthRings: document.getElementById("showDepthRings"),
  showReticle: document.getElementById("showReticle"),
  showHud: document.getElementById("showHud"),
  showEyeInset: document.getElementById("showEyeInset"),
  showMovementChart: document.getElementById("showMovementChart"),
  showHeatmap: document.getElementById("showHeatmap"),
  showBodyLanguage: document.getElementById("showBodyLanguage"),
  showGaze: document.getElementById("showGaze"),
  anatomy: document.getElementById("anatomy"),
  anatomyMode: document.getElementById("anatomyMode"),
  anatomyXray: document.getElementById("anatomyXray"),
  anatomyOpacity: document.getElementById("anatomyOpacity"),
  anatomyReveal: document.getElementById("anatomyReveal"),
};

function updateLabels() {
  document.getElementById("valAnatomyReveal").textContent = Math.round(Number(fields.anatomyReveal.value) * 100) + "%";
  document.getElementById("valAnatomyOpacity").textContent = Math.round(Number(fields.anatomyOpacity.value) * 100) + "%";
  document.getElementById("valMaxFaces").textContent = fields.maxFaces.value;
  document.getElementById("valSmoothing").textContent = `${Math.round(parseFloat(fields.smoothing.value) * 100)}%`;
  document.getElementById("valSensitivity").textContent = `${parseFloat(fields.eyeSensitivity.value).toFixed(1)}×`;
  document.getElementById("valGlow").textContent = `${parseFloat(fields.glowIntensity.value).toFixed(1)}×`;
}

function saveSettings() {
  updateLabels();
  chrome.storage.sync.set({
    enabled: fields.enabled.checked,
    maxFaces: parseInt(fields.maxFaces.value, 10),
    smoothing: parseFloat(fields.smoothing.value),
    eyeSensitivity: parseFloat(fields.eyeSensitivity.value),
    glowIntensity: parseFloat(fields.glowIntensity.value),
    beamStyle: fields.beamStyle.value,
    showAllFaces: fields.showAllFaces.checked,
    showDepthRings: fields.showDepthRings.checked,
    showReticle: fields.showReticle.checked,
    showHud: fields.showHud.checked,
    showEyeInset: fields.showEyeInset.checked,
    showMovementChart: fields.showMovementChart.checked,
    showHeatmap: fields.showHeatmap.checked,
    showBodyLanguage: fields.showBodyLanguage.checked,
    showGaze: fields.showGaze.checked,
    anatomy: fields.anatomy.checked,
    anatomyMode: fields.anatomyMode.value,
    anatomyXray: fields.anatomyXray.checked,
    anatomyOpacity: Number(fields.anatomyOpacity.value),
    anatomyReveal: Number(fields.anatomyReveal.value),
    anatomyEnabled: false,
  });
}

chrome.storage.sync.get(DEFAULTS, (stored) => {
  const cfg = { ...DEFAULTS, ...stored };
  fields.enabled.checked = cfg.enabled;
  fields.maxFaces.value = cfg.maxFaces;
  fields.smoothing.value = cfg.smoothing;
  fields.eyeSensitivity.value = cfg.eyeSensitivity;
  fields.glowIntensity.value = cfg.glowIntensity;
  fields.beamStyle.value = cfg.beamStyle;
  fields.showAllFaces.checked = cfg.showAllFaces;
  fields.showDepthRings.checked = cfg.showDepthRings;
  fields.showReticle.checked = cfg.showReticle;
  fields.showHud.checked = cfg.showHud;
  fields.showEyeInset.checked = cfg.showEyeInset;
  fields.showMovementChart.checked = cfg.showMovementChart;
  fields.showHeatmap.checked = cfg.showHeatmap;
  fields.showBodyLanguage.checked = cfg.showBodyLanguage;
  fields.showGaze.checked = cfg.showGaze;
  fields.anatomy.checked = cfg.anatomy;
  fields.anatomyMode.value = cfg.anatomyMode;
  fields.anatomyXray.checked = cfg.anatomyXray;
  fields.anatomyOpacity.value = cfg.anatomyOpacity;
  fields.anatomyReveal.value = cfg.anatomyReveal;
  updateLabels();
});

let saveTimer;
Object.values(fields).forEach((el) => {
  el.addEventListener("input", () => {
    updateLabels();
    clearTimeout(saveTimer);
    saveTimer = setTimeout(saveSettings, 150);
  });
  el.addEventListener("change", () => {
    clearTimeout(saveTimer);
    saveSettings();
  });
});

function refreshStatus() {
  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    const tab = tabs && tabs[0];
    if (!tab || !tab.id) return;
    chrome.tabs.sendMessage(tab.id, { type: "GET_STATUS" }, (res) => {
      if (chrome.runtime.lastError || !res) {
        statusBar.textContent = "Open any page with a video to start";
        return;
      }
      if (!res.enabled) {
        statusBar.textContent = "Tracking is off";
      } else if (res.corsBlocked) {
        statusBar.textContent = "This site does not allow video frame access";
      } else if (res.error) {
        statusBar.textContent = "Detector unavailable · retrying";
      } else if (res.hasVideo && res.faces && !res.reliableFaces) {
        statusBar.textContent = "Face found · gaze uncertain";
      } else if (res.hasVideo) {
        statusBar.textContent = `LIVE (${res.backend}) · Tracking ${res.faces} ${res.faces === 1 ? "face" : "faces"}`;
      } else {
        statusBar.textContent = "No playing video detected on this tab";
      }
    });
    chrome.tabs.sendMessage(tab.id, { type: "ANATOMY_STATUS" }, (res) => {
      if (!chrome.runtime.lastError && res && anatomyStatus) {
        anatomyStatus.textContent = res;
      }
    });
  });
}

refreshStatus();
setInterval(refreshStatus, 800);
