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
  anatomyEnabled: false,
  anatomyLayer: "reveal",
  anatomyOpacity: .95,
  anatomyAppearance: "white",
  anatomyReveal: .5,
  anatomyAnimate: true,
  anatomyFocus: "body",
  showGaze: true,
};

const statusBar = document.getElementById("statusBar");
document.getElementById("openStudio").addEventListener("click", () => {
  chrome.tabs.create({ url: chrome.runtime.getURL("studio.html") });
});
document.getElementById("openAnatomy").addEventListener("click", () => {
  chrome.tabs.create({ url: chrome.runtime.getURL("anatomy.html") });
});
document.getElementById("playAnatomy").addEventListener("click", () => {
  chrome.storage.sync.set({enabled:true, anatomyEnabled:true, anatomyLayer:"reveal",
    anatomyAppearance:"white", anatomyFocus:"body", anatomyAnimate:true, anatomyOpacity:.95, showGaze:false},
    () => window.close());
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
  anatomyEnabled: document.getElementById("anatomyEnabled"),
  anatomyLayer: document.getElementById("anatomyLayer"),
  anatomyOpacity: document.getElementById("anatomyOpacity"),
  anatomyAppearance: document.getElementById("anatomyAppearance"),
  anatomyReveal: document.getElementById("anatomyReveal"),
  anatomyAnimate: document.getElementById("anatomyAnimate"),
  anatomyFocus: document.getElementById("anatomyFocus"),
  showGaze: document.getElementById("showGaze"),
};

function updateLabels() {
  document.getElementById("valAnatomyReveal").textContent = Math.round(Number(fields.anatomyReveal.value)*100) + "%";
  document.getElementById("valAnatomyOpacity").textContent = Math.round(Number(fields.anatomyOpacity.value)*100) + "%";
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
    anatomyEnabled: fields.anatomyEnabled.checked,
    anatomyLayer: fields.anatomyLayer.value,
    anatomyOpacity: Number(fields.anatomyOpacity.value),
    anatomyAppearance: fields.anatomyAppearance.value,
    anatomyReveal: Number(fields.anatomyReveal.value),
    anatomyAnimate: fields.anatomyAnimate.checked,
    anatomyFocus: fields.anatomyFocus.value,
    showGaze: fields.showGaze.checked,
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
  fields.anatomyEnabled.checked = cfg.anatomyEnabled;
  fields.anatomyLayer.value = cfg.anatomyLayer;
  fields.anatomyOpacity.value = cfg.anatomyOpacity;
  fields.anatomyAppearance.value = cfg.anatomyAppearance;
  fields.anatomyReveal.value = cfg.anatomyReveal;
  fields.anatomyAnimate.checked = cfg.anatomyAnimate;
  fields.anatomyFocus.value = cfg.anatomyFocus;
  fields.showGaze.checked = cfg.showGaze;
  updateLabels();
});

let saveTimer;
fields.anatomyReveal.addEventListener("input", () => { fields.anatomyAnimate.checked=false; });
Object.values(fields).forEach((el) => {
  el.addEventListener("input", () => {
    updateLabels();
    clearTimeout(saveTimer);
    saveTimer = setTimeout(saveSettings, 250);
  });
  el.addEventListener("change", () => {
    clearTimeout(saveTimer);
    saveSettings();
  });
});

// Query active tab for live status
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
    } else if (res.anatomyError) {
      statusBar.textContent = "Anatomy unavailable · check WebGL and reload";
    } else if (res.error) {
      statusBar.textContent = "Detector unavailable · retrying";
    } else if (res.hasVideo && res.anatomyEnabled && res.anatomyTracked) {
      statusBar.textContent = "LIVE · Anatomy following visible person";
    } else if (res.hasVideo && res.faces && !res.reliableFaces) {
      statusBar.textContent = "Face found · gaze uncertain";
    } else if (res.hasVideo) {
      statusBar.textContent = `LIVE (${res.backend}) · Tracking ${res.faces} ${res.faces === 1 ? "face" : "faces"}`;
    } else {
      statusBar.textContent = "No playing video detected on this tab";
    }
  });
});
}
refreshStatus();
setInterval(refreshStatus, 1000);
