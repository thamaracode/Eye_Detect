const DEFAULTS = {
  enabled: true,
  maxFaces: 6,
  smoothing: 0.35,
  eyeSensitivity: 1.6,
  glowIntensity: 0.9,
  showAllFaces: true,
  showDepthRings: true,
  showReticle: true,
  showHud: true,
  showEyeInset: false,
};

const statusBar = document.getElementById("statusBar");

const fields = {
  enabled: document.getElementById("enabled"),
  maxFaces: document.getElementById("maxFaces"),
  smoothing: document.getElementById("smoothing"),
  eyeSensitivity: document.getElementById("eyeSensitivity"),
  glowIntensity: document.getElementById("glowIntensity"),
  showAllFaces: document.getElementById("showAllFaces"),
  showDepthRings: document.getElementById("showDepthRings"),
  showReticle: document.getElementById("showReticle"),
  showHud: document.getElementById("showHud"),
  showEyeInset: document.getElementById("showEyeInset"),
};

function updateLabels() {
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
    showAllFaces: fields.showAllFaces.checked,
    showDepthRings: fields.showDepthRings.checked,
    showReticle: fields.showReticle.checked,
    showHud: fields.showHud.checked,
    showEyeInset: fields.showEyeInset.checked,
  });
}

chrome.storage.sync.get(DEFAULTS, (stored) => {
  const cfg = { ...DEFAULTS, ...stored };
  fields.enabled.checked = cfg.enabled;
  fields.maxFaces.value = cfg.maxFaces;
  fields.smoothing.value = cfg.smoothing;
  fields.eyeSensitivity.value = cfg.eyeSensitivity;
  fields.glowIntensity.value = cfg.glowIntensity;
  fields.showAllFaces.checked = cfg.showAllFaces;
  fields.showDepthRings.checked = cfg.showDepthRings;
  fields.showReticle.checked = cfg.showReticle;
  fields.showHud.checked = cfg.showHud;
  fields.showEyeInset.checked = cfg.showEyeInset;
  updateLabels();
});

Object.values(fields).forEach((el) => {
  el.addEventListener("input", saveSettings);
  el.addEventListener("change", saveSettings);
});

// Query active tab for live status
chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
  const tab = tabs && tabs[0];
  if (!tab || !tab.id) return;
  chrome.tabs.sendMessage(tab.id, { type: "GET_STATUS" }, (res) => {
    if (chrome.runtime.lastError || !res) {
      statusBar.textContent = "Open any page with a video to start";
      return;
    }
    if (res.corsBlocked) {
      statusBar.textContent = "Video blocked by site CORS policy";
    } else if (res.hasVideo) {
      statusBar.textContent = `LIVE (${res.backend}) · Tracking ${res.faces} ${res.faces === 1 ? "face" : "faces"}`;
    } else {
      statusBar.textContent = "No playing video detected on this tab";
    }
  });
});
