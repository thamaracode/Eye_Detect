/**
 * GAZE 3D Background Service Worker (Manifest V3)
 * Maintains a low-latency persistent Port bridge between content scripts and
 * the WebGL GPU offscreen detector (zero per-frame sendMessage overhead).
 */

let creatingOffscreen = null;
let offscreenPort = null;
const contentPorts = new Map();
let nextClientId = 1;

async function ensureOffscreen() {
  const offscreenUrl = chrome.runtime.getURL("offscreen.html");
  if (chrome.runtime.getContexts) {
    const existing = await chrome.runtime.getContexts({
      contextTypes: ["OFFSCREEN_DOCUMENT"],
      documentUrls: [offscreenUrl],
    });
    if (existing.length > 0) return;
  }

  if (creatingOffscreen) {
    await creatingOffscreen;
    return;
  }

  creatingOffscreen = chrome.offscreen
    .createDocument({
      url: "offscreen.html",
      reasons: ["DOM_SCRAPING"],
      justification: "Run MediaPipe FaceLandmarker on WebGL GPU for real-time 3D eye-gaze tracking.",
    })
    .catch((err) => {
      if (!String(err).includes("single offscreen document")) {
        throw err;
      }
    })
    .finally(() => {
      creatingOffscreen = null;
    });

  await creatingOffscreen;
}

chrome.runtime.onConnect.addListener((port) => {
  if (port.name === "gaze3d-offscreen") {
    offscreenPort = port;
    port.onMessage.addListener((msg) => {
      const clientPort = contentPorts.get(msg.clientId);
      if (clientPort) {
        try {
          clientPort.postMessage(msg);
        } catch {
          contentPorts.delete(msg.clientId);
        }
      }
    });
    port.onDisconnect.addListener(() => {
      if (offscreenPort === port) offscreenPort = null;
    });
    return;
  }

  if (port.name === "gaze3d-content") {
    const clientId = nextClientId++;
    contentPorts.set(clientId, port);

    port.onMessage.addListener(async (msg) => {
      try {
        if (!offscreenPort) await ensureOffscreen();
        // Wait briefly for offscreen port to connect on first frame
        let tries = 0;
        while (!offscreenPort && tries < 40) {
          await new Promise((r) => setTimeout(r, 25));
          tries++;
        }
        if (offscreenPort) {
          offscreenPort.postMessage({ ...msg, clientId });
        } else {
          port.postMessage({ ok: false, faces: [], reqId: msg.reqId, generation: msg.generation });
        }
      } catch (err) {
        try {
          port.postMessage({ ok: false, error: String(err), faces: [], reqId: msg.reqId, generation: msg.generation });
        } catch {}
      }
    });

    port.onDisconnect.addListener(() => {
      contentPorts.delete(clientId);
    });
  }
});
