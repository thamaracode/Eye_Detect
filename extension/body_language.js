/**
 * GAZE 3D Extension — Live Multi-Modal Body Language & Behavioral Cue Analyzer.
 * Fuses eyes/gaze stability, blink rate, 52 facial expression blendshapes, and
 * head tilt/nod/shake kinematics into transparent, evidence-backed states.
 */
(() => {
  const STATE_NOTES = {
    "Engaged & Receptive": "Steady eye contact and attentive head posture",
    "Warm / Genuine Positive": "Duchenne smile (eyes + cheeks raised)",
    "Deep Thinking / Recall": "Gaze aversion with brow concentration",
    "Evaluating / Skeptical": "Asymmetric facial tension or brow furrow",
    "Guarded / Tense": "Lip compression, tension, or rapid blink/gaze shifts",
    "Expressive / Explaining": "Active speech motion & expressive facial energy",
    "Surprised / Alert": "Widened eyes and raised brows",
  };

  function stdDev(arr) {
    if (arr.length < 4) return 0;
    const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
    const v = arr.reduce((a, b) => a + (b - mean) * (b - mean), 0) / arr.length;
    return Math.sqrt(v);
  }

  class ExtensionBodyLanguage {
    constructor() {
      this.history = new Map();
    }

    reset() {
      this.history.clear();
    }

    analyze(face, tSec) {
      let h = this.history.get(face.id);
      if (!h) {
        h = { yaw: [], pitch: [], blinks: [], inBlink: false, lastRead: null };
        this.history.set(face.id, h);
      }

      const ex = face.expr || {};
      const smileL = ex.smileL || 0;
      const smileR = ex.smileR || 0;
      const smile = 0.5 * (smileL + smileR);
      const cheek = ex.cheek || 0;
      const duchenne = smile > 0.18 ? Math.min(1, smile * 0.65 + cheek * 0.65) : 0;
      const browDown = ex.browDown || 0;
      const browInnerUp = ex.browInnerUp || 0;
      const browOuterUp = ex.browOuterUp || 0;
      const eyeWide = ex.eyeWide || 0;
      const lipPress = ex.lipPress || 0;
      const frown = ex.frown || 0;
      const sneer = ex.sneer || 0;
      const jawOpen = ex.jawOpen || 0;
      const asymSmile = Math.abs(smileL - smileR);

      const surprise = Math.min(1, eyeWide * 0.55 + browOuterUp * 0.45 + jawOpen * 0.35);
      const tensionFace = Math.min(1, lipPress * 0.7 + frown * 0.45 + browDown * 0.35);
      const skepticFace = Math.min(1, asymSmile * 1.1 + sneer * 0.75 + browDown * 0.45);

      // Blink rate (rolling 20s window -> per minute)
      if ((face.blink || 0) > 0.52) {
        if (!h.inBlink) {
          h.inBlink = true;
          h.blinks.push(tSec);
        }
      } else {
        h.inBlink = false;
      }
      while (h.blinks.length && tSec - h.blinks[0] > 20) h.blinks.shift();
      const blinkBpm = Math.round(h.blinks.length * 3);

      h.yaw.push(face.yawDeg || 0);
      h.pitch.push(face.pitchDeg || 0);
      if (h.yaw.length > 24) h.yaw.shift();
      if (h.pitch.length > 24) h.pitch.shift();

      const yawStd = stdDev(h.yaw);
      const pitchStd = stdDev(h.pitch);
      const gazeSteady = Math.max(0, Math.min(1, 1 - (yawStd + pitchStd) / 22));
      const socialLock = face.target && (face.target.isPerson || face.target.isCam) ? 1 : 0;
      const cognitiveGaze = !socialLock && (Math.abs(face.yawDeg || 0) > 16 || (face.pitchDeg || 0) > 10) ? 1 : 0;

      const roll = Math.abs(face.headRollDeg || 0);
      const listeningTilt = roll >= 6.5 && roll <= 24 ? 1 : 0;
      const nodCue = pitchStd > 3.2 && pitchStd > yawStd * 1.3 ? 1 : 0;
      const shakeCue = yawStd > 4.5 && yawStd > pitchStd * 1.4 ? 1 : 0;

      const scores = [
        ["Engaged & Receptive", 0.42 * socialLock + 0.28 * gazeSteady + 0.16 * listeningTilt + 0.14 * nodCue],
        ["Warm / Genuine Positive", 0.64 * duchenne + 0.24 * smile + 0.12 * socialLock],
        ["Deep Thinking / Recall", 0.42 * cognitiveGaze + 0.36 * browDown + 0.20 * (blinkBpm > 22 ? 1 : 0)],
        ["Evaluating / Skeptical", 0.42 * skepticFace + 0.28 * browDown + 0.22 * lipPress + 0.14 * shakeCue],
        ["Guarded / Tense", 0.46 * tensionFace + 0.26 * (blinkBpm > 26 ? 1 : 0) + 0.24 * (1 - gazeSteady)],
        ["Expressive / Explaining", 0.56 * Math.min(1, jawOpen * 2.4) + 0.26 * browOuterUp + 0.18 * (1 - gazeSteady)],
        ["Surprised / Alert", 0.68 * surprise + 0.22 * browInnerUp + 0.12 * eyeWide],
      ];
      scores.sort((a, b) => b[1] - a[1]);

      const [state, raw] = scores[0];
      const confidence = Math.round(Math.min(92, Math.max(38, 36 + raw * 62)));

      const cues = [];
      if (socialLock) cues.push("Eye contact");
      else if (cognitiveGaze) cues.push("Gaze recall shift");
      if (duchenne > 0.32) cues.push("Duchenne smile");
      else if (smile > 0.28) cues.push("Social smile");
      if (browDown > 0.28) cues.push("Brow furrow");
      if (surprise > 0.35) cues.push("Eyes widened");
      if (lipPress > 0.28 || frown > 0.28) cues.push("Lip tension");
      if (asymSmile > 0.2 || sneer > 0.25) cues.push("Asymmetric cue");
      if (jawOpen > 0.16) cues.push("Speaking");
      if (listeningTilt) cues.push(`Head tilt ${Math.round(face.headRollDeg || 0)}°`);
      if (nodCue) cues.push("Nodding");
      else if (shakeCue) cues.push("Head shake");
      if (!cues.length) cues.push("Neutral baseline");

      const reading = {
        state,
        confidence,
        note: STATE_NOTES[state] || "",
        cues: cues.slice(0, 3),
        blinkBpm,
      };
      h.lastRead = reading;
      return reading;
    }

    prune(activeIds) {
      for (const id of this.history.keys()) {
        if (!activeIds.has(id)) this.history.delete(id);
      }
    }
  }

  window.GazeBodyLanguage = new ExtensionBodyLanguage();
})();
