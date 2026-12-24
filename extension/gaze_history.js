// Short, bounded history of measured gaze angles for the most stable visible face.
class GazeHistory {
  constructor() {
    this.selectedId = null;
    this.reset();
  }

  select(id) {
    this.selectedId = id;
    this.reset();
  }

  reset() {
    this.primaryId = null;
    this.samples = [];
  }

  update(tracks, now) {
    const visible = [...tracks.values()].filter((track) => track.lastSeenMs === now);
    const area = (track) => Math.max(0, track.tBbox[2] - track.tBbox[0]) *
      Math.max(0, track.tBbox[3] - track.tBbox[1]);
    if (!visible.length) return;
    const largest = visible.reduce((a, b) => area(a) >= area(b) ? a : b);
    const previous = visible.find((track) => track.id === this.primaryId);
    const primary = this.selectedId !== null
      ? visible.find((track) => track.id === this.selectedId)
      : previous && area(previous) >= area(largest) * 0.7 ? previous : largest;
    if (!primary) return;
    if (primary.id !== this.primaryId) {
      this.primaryId = primary.id;
      this.samples = [];
    }
    if (primary.blink > 0.55 || (primary.quality ?? 1) < 0.22) return;
    const [x, y, z] = primary.tGaze;
    if (![x, y, z].every(Number.isFinite)) return;
    const yaw = Math.atan2(x, Math.max(Math.abs(z), 1e-4)) * 180 / Math.PI;
    const pitch = Math.asin(Math.max(-1, Math.min(1, y))) * 180 / Math.PI;
    this.samples.push({ time: now, yaw, pitch });
    while (this.samples.length && (this.samples[0].time < now - 8000 || this.samples.length > 180)) {
      this.samples.shift();
    }
  }
}

if (typeof module !== 'undefined' && module.exports) module.exports = GazeHistory;
