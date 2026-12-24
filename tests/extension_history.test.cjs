const test = require('node:test');
const assert = require('node:assert/strict');
const GazeHistory = require('../extension/gaze_history.js');

function track(id, size, time, blink = 0) {
  return { id, tBbox: [0, 0, size, size], tGaze: [0.2, 0, 1], lastSeenMs: time, blink };
}

test('keeps a stable primary until another face is substantially larger', () => {
  const history = new GazeHistory();
  history.update(new Map([[1, track(1, 100, 0)], [2, track(2, 90, 0)]]), 0);
  history.update(new Map([[1, track(1, 100, 50)], [2, track(2, 110, 50)]]), 50);
  assert.equal(history.primaryId, 1);
  assert.equal(history.samples.length, 2);
  history.update(new Map([[1, track(1, 100, 100)], [2, track(2, 140, 100)]]), 100);
  assert.equal(history.primaryId, 2);
  assert.equal(history.samples.length, 1);
});

test('skips blinks and bounds history by time and sample count', () => {
  const history = new GazeHistory();
  history.update(new Map([[1, track(1, 100, 0, 0.9)]]), 0);
  assert.equal(history.samples.length, 0);
  for (let i = 1; i <= 250; i++) {
    const time = i * 50;
    history.update(new Map([[1, track(1, 100, time)]]), time);
  }
  assert.ok(history.samples.length <= 180);
  assert.ok(history.samples[0].time >= 12500 - 8000);
  assert.ok(history.samples[0].yaw > 0);
  history.reset();
  assert.equal(history.primaryId, null);
  assert.deepEqual(history.samples, []);
});
