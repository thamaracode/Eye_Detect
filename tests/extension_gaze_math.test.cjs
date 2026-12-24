const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '..', 'extension', 'offscreen.js'), 'utf8')
  .replace(/^import .*;$/m, '')
  .replace(/^connectBg\(\);$/m, '');
const math = vm.createContext({});
vm.runInContext(source, math);

test('reads column-major pose data and removes scale', () => {
  const matrix = [
    0, 0, -2, 0,
    0, 3,  0, 0,
    4, 0,  0, 0,
    0, 0,  0, 1,
  ];
  const landmarks = Array.from({ length: 478 }, () => ({ x: .5, y: .5 }));
  const { gaze } = math.estimateGaze3d(landmarks, { data: matrix }, null, 640, 360, 1);
  assert.ok(Math.abs(gaze[0] - 1) < 1e-6);
  assert.ok(Math.abs(gaze[1]) < 1e-6);
  assert.ok(Math.abs(gaze[2]) < 1e-6);
});

test('falls back to a finite rotation for degenerate pose data', () => {
  const rotation = math.headRotation(Array(16).fill(0));
  assert.deepEqual(Array.from(rotation), [1, 0, 0, 0, 1, 0, 0, 0, 1]);
});

function eyes() {
  const points = Array.from({ length: 478 }, () => ({ x: .5, y: .5 }));
  const put = (id, x, y) => { points[id] = { x: x / 1000, y: y / 500 }; };
  for (const [outer, inner, top, bottom, iris, x, left] of [
    [263, 362, 386, 374, 473, 600, true], [33, 133, 159, 145, 468, 300, false],
  ]) {
    put(outer, x + (left ? 40 : 0), 100);
    put(inner, x + (left ? 0 : 40), 100);
    put(top, x + 20, 94); put(bottom, x + 20, 106); put(iris, x + 20, 100);
  }
  return { points, put };
}

test('pairs each iris with its own eye and follows horizontal and vertical movement', () => {
  const { points, put } = eyes();
  const neutral = math.estimateGaze3d(points, null, null, 1000, 500, 1);
  assert.ok(Math.abs(neutral.gaze[0]) < 1e-6);
  assert.ok(Math.abs(neutral.gaze[1]) < 1e-6);
  assert.ok(neutral.quality > .9);
  put(473, 624, 98); put(468, 324, 98);
  const rightUp = math.estimateGaze3d(points, null, null, 1000, 500, 1);
  assert.ok(rightUp.gaze[0] > 0 && rightUp.gaze[1] > 0);
  put(473, 616, 102); put(468, 316, 102);
  const leftDown = math.estimateGaze3d(points, null, null, 1000, 500, 1);
  assert.ok(leftDown.gaze[0] < 0 && leftDown.gaze[1] < 0);
});

test('ignores a blinking eye and marks both closed eyes unreliable', () => {
  const { points, put } = eyes();
  put(473, 616, 100); put(468, 324, 100);
  const shapes = { categories: [{ categoryName: 'eyeBlinkLeft', score: 1 }] };
  const wink = math.estimateGaze3d(points, null, shapes, 1000, 500, 1);
  assert.ok(wink.gaze[0] > 0);
  shapes.categories.push({ categoryName: 'eyeBlinkRight', score: 1 });
  assert.equal(math.estimateGaze3d(points, null, shapes, 1000, 500, 1).quality, 0);
});
