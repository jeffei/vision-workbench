const test = require('node:test');
const assert = require('node:assert/strict');
const {
  createDrawing,
  drawRegions,
  simplifyContour,
} = require('../frontend/detect/drawing.mjs');
const {buildTrainingZip} = require('../frontend/detect/training.mjs');
const JSZip = require('../web/vendor/jszip.min.js');

function drawing(tool = 'shape') {
  const editor = createDrawing(tool);
  const handlers = editor.handlers(() => {});
  const el = {
    width: 800,
    height: 400,
    getBoundingClientRect: () => ({left: 0, top: 0, width: 400, height: 300}),
    setPointerCapture() {},
    hasPointerCapture: () => true,
    releasePointerCapture() {},
  };
  const names = {
    pointerdown: 'onPointerDown',
    pointerup: 'onPointerUp',
    pointermove: 'onPointerMove',
    pointercancel: 'onPointerCancel',
    dblclick: 'onDoubleClick',
  };
  const event = (type, x, y, detail = 1) =>
    handlers[names[type]]({
      type,
      currentTarget: el,
      clientX: x,
      clientY: y,
      button: 0,
      pointerId: 1,
      detail,
    });
  const click = (x, y, detail = 1) => {
    event('pointerdown', x, y, detail);
    event('pointerup', x, y, detail);
  };
  return {event, click, ...editor};
}

test('four-vertex polygon closes at origin and remains editable in letterboxed canvas', () => {
  const d = drawing();
  d.click(100, 10);
  assert.equal(d.snapshot().draft, null);
  [
    [50, 100],
    [200, 100],
    [200, 200],
    [50, 200],
    [50, 100],
  ].forEach((p) => d.click(...p));
  assert.deepEqual(d.snapshot().regions, [
    [
      [100, 100],
      [400, 100],
      [400, 300],
      [100, 300],
    ],
  ]);
  d.event('pointerdown', 50, 100);
  d.event('pointermove', 75, 125);
  d.event('pointerup', 75, 125);
  assert.deepEqual(d.snapshot().regions[0][0], [150, 150]);
  assert.equal(d.snapshot().regions.length, 1);
  const calls = [];
  const pen = new Proxy(
    {},
    {
      get:
        (_, key) =>
        (...args) =>
          calls.push([key, ...args]),
      set: () => true,
    },
  );
  drawRegions(pen, 800, d.snapshot());
  assert.equal(calls.filter((c) => c[0] === 'strokeRect').length, 0);
  assert.equal(calls.filter((c) => c[0] === 'arc').length, 4);
});

test('double-click closes without duplicate terminal vertex', () => {
  const d = drawing();
  [
    [50, 100],
    [200, 100],
    [200, 200],
  ].forEach((p) => d.click(...p));
  d.click(200, 200, 2);
  d.event('dblclick', 200, 200);
  assert.equal(d.snapshot().regions[0].length, 3);
  assert.equal(d.snapshot().draft, null);
});

test('box pointer capture clamps outside coordinates and cancel discards draft', () => {
  const d = drawing('box');
  d.event('pointerdown', 50, 100);
  d.event('pointermove', 500, 400);
  d.event('pointerup', 500, 400);
  assert.deepEqual(d.snapshot().regions, [[100, 100, 800, 400]]);
  d.event('pointerdown', 50, 100);
  d.event('pointermove', 100, 150);
  d.event('pointercancel', 100, 150);
  assert.equal(d.snapshot().regions.length, 1);
  assert.equal(d.snapshot().draft, null);
});

test('press-drag draws a continuous contour and releasing closes it for vertex editing', () => {
  const d = drawing();
  d.event('pointerdown', 50, 100);
  [
    [100, 90],
    [180, 110],
    [200, 180],
    [120, 210],
    [50, 180],
  ].forEach((p) => d.event('pointermove', ...p));
  assert.equal(d.snapshot().draft.length, 6);
  d.event('pointerup', 48, 150);
  assert.equal(d.snapshot().draft, null);
  assert.equal(d.snapshot().regions.length, 1);
  assert.deepEqual(d.snapshot().regions[0].at(-1), [100, 260]); // Closing-edge sample is redundant.
  d.event('pointerdown', 50, 100);
  d.event('pointermove', 60, 90);
  d.event('pointerup', 60, 90);
  assert.deepEqual(d.snapshot().regions[0][0], [120, 80]);
  assert.equal(d.snapshot().regions.length, 1);
});

test('cancelled freehand stroke is discarded and tiny pointer jitter does not add vertices', () => {
  const d = drawing();
  d.event('pointerdown', 50, 100);
  d.event('pointermove', 51, 101);
  assert.equal(d.snapshot().draft.length, 1);
  d.event('pointermove', 150, 100);
  d.event('pointermove', 150, 200);
  d.event('pointercancel', 150, 200);
  assert.equal(d.snapshot().draft, null);
  assert.equal(d.snapshot().regions.length, 0);
});

test('dense freehand rectangle becomes four corners on release', () => {
  const d = drawing();
  d.event('pointerdown', 50, 100);
  for (let x = 60; x <= 200; x += 10) {
    d.event('pointermove', x, 100);
  }
  for (let y = 110; y <= 200; y += 10) {
    d.event('pointermove', 200, y);
  }
  for (let x = 190; x >= 50; x -= 10) {
    d.event('pointermove', x, 200);
  }
  for (let y = 190; y >= 100; y -= 10) {
    d.event('pointermove', 50, y);
  }
  assert.ok(d.snapshot().draft.length > 40);
  d.event('pointerup', 50, 100);
  assert.deepEqual(d.snapshot().regions[0], [
    [100, 100],
    [400, 100],
    [400, 300],
    [100, 300],
  ]);
});

test('round contours lose dense samples while concave corners and tiny polygons survive', () => {
  drawing();
  const points = Array.from({length: 121}, (_, i) => [
    200 + 100 * Math.cos((i * Math.PI) / 60),
    200 + 100 * Math.sin((i * Math.PI) / 60),
  ]);
  const circle = simplifyContour(points, 8);
  assert.ok(circle.length >= 6 && circle.length <= 12);
  assert.deepEqual(
    simplifyContour(
      [
        [0, 0],
        [50, 0],
        [100, 0],
        [100, 100],
        [50, 40],
        [0, 100],
      ],
      8,
    ),
    [
      [0, 0],
      [100, 0],
      [100, 100],
      [50, 40],
      [0, 100],
    ],
  );
  assert.equal(
    simplifyContour(
      [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
      ],
      8,
    ).length,
    3,
  );
});

test('YOLO and COCO exports use the same visual name as detection results', async () => {
  const exportFrames = [
    {
      image: {arrayBuffer: async () => new ArrayBuffer(0)},
      width: 100,
      height: 100,
      mode: 'visual',
      detections: [{class_id: 0, label: '行人', box: [10, 10, 50, 50]}],
    },
  ];
  for (const format of ['yolo', 'coco']) {
    const blob = await buildTrainingZip(format, exportFrames, ['行人']);
    const zip = await JSZip.loadAsync(await blob.arrayBuffer());
    if (format === 'yolo') {
      assert.match(await zip.file('data.yaml').async('string'), /行人/);
    } else {
      assert.equal(
        JSON.parse(
          await zip.file('annotations/instances_train.json').async('string'),
        ).categories[0].name,
        '行人',
      );
    }
  }
});
