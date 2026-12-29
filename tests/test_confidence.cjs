const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {scenes} = require('../frontend/detect/scenes.mjs');
const {filterDetections, paint} = require('../frontend/detect/results.mjs');

const data = {
  threshold: 0.05,
  prompt_mode: 'text',
  classes: ['person'],
  detections: [0.1, 0.25, 0.7, 0.95].map((confidence) => ({
    class_id: 0,
    label: 'person',
    confidence,
    box: [0, 0, 10, 10],
  })),
};

test('filtering in either direction preserves all candidates and the inference threshold', () => {
  for (const [threshold, count] of [
    [0.6, 2],
    [0.95, 1],
    [0.05, 4],
    [0.7, 2],
    [0.25, 3],
  ]) {
    const result = filterDetections(data, threshold);
    assert.equal(result.threshold, threshold);
    assert.equal(result.inference_threshold, 0.05);
    assert.equal(result.detections.length, count);
    assert.equal(data.detections.length, 4);
  }
});

test('training export uses the latest threshold for every frame', () => {
  const frames = [data, data];
  for (const [threshold, expected] of [
    [0.7, 2],
    [0.05, 4],
  ]) {
    for (const frame of frames) {
      assert.equal(
        filterDetections(frame, threshold).detections.length,
        expected,
      );
    }
  }
});

test('visual names apply to display and training frames only in visual mode', () => {
  for (const source of [{prompt_mode: 'visual'}, {mode: 'visual'}]) {
    const frame = {...data, ...source};
    const result = filterDetections(frame, 0.25, '  行人  ');
    assert.deepEqual(result.classes, ['行人']);
    assert.ok(result.detections.every((d) => d.label === '行人'));
    assert.equal(
      filterDetections(frame, 0.25, ' ').detections[0].label,
      'object0',
    );
  }
  assert.equal(
    filterDetections(data, 0.25, '行人').detections[0].label,
    'person',
  );
});

test('official detection examples have an image and bilingual prompts', () => {
  const refExamples = Object.values(scenes).filter((cfg) =>
    cfg.group.includes('RefCOCOg'),
  );
  assert.equal(refExamples.length, 5);
  assert.equal(Object.keys(scenes).length, 11);
  for (const [name, cfg] of Object.entries(scenes)) {
    assert.ok(
      fs.existsSync('web' + (cfg.image || '/assets/detect/' + name)),
      name,
    );
    assert.match(name, /\.jpg$/);
    assert.ok(cfg.ref.trim() && cfg.ref.length <= 256, name);
    assert.match(cfg.zh, /[一-龥]/);
    assert.equal(cfg.en.split(',').length, cfg.zh.split('，').length);
  }
});

test('dense detections keep all boxes and prefer the more confident overlapping label', () => {
  const ctx = {};
  const canvas = {width: 640, height: 480, getContext: () => ctx};
  let boxes = 0;
  const labels = [];
  Object.assign(ctx, {
    clearRect() {},
    drawImage() {},
    strokeRect() {
      boxes++;
    },
    fillRect() {},
    measureText() {
      return {width: 40};
    },
    fillText(t) {
      labels.push(t);
    },
  });
  const result = {
    detections: [0.4, 0.8].map((confidence) => ({
      label: 'boat',
      confidence,
      class_id: 0,
      box: [20, 50, 50, 110],
    })),
  };
  paint(canvas, {}, result, true);
  assert.equal(boxes, 2);
  assert.deepEqual(labels, ['boat 80%']);
  assert.equal(result.detections[0].confidence, 0.4);
});

test('visual prompts show both bus.jpg bollard scores when the upper labels collide', () => {
  const ctx = {};
  const canvas = {getContext: () => ctx};
  Object.assign(canvas, {
    width: 810,
    height: 1080,
    clientWidth: 942,
    clientHeight: 396,
  });
  const labels = [];
  Object.assign(ctx, {
    clearRect() {},
    drawImage() {},
    strokeRect() {},
    measureText(t) {
      return {width: t.length > 4 ? 200 : 70};
    },
    fillRect(x, y, w, h) {
      if (this.fillStyle.length === 7) {
        labels.push({x, y, w, h});
      }
    },
    fillText(t) {
      labels[labels.length - 1].text = t;
    },
  });
  const result = {
    prompt_mode: 'visual',
    detections: [
      {
        label: 'object0',
        confidence: 0.9408,
        class_id: 0,
        box: [426, 661, 460, 760],
      },
      {
        label: 'object0',
        confidence: 0.9386,
        class_id: 0,
        box: [659, 626, 687, 714],
      },
    ],
  };
  for (const [left, right, expected] of [
    [0.9408, 0.9386, ['object0 94%', 'object0 94%']],
    [0.6823, 0.814, ['object0 81%', 'object0 68%']],
  ]) {
    labels.length = 0;
    result.detections[0].confidence = left;
    result.detections[1].confidence = right;
    paint(canvas, {}, result, true);

    assert.deepEqual(
      labels.map((r) => r.text),
      expected,
    );
    const [a, b] = labels;
    assert.ok(
      a.x + a.w <= b.x ||
        b.x + b.w <= a.x ||
        a.y + a.h <= b.y ||
        b.y + b.h <= a.y,
    );
    for (const r of labels) {
      assert.ok(r.x >= 0 && r.x + r.w <= 810 && r.y >= 0 && r.y + r.h <= 1080);
    }
  }
  labels.length = 0;
  ctx.measureText = (t) => ({width: t.includes(' ') ? 900 : 70});
  paint(canvas, {}, result, true);
  assert.deepEqual(
    labels.map((r) => r.text),
    ['81%', '68%'],
  );
});
