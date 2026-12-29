const test = require('node:test');
const assert = require('node:assert/strict');
const {
  composeMasks,
  colorMasks,
  maskOrder,
  maskScoreLabel,
} = require('../frontend/segment/masks.mjs');

test('preserve backend IDs and order even when larger masks come later', () => {
  const items = [
    {id: 1, area: 3, score: 0.99, png: 'first'},
    {id: 2, area: 9, score: 0.8, png: 'second'},
    {id: 3, area: 9, score: 0.7, png: 'third'},
  ];
  const masks = colorMasks(items);
  assert.deepEqual(
    masks.map((m) => [m.id, m.source_id, m.png, m.score]),
    [
      [1, 1, 'first', 0.99],
      [2, 2, 'second', 0.8],
      [3, 3, 'third', 0.7],
    ],
  );
  assert.equal(items[0].id, 1);
  assert.deepEqual(colorMasks([]), []);
});

test('colors remain distinct for 40 masks and keep supplied region colors', () => {
  const masks = colorMasks(
    Array.from({length: 40}, (_, i) => ({id: i + 1, area: i + 1})),
  );
  assert.equal(new Set(masks.map((m) => m.color)).size, 40);
  const regions = colorMasks([
    {id: 1, area: 4, color: '#112233', label: 'cat'},
    {id: 2, area: 6, color: '#445566', label: 'dog'},
  ]);
  assert.deepEqual(
    regions.map((m) => [m.label, m.color]),
    [
      ['cat', '#112233'],
      ['dog', '#445566'],
    ],
  );
});

test('automatic mask overview draws larger regions first', () => {
  const draws = [];
  global.document = {
    createElement: () => ({
      getContext: () => ({drawImage: (image) => draws.push(image)}),
    }),
  };
  try {
    const masks = colorMasks([
      {id: 1, area: 10},
      {id: 2, area: 100},
    ]);
    composeMasks(
      {width: 800, height: 600, masks},
      masks.map((m) => m.source_id),
    );
    assert.deepEqual(draws, [2, 1]);
    assert.deepEqual(
      masks.map((m) => m.id),
      [1, 2],
    );
  } finally {
    delete global.document;
  }
});

test('sort either way without changing selection indices, colors or tied order', () => {
  const masks = colorMasks([
    {id: 1, area: 2, score: 0.9},
    {id: 2, area: 8, score: 0.5},
    {id: 3, area: 8, score: 0.95},
    {id: 4, area: 1, score: null},
  ]);
  const original = JSON.stringify(masks);
  assert.deepEqual(maskOrder(masks, 'area'), [1, 2, 0, 3]);
  assert.deepEqual(maskOrder(masks, 'score'), [2, 0, 1, 3]);
  assert.deepEqual(maskOrder(masks, 'model'), [0, 1, 2, 3]);
  assert.equal(JSON.stringify(masks), original);
});

test('score option follows the actual model output', () => {
  for (const mode of ['auto', 'prompt']) {
    assert.equal(maskScoreLabel(mode), '估计 IoU');
  }
  for (const mode of ['text', 'exemplar', 'instance']) {
    assert.equal(maskScoreLabel(mode), '置信度');
  }
  for (const mode of ['semantic', 'panoptic']) {
    assert.equal(maskScoreLabel(mode), null);
  }
});
