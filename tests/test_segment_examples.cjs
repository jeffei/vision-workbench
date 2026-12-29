const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {imageExamples, allowedModes} = require('../frontend/segment/config.mjs');

test('all segmentation examples have a source, a local image and valid presets', () => {
  for (const [key, {source, file, words, preset}] of Object.entries(
    imageExamples,
  )) {
    assert.ok(source && words.length, key);
    assert.ok(fs.existsSync('web/assets/' + (file || `sam-${key}.jpg`)), key);
    if (preset) {
      const mode = preset.box ? 'prompt' : preset.text ? 'concept' : 'auto';
      assert.ok(allowedModes(preset.model).includes(mode), key);
      if (preset.text) {
        assert.ok(words.includes(preset.text), key);
      }
      if (preset.box) {
        const [x1, y1, x2, y2] = preset.box;
        assert.ok(x1 >= 0 && y1 >= 0 && x2 > x1 && y2 > y1, key);
      }
    }
  }
});

test('image filters apply only to modes that consume the corresponding score', () => {
  const {imageDefaults} = require('../frontend/segment/config.mjs');
  for (const model of ['sam-vit-b', 'sam2.1-tiny', 'sam3']) {
    assert.deepEqual(imageDefaults(model, 'prompt'), {});
    assert.equal(imageDefaults(model, 'auto').stability_threshold, 0.95);
  }
  for (const mode of ['text', 'exemplar']) {
    assert.deepEqual(imageDefaults('sam3', mode), {score_threshold: 0.5});
  }
  assert.deepEqual(imageDefaults('eomt', 'semantic'), {});
  assert.deepEqual(imageDefaults('eomt', 'instance'), {score_threshold: 0.5});
  assert.deepEqual(imageDefaults('eomt', 'panoptic'), {
    score_threshold: 0.8,
    overlap_threshold: 0.8,
  });
});
