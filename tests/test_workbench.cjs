const {test, before, after, beforeEach, afterEach} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {chromium} = require('playwright-core');
const JSZip = require('../web/vendor/jszip.min.js');
const {classColor} = require('../frontend/detect/results.mjs');

const models = [
  {
    id: 'yoloe-v8s',
    label: 'YOLOE-v8-S',
    language: 'en',
    modes: ['text', 'visual', 'free'],
    relate: true,
  },
  {
    id: 'wedetect-base',
    label: 'WeDetect-Base',
    language: 'zh',
    modes: ['text', 'free'],
    relate: true,
  },
  {
    id: 'wedetect-ref-2b',
    label: 'WeDetect-Ref-2B',
    language: 'zh-en',
    modes: ['ref'],
  },
].map((m) => ({...m, ready_modes: m.modes}));
const detections = [
  {label: 'boat', confidence: 0.7, class_id: 4, box: [20, 50, 50, 110]},
  {label: 'person', confidence: 0.9, class_id: 1, box: [120, 50, 150, 110]},
];
const candidates = [0.8, 0.25].map((score, id) => ({
  score,
  id,
  subject: 1,
  object: 0,
  predicate: 'riding',
}));
let browser;
let page;
let errors;
let api;
let calls;
const click = (id) => page.click('#' + id);
const select = (id, value) => page.selectOption('#' + id, value);
const text = (id) => page.locator('#' + id).textContent();
const wait = (id, value) =>
  page.waitForFunction(
    ([id, value]) => document.getElementById(id)?.textContent.includes(value),
    [id, value],
  );

async function slider(id, value) {
  await page.locator('#' + id).evaluate((el, v) => {
    Object.getOwnPropertyDescriptor(
      HTMLInputElement.prototype,
      'value',
    ).set.call(el, v);
    el.dispatchEvent(new Event('input', {bubbles: true}));
  }, value);
}

async function open(path = '/') {
  await page.goto('http://workbench.test' + path);
  await wait(
    path.includes('segment')
      ? 'sam-resolution'
      : path.includes('relate')
        ? 'rel-resolution'
        : 'resolution',
    '×',
  );
  await wait('connection', '已连接');
}

async function download(id) {
  const [file] = await Promise.all([page.waitForEvent('download'), click(id)]);
  return fs.readFileSync(await file.path());
}
before(async () => {
  browser = await chromium.launch({channel: 'chrome'});
});
after(async () => browser?.close());
beforeEach(async () => {
  page = await browser.newPage();
  page.setDefaultTimeout(8000);
  calls = [];
  errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  api = {
    '/api/health': {models},
    '/api/relate/models': {
      models: [
        {
          id: 'relsgg-vits16plus',
          description: 'S',
          backend: 'CPU',
          installed: true,
        },
      ],
    },
    '/api/detect': {
      threshold: 0.05,
      model: 'YOLOE',
      classes: ['boat', 'person'],
      inference_ms: 10,
      detections,
      width: 810,
      height: 1080,
      prompt_mode: 'free',
    },
    '/api/relate': {
      relation_limit: 24,
      relation_candidates: candidates,
      relation_ms: 123,
      total_ms: 200,
      detections,
    },
    '/api/segment/status': {
      models: ['sam-vit-b', 'sam2.1-tiny', 'sam3'].map((id) => ({
        id,
        ready: true,
      })),
    },
    '/api/eomt/status': {
      panoptic: {missing: []},
      semantic: {missing: []},
      instance: {missing: []},
    },
  };
  // Serve only bundled files and fixtures, without a Python process or downloaded weights.
  await page.route('**/*', (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path.startsWith('/api/')) {
      calls.push(path);
      return route.fulfill({json: api[path]});
    }
    return route.fulfill({path: 'web' + (path === '/' ? '/index.html' : path)});
  });
});
afterEach(async () => {
  await page.close();
  assert.deepEqual(errors, []);
});

test('workspaces align the slider and use the same responsive column widths', async () => {
  async function measure() {
    const layouts = [];
    for (const width of [390, 799, 859, 1001, 1280, 1600]) {
      await page.setViewportSize({width, height: 695});
      layouts.push(
        await page.locator('main:not(.hidden)').evaluate((main) => {
          const slider = main.querySelector('.intro input[type=range]');
          const workspace = main.querySelector(
            '.workspace, .rel-workspace, .sam-workspace',
          );
          const rows = Array.from(slider.parentElement.children, (el) => {
            const {x, y, width, height} = el.getBoundingClientRect();
            return [x, y, width, height];
          });
          return {
            rows,
            columns: getComputedStyle(workspace).gridTemplateColumns,
          };
        }),
      );
    }
    return layouts;
  }
  await open();
  const detection = await measure();
  await page.click('[data-workspace=relate]');
  assert.deepEqual(await measure(), detection);
  await open('/segment.html');
  assert.deepEqual(await measure(), detection);
});

test('opacity stays in the header while SAM 3 tracking settings change', async () => {
  await open('/segment.html');
  const opacity = page.locator('.intro .sam-opacity #opacity');
  const confidence = page.locator('.sam-sidebar .sam-config #video-threshold');
  await slider('opacity', 0.65);
  const position = await opacity.boundingBox();
  await select('sam-model', 'sam3');
  await select('sam-mode', 'video');
  await page.waitForSelector('#video-prompt-mode:enabled');
  for (const mode of ['text', 'prompt', 'exemplar']) {
    await select('video-prompt-mode', mode);
    assert.equal(await confidence.count(), mode === 'prompt' ? 0 : 1);
    assert.equal(await page.locator('#opacity').count(), 1);
    assert.equal(await opacity.inputValue(), '0.65');
    assert.deepEqual(await opacity.boundingBox(), position);
  }
  await select('sam-model', 'sam2.1-tiny');
  assert.equal(await confidence.count(), 0);
  await select('sam-mode', 'auto');
  assert.deepEqual(await opacity.boundingBox(), position);
  assert.equal(await opacity.inputValue(), '0.65');
});

test('slider filters locally, preserves frame count, class colors and JSON threshold', async () => {
  await open();
  assert.equal(await text('confidence-value'), '0.60');
  await click('run');
  await wait('mode', '检测完成');
  for (const [value, count] of [
    [0.8, 1],
    [0.95, 0],
    [0.05, 2],
    [0.8, 1],
  ]) {
    await slider('confidence', value);
    assert.equal(await text('count'), String(count));
    assert.equal(await text('frame-count'), '1 帧已分析');
  }
  const color = await page
    .locator('.bar-fill')
    .evaluate((el) => el.style.backgroundColor);
  const expected = await page.evaluate((value) => {
    const el = document.createElement('div');
    el.style.color = value;
    return el.style.color;
  }, classColor(1));
  assert.equal(color, expected);
  const data = JSON.parse(await download('export-json'));
  assert.equal(data.threshold, 0.8);
  assert.deepEqual(data.detections, [detections[1]]);
  assert.equal(calls.filter((path) => path === '/api/detect').length, 1);
});

test('Detect lists only the retained example filenames', async () => {
  await open();
  const options = page.locator('#detect-example option:not([hidden])');
  const labels = await options.allTextContents();
  assert.equal(labels.length, 11);
  assert.deepEqual(
    labels,
    await options.evaluateAll((items) => items.map((item) => item.value)),
  );
  for (const label of labels) {
    assert.match(label, /^[\w-]+\.jpg$/);
    assert.doesNotMatch(label, /^(boats?|airport)\.jpg$/);
  }
});

test('late detection uses the latest slider value, switching images clears old results', async () => {
  let release;
  const blocked = new Promise((resolve) => {
    release = resolve;
  });
  await page.route('**/api/detect', async (route) => {
    await blocked;
    await route.fallback();
  });
  await open();
  await click('run');
  await slider('confidence', 0.8);
  release();
  await wait('mode', '检测完成');
  assert.equal(await text('count'), '1');
  await select('detect-example', 'backpack.jpg');
  await wait('filename', 'backpack.jpg');
  await slider('confidence', 0.05);
  assert.equal(await text('count'), '—');
  assert.equal(await text('training-count'), '0 张图像');
  api['/api/detect'].detections = [];
  await click('run');
  await wait('mode', '检测完成');
  assert.equal(await text('count'), '0');
});

test('Detect asks before downloading over 1 GB and cancellation sends no detection request', async () => {
  const large = {
    ...models[1],
    id: 'wedetect-large',
    label: 'WeDetect-Large',
    ready_modes: [],
    download_bytes: {text: 3_199_339_242, free: 1_000_000_000},
  };
  api['/api/health'].models = [...models, large];
  const messages = [];
  page.on('dialog', (dialog) => {
    messages.push(dialog.message());
    return messages.length === 1 ? dialog.dismiss() : dialog.accept();
  });
  await open();
  await select('model-select', large.id);
  await click('run');
  await wait('mode', '检测完成');
  await select('prompt-select', 'text');
  assert.equal(messages.length, 0);
  await click('run');
  assert.match(messages[0], /WeDetect-Large.*3\.20 GB/);
  assert.equal(await text('mode'), '等待检测');
  assert.equal(calls.filter((path) => path === '/api/detect').length, 1);

  await page.route('**/api/detect', (route) => {
    large.download_bytes.text = 0;
    large.ready_modes = ['text'];
    return route.fallback();
  });
  await click('run');
  await wait('model-state', '已就绪');
  await click('run');
  await wait('mode', '检测完成');
  assert.equal(messages.length, 2);
  assert.equal(calls.filter((path) => path === '/api/detect').length, 3);
});

test('detector changes preserve language inputs and discard previous detections', async () => {
  await open();
  await select('prompt-select', 'text');
  await page.fill('#classes', 'helmet, bus');
  await click('run');
  await wait('mode', '检测完成');
  await select('model-select', 'wedetect-base');
  assert.equal(await text('count'), '—');
  assert.equal(await text('training-count'), '0 张图像');
  assert.match(await page.inputValue('#classes'), /公共汽车/);
  await page.fill('#classes', '安全帽，公交车');
  await select('model-select', 'yoloe-v8s');
  assert.equal(await page.inputValue('#classes'), 'helmet, bus');
  await select('prompt-select', 'visual');
  await select('model-select', 'wedetect-base');
  assert.equal(await page.inputValue('#prompt-select'), 'text');
  assert.equal(await page.inputValue('#classes'), '安全帽，公交车');
  await select('model-select', 'wedetect-ref-2b');
  assert.equal(await page.inputValue('#prompt-select'), 'ref');
  assert.equal(await page.locator('#prompt-select option').count(), 1);
  await page.fill('#ref-query', '右侧，戴眼镜的人');
  await select('model-select', 'wedetect-base');
  await select('model-select', 'wedetect-ref-2b');
  assert.equal(await page.inputValue('#ref-query'), '右侧，戴眼镜的人');
});

test('reference preview, drawing and imported reference work before first detection', async () => {
  await open();
  await select('prompt-select', 'visual');
  assert.equal(
    await page.locator('#ref-thumb').evaluate((el) => el.width),
    810,
  );
  await click('enlarge-reference');
  const rect = await page.locator('#ref-editor').boundingBox();
  const x = rect.x + rect.width / 2;
  const y = rect.y + rect.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + 40, y + 40);
  await page.mouse.up();
  await click('close-ref');
  assert.match(await text('region-status'), /已标注 1/);
  await select('reference-source', 'imported');
  assert.equal(await text('upload-reference'), '选择参考图片');
  assert.ok(await page.isDisabled('#enlarge-reference'));
  await page.setInputFiles('#reference-file', 'web/assets/sports.jpg');
  await wait('upload-reference', '更换参考图片');
  assert.equal(
    await page.locator('#ref-thumb').evaluate((el) => el.width),
    1280,
  );
});

test('relation review survives filtering and is included in focused evidence', async () => {
  await open('/#relate');
  await click('rel-run');
  await wait('rel-status', '分析完成');
  await page.click('.rel-evidence');
  await page.click('[data-state=confirmed]');
  await slider('rel-threshold', 0.95);
  assert.equal(await text('rel-count'), '0');
  await slider('rel-threshold', 0.2);
  assert.equal(await text('rel-reviewed'), '1');
  await page.locator('.rel-evidence').first().click();
  const zip = await JSZip.loadAsync(await download('rel-export'));
  const result = JSON.parse(await zip.file('relations.json').async('string'));
  assert.equal(result.relations[0].review, 'confirmed');
  assert.equal(result.annotation_view, 'focused');
  assert.equal(result.evidence_relation_index, 0);
  assert.equal(calls.filter((path) => path === '/api/relate').length, 1);
});

test('first segmentation card follows the selected model across modes', async () => {
  await open('/segment.html');
  const name = page.locator(
    '.sam-sidebar > section:first-child .sam-model-name',
  );
  assert.equal(await name.textContent(), 'sam_vit_b_01ec64');
  await select('sam-model', 'sam3');
  for (const mode of ['auto', 'concept', 'prompt', 'video']) {
    await select('sam-mode', mode);
    assert.equal(await name.textContent(), 'sam3');
  }
  await select('sam-model', 'sam2.1-tiny');
  assert.equal(await name.textContent(), 'sam2.1_hiera_tiny');
});

test('image score filters follow the model and prompt type', async () => {
  await open('/segment.html?model=sam3');
  await select('sam-mode', 'concept');
  await slider('image-score', 0.37);
  await select('concept-mode', 'exemplar');
  assert.equal(await text('image-score-value'), '0.50');
  await select('concept-mode', 'text');
  assert.equal(await text('image-score-value'), '0.37');
  api['/api/segment'] = {
    mode: 'text',
    score_threshold: 0.37,
    width: 1600,
    height: 1067,
    elapsed_ms: 10,
    masks: [],
  };
  const request = page.waitForRequest('**/api/segment');
  await click('sam-run');
  const body = (await request).postDataBuffer().toString();
  assert.match(body, /name="score_threshold"\r\n\r\n0\.37/);
  assert.doesNotMatch(body, /pred_iou_threshold|stability_threshold/);
  await wait('status', '分割完成');
  await page.getByRole('button', {name: '恢复默认'}).click();
  assert.equal(await text('image-score-value'), '0.50');
  await select('sam-mode', 'prompt');
  for (const model of ['sam3', 'sam2.1-tiny', 'sam-vit-b']) {
    await select('sam-model', model);
    assert.equal(await page.inputValue('#sam-mode'), 'prompt');
    assert.equal(
      await page.locator('#prompt-panel input[type="range"]').count(),
      0,
    );
    assert.equal(await page.locator('#prompt-panel .sam-reset').count(), 0);
    assert.equal(await page.locator('#prompt-count').count(), 1);
  }
  await select('sam-model', 'eomt');
  assert.equal(await text('image-overlap-value'), '0.80');
  await select('sam-mode', 'instance');
  assert.equal(await text('image-score-value'), '0.50');
  assert.equal(await page.locator('#image-overlap').count(), 0);
  await select('sam-mode', 'semantic');
  assert.equal(await page.locator('.sam-config').count(), 0);
});

test('automatic mask settings apply on the next segmentation request', async () => {
  await open('/segment.html');
  assert.equal(await page.inputValue('#sam-stability'), '0.95');
  assert.equal(await text('sam-points-value'), '8 × 8');
  assert.equal(await text('sam-pred-iou-value'), '0.88');
  await select('sam-model', 'sam2.1-tiny');
  assert.equal(await text('sam-pred-iou-value'), '0.80');
  await select('sam-model', 'sam3');
  await slider('sam-stability', 0.85);
  await slider('sam-points', 12);
  await slider('sam-pred-iou', 0.76);
  api['/api/segment'] = {
    mode: 'auto',
    stability_threshold: 0.85,
    points_per_side: 12,
    pred_iou_threshold: 0.76,
    width: 1600,
    height: 1067,
    elapsed_ms: 200,
    masks: [],
  };
  const request = page.waitForRequest('**/api/segment');
  await click('sam-run');
  const body = (await request).postDataBuffer().toString();
  assert.match(body, /name="stability_threshold"\r\n\r\n0\.85/);
  assert.match(body, /name="points_per_side"\r\n\r\n12/);
  assert.match(body, /name="pred_iou_threshold"\r\n\r\n0\.76/);
  await wait('status', '分割完成');
  await slider('sam-stability', 0.9);
  assert.match(
    await page.locator('#auto-panel [role="status"]').textContent(),
    /当前结果使用 12 × 12.*0\.76.*0\.85/,
  );
  await page.getByRole('button', {name: '恢复默认'}).click();
  assert.equal(await text('sam-points-value'), '8 × 8');
  assert.equal(await text('sam-pred-iou-value'), '0.88');
  assert.equal(await text('sam-stability-value'), '0.95');
  await select('sam-mode', 'prompt');
  assert.equal(await page.locator('#sam-stability').count(), 0);
});

test('mask selection enables exports and stops old pulses on selection or reset', async () => {
  await open('/segment.html');
  const png = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.getContext('2d').fillRect(0, 0, 3, 3);
    return canvas.toDataURL().split(',')[1];
  });
  api['/api/segment'] = {
    model: 'SAM ViT-B',
    stability_threshold: 0.95,
    points_per_side: 8,
    pred_iou_threshold: 0.88,
    mode: 'auto',
    width: 1600,
    height: 1067,
    elapsed_ms: 200,
    masks: [
      {id: 1, png, area: 10, score: 0.9},
      {id: 2, png, area: 100, score: 0.8},
    ],
  };
  await click('sam-run');
  await wait('status', '分割完成');
  assert.equal(
    await page.locator('.sam-model-name').textContent(),
    'sam_vit_b_01ec64',
  );
  assert.ok(await page.isDisabled('#export-mask'));
  await page.evaluate(() => {
    window.canceled = [];
    const cancel = window.cancelAnimationFrame.bind(window);
    window.cancelAnimationFrame = (id) => {
      if (id) {
        window.canceled.push(id);
      }
      cancel(id);
    };
  });
  await page.locator('.mask-card').first().click();
  assert.ok(await page.isEnabled('#export-mask'));
  assert.equal(await page.inputValue('#mask-order'), 'score');
  await select('mask-order', 'area');
  const cards = page.locator('.mask-card');
  assert.match(await cards.first().innerText(), /掩膜 2/);
  assert.equal(await cards.last().getAttribute('aria-pressed'), 'true');
  await cards.first().click();
  await select('mask-order', 'score');
  assert.equal(await cards.last().getAttribute('aria-pressed'), 'true');
  assert.equal(calls.filter((path) => path === '/api/segment').length, 1);
  const annotations = JSON.parse(await download('export-json'));
  assert.equal(annotations.selected_mask, 2);
  assert.deepEqual(
    annotations.masks.map((m) => [m.id, m.source_id, m.area]),
    [
      [1, 1, 10],
      [2, 2, 100],
    ],
  );
  assert.match(
    await page.locator('.mask-card').first().innerText(),
    /掩膜 1.*\n.*0\.900/,
  );
  const borders = await page
    .locator('.mask-card')
    .evaluateAll((nodes) =>
      nodes.map((node) => getComputedStyle(node).borderLeftColor),
    );
  assert.deepEqual(borders, ['rgb(80, 229, 194)', 'rgb(88, 189, 255)']);
  await select('sam-mode', 'prompt');
  assert.ok(await page.isDisabled('#export-mask'));
  assert.ok(await page.evaluate(() => window.canceled.length >= 2));
  await click('sam-canvas');
  await select('sam-tool', 'negative');
  await click('sam-canvas');
  assert.match(await text('prompt-count'), /2 个点/);
  await click('undo');
  assert.match(await text('prompt-count'), /1 个点/);
});

test('SAM confirms on run and shows transfer, verification and inference in order', async () => {
  const state = api['/api/segment/status'];
  const model = {
    id: 'sam-vit-l',
    label: 'SAM ViT-L',
    runtime: true,
    download_bytes: 1249524607,
    confirm_download: true,
  };
  state.models.push(model);
  const messages = [];
  page.on('dialog', (dialog) => {
    messages.push(dialog.message());
    return messages.length === 1 ? dialog.dismiss() : dialog.accept();
  });
  await open('/segment.html');
  await select('sam-model', model.id);
  assert.equal(messages.length, 0);
  assert.equal(await text('model-state'), '首次分割下载约 1.25 GB');
  await click('sam-run');
  assert.match(messages[0], /SAM ViT-L.*1\.25 GB[\s\S]+确认下载并开始分割/);
  assert.equal(await text('status'), '待分割');
  assert.equal(await page.inputValue('#sam-model'), model.id);
  assert.ok(!calls.includes('/api/segment'));

  let release;
  const blocked = new Promise((resolve) => {
    release = resolve;
  });
  api['/api/segment'] = {
    mode: 'auto',
    width: 1600,
    height: 1067,
    masks: [],
    elapsed_ms: 100,
  };
  await page.route('**/api/segment', async (route) => {
    await blocked;
    await route.fallback();
  });
  const request = page.waitForRequest('**/api/segment');
  await click('sam-run');
  try {
    assert.match(
      (await request).postData(),
      /name="confirm_download"\r\n\r\nsam-vit-l/,
    );
    await wait('progress', '下载并校验后自动分割');
    state.download = {
      file: 'sam_vit_l_0b3195.pth',
      received: 624762304,
      total: model.download_bytes,
    };
    await wait('progress', 'sam_vit_l_0b3195.pth · 50% / 1.25 GB');
    state.download.received = state.download.total;
    await wait('sam-loading', '正在校验权重');
    state.download = null;
    state.progress = '正在加载 SAM ViT-L';
    Object.assign(model, {
      ready: true,
      download_bytes: 0,
      confirm_download: false,
    });
    await wait('progress', state.progress);
  } finally {
    release();
  }
  await wait('status', '分割完成');
  await click('sam-run');
  await wait('status', '分割完成');
  assert.equal(messages.length, 2);
});

test('SAM video preserves prompts on cancel and submits consent on retry', async () => {
  api['/api/segment/status'].models.push({
    id: 'sam2.1-large',
    label: 'SAM 2.1 Large',
    runtime: true,
    download_bytes: 898083611,
    confirm_download: true,
  });
  const messages = [];
  page.on('dialog', (dialog) => {
    messages.push(dialog.message());
    return messages.length === 1 ? dialog.dismiss() : dialog.accept();
  });
  await open('/segment.html');
  await select('sam-model', 'sam2.1-large');
  await select('sam-mode', 'video');
  await wait('video-size', '12 帧');
  assert.equal(messages.length, 0);
  assert.ok(await page.isDisabled('#video-run'));
  await click('video-canvas');
  await click('video-run');
  assert.match(messages[0], /SAM 2\.1 Large.*899 MB[\s\S]+确认下载并开始跟踪/);
  assert.ok(!calls.includes('/api/segment/video'));
  assert.match(await text('video-prompt-count'), /1 个点/);

  let release;
  const blocked = new Promise((resolve) => {
    release = resolve;
  });
  await page.route('**/api/segment/video', async (route) => {
    await blocked;
    await route.fulfill({json: {frames: [[]], elapsed_ms: 100}});
  });
  api['/api/segment/status'].download = {
    file: 'sam2.1_hiera_large.pt',
    received: 449041806,
    total: 898083611,
  };
  const request = page.waitForRequest('**/api/segment/video');
  await click('video-run');
  try {
    assert.match(
      (await request).postData(),
      /name="confirm_download"\r\n\r\nsam2\.1-large/,
    );
    await wait('progress', 'sam2.1_hiera_large.pt · 50% / 899 MB');
  } finally {
    release();
  }
  await wait('video-state', '未找到目标');
  assert.equal(await page.locator('#sam-loading').count(), 0);
});

test('SAM menus list automatic segmentation first without resetting a compatible selection', async () => {
  await open('/segment.html');
  assert.equal(await page.inputValue('#sam-mode'), 'auto');
  await select('sam-mode', 'prompt');
  for (const model of ['sam-vit-b', 'sam2.1-tiny', 'sam3']) {
    await select('sam-model', model);
    assert.equal(
      await page.locator('#sam-mode option').first().getAttribute('value'),
      'auto',
    );
    assert.equal(await page.inputValue('#sam-mode'), 'prompt');
  }
});

test('segmentation credits follow the image and presets are opt-in', async () => {
  await open('/segment.html');
  await select('sam-example', 'coffee');
  await wait('file-name', 'coffee.jpg');
  assert.equal(await text('source-note'), 'SAM 2 · 官方演示视频首帧');
  assert.equal(await page.inputValue('#sam-model'), 'sam-vit-b');
  const preset = page.getByRole('button', {name: /载入推荐配置/});
  await preset.click();
  assert.equal(await page.inputValue('#sam-model'), 'sam2.1-tiny');
  await wait('prompt-count', '已框选');
  await select('sam-example', 'court');
  await wait('file-name', 'court.jpg');
  await wait('prompt-count', '无框选');
  await preset.click();
  assert.equal(await page.inputValue('#sam-model'), 'sam3');
  assert.equal(await page.inputValue('#sam-text'), 'person');
  assert.ok(!calls.includes('/api/segment'));
  await page.setInputFiles('#sam-file', 'web/assets/sam-court.jpg');
  await wait('source-note', '本地上传');
  assert.equal(await preset.count(), 0);
});

test('SAM 3 presets and EoMT modes retain the selected scene', async () => {
  await open('/segment.html?model=sam3');
  await select('sam-mode', 'concept');
  await select('sam-example', 'dog');
  await wait('file-name', 'dog.jpg');
  assert.equal(await page.inputValue('#sam-text'), 'dog');
  await select('concept-mode', 'exemplar');
  assert.match(await text('prompt-count'), /框选示例/);
  await select('sam-model', 'eomt');
  assert.equal(await page.inputValue('#sam-mode'), 'panoptic');
  await select('sam-mode', 'semantic');
  assert.equal(await text('file-name'), 'dog.jpg');
});

test('sampled video detection exports successive half-second timestamps', async () => {
  await open();
  await page.setInputFiles('#file', 'web/assets/bedroom.mp4');
  await wait('media-kind', '视频');
  await click('run');
  await wait('mode', '检测完成');
  const zip = await JSZip.loadAsync(await download('export-training'));
  const frames = JSON.parse(await zip.file('sources.json').async('string'));
  assert.ok(frames.length >= 12);
  assert.deepEqual(
    frames.map((f) => f.seconds),
    frames.map((_, i) => i / 2),
  );
});

test('SAM video supports positive and negative points, one box and single playback', async () => {
  await open('/segment.html');
  await select('sam-model', 'sam2.1-tiny');
  await select('sam-mode', 'video');
  await wait('video-size', '12 帧');
  await click('video-canvas');
  await select('video-tool', 'negative');
  await click('video-canvas');
  await select('video-tool', 'box');
  const rect = await page.locator('#video-canvas').boundingBox();
  const x = rect.x + rect.width / 2;
  const y = rect.y + rect.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + 60, y + 60);
  await page.mouse.up();
  assert.equal(await text('video-prompt-count'), '2 个点 · 已框选');
  assert.ok(await page.isEnabled('#video-run'));
  await slider('video-seek', 10);
  await click('video-play');
  await wait('video-position', '12 / 12');
  await page.waitForSelector('#video-play[aria-label=Play]');
  assert.equal(await page.inputValue('#video-seek'), '11');
});
