import {
  decodeImage,
  makeCanvas,
  readImage,
  request,
  toBlob,
} from '../shared/media.mjs';
import {imageExamples, tasks} from './config.mjs';

export async function readInput(input) {
  const media = await readImage(input);
  const scale = Math.min(1, 1600 / Math.max(media.width, media.height));
  const image = makeCanvas(
    Math.round(media.width * scale),
    Math.round(media.height * scale),
    media.image,
  );
  return {
    ...media,
    words: imageExamples[media.example]?.words,
    width: image.width,
    height: image.height,
    image,
    blob: await toBlob(image),
    scale,
  };
}

const palette = [
  '#50e5c2',
  '#58bdff',
  '#d39aff',
  '#f5cf70',
  '#fa86a2',
  '#9bde73',
];

/** Keep the backend order and IDs when assigning preview and list colors. */
export function colorMasks(masks) {
  const used = new Set();
  let extra = 0;
  return masks.map((mask, index) => {
    let color = mask.color || palette[index];
    // Continue around the color wheel instead of repeating the first six colors.
    if (!color || used.has(color)) {
      const hue = (++extra * 137.508) % 360;
      color = `hsl(${hue.toFixed(2)} 78% 62%)`;
    }
    used.add(color);
    return {...mask, source_id: mask.id, color};
  });
}

export function maskScoreLabel(mode) {
  if (mode === 'semantic' || mode === 'panoptic') {
    return null;
  }
  return ['text', 'exemplar', 'instance'].includes(mode)
    ? '置信度'
    : '估计 IoU';
}

/** Reorder only list indices. Selection, canvases and exports use the original indices. */
export function maskOrder(masks, order) {
  const indices = masks.map((_, i) => i);
  if (order === 'model') {
    return indices;
  }
  return indices.sort(
    (a, b) => (masks[b][order] ?? -1) - (masks[a][order] ?? -1),
  );
}

async function dinoResult(form, mode) {
  form.append('task', mode);
  const result = await request('/api/eomt', form);
  const masks = await Promise.all(
    result.regions.map(async (region) => {
      const img = await decodeImage('data:image/png;base64,' + region.png);
      const c = makeCanvas(result.width, result.height);
      const x = c.getContext('2d');
      x.imageSmoothingEnabled = false;
      x.drawImage(img, 0, 0, c.width, c.height);
      const pixels = x.getImageData(0, 0, c.width, c.height);
      let area = 0;
      for (let i = 0; i < pixels.data.length; i += 4) {
        const value = pixels.data[i + 3];
        if (value) {
          area++;
        }
        pixels.data[i] = pixels.data[i + 1] = pixels.data[i + 2] = value;
        pixels.data[i + 3] = 255;
      }
      x.putImageData(pixels, 0, 0);
      return {...region, area, png: c.toDataURL('image/png').split(',')[1]};
    }),
  );
  return {
    score_threshold: result.score_threshold,
    overlap_threshold: result.overlap_threshold,
    model: result.model,
    mode,
    width: result.width,
    height: result.height,
    elapsed_ms: result.elapsed_ms,
    masks,
  };
}

async function maskCanvas(record, width, height) {
  const im = await decodeImage('data:image/png;base64,' + record.png);
  const c = makeCanvas(width, height);
  const x = c.getContext('2d');
  x.drawImage(im, 0, 0);
  const pixels = x.getImageData(0, 0, c.width, c.height);
  // The SAM PNG stores coverage in the grayscale channel.
  for (let i = 0; i < pixels.data.length; i += 4) {
    pixels.data[i + 3] = pixels.data[i];
  }
  x.putImageData(pixels, 0, 0);
  x.globalCompositeOperation = 'source-in';
  x.fillStyle = record.color;
  x.fillRect(0, 0, width, height);
  return c;
}

/** Only the paint order depends on area so small regions stay visible. */
export function composeMasks({width, height, masks}, images) {
  const all = makeCanvas(width, height);
  const ctx = all.getContext('2d');
  masks
    .map((mask, i) => ({area: mask.area, image: images[i]}))
    .sort((a, b) => b.area - a.area)
    .forEach(({image}) => ctx.drawImage(image, 0, 0));
  return all;
}

/** Normalizes EoMT and SAM results into per-mask canvases for the viewer. */
export async function segment(media, form, mode, text, prompts) {
  form.append('file', media.blob, 'input.png');
  let data;
  if (mode in tasks) {
    data = await dinoResult(form, mode);
  } else {
    form.append('mode', mode);
    if (mode === 'text') {
      form.append('text', text.trim());
    }
    form.append('prompts', JSON.stringify(prompts));
    data = await request('/api/segment', form);
  }
  data.masks = colorMasks(data.masks);
  const images = await Promise.all(
    data.masks.map((mask) => maskCanvas(mask, media.width, media.height)),
  );
  return {
    data,
    images,
    all: mode === 'prompt' ? null : composeMasks(data, images),
  };
}
