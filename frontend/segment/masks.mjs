import { decodeImage, makeCanvas, readImage, request, toBlob } from '../shared/media.mjs';
import { conceptExamples, tasks, modelForm } from './config.mjs';

export async function readInput(input) {
  const media = await readImage(input);
  const scale = Math.min(1, 1600 / Math.max(media.width, media.height));
  const image = makeCanvas(Math.round(media.width * scale), Math.round(media.height * scale), media.image);
  return {
    ...media,
    words: conceptExamples[media.example],
    width: image.width,
    height: image.height,
    image,
    blob: await toBlob(image),
    scale,
  };
}

export const colors = [
  [80, 229, 194],
  [88, 189, 255],
  [211, 154, 255],
  [245, 207, 112],
  [250, 134, 162],
  [155, 222, 115],
];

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
        if (value) area++;
        pixels.data[i] = pixels.data[i + 1] = pixels.data[i + 2] = value;
        pixels.data[i + 3] = 255;
      }
      x.putImageData(pixels, 0, 0);
      return { ...region, area, png: c.toDataURL('image/png').split(',')[1] };
    })
  );
  return {
    model: result.model,
    mode,
    width: result.width,
    height: result.height,
    elapsed_ms: result.elapsed_ms,
    masks,
  };
}

async function maskCanvas(record, index, width, height) {
  const im = await decodeImage('data:image/png;base64,' + record.png);
  const c = makeCanvas(width, height);
  const x = c.getContext('2d');
  x.drawImage(im, 0, 0);
  const pixels = x.getImageData(0, 0, c.width, c.height);
  const rgb = record.color
    ? record.color
        .slice(1)
        .match(/../g)
        .map((n) => parseInt(n, 16))
    : colors[index % colors.length];
  for (let i = 0; i < pixels.data.length; i += 4) {
    const a = pixels.data[i];
    pixels.data[i] = rgb[0];
    pixels.data[i + 1] = rgb[1];
    pixels.data[i + 2] = rgb[2];
    pixels.data[i + 3] = a;
  }
  x.putImageData(pixels, 0, 0);
  return c;
}

export function composeMasks({ width, height, masks }, images) {
  const all = makeCanvas(width, height);
  const ctx = all.getContext('2d');
  masks
    .map((m, i) => ({ m, i }))
    .sort((a, b) => b.m.area - a.m.area)
    .forEach(({ i }) => ctx.drawImage(images[i], 0, 0));
  return all;
}

export async function segment(media, model, confirmed, mode, text, prompts) {
  const form = mode in tasks ? new FormData() : modelForm(model, confirmed);
  form.append('file', media.blob, 'input.png');
  let data;
  if (mode in tasks) data = await dinoResult(form, mode);
  else {
    form.append('mode', mode);
    if (mode === 'text') form.append('text', text.trim());
    form.append('prompts', JSON.stringify(prompts));
    data = await request('/api/segment', form);
  }
  const images = await Promise.all(data.masks.map((mask, i) => maskCanvas(mask, i, media.width, media.height)));
  return { data, images, all: mode === 'prompt' ? null : composeMasks(data, images) };
}
