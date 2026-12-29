import {
  decodeImage,
  makeCanvas,
  ready,
  request,
  toBlob,
} from '../shared/media.mjs';

const colors = [
  '#3ce5ae',
  '#ff9473',
  '#66bfff',
  '#f7d35b',
  '#d58bff',
  '#ef729f',
];
const color = (mode, id) =>
  mode !== 'prompt' ? colors[id % colors.length] : '#00e6ff';

/** Samples up to 12 frames at half-second intervals using even dimensions. */
export async function sampleVideo({file, example}) {
  const video = document.createElement('video');
  const name = file?.name || example;
  const url = file ? URL.createObjectURL(file) : '/assets/' + name;
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  try {
    const loaded = ready(video, 'loadeddata');
    video.src = url;
    await loaded;
    const scale = Math.min(
      1,
      640 / Math.max(video.videoWidth, video.videoHeight),
    );
    const w = 2 * Math.floor((video.videoWidth * scale) / 2);
    const h = 2 * Math.floor((video.videoHeight * scale) / 2);
    if (
      Math.min(w, h) < 16 ||
      !Number.isFinite(video.duration) ||
      video.duration <= 0.5
    ) {
      throw Error('请使用时长超过 0.5 秒、宽高至少 16 像素的视频。');
    }
    const sampled = [];
    for (let n = 0; n < 12 && n / 2 < video.duration; n++) {
      if (n) {
        const sought = ready(video, 'seeked');
        video.currentTime = n / 2;
        await sought;
      }
      sampled.push(makeCanvas(w, h, video));
    }

    return {frames: sampled, name, example, width: w, height: h};
  } finally {
    if (file) {
      URL.revokeObjectURL(url);
    }
    video.removeAttribute('src');
    video.load();
  }
}

async function compose(objects, mode, canvas) {
  const {width, height} = canvas;
  const overlay = makeCanvas(width, height);
  const outline = makeCanvas(width, height);
  const c = overlay.getContext('2d', {willReadFrequently: true});
  const edges = outline.getContext('2d');
  const fill = c.createImageData(width, height);
  const border = edges.createImageData(width, height);
  for (const {id, png} of objects) {
    const image = await decodeImage('data:image/png;base64,' + png);
    c.drawImage(image, 0, 0, width, height);
    const mask = c.getImageData(0, 0, width, height).data;
    const row = width * 4;
    const rgb = parseInt(color(mode, id).slice(1), 16);
    const rgba = [rgb >> 16, (rgb >> 8) & 255, rgb & 255, 255];
    for (let i = 0; i < mask.length; i += 4) {
      if (!mask[i]) {
        continue;
      }
      fill.data.set(rgba, i);
      if (
        i % row === 0 ||
        (i + 4) % row === 0 ||
        !mask[i - 4] ||
        !mask[i + 4] ||
        !mask[i - row] ||
        !mask[i + row]
      ) {
        border.data.set(rgba, i);
      }
    }
  }
  c.putImageData(fill, 0, 0);
  edges.putImageData(border, 0, 0);
  return {objects, overlay, outline};
}

/** Sends frames in playback order and counts distinct track IDs. */
export async function track(
  media,
  form,
  mode,
  text,
  strategy,
  threshold,
  prompt,
) {
  form.append('prompt_mode', mode);
  if (mode === 'text') {
    form.append('text', text.trim());
    form.append('strategy', strategy);
  } else {
    form.append('prompts', JSON.stringify(prompt));
  }
  if (mode !== 'prompt') {
    form.append('threshold', threshold);
  }
  for (const frame of media.frames) {
    form.append('frames', await toBlob(frame, 'image/jpeg', 0.95), 'frame.jpg');
  }
  const data = await request('/api/segment/video', form);
  const frames = await Promise.all(
    data.frames.map((objects) => compose(objects, mode, media)),
  );
  return {
    frames,
    count: new Set(data.frames.flat().map((m) => m.id)).size,
    elapsed: data.elapsed_ms,
  };
}

export function drawTracking(ctx, result, opacity, mode) {
  const {overlay, outline, objects} = result;
  ctx.globalAlpha = opacity;
  ctx.drawImage(overlay, 0, 0);
  ctx.globalAlpha = 1;
  if (opacity > 0) {
    ctx.drawImage(outline, 0, 0);
  }
  ctx.font = 'bold 13px sans-serif';
  for (const {
    id,
    box: [x, y],
  } of objects) {
    ctx.fillStyle = color(mode, id);
    ctx.fillRect(x, y, 45, 20);
    ctx.fillStyle = '#07151b';
    ctx.fillText('ID ' + id, x + 4, y + 15);
  }
}
