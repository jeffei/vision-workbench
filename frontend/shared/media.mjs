export function makeCanvas(width, height, source) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  if (source) {
    canvas.getContext('2d').drawImage(source, 0, 0, width, height);
  }
  return canvas;
}

export function toBlob(canvas, type = 'image/png', quality) {
  return new Promise((resolve, reject) =>
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(Error('图像编码失败'))),
      type,
      quality,
    ),
  );
}

export async function decodeImage(src) {
  const image = new Image();
  image.src = src;
  await image.decode();
  return image;
}

export async function readImage({file, url, name, example}) {
  let blob = file;
  if (!blob) {
    const response = await fetch(url);
    if (!response.ok) {
      throw Error('官方示例加载失败');
    }
    blob = await response.blob();
  }
  const src = URL.createObjectURL(blob);
  try {
    const image = await decodeImage(src);
    return {
      name: file?.name || name,
      example,
      blob,
      image,
      width: image.naturalWidth,
      height: image.naturalHeight,
    };
  } catch {
    throw Error('无法读取图片，请重新选择');
  } finally {
    URL.revokeObjectURL(src);
  }
}

export function ready(video, event) {
  return new Promise((resolve, reject) => {
    const timeout = setTimeout(() => finish(false), 15000);
    function finish(ok) {
      clearTimeout(timeout);
      video['on' + event] = video.onerror = null;
      if (ok) {
        resolve();
      } else {
        reject(Error('无法读取视频，请使用浏览器支持的 MP4 视频。'));
      }
    }
    video['on' + event] = () => finish(true);
    video.onerror = () => finish(false);
  });
}

export function download(blob, name) {
  const a = document.createElement('a');
  const url = URL.createObjectURL(blob);
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadJSON(data, name) {
  download(
    new Blob([JSON.stringify(data, null, 2)], {type: 'application/json'}),
    name,
  );
}

/** Reads JSON from the API, using POST when a request body is supplied. */
export async function request(url, body, signal) {
  const response = await fetch(url, {
    method: body ? 'POST' : 'GET',
    body,
    signal,
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw Error(error.detail || `HTTP ${response.status}`);
  }
  return response.json();
}

export function fileSize(bytes) {
  return bytes >= 1e9
    ? `${(bytes / 1e9).toFixed(2)} GB`
    : `${Math.ceil(bytes / 1e6)} MB`;
}

export function downloadProgress(d) {
  return `${d.file} · ${Math.floor((100 * d.received) / d.total)}% / ${fileSize(d.total)}`;
}

export function confirmDownload(label, bytes, action) {
  return window.confirm(
    `${label} 当前模式需要的权重约为 ${fileSize(bytes)}。\n\n确认下载并开始${action}吗？`,
  );
}

export function downloadStatus(bytes, action, download) {
  if (!download) {
    return [
      '正在下载模型权重',
      `约 ${fileSize(bytes)} · 下载并校验后自动${action}`,
    ];
  }
  return [
    download.received === download.total ? '正在校验权重' : '正在下载模型权重',
    downloadProgress(download),
  ];
}
