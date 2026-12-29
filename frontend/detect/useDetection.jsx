import {useContext, useRef, useState} from 'react';
import {ToastContext, usePoll} from '../shared/hooks';
import {
  confirmDownload,
  downloadStatus,
  makeCanvas,
  readImage,
  ready,
  request,
  toBlob,
} from '../shared/media.mjs';

export async function readSource(input) {
  if (!input.file?.type.startsWith('video/')) {
    return readImage(input);
  }
  const video = document.createElement('video');
  const url = URL.createObjectURL(input.file);
  video.muted = video.playsInline = true;
  const dispose = () => {
    video.removeAttribute('src');
    video.load();
    URL.revokeObjectURL(url);
  };
  try {
    const loaded = ready(video, 'loadeddata');
    video.src = url;
    await loaded;
    const width = video.videoWidth;
    const height = video.videoHeight;
    return {
      video,
      width,
      height,
      name: input.file.name,
      image: makeCanvas(width, height, video),
      dispose,
    };
  } catch (e) {
    dispose();
    throw e;
  }
}

/** Coordinates downloads, inference and cancellation for images and videos. */
export function useDetection({model, mode, busy, setBusy, refresh}) {
  const toast = useContext(ToastContext);
  const controller = useRef(null);
  const [current, setCurrent] = useState(null);
  const [training, setTraining] = useState(new Map());
  const [status, setStatus] = useState('等待检测');
  const [progress, setProgress] = useState(null);
  const bytes = model.download_bytes?.[mode];
  usePoll(busy && bytes ? '/api/health' : null, 1000, (state) => {
    const d = state.download;
    if (d) {
      setProgress(downloadStatus(bytes, '检测', d));
    } else if (
      state.models.find((m) => m.id === model.id)?.ready_modes.includes(mode)
    ) {
      setProgress(['正在理解画面', '权重已就绪，正在本机加载模型并检测']);
    }
  });

  function clear() {
    setCurrent(null);
    setTraining(new Map());
    setStatus('等待检测');
  }

  function stop() {
    controller.current?.abort();
    setBusy(false);
    setStatus(current ? '检测完成' : '等待检测');
  }

  async function run(media, classes, query, drawing, reference) {
    if (mode === 'ref' && !query.trim()) {
      return toast('请先输入目标描述');
    }
    if (mode === 'text' && !classes.replace(/[,，]/g, '').trim()) {
      return toast('请先输入目标类别');
    }
    const {drawingTool, regions} = drawing.snapshot();
    if (mode === 'visual' && !regions.length) {
      return toast('请先选择参考图并标注目标');
    }
    if (bytes > 1_000_000_000 && !confirmDownload(model.label, bytes, '检测')) {
      return;
    }
    const {video, width, height} = media;
    const task = new AbortController();
    controller.current = task;
    setBusy(true);
    setStatus('正在检测...');
    setProgress(
      bytes
        ? downloadStatus(bytes, '检测')
        : [
            '正在理解画面',
            mode === 'ref'
              ? '正在匹配目标描述，本机 CPU 推理可能需要数十秒'
              : '首次加载模型或构建无提示词表可能需要较长时间',
          ],
    );
    try {
      // Seek explicitly so frame timestamps match the pixels sent to inference.
      for (let seconds = video ? video.currentTime : null; ; seconds += 0.5) {
        if (video && video.currentTime !== seconds) {
          const sought = ready(video, 'seeked');
          video.currentTime = seconds;
          await sought;
        }
        if (task.signal.aborted) {
          return;
        }
        const image = video ? makeCanvas(width, height, video) : media.image;
        const blob = video
          ? await toBlob(image, 'image/jpeg', 0.9)
          : media.blob;
        const form = new FormData();
        form.append('file', blob, 'frame.jpg');
        form.append(
          mode === 'ref' ? 'query' : 'classes',
          mode === 'ref' ? query.trim() : classes,
        );
        form.append('confidence', '0.05');
        form.append('prompt_mode', mode);
        form.append('model_id', model.id);
        if (mode === 'visual') {
          form.append('visual', JSON.stringify({kind: drawingTool, regions}));
          if (reference) {
            form.append('reference', reference.blob);
          }
        }
        const data = await request('/api/detect', form, task.signal);
        if (task.signal.aborted) {
          return;
        }
        setCurrent((old) => ({image, data, frames: (old?.frames || 0) + 1}));
        setTraining((old) =>
          new Map(old).set(seconds ?? 0, {
            mode,
            image: blob,
            filename: media.name,
            seconds,
            width,
            height,
            model: data.model,
            detections: data.detections,
            threshold: data.threshold,
          }),
        );
        if (!video) {
          break;
        }
        if (seconds + 0.5 >= video.duration) {
          video.currentTime = 0;
          toast('视频分析完毕');
          break;
        }
      }
      setStatus('检测完成');
    } catch (e) {
      if (!task.signal.aborted) {
        toast('检测失败：' + e.message);
        setStatus('检测异常');
      }
    } finally {
      if (!task.signal.aborted) {
        setBusy(false);
        if (bytes) {
          refresh();
        }
      }
    }
  }
  return {clear, run, stop, current, training, status, progress};
}
