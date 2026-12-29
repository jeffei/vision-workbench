import { useContext, useEffect, useState } from 'react';
import { Slider } from '../shared/Controls';
import { ToastContext, useMedia } from '../shared/hooks';
import { fileSize, request } from '../shared/media.mjs';
import { allowedModes, modes } from './config.mjs';
import { readInput } from './masks.mjs';
import { sampleVideo } from './video.mjs';
import ImageWorkspace, { sample } from './ImageWorkspace';
import VideoWorkspace from './VideoWorkspace';

const requested = new URLSearchParams(location.search).get('model');
const initialModel = ['eomt', 'sam3'].includes(requested) ? requested : 'sam-vit-b';

export default function Segment({ setConnection }) {
  const toast = useContext(ToastContext);
  const [model, setModel] = useState(initialModel);
  const [confirmed, setConfirmed] = useState(false);
  const [mode, setMode] = useState(model === 'eomt' ? 'panoptic' : 'auto');
  const [concept, setConcept] = useState('text');
  const [videoPrompt, setVideoPrompt] = useState('text');
  const [opacity, setOpacity] = useState(0.45);
  const [threshold, setThreshold] = useState(0.5);
  const [busy, setBusy] = useState(false);
  const [catalog, setCatalog] = useState([]);
  const [dino, setDino] = useState(null);
  const [failed, setFailed] = useState(false);
  const [text, setText] = useState('truck');
  const [videoText, setVideoText] = useState('person');
  const [strategy, setStrategy] = useState('locked');
  const video = mode === 'video';
  const prompt = model === 'sam3' ? videoPrompt : 'prompt';
  const showThreshold = video && prompt !== 'prompt';
  const imageSource = useMedia(sample('truck'), readInput, (next) => {
    if (next.scale < 1) toast('图片已等比缩小至最长边 1600 像素，导出使用此尺寸');
    if (next.words?.length) setText(next.words[0]);
  });
  const videoSource = useMedia(null, sampleVideo);
  const { media: clip, pending: loading, load: loadVideo } = videoSource;
  useEffect(() => {
    if (video && !clip && !loading) loadVideo({ example: 'bedroom.mp4' });
  }, [video]);

  useEffect(() => {
    if (busy) return;
    const controller = new AbortController();
    request(model === 'eomt' ? '/api/eomt/status' : '/api/segment/status', undefined, controller.signal)
      .then((state) => {
        if (model === 'eomt') setDino(state);
        else setCatalog(state.models);
        setFailed(false);
        setConnection('已连接');
      })
      .catch(() => {
        if (controller.signal.aborted) return;
        setFailed(true);
        setConnection('服务未连接');
      });
    return () => controller.abort();
  }, [model, mode, busy]);

  const item = catalog.find((m) => m.id === model);
  const missing = dino?.[mode]?.missing;
  const available = !failed && (model === 'eomt' ? missing?.length === 0 : item?.ready || item?.runtime);
  function modelNote() {
    if (failed) return '请启动或重启本地服务';
    if (model === 'eomt') {
      if (!missing) return '正在检查模型';
      return missing.length ? '待安装：' + missing.join('、') : '权重已就绪 · 本机 CPU';
    }
    if (!item) return '正在检查模型';
    if (item.ready) return '权重已就绪 · 本机 CPU';
    if (item.runtime && item.download_bytes) return '首次运行下载 · ' + fileSize(item.download_bytes);
    return item.note || '请重启本地服务';
  }
  function switchModel(e) {
    const option = e.target.selectedOptions[0],
      next = option.value;
    const state = catalog.find((m) => m.id === next);
    const ask = state?.confirm_download ?? Boolean(option.dataset.large);
    if (ask) {
      const size = state?.download_bytes ? fileSize(state.download_bytes) : option.dataset.large;
      if (
        !window.confirm(
          option.textContent +
            ' 的权重约为 ' +
            size +
            '，文件较大，且 CPU 推理占用较多内存，不建议下载。\n\n确定要选择此模型，并在首次运行时下载权重吗？'
        )
      )
        return;
    }
    setConfirmed(ask);
    setModel(next);
    const allowed = allowedModes(next);
    if (!allowed.includes(mode)) setMode(allowed[0]);
    if (next === 'sam3' && imageSource.media?.words?.length) setText(imageSource.media.words[0]);
  }

  const opacitySlider = (
    <div className="sam-control sam-opacity">
      <Slider
        id="opacity"
        label="叠加透明度"
        value={opacity}
        onChange={setOpacity}
        min={0}
        max={0.8}
        percent
        hint="即时调整 · 无需重新分割"
      />
    </div>
  );
  const common = { model, confirmed, available, busy, setBusy, opacity };
  return (
    <main id="segment-view">
      <section className="intro">
        <div>
          <h1>Segment Anything</h1>
          <p>选择模型和分割模式，分割图片或跟踪视频中的目标。</p>
        </div>
        <div className="sam-controls">
          <div className="sam-control">
            <label htmlFor="sam-model">分割模型</label>
            <select id="sam-model" value={model} onChange={switchModel} disabled={busy}>
              <optgroup label="SAM">
                <option value="sam-vit-b">SAM ViT-B · Base</option>
                <option value="sam-vit-l" data-large="1.25 GB">
                  SAM ViT-L · Large
                </option>
                <option value="sam-vit-h" data-large="2.56 GB">
                  SAM ViT-H · Huge
                </option>
              </optgroup>
              <optgroup label="SAM 2.1">
                <option value="sam2.1-tiny">SAM 2.1 Tiny</option>
                <option value="sam2.1-small">SAM 2.1 Small</option>
                <option value="sam2.1-base-plus">SAM 2.1 Base+</option>
                <option value="sam2.1-large" data-large="898 MB">
                  SAM 2.1 Large
                </option>
              </optgroup>
              <option value="sam3">SAM 3</option>
              <option value="eomt">DINOv3 · EoMT</option>
            </select>
            <small id="model-state">{modelNote()}</small>
          </div>
          <div className="sam-control">
            <label htmlFor="sam-mode">分割模式</label>
            <select id="sam-mode" value={mode} disabled={busy} onChange={(e) => setMode(e.target.value)}>
              {Object.entries(modes)
                .filter(([id]) => allowedModes(model).includes(id))
                .map(([id, title]) => (
                  <option key={id} value={id}>
                    {title}
                  </option>
                ))}
            </select>
            <small>本机 CPU · 本地处理</small>
          </div>
          {showThreshold ? (
            <div id="video-confidence" className="sam-control">
              <Slider
                id="video-threshold"
                label="检测置信度阈值"
                value={threshold}
                onChange={setThreshold}
                disabled={busy || !!loading}
                hint="调整后需重新跟踪"
              />
            </div>
          ) : (
            opacitySlider
          )}
        </div>
      </section>
      {video ? (
        <VideoWorkspace
          key={[model, prompt, videoSource.version].join('/')}
          {...common}
          source={videoSource}
          mode={prompt}
          setMode={setVideoPrompt}
          {...{ threshold, strategy, setStrategy, videoText, setVideoText }}
          opacitySlider={showThreshold && opacitySlider}
        />
      ) : (
        <ImageWorkspace
          key={[model, mode, concept, imageSource.version].join('/')}
          {...common}
          source={imageSource}
          mode={mode === 'concept' ? concept : mode}
          {...{ setConcept, text, setText }}
        />
      )}
      <footer>
        <span>
          <i />
          LOCAL-FIRST SEGMENTATION WORKSPACE
        </span>
        <span>本机 CPU · 图像与视频分割</span>
      </footer>
    </main>
  );
}
