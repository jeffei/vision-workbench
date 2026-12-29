import {useContext, useEffect, useState} from 'react';
import {Loading, Slider} from '../shared/Controls';
import {ToastContext, useMedia, usePoll} from '../shared/hooks';
import {
  confirmDownload,
  downloadStatus,
  fileSize,
  request,
} from '../shared/media.mjs';
import {allowedModes, imageDefaults, modelForm, modes} from './config.mjs';
import {readInput} from './masks.mjs';
import {sampleVideo} from './video.mjs';
import ImageWorkspace, {sample} from './ImageWorkspace';
import VideoWorkspace from './VideoWorkspace';

const checkpointNames = {
  'sam-vit-b': 'sam_vit_b_01ec64',
  'sam-vit-l': 'sam_vit_l_0b3195',
  'sam-vit-h': 'sam_vit_h_4b8939',
  'sam2.1-tiny': 'sam2.1_hiera_tiny',
  'sam2.1-small': 'sam2.1_hiera_small',
  'sam2.1-base-plus': 'sam2.1_hiera_base_plus',
  'sam2.1-large': 'sam2.1_hiera_large',
  sam3: 'sam3',
};

const requested = new URLSearchParams(location.search).get('model');
const initialModel = ['eomt', 'sam3'].includes(requested)
  ? requested
  : 'sam-vit-b';

export default function Segment({setConnection}) {
  const toast = useContext(ToastContext);
  const [model, setModel] = useState(initialModel);
  const [mode, setMode] = useState(model === 'eomt' ? 'panoptic' : 'auto');
  const [preset, setPreset] = useState({version: 0});
  const [concept, setConcept] = useState('text');
  const [videoPrompt, setVideoPrompt] = useState('text');
  const [opacity, setOpacity] = useState(0.45);
  const [overrides, setOverrides] = useState({});
  const imageMode = mode === 'concept' ? concept : mode;
  const settingsKey = model + '/' + imageMode;
  const settings = overrides[settingsKey] ?? imageDefaults(model, imageMode);
  function setSettings(values) {
    setOverrides((prev) => ({...prev, [settingsKey]: values}));
  }
  const [threshold, setThreshold] = useState(0.5);
  const [runState, setRunState] = useState(null);
  const busy = runState !== null;
  const [catalog, setCatalog] = useState([]);
  const [dino, setDino] = useState(null);
  const [failed, setFailed] = useState(false);
  const [text, setText] = useState('truck');
  const [videoText, setVideoText] = useState('person');
  const [strategy, setStrategy] = useState('locked');
  const video = mode === 'video';
  const prompt = model === 'sam3' ? videoPrompt : 'prompt';
  const imageSource = useMedia(sample('truck'), readInput, (next) => {
    if (next.scale < 1) {
      toast('图片已等比缩小至最长边 1600 像素，导出使用此尺寸');
    }
    if (next.words?.length) {
      setText(next.words[0]);
    }
  });
  const videoSource = useMedia(null, sampleVideo);
  const {media: clip, pending: loading, load: loadVideo} = videoSource;
  useEffect(() => {
    if (video && !clip && !loading) {
      loadVideo({example: 'bedroom.mp4'});
    }
  }, [video]);

  useEffect(() => {
    if (busy) {
      return;
    }
    const controller = new AbortController();
    request(
      model === 'eomt' ? '/api/eomt/status' : '/api/segment/status',
      undefined,
      controller.signal,
    )
      .then((state) => {
        if (model === 'eomt') {
          setDino(state);
        } else {
          setCatalog(state.models);
        }
        setFailed(false);
        setConnection('已连接');
      })
      .catch(() => {
        if (controller.signal.aborted) {
          return;
        }
        setFailed(true);
        setConnection('服务未连接');
      });
    return () => controller.abort();
  }, [model, mode, busy]);

  const item = catalog.find((m) => m.id === model);
  const action = video ? '跟踪' : '分割';
  const bytes = item?.download_bytes;
  const downloading = busy && Boolean(bytes);
  usePoll(
    busy && model !== 'eomt' && (!video || downloading)
      ? '/api/segment/status'
      : null,
    downloading ? 1000 : 2000,
    (state) => {
      if (downloading) {
        setCatalog(state.models);
      }
      setRunState((current) => current && state);
    },
  );

  function beginRun() {
    const ask = item?.confirm_download;
    if (ask && !confirmDownload(item.label || model, bytes, action)) {
      return null;
    }
    setRunState({});
    return model === 'eomt' ? new FormData() : modelForm(model, ask);
  }

  const missing = dino?.[mode]?.missing;
  const available =
    !failed &&
    (model === 'eomt' ? missing?.length === 0 : item?.ready || item?.runtime);
  function modelNote() {
    if (failed) {
      return '请启动或重启本地服务';
    }
    if (model === 'eomt') {
      if (!missing) {
        return '正在检查模型';
      }
      return missing.length
        ? '待安装：' + missing.join('、')
        : '权重已就绪 · 本机 CPU';
    }
    if (!item) {
      return '正在检查模型';
    }
    if (item.ready) {
      return '权重已就绪 · 本机 CPU';
    }
    if (item.runtime && item.download_bytes) {
      return `首次${action}下载约 ${fileSize(bytes)}`;
    }
    return item.note || '请重启本地服务';
  }
  function loadPreset({model: next, text, box}) {
    setModel(next);
    setMode(text ? 'concept' : box ? 'prompt' : 'auto');
    if (text) {
      setConcept('text');
      setText(text);
    }
    const presetMode = text ? 'text' : box ? 'prompt' : 'auto';
    setOverrides((prev) => ({...prev, [next + '/' + presetMode]: undefined}));
    setPreset((prev) => ({
      version: prev.version + 1,
      box,
      source: imageSource.version,
    }));
    toast('已载入推荐配置，点击「开始分割」查看结果');
  }

  function switchModel(e) {
    setPreset({version: 0});
    const next = e.target.value;
    setModel(next);
    const allowed = allowedModes(next);
    if (!allowed.includes(mode)) {
      setMode(allowed[0]);
    }
    if (next === 'sam3' && imageSource.media?.words?.length) {
      setText(imageSource.media.words[0]);
    }
  }

  const [title, detail] = downloading
    ? downloadStatus(bytes, action, runState.download)
    : ['正在分割画面', runState?.progress || '正在准备模型与图像编码'];
  const loadingOverlay = busy && (!video || downloading) && (
    <Loading id="sam-loading" title={title}>
      <span id="progress">{detail}</span>
    </Loading>
  );
  const common = {
    modelName:
      model === 'eomt'
        ? dino?.[mode]?.model || 'DINOv3 · EoMT'
        : checkpointNames[model],
    available,
    busy,
    beginRun,
    finishRun: () => setRunState(null),
    loadingOverlay,
    opacity,
  };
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
            <select
              id="sam-model"
              value={model}
              onChange={switchModel}
              disabled={busy}
            >
              <optgroup label="SAM">
                <option value="sam-vit-b">SAM ViT-B · Base</option>
                <option value="sam-vit-l">SAM ViT-L · Large</option>
                <option value="sam-vit-h">SAM ViT-H · Huge</option>
              </optgroup>
              <optgroup label="SAM 2.1">
                <option value="sam2.1-tiny">SAM 2.1 Tiny</option>
                <option value="sam2.1-small">SAM 2.1 Small</option>
                <option value="sam2.1-base-plus">SAM 2.1 Base+</option>
                <option value="sam2.1-large">SAM 2.1 Large</option>
              </optgroup>
              <option value="sam3">SAM 3</option>
              <option value="eomt">DINOv3 · EoMT</option>
            </select>
            <small id="model-state">{modelNote()}</small>
          </div>
          <div className="sam-control">
            <label htmlFor="sam-mode">分割模式</label>
            <select
              id="sam-mode"
              value={mode}
              disabled={busy}
              onChange={(e) => {
                setPreset({version: 0});
                setMode(e.target.value);
              }}
            >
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
          <div className="sam-control sam-opacity">
            <Slider
              id="opacity"
              label="叠加透明度"
              value={opacity}
              onChange={setOpacity}
              min={0}
              max={0.8}
              percent
              hint={
                video ? '即时调整 · 无需重新跟踪' : '即时调整 · 无需重新分割'
              }
            />
          </div>
        </div>
      </section>
      {video ? (
        <VideoWorkspace
          key={[model, prompt, videoSource.version].join('/')}
          {...common}
          model={model}
          source={videoSource}
          mode={prompt}
          setMode={setVideoPrompt}
          {...{
            threshold,
            setThreshold,
            strategy,
            setStrategy,
            videoText,
            setVideoText,
          }}
        />
      ) : (
        <ImageWorkspace
          key={[model, mode, concept, imageSource.version, preset.version].join(
            '/',
          )}
          loadPreset={loadPreset}
          initialBox={
            preset.source === imageSource.version ? preset.box : undefined
          }
          {...common}
          source={imageSource}
          mode={imageMode}
          {...{setConcept, text, setText, settings, setSettings}}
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
