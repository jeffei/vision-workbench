import {useEffect, useLayoutEffect, useRef, useState} from 'react';
import {Examples, Slider, Upload} from '../shared/Controls';
import {PromptTools, drawPrompts, usePrompts} from './Prompts';
import {drawTracking, track} from './video.mjs';

const examples = {'bedroom.mp4': 'bedroom.mp4', 'dancers.mp4': 'dancers.mp4'};

function Timeline({count, playing, setPlaying, index, setIndex}) {
  const last = count - 1;
  useEffect(() => {
    if (!playing) {
      return;
    }
    if (index >= last) {
      setPlaying(false);
      return;
    }
    const timer = setTimeout(() => setIndex(index + 1), 500);
    return () => clearTimeout(timer);
  }, [playing, index, last, setIndex, setPlaying]);
  function toggle() {
    if (!playing && index === last) {
      setIndex(0);
    }
    setPlaying(!playing);
  }
  return (
    <div className="video-timeline">
      <button
        id="video-play"
        aria-label={playing ? 'Pause' : 'Play'}
        disabled={!count}
        onClick={toggle}
      >
        <svg
          width="18"
          height="18"
          viewBox="0 0 24 24"
          fill="currentColor"
          aria-hidden="true"
        >
          <path d="M6 3v18l15-9z" />
          <path d="M5 4h5v16H5zM14 4h5v16h-5z" />
        </svg>
      </button>
      <input
        type="range"
        id="video-seek"
        aria-label="选择视频帧"
        min="0"
        max={Math.max(0, last)}
        value={index}
        disabled={!count}
        onChange={(e) => {
          setPlaying(false);
          setIndex(Number(e.target.value));
        }}
      />
      <output id="video-position">
        {count ? `${(index / 2).toFixed(1)} 秒 · ${index + 1} / ${count}` : '—'}
      </output>
    </div>
  );
}

export default function VideoWorkspace({
  model,
  modelName,
  mode,
  setMode,
  beginRun,
  finishRun,
  loadingOverlay,
  available,
  busy,
  opacity,
  threshold,
  setThreshold,
  source,
  videoText,
  setVideoText,
  strategy,
  setStrategy,
}) {
  const {media, pending, load} = source;
  const canvas = useRef(null);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [result, setResult] = useState(null);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const text = mode === 'text';
  const disabled = busy || !!pending;
  const controls = usePrompts(mode, disabled || !media, reset, beforeDraw);
  const {prompt, draft} = controls;
  const valid = text
    ? !!videoText.trim()
    : !!prompt.box || prompt.labels.includes(1);
  const frame = result?.frames[index];
  const count = media?.frames.length || 0;

  function reset() {
    setIndex(0);
    setPlaying(false);
    setResult(null);
    setError('');
    setNotice('');
  }
  function beforeDraw() {
    if (!playing && !index) {
      return true;
    }
    setPlaying(false);
    setIndex(0);
    setNotice('已返回首帧，请重新选择');
    return false;
  }
  useLayoutEffect(() => {
    reset();
  }, [threshold]);
  useLayoutEffect(() => {
    if (!media) {
      return;
    }
    const ctx = canvas.current.getContext('2d');
    ctx.drawImage(media.frames[index], 0, 0);
    if (frame) {
      drawTracking(ctx, frame, opacity, mode);
    }
    if (!index && !text && (!frame || draft)) {
      drawPrompts(canvas.current, prompt, draft, true);
    }
  }, [media, index, frame, opacity, mode, prompt, draft, text]);

  async function run() {
    const form = beginRun();
    if (!form) {
      return;
    }
    reset();
    setElapsed(0);
    const started = Date.now();
    const timer = setInterval(
      () => setElapsed(Math.floor((Date.now() - started) / 1000)),
      1000,
    );
    try {
      const next = await track(
        media,
        form,
        mode,
        videoText,
        strategy,
        threshold,
        prompt,
      );
      setResult(next);
      setIndex(0);
      setPlaying(next.count > 0);
    } catch (e) {
      setError(e.message);
    } finally {
      clearInterval(timer);
      finishRun();
    }
  }
  function status() {
    if (pending) {
      return '正在抽帧';
    }
    if (loadingOverlay) {
      return '正在准备权重';
    }
    if (busy) {
      return elapsed ? `正在跟踪 · ${elapsed} 秒` : '正在跟踪';
    }
    if (error) {
      return '跟踪失败';
    }
    if (notice) {
      return notice;
    }
    if (result) {
      return result.count ? '跟踪完成' : '未找到目标';
    }
    return valid ? '待跟踪' : '请选择目标';
  }
  function report() {
    if (loadingOverlay) {
      return '权重下载并校验后自动开始跟踪。';
    }
    if (busy) {
      return '正在加载模型并跟踪目标，CPU 推理可能需要数分钟。';
    }
    if (error) {
      return error;
    }
    if (!result) {
      return '跟踪完成后可逐帧查看掩膜，相同 ID 使用相同颜色。';
    }
    return result.count
      ? `共 ${result.count} 个跟踪 ID · ${count} 帧 · ${(result.elapsed / 1000).toFixed(1)} 秒`
      : '请更换目标提示后重试。';
  }
  return (
    <div id="video-workspace" className="sam-workspace">
      <section className="panel sam-viewer">
        <div className="panel-heading">
          <div className="heading-title">
            <b id="video-name">
              {pending?.file?.name || pending?.example || media?.name}
            </b>
            <span className="subtle" id="video-size">
              {media && `${media.width} × ${media.height} · ${count} 帧`}
            </span>
          </div>
          <span id="video-state" className="tag" role="status">
            {status()}
          </span>
        </div>
        <div className="viewer-toolbar">
          <div className="toolbar-left">
            <button
              id="video-run"
              className="primary"
              disabled={disabled || !available || !count || !valid}
              onClick={run}
            >
              开始跟踪
            </button>
            <Upload
              id="video-upload"
              inputId="video-file"
              accept="video/*"
              onFile={(file) => load({file})}
              disabled={disabled}
            >
              导入视频
            </Upload>
            <Examples
              id="video-example"
              value={(pending || media)?.example}
              onChange={(example) => load({example})}
              options={examples}
              disabled={disabled}
            />
          </div>
        </div>
        <div className="sam-stage">
          <canvas
            ref={canvas}
            width={media?.width}
            height={media?.height}
            id="video-canvas"
            style={{cursor: text ? 'default' : 'crosshair'}}
            aria-label="视频画面，支持首帧保留点、排除点和矩形框"
            {...controls.handlers}
          />
          {loadingOverlay}
        </div>
        <Timeline {...{count, playing, setPlaying, index, setIndex}} />
      </section>
      <aside className="sam-sidebar">
        <section className="panel sam-config">
          <div className="panel-heading">
            <b>跟踪配置</b>
          </div>
          <h2 className="sam-model-name">{modelName}</h2>
          {model === 'sam3' && (
            <div id="video-controls">
              <label>
                目标提示方式
                <select
                  id="video-prompt-mode"
                  value={mode}
                  disabled={disabled}
                  onChange={(e) => setMode(e.target.value)}
                >
                  <option value="text">文本描述 · 跟踪同类</option>
                  <option value="prompt">点选 / 框选 · 单个目标</option>
                  <option value="exemplar">示例框 · 跟踪同类</option>
                </select>
              </label>
              {text && (
                <div id="video-concept">
                  <label>
                    目标描述（英文）
                    <input
                      id="video-text"
                      type="text"
                      value={videoText}
                      maxLength="100"
                      disabled={disabled}
                      onChange={(e) => {
                        setVideoText(e.target.value);
                        reset();
                      }}
                    />
                  </label>
                  <label>
                    跟踪策略
                    <select
                      id="video-strategy"
                      aria-describedby="strategy-help"
                      value={strategy}
                      disabled={disabled}
                      onChange={(e) => {
                        setStrategy(e.target.value);
                        reset();
                      }}
                    >
                      <option value="locked">首帧锁定跟踪</option>
                      <option value="dynamic">动态概念跟踪</option>
                    </select>
                  </label>
                  <div id="strategy-help">
                    <p>
                      <b>首帧锁定跟踪</b> ·
                      只跟踪第一帧中符合描述的目标。途中离开后，如果模型认出原来的
                      ID，就会再次显示。
                    </p>
                    <p>
                      <b>动态概念跟踪</b> ·
                      每帧都按描述寻找目标。后来进入画面的人或物也会获得新 ID。
                    </p>
                  </div>
                </div>
              )}
              {mode !== 'prompt' && (
                <div id="video-confidence">
                  <Slider
                    id="video-threshold"
                    label="检测置信度阈值"
                    value={threshold}
                    onChange={setThreshold}
                    disabled={disabled}
                    hint="调整后需重新跟踪"
                  />
                </div>
              )}
            </div>
          )}
          {!text && (
            <div id="video-spatial">
              <PromptTools controls={controls} video />
            </div>
          )}
          <p className="sam-help" id="video-hint">
            {text
              ? '提高阈值可减少误选，降低阈值可找回漏选目标。'
              : mode === 'exemplar'
                ? '首帧锁定跟踪 · 在第一帧紧贴单个目标画框，跟踪首帧中相似的目标。后续不增加新 ID。'
                : '首帧锁定跟踪 · 在第一帧用绿色保留点或矩形框选中目标，用粉色排除点去掉误选区域。多个点和一个框共同描述同一目标。'}
          </p>
        </section>
        <section className="panel sam-results">
          <div className="panel-heading">
            <b>跟踪结果</b>
          </div>
          <p id="video-report" className="sam-help" role="status">
            {report()}
          </p>
          <p id="video-ids" className="sam-help">
            {frame &&
              (frame.objects.length
                ? '当前帧 · ' +
                  frame.objects.map((m) => 'ID ' + m.id).join('、') +
                  (opacity ? '' : ' · 掩膜已隐藏，请调高叠加透明度')
                : '当前帧未找到目标')}
          </p>
        </section>
        <section className="panel">
          <div className="panel-heading">
            <b>视频采样</b>
          </div>
          <p className="sam-help">
            本机 CPU 处理前 6 秒，每秒采样 2 帧，最长边 640
            像素。播放和跟踪均使用采样画面。官方示例已预先抽帧。
          </p>
        </section>
      </aside>
    </div>
  );
}
