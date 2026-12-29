import {useContext, useLayoutEffect, useMemo, useRef, useState} from 'react';
import {
  Enlarge,
  Examples,
  ImageHeading,
  Loading,
  ModelOptions,
  Slider,
  Upload,
} from '../shared/Controls';
import {ToastContext, useMedia} from '../shared/hooks';
import {download, fileSize, readImage, toBlob} from '../shared/media.mjs';
import {createDrawing} from './drawing.mjs';
import {filterDetections, paint} from './results.mjs';
import {scenes} from './scenes.mjs';
import {Insights, Records} from './Results';
import ReferenceEditor from './ReferenceEditor';
import {readSource, useDetection} from './useDetection';

const defaultModel = {
  id: 'yoloe-v8s',
  label: 'YOLOE-v8-S',
  language: 'en',
  modes: ['text', 'visual', 'free'],
  ready_modes: [],
};
const examples = Object.fromEntries(
  Object.keys(scenes).map((name) => [name, name]),
);
const modeLabels = {
  text: 'TEXT PROMPT',
  visual: 'VISUAL PROMPT',
  free: 'PROMPT-FREE',
  ref: 'REFERRING EXPRESSION',
};

function sample(name) {
  return {
    name,
    example: name,
    url: scenes[name].image || '/assets/detect/' + name,
  };
}

function Settings({
  models,
  model,
  mode,
  change,
  busy,
  confidence,
  setConfidence,
}) {
  const bytes = model.download_bytes?.[mode];
  const zh = model.language === 'zh';
  const names = {
    free: 'Prompt-Free · 无提示',
    text: zh ? '中文文本提示' : '文本提示',
    visual: '视觉提示',
    ref: '指代表达',
  };
  return (
    <div className="see-controls" aria-label="识别选项">
      <div className="model-badge">
        <div>
          <label htmlFor="model-select">检测模型</label>
          <select
            id="model-select"
            value={model.id}
            disabled={busy}
            onChange={(e) =>
              change(
                models.find((m) => m.id === e.target.value),
                mode,
              )
            }
          >
            <ModelOptions models={models.length ? models : [defaultModel]} />
          </select>
          <small id="model-state">
            {model.ready_modes.includes(mode)
              ? '权重已就绪 · 本机 CPU'
              : bytes
                ? `首次检测下载约 ${fileSize(bytes)}`
                : model.auto_download
                  ? '首次检测将下载官方权重'
                  : '请运行 setup-detection.command'}
          </small>
        </div>
      </div>
      <div className="model-badge">
        <div>
          <label htmlFor="prompt-select">提示模式</label>
          <select
            id="prompt-select"
            value={mode}
            disabled={busy}
            onChange={(e) => change(model, e.target.value)}
          >
            {Object.entries(names)
              .filter(([value]) => model.modes.includes(value))
              .map(([value, name]) => (
                <option key={value} value={value}>
                  {name}
                </option>
              ))}
          </select>
          <small id="prompt-hint">
            {mode === 'ref'
              ? '用一句中英文描述定位目标'
              : !zh
                ? '选择模型理解目标的方式'
                : model.modes.includes('free')
                  ? '支持中文类别和无提示检测'
                  : '仅支持中文文本提示'}
          </small>
        </div>
      </div>
      <div className="model-badge see-threshold">
        <Slider
          id="confidence"
          label="识别置信度阈值"
          value={confidence}
          onChange={setConfidence}
        />
      </div>
    </div>
  );
}

export default function Detect({active, models, busy, setBusy, refresh}) {
  const toast = useContext(ToastContext);
  const canvas = useRef(null);
  const [modelId, setModelId] = useState(defaultModel.id);
  const [mode, setMode] = useState('free');
  const [confidence, setConfidence] = useState(0.6);
  const [boxes, setBoxes] = useState(true);
  const [inputs, setInputs] = useState(scenes['bus.jpg']);
  const [visualLabel, setVisualLabel] = useState('');
  const [external, setExternal] = useState(false);
  const [drawing, setDrawing] = useState(() => createDrawing());
  const model = models.find((m) => m.id === modelId) || defaultModel;
  const language = model.language === 'zh' ? 'zh' : 'en';
  const detection = useDetection({model, mode, busy, setBusy, refresh});
  const {clear, current, status, progress} = detection;
  function resetDrawing() {
    setDrawing((old) => createDrawing(old.snapshot().drawingTool));
  }
  const {media, load, pending} = useMedia(
    sample('bus.jpg'),
    readSource,
    (next) => {
      setInputs((old) => scenes[next.example] || {...old, ref: ''});
      if (!external) {
        resetDrawing();
      }
      clear();
    },
  );
  const imported = useMedia(null, readImage, () => {
    resetDrawing();
    clear();
  });
  const cfg = scenes[media?.example];
  const result = useMemo(
    () =>
      current ? filterDetections(current.data, confidence, visualLabel) : null,
    [current, confidence, visualLabel],
  );
  useLayoutEffect(() => {
    if (!active || !media) {
      return;
    }
    const draw = () =>
      paint(canvas.current, current?.image || media.image, result, boxes);
    draw();
    window.addEventListener('resize', draw);
    return () => window.removeEventListener('resize', draw);
  }, [active, media, current, result, boxes]);

  function change(next, prompt) {
    setModelId(next.id);
    setMode(next.modes.includes(prompt) ? prompt : next.modes[0]);
    clear();
  }
  function edit(field, value) {
    setInputs({...inputs, [field]: value});
    if (current) {
      clear();
    }
  }
  function toggleRun() {
    if (busy) {
      return detection.stop();
    }
    detection.run(
      media,
      inputs[language],
      inputs.ref,
      drawing,
      external ? imported.media : null,
    );
  }
  async function screenshot() {
    download(await toBlob(canvas.current), `detection_${Date.now()}.png`);
    toast('已保存当前截图');
  }

  const parameters = (
    <section className="panel parameters">
      <div className="panel-heading">
        <b>识别配置</b>
        <span className="tiny-label" id="prompt-mode-label">
          {modeLabels[mode]}
        </span>
      </div>
      {mode === 'text' && (
        <div id="text-settings">
          <label htmlFor="classes" className="field-label">
            想寻找什么？
            <span id="classes-hint">
              {language === 'zh' ? '中文' : '英文'}名称，以逗号分隔
            </span>
          </label>
          <textarea
            id="classes"
            rows="2"
            spellCheck={false}
            readOnly={busy}
            value={inputs[language]}
            onChange={(e) => edit(language, e.target.value)}
          />
          <div id="prompt-tags" className="prompt-tags">
            {inputs[language]
              .split(/[,，]/)
              .map((s) => s.trim())
              .filter(Boolean)
              .map((name, i) => (
                <span key={i}>{name}</span>
              ))}
          </div>
        </div>
      )}
      {mode === 'ref' && (
        <div id="ref-settings">
          <label htmlFor="ref-query" className="field-label">
            想找哪个目标？<span>一句中文或英文描述</span>
          </label>
          <textarea
            id="ref-query"
            rows="3"
            maxLength="256"
            placeholder="例如，公交车前穿黑色外套的男人"
            readOnly={busy}
            value={inputs.ref}
            onChange={(e) => edit('ref', e.target.value)}
          />
          <p className="visual-help">
            可以描述位置、外观和动作。模型先找出候选框，再按描述匹配。
          </p>
        </div>
      )}
      {mode === 'free' && (
        <div id="free-settings" className="mode-explainer">
          <h3>内置词表检测</h3>
          <p id="free-description">
            {language === 'zh'
              ? `使用 ${model.label}-Uni 提取候选框，再匹配内置中文词表。`
              : '使用官方 Prompt-Free 权重与内置词表识别画面中的目标，无需输入名称或画框。'}
          </p>
          <small>识别范围受内置词表和模型能力限制。</small>
        </div>
      )}
      {mode === 'visual' && (
        <>
          <div id="visual-settings">
            <p className="visual-help">
              在参考图中框选或手绘。多个区域指向同一类目标，大画面显示待检测素材和推理结果。
            </p>
            <label className="field-label" htmlFor="visual-label">
              目标类别名称（检测框与训练导出）
            </label>
            <input
              id="visual-label"
              placeholder="object0"
              maxLength="80"
              value={visualLabel}
              onChange={(e) => setVisualLabel(e.target.value)}
            />
          </div>
          <ReferenceEditor
            drawing={drawing}
            image={external ? imported.media?.image : media?.image}
            external={external}
            video={media?.video}
            busy={busy || !!imported.pending}
            onSource={(next) => {
              setExternal(next);
              resetDrawing();
              clear();
            }}
            onUpload={(file) => imported.load({file})}
            onClear={resetDrawing}
          />
        </>
      )}
      <p className="config-note">
        阈值即时筛选已缓存的候选结果；修改其他识别配置后重新检测。视频逐帧分析，速度取决于本机算力。
      </p>
    </section>
  );
  return (
    <main id="see-view" className={active ? '' : 'hidden'}>
      <section className="intro">
        <div>
          <h1>Detect Anything</h1>
          <p>用文本、参考图或内置词表检测目标，核对结果后导出标注。</p>
        </div>
        <Settings
          {...{models, model, mode, change, busy, confidence, setConfidence}}
        />
      </section>
      <div className="workspace">
        <section className="viewer panel">
          <div className="panel-heading">
            <ImageHeading media={media} nameId="filename" sizeId="resolution" />
            <div className="image-viewer-actions">
              <Enlarge source={canvas} media={media} title="Detect Anything" />
              <span className="mode" id="mode">
                {status}
              </span>
            </div>
          </div>
          <div className="viewer-toolbar">
            <div className="toolbar-left">
              <button
                id="run"
                className={'primary' + (busy ? ' running' : '')}
                onClick={toggleRun}
                disabled={!media || !!pending || !!imported.pending}
              >
                <span>{busy ? '停止检测' : '开始检测'}</span>
              </button>
              <Upload
                id="upload"
                inputId="file"
                accept="image/jpeg,image/png,image/webp,video/mp4,video/webm,video/quicktime"
                disabled={busy}
                onFile={(file) => load({file})}
              />
              <span className="file-hint">图片 / 视频</span>
              <Examples
                id="detect-example"
                value={(pending || media)?.example}
                options={examples}
                disabled={busy}
                onChange={(name) => load(sample(name))}
              />
            </div>
            <div className="toolbar-right">
              <label className="toggle">
                <input
                  type="checkbox"
                  id="boxes"
                  checked={boxes}
                  onChange={(e) => setBoxes(e.target.checked)}
                />
                <span />
                检测框
              </label>
              <button
                id="export-image"
                className="icon-button"
                title="保存检测截图"
                onClick={screenshot}
              >
                ↓
              </button>
            </div>
          </div>
          <div id="stage" className="stage">
            <canvas
              ref={canvas}
              id="canvas"
              width={media?.width}
              height={media?.height}
              aria-label="目标检测图像与检测框"
            />
            {busy && (
              <Loading id="loading" title={progress[0]}>
                {progress[1]}
              </Loading>
            )}
          </div>
          <div className="source-row">
            <span id="media-kind">{media?.video ? '视频' : '图片'}</span>
            <span id="source-note">
              {cfg
                ? cfg.note
                  ? `${cfg.group} · ${cfg.note}`
                  : 'Ultralytics 官方示例'
                : '客户本地素材'}
            </span>
          </div>
        </section>
        <aside>
          {mode !== 'free' && parameters}
          <Insights
            model={model}
            mode={mode}
            result={result}
            frames={current?.frames || 0}
          />
          {mode === 'free' && parameters}
        </aside>
      </div>
      <Records
        result={result}
        training={detection.training}
        visualLabel={visualLabel}
      />
      <footer>
        <span>
          <i />
          LOCAL-FIRST VISION WORKSPACE
        </span>
        <span>
          THU-MIG · Ultralytics · WeChatCV <b>·</b> 本地演示版
        </span>
      </footer>
    </main>
  );
}
