import {useContext, useLayoutEffect, useRef, useState} from 'react';
import {
  Enlarge,
  Examples,
  ImageHeading,
  Slider,
  Upload,
} from '../shared/Controls';
import {ToastContext} from '../shared/hooks';
import {download, downloadJSON, makeCanvas, toBlob} from '../shared/media.mjs';
import {help, imageExamples, tasks} from './config.mjs';
import {maskOrder, maskScoreLabel, segment} from './masks.mjs';
import {PromptTools, drawPrompts, usePrompts} from './Prompts';

const examples = Object.fromEntries(
  Object.keys(imageExamples).map((id) => [id, id + '.jpg']),
);

export function sample(example) {
  const name = examples[example];
  const file = imageExamples[example].file || 'sam-' + name;
  return {example, name, url: '/assets/' + file};
}

function MaskList({data, order, selected, select}) {
  if (!data) {
    return <p className="empty">分割完成后选择候选掩膜</p>;
  }
  if (!data.masks.length) {
    return (
      <p className="empty">
        {data.mode !== 'prompt' && data.score_threshold != null
          ? '未得到有效掩膜，可尝试调低筛选阈值后重新分割。'
          : data.mode in tasks || data.mode === 'auto'
            ? '当前图片未检出该任务的有效区域'
            : '未得到有效掩膜，请调整提示后重试'}
      </p>
    );
  }
  const scoreLabel = maskScoreLabel(data.mode);
  return maskOrder(data.masks, order).map((i) => {
    const m = data.masks[i];
    const active = i === selected;
    const title = m.label
      ? data.mode === 'semantic'
        ? m.label
        : m.label + ' #' + m.id
      : `掩膜 ${m.id} · ${active ? '当前选择' : '点击查看'}`;
    return (
      <button
        key={i}
        className={'mask-card' + (active ? ' active' : '')}
        style={{borderLeftColor: m.color}}
        aria-pressed={active}
        onClick={() => select(i)}
      >
        <strong>{title}</strong>
        <small>
          {m.score != null && `${scoreLabel} ${m.score.toFixed(3)} · `}区域占比{' '}
          {((m.area / (data.width * data.height)) * 100).toFixed(1)}%
        </small>
      </button>
    );
  });
}

function MaskExports({media, result, selected, prompts}) {
  const data = result?.data;
  const mask = data?.masks[selected];
  const prefix = data?.mode in tasks ? 'eomt-' + data.mode : 'sam';
  function exportMask() {
    const bytes = Uint8Array.from(atob(mask.png), (c) => c.charCodeAt(0));
    download(new Blob([bytes], {type: 'image/png'}), prefix + '-mask.png');
  }
  async function cutout() {
    const c = makeCanvas(media.width, media.height, media.image);
    const ctx = c.getContext('2d');
    ctx.globalCompositeOperation = 'destination-in';
    ctx.drawImage(result.images[selected], 0, 0);
    download(await toBlob(c), prefix + '-cutout.png');
  }
  function json() {
    downloadJSON(
      {...data, prompts, selected_mask: mask.id, source: media.name},
      prefix + '-annotations.json',
    );
  }
  return (
    <div className="sam-export">
      <button id="export-mask" disabled={!mask} onClick={exportMask}>
        导出掩膜 PNG ↓
      </button>
      <button id="export-cutout" disabled={!mask} onClick={cutout}>
        导出透明抠图 ↓
      </button>
      <button id="export-json" disabled={!mask} onClick={json}>
        导出标注 JSON ↓
      </button>
    </div>
  );
}

function MaskCanvas({canvas, media, opacity, result, selection, controls}) {
  const {prompt, draft, handlers} = controls;
  useLayoutEffect(() => {
    if (!media) {
      return;
    }
    const {width, height, image} = media;
    const target = canvas.current;
    const ctx = target.getContext('2d');
    const selected = result?.images[selection.index];
    const overlay = result?.all || selected;
    let animation;
    const highlight = selection.start ? selected : null;
    function paint() {
      ctx.clearRect(0, 0, width, height);
      ctx.drawImage(image, 0, 0);
      if (overlay) {
        ctx.globalAlpha = opacity;
        ctx.drawImage(overlay, 0, 0);
        ctx.globalAlpha = 1;
      }
      const elapsed = performance.now() - selection.start;
      if (highlight && elapsed < 4800) {
        ctx.globalAlpha =
          0.2 + 0.25 * (1 - Math.cos((elapsed * Math.PI) / 800));
        ctx.drawImage(highlight, 0, 0);
        ctx.globalAlpha = 1;
        animation = requestAnimationFrame(paint);
      }
      drawPrompts(target, prompt, draft);
    }
    function resize() {
      cancelAnimationFrame(animation);
      paint();
    }
    paint();
    window.addEventListener('resize', resize);
    return () => {
      cancelAnimationFrame(animation);
      window.removeEventListener('resize', resize);
    };
  }, [canvas, media, opacity, result, selection, prompt, draft]);
  return (
    <canvas
      id="sam-canvas"
      ref={canvas}
      width={media?.width}
      height={media?.height}
      aria-label="分割图像；点击添加提示或拖动框选"
      {...handlers}
    />
  );
}

function ImageControls({mode, settings, onChange, busy, data}) {
  const side = settings.points_per_side;
  const scoreLabel =
    {
      instance: '实例置信度阈值',
      panoptic: '类别置信度阈值',
    }[mode] ?? '检测置信度阈值';
  const fields = Object.keys(settings);
  const missing = data && fields.some((key) => data[key] == null);
  const changed = data && fields.some((key) => data[key] !== settings[key]);
  function sliderProps(key) {
    return {
      value: settings[key],
      onChange: (value) => onChange({...settings, [key]: value}),
      disabled: busy,
      min: 0,
      max: 1,
      step: 0.01,
    };
  }
  return (
    <div className="sam-auto-controls">
      {mode === 'auto' && (
        <>
          <div>
            <Slider
              {...sliderProps('points_per_side')}
              id="sam-points"
              label="采样密度"
              min={1}
              max={32}
              step={1}
              formatValue={(n) => `${n} × ${n}`}
              hint={`共 ${side * side} 个采样点。采样越密，推理越慢。`}
            />
          </div>
          <div>
            <Slider
              {...sliderProps('pred_iou_threshold')}
              id="sam-pred-iou"
              label="预测 IoU 阈值"
              hint="调高可滤除模型预估质量较低的掩膜。"
            />
          </div>
          <div>
            <Slider
              {...sliderProps('stability_threshold')}
              id="sam-stability"
              label="稳定性筛选阈值"
              hint="调低可保留更多候选，也可能增加误分。"
            />
          </div>
        </>
      )}
      {'score_threshold' in settings && (
        <div>
          <Slider
            {...sliderProps('score_threshold')}
            id="image-score"
            label={scoreLabel}
            hint="调低可保留更多目标，也可能增加误检。"
          />
        </div>
      )}
      {'overlap_threshold' in settings && (
        <div>
          <Slider
            {...sliderProps('overlap_threshold')}
            id="image-overlap"
            label="重叠筛选阈值"
            hint="调高会更严格地剔除重叠竞争后保留面积偏小的区域。"
          />
        </div>
      )}
      <small role="status">
        {missing
          ? '后端未返回完整配置，请重启本地服务后重新分割。'
          : changed && mode !== 'auto'
            ? `当前结果使用${scoreLabel} ${data.score_threshold.toFixed(2)}${mode === 'panoptic' ? '，重叠筛选阈值 ' + data.overlap_threshold.toFixed(2) : ''}。点击「开始分割」应用新配置。`
            : changed
              ? `当前结果使用 ${data.points_per_side} × ${data.points_per_side}，预测 IoU 阈值 ${data.pred_iou_threshold.toFixed(2)}，稳定性阈值 ${data.stability_threshold.toFixed(2)}。点击「开始分割」应用新配置。`
              : '调整后点击「开始分割」生效。'}
      </small>
    </div>
  );
}

export default function ImageWorkspace({
  modelName,
  initialBox,
  loadPreset,
  settings,
  setSettings,
  mode,
  beginRun,
  finishRun,
  loadingOverlay,
  available,
  busy,
  opacity,
  source,
  text,
  setText,
  setConcept,
}) {
  const toast = useContext(ToastContext);
  const canvas = useRef(null);
  const {media, pending, load} = source;
  const scoreLabel = maskScoreLabel(mode);
  const [order, setOrder] = useState(scoreLabel ? 'score' : 'model');
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState('待分割');
  const [selection, select] = useState({index: -1});
  const example = imageExamples[media?.example];
  const controls = usePrompts(
    mode,
    busy || !media,
    clear,
    undefined,
    initialBox,
  );
  const {prompt} = controls;
  const concept = mode === 'text' || mode === 'exemplar';
  const spatial = mode === 'prompt' || mode === 'exemplar';
  const data = result?.data;
  const configurable = Object.keys(settings).length > 0;
  function clear() {
    setResult(null);
    select({index: -1});
    setStatus('待分割');
  }
  function edit(value) {
    setText(value);
    clear();
  }
  async function run() {
    if (mode === 'text' && !text.trim()) {
      return toast('请输入要分割的目标名称');
    }
    if (mode === 'exemplar' && !prompt.box) {
      return toast('请先框选一个完整的示例目标');
    }
    if (mode === 'prompt' && !prompt.points.length && !prompt.box) {
      return toast('请先添加提示点或框选区域');
    }
    const form = beginRun();
    if (!form) {
      return;
    }
    for (const [key, value] of Object.entries(settings)) {
      form.append(key, String(value));
    }
    clear();
    setStatus('正在分割');
    try {
      const next = await segment(media, form, mode, text, prompt);
      setResult(next);
      if (mode === 'prompt' && next.images.length) {
        select({index: 0});
      }
      setStatus('分割完成');
      if (next.data.truncated) {
        toast('已保留分数最高的 40 个区域');
      }
    } catch (e) {
      setStatus('分割失败');
      toast(e.message);
    } finally {
      finishRun();
    }
  }
  return (
    <div className="sam-workspace" id="image-workspace">
      <section className="panel sam-viewer">
        <div className="panel-heading">
          <ImageHeading
            media={media}
            nameId="file-name"
            sizeId="sam-resolution"
          />
          <div className="image-viewer-actions">
            <Enlarge
              source={canvas}
              media={media}
              title="Segment Anything"
              disabled={busy}
            />
            <span className="tag" id="status">
              {status}
            </span>
          </div>
        </div>
        <div className="viewer-toolbar">
          <div className="toolbar-left">
            <button
              id="sam-run"
              className="primary"
              disabled={busy || !media || !!pending || !available}
              onClick={run}
            >
              开始分割
            </button>
            <Upload
              id="sam-upload"
              inputId="sam-file"
              onFile={(file) => load({file})}
              disabled={busy}
            />
            <Examples
              id="sam-example"
              options={examples}
              value={(pending || media)?.example}
              onChange={(id) => load(sample(id))}
              disabled={busy}
            />
          </div>
        </div>
        <div className="sam-stage">
          <MaskCanvas
            {...{canvas, media, opacity, result, selection, controls}}
          />
          {loadingOverlay}
        </div>
        <div className="source-row sam-source">
          <span>图片</span>
          {example?.preset && (
            <button
              type="button"
              disabled={busy || !!pending}
              onClick={() => loadPreset(example.preset)}
            >
              载入推荐配置 · {example.preset.label}
            </button>
          )}
          <span id="source-note">
            {example?.source || (media ? '本地上传' : '—')}
          </span>
        </div>
      </section>
      <aside className="sam-sidebar">
        <section className="panel sam-metrics">
          <h2 className="sam-model-name">{modelName}</h2>
          <div className="sam-summary">
            <div>
              <strong id="size">
                {media ? `${media.width} × ${media.height}` : '—'}
              </strong>
              <span>处理尺寸</span>
            </div>
            <div>
              <strong id="mask-count">{data?.masks.length ?? '—'}</strong>
              <span>候选掩膜</span>
            </div>
            <div>
              <strong id="elapsed">
                {data ? (data.elapsed_ms / 1000).toFixed(1) : '—'}
              </strong>
              <span>总耗时 / 秒</span>
            </div>
          </div>
        </section>
        {(configurable || concept || spatial) && (
          <section
            id={mode === 'auto' ? 'auto-panel' : 'prompt-panel'}
            className="panel sam-config"
          >
            <div className="panel-heading">
              <b>分割配置</b>
              {configurable && (
                <button
                  className="sam-reset"
                  disabled={busy}
                  onClick={() => setSettings(undefined)}
                >
                  恢复默认
                </button>
              )}
            </div>
            {concept && (
              <div id="concept-config" className="sam-prompt-tools">
                <label htmlFor="concept-mode">提示方式</label>
                <select
                  id="concept-mode"
                  value={mode}
                  disabled={busy}
                  onChange={(e) => setConcept(e.target.value)}
                >
                  <option value="text">文本提示</option>
                  <option value="exemplar">视觉示例</option>
                </select>
              </div>
            )}
            {mode === 'text' && (
              <div id="concept-tools">
                <label htmlFor="sam-text">目标描述（英文）</label>
                <input
                  id="sam-text"
                  type="text"
                  maxLength="100"
                  value={text}
                  placeholder="例如 truck、dog、person"
                  disabled={busy}
                  onChange={(e) => edit(e.target.value)}
                />
                <div id="concept-presets">
                  {media?.words?.map((word) => (
                    <button
                      key={word}
                      disabled={busy}
                      onClick={() => edit(word)}
                    >
                      {word}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {spatial && (
              <>
                <PromptTools controls={controls} />
                <p className="sam-help" id="spatial-help">
                  {mode === 'exemplar'
                    ? '请紧贴一个完整目标画框，尽量少包含背景。再次拖动可替换示例框。'
                    : '保留点选中目标，排除点去掉误选区域。多个提示共同描述同一个目标。'}
                </p>
              </>
            )}
            {configurable && (
              <ImageControls
                mode={mode}
                settings={settings}
                onChange={setSettings}
                busy={busy}
                data={data}
              />
            )}
          </section>
        )}
        <section className="panel sam-results">
          <div className="panel-heading">
            <b>分割结果</b>
            <select
              id="mask-order"
              aria-label="分割结果排序"
              value={order}
              onChange={(e) => setOrder(e.target.value)}
            >
              <option value="area">按面积排序</option>
              {scoreLabel ? (
                <option value="score">
                  {scoreLabel === '估计 IoU'
                    ? '按估计 IoU 排序'
                    : '按置信度排序'}
                </option>
              ) : (
                <option value="model">按模型返回顺序</option>
              )}
            </select>
          </div>
          <p className="sam-help" id="help">
            {help[mode]}
          </p>
          <div id="mask-list">
            <MaskList
              data={data}
              order={order}
              selected={selection.index}
              select={(index) => select({index, start: performance.now()})}
            />
          </div>
          <MaskExports
            media={media}
            result={result}
            selected={selection.index}
            prompts={prompt}
          />
          {['auto', 'prompt'].includes(mode) && (
            <p className="sam-help" id="score-help">
              SAM 输出像素区域，不预测类别名称。候选质量分数为模型估计
              IoU，不代表经过验证的准确率。提示模式下的候选是同一目标的不同分割方案。
            </p>
          )}
        </section>
      </aside>
    </div>
  );
}
