import { useContext, useLayoutEffect, useRef, useState } from 'react';
import { Enlarge, Examples, ImageHeading, Loading, Upload } from '../shared/Controls';
import { ToastContext, usePoll } from '../shared/hooks';
import { download, downloadJSON, makeCanvas, toBlob } from '../shared/media.mjs';
import { conceptExamples, help, tasks } from './config.mjs';
import { colors, segment } from './masks.mjs';
import { drawPrompts, PromptTools, usePrompts } from './Prompts';

const examples = Object.fromEntries(Object.keys(conceptExamples).map((id) => [id, id + '.jpg']));
export function sample(example) {
  const name = examples[example],
    prefix = ['pca_dog', 'foreground_cat', 'image_left', 'image_right'].includes(example) ? '' : 'sam-';
  return { example, name, url: '/assets/' + prefix + name };
}

function MaskList({ data, selected, select }) {
  if (!data) return <p className="empty">分割完成后选择候选掩膜</p>;
  if (!data.masks.length)
    return (
      <p className="empty">
        {data.mode in tasks || data.mode === 'auto'
          ? '当前图片未检出该任务的有效区域'
          : '未得到有效掩膜，请调整提示后重试'}
      </p>
    );
  const scoreLabel = ['text', 'exemplar', 'instance'].includes(data.mode) ? '置信度' : '估计 IoU';
  return data.masks.map((m, i) => {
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
        style={{ borderLeftColor: m.color || `rgb(${colors[i % colors.length].join(',')})` }}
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

function MaskExports({ media, result, selected, prompts }) {
  const data = result?.data;
  const mask = data?.masks[selected];
  const prefix = data?.mode in tasks ? 'eomt-' + data.mode : 'sam';
  function exportMask() {
    const bytes = Uint8Array.from(atob(mask.png), (c) => c.charCodeAt(0));
    download(new Blob([bytes], { type: 'image/png' }), prefix + '-mask.png');
  }
  async function cutout() {
    const c = makeCanvas(media.width, media.height, media.image);
    const ctx = c.getContext('2d');
    ctx.globalCompositeOperation = 'destination-in';
    ctx.drawImage(result.images[selected], 0, 0);
    download(await toBlob(c), prefix + '-cutout.png');
  }
  function json() {
    downloadJSON({ ...data, prompts, selected_mask: mask.id, source: media.name }, prefix + '-annotations.json');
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

function MaskCanvas({ canvas, media, opacity, result, selection, controls }) {
  const { prompt, draft, handlers } = controls;
  useLayoutEffect(() => {
    if (!media) return;
    const { width, height, image } = media;
    const target = canvas.current,
      ctx = target.getContext('2d');
    const selected = result?.images[selection.index];
    const overlay = result?.all || selected;
    let animation, highlight;
    if (selection.start && selected) {
      highlight = makeCanvas(width, height, selected);
      const c = highlight.getContext('2d');
      c.globalCompositeOperation = 'source-in';
      c.fillStyle = '#fff';
      c.fillRect(0, 0, width, height);
    }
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
        ctx.globalAlpha = 0.2 + 0.25 * (1 - Math.cos((elapsed * Math.PI) / 800));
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

export default function ImageWorkspace({
  model,
  mode,
  confirmed,
  available,
  busy,
  setBusy,
  opacity,
  source,
  text,
  setText,
  setConcept,
}) {
  const toast = useContext(ToastContext);
  const canvas = useRef(null);
  const { media, pending, load } = source;
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState('待分割');
  const [progress, setProgress] = useState('');
  const [selection, select] = useState({ index: -1 });
  const controls = usePrompts(mode, busy || !media, clear);
  const { prompt } = controls;
  const concept = mode === 'text' || mode === 'exemplar',
    spatial = mode === 'prompt' || mode === 'exemplar';
  const data = result?.data;
  usePoll(busy && model !== 'eomt' ? '/api/segment/status' : null, 2000, (state) => {
    if (state.progress) setProgress(state.progress);
  });
  function clear() {
    setResult(null);
    select({ index: -1 });
    setStatus('待分割');
  }
  function edit(value) {
    setText(value);
    clear();
  }
  async function run() {
    if (mode === 'text' && !text.trim()) return toast('请输入要分割的目标名称');
    if (mode === 'exemplar' && !prompt.box) return toast('请先框选一个完整的示例目标');
    if (mode === 'prompt' && !prompt.points.length && !prompt.box) return toast('请先添加提示点或框选区域');
    clear();
    setBusy(true);
    setStatus('正在分割');
    setProgress('正在准备模型与图像编码');
    try {
      const next = await segment(media, model, confirmed, mode, text, prompt);
      setResult(next);
      if (mode === 'prompt' && next.images.length) select({ index: 0 });
      setStatus('分割完成');
      if (next.data.truncated) toast('已保留分数最高的 40 个区域');
    } catch (e) {
      setStatus('分割失败');
      toast(e.message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="sam-workspace" id="image-workspace">
      <section className="panel sam-viewer">
        <div className="panel-heading">
          <ImageHeading media={media} nameId="file-name" sizeId="sam-resolution" />
          <div className="image-viewer-actions">
            <Enlarge source={canvas} media={media} title="Segment Anything" disabled={busy} />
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
            <Upload id="sam-upload" inputId="sam-file" onFile={(file) => load({ file })} disabled={busy} />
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
          <MaskCanvas {...{ canvas, media, opacity, result, selection, controls }} />
          {busy && (
            <Loading id="sam-loading" title="正在分割画面">
              <span id="progress">{progress}</span>
            </Loading>
          )}
        </div>
      </section>
      <aside className="sam-sidebar">
        {(concept || spatial) && (
          <section id="prompt-panel" className="panel sam-config">
            <div className="panel-heading">
              <b>分割配置</b>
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
                    <button key={word} disabled={busy} onClick={() => edit(word)}>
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
          </section>
        )}
        <section className="panel sam-metrics">
          <div className="sam-summary">
            <div>
              <strong id="size">{media ? `${media.width} × ${media.height}` : '—'}</strong>
              <span>处理尺寸</span>
            </div>
            <div>
              <strong id="mask-count">{data?.masks.length ?? '—'}</strong>
              <span>候选掩膜</span>
            </div>
            <div>
              <strong id="elapsed">{data ? (data.elapsed_ms / 1000).toFixed(1) : '—'}</strong>
              <span>总耗时 / 秒</span>
            </div>
          </div>
        </section>
        <section className="panel sam-results">
          <div className="panel-heading">
            <b>分割结果</b>
          </div>
          <p className="sam-help" id="help">
            {help[mode]}
          </p>
          <div id="mask-list">
            <MaskList
              data={data}
              selected={selection.index}
              select={(index) => select({ index, start: performance.now() })}
            />
          </div>
          <MaskExports media={media} result={result} selected={selection.index} prompts={prompt} />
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
