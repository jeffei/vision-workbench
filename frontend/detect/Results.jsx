import {useContext, useState} from 'react';
import {ToastContext} from '../shared/hooks';
import {download, downloadJSON} from '../shared/media.mjs';
import {buildTrainingZip} from './training.mjs';
import {classColor, filterDetections} from './results.mjs';

export function Insights({model, mode, result, frames}) {
  const zh = model.language === 'zh';
  const suffix = mode === 'free' ? (zh ? '-Uni' : '-PF') : '';
  const descriptions = {
    free: zh ? '无提示 · 中文词表' : '无提示 · 英文词表',
    text: zh ? '文本提示 · 中文类别' : '文本提示 · 英文类别',
    visual: '视觉提示 · 矩形框或手绘轮廓',
    ref: '指代表达 · WeDetect-Base-Uni 候选框',
  };
  const counts = new Map();
  for (const d of result?.detections || []) {
    const count = counts.get(d.label)?.count || 0;
    counts.set(d.label, {count: count + 1, color: classColor(d.class_id)});
  }
  const max = Math.max(...Array.from(counts.values(), (v) => v.count));
  return (
    <>
      <section className="panel overview">
        <div className="panel-heading">
          <b>场景洞察</b>
        </div>
        <h2 id="scenario-name">{result?.model || model.label + suffix}</h2>
        <p id="scenario-description">{descriptions[mode]}</p>
        <div className="metrics">
          <div>
            <strong id="count">{result?.detections.length ?? '—'}</strong>
            <span>当前帧目标</span>
          </div>
          <div>
            <strong id="categories">{result ? counts.size : '—'}</strong>
            <span>识别类别</span>
          </div>
          <div>
            <strong id="latency">{result?.inference_ms ?? '—'}</strong>
            <span>推理耗时 / ms</span>
          </div>
        </div>
        <div className="overview-foot">
          <span id="result-origin">
            {result
              ? `模型推理耗时 ${result.inference_ms} ms · ${result.model}`
              : '等待真实推理'}
          </span>
          <span id="frame-count">{frames} 帧已分析</span>
        </div>
      </section>
      <section className="panel distribution">
        <div className="panel-heading">
          <b>目标分布</b>
          <span id="objects-tag" className="tag">
            当前帧
          </span>
        </div>
        <div id="bars" className="bars">
          {counts.size ? (
            Array.from(counts, ([name, {count, color}]) => (
              <div className="bar-row" key={name}>
                <span className="bar-label">{name}</span>
                <div className="bar-track">
                  <div
                    className="bar-fill"
                    style={{
                      width: Math.round((count / max) * 100) + '%',
                      background: color,
                    }}
                  />
                </div>
                <span className="bar-val">{count}</span>
              </div>
            ))
          ) : (
            <p className="empty">
              {result ? '未识别到任何目标' : '点击「开始检测」分析当前画面'}
            </p>
          )}
        </div>
        <div className="legend-note">
          按当前帧统计，重复出现的目标不跨帧去重
        </div>
      </section>
    </>
  );
}

export function Records({result, training, visualLabel}) {
  const [format, setFormat] = useState('yolo');
  const toast = useContext(ToastContext);
  function exportJSON() {
    if (!result) {
      return toast('暂无检测数据');
    }
    downloadJSON(result, `detection_${Date.now()}.json`);
    toast('已导出 JSON');
  }
  async function exportZip() {
    try {
      const frames = Array.from(training.values(), (frame) =>
        filterDetections(frame, result.threshold, visualLabel),
      );
      const zip = await buildTrainingZip(format, frames, result.classes);
      download(zip, `${format.toUpperCase()}_dataset_${Date.now()}.zip`);
      toast('已导出训练数据集');
    } catch (e) {
      toast(e.message);
    }
  }
  return (
    <section className="bottom-grid">
      <div className="panel activity">
        <div className="panel-heading">
          <b>识别记录</b>
          <button id="export-json" className="text-button" onClick={exportJSON}>
            导出 JSON ↗
          </button>
        </div>
        <div className="training-export">
          <label htmlFor="train-format">训练标注</label>
          <select
            id="train-format"
            value={format}
            onChange={(e) => setFormat(e.target.value)}
          >
            <option value="yolo">YOLO 检测框</option>
            <option value="coco">COCO Detection</option>
          </select>
          <button
            id="export-training"
            disabled={!training.size}
            onClick={exportZip}
          >
            导出 ZIP ↓
          </button>
          <small id="training-count">{training.size} 张图像</small>
          <small>更换素材或配置前请先导出</small>
        </div>
        <div className="log-head">
          <span>目标类别</span>
          <span>置信度</span>
          <span>位置 / XYXY</span>
          <span>状态</span>
        </div>
        <div id="log">
          {result?.detections.length ? (
            result.detections.map((d, i) => (
              <div className="log-row" key={i}>
                <span>
                  <b>{d.label}</b>
                </span>
                <span>{(d.confidence * 100).toFixed(1)}%</span>
                <span className="subtle">
                  [{d.box.map(Math.round).join(', ')}]
                </span>
                <span className="tag">检出</span>
              </div>
            ))
          ) : (
            <div className="log-empty">
              {result
                ? '当前画面未检测到目标'
                : '检测完成后，在这里查看目标明细'}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
