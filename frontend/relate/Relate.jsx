import {
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  Enlarge,
  Examples,
  ImageHeading,
  Loading,
  ModelOptions,
  Slider,
  Upload,
} from '../shared/Controls';
import {ToastContext, useMedia, usePoll} from '../shared/hooks';
import {
  downloadProgress,
  fileSize,
  readImage,
  request,
} from '../shared/media.mjs';
import {evidence, exportEvidence, paint} from './evidence.mjs';
import {Review, Summary} from './Review';

const examples = Object.fromEntries(
  [
    'horse',
    'bicycle',
    'skateboard',
    'tennis',
    'frisbee',
    'catlaptop',
    'chef',
    'farmer',
    'pigeons',
    'playground',
  ].map((key) => [key, key + '.jpg']),
);

function sample(example) {
  return {
    example,
    name: examples[example],
    url: '/assets/relate-' + example + '.jpg',
  };
}

export default function Relate({active, models, refresh, busy, setBusy}) {
  const canvas = useRef(null);
  const toast = useContext(ToastContext);
  const [catalog, setCatalog] = useState([]);
  const [detector, setDetector] = useState('yoloe-v8s');
  const [relation, setRelation] = useState('relsgg-vits16plus');
  const [threshold, setThreshold] = useState(0.56);
  const [relatedOnly, setRelatedOnly] = useState(false);
  const [filter, setFilter] = useState('all');
  const [reviews, setReviews] = useState({});
  const [selectedId, select] = useState(null);
  const [status, setStatus] = useState('待分析');
  const [progress, setProgress] = useState('');
  const [result, setResult] = useState(null);
  const {media, pending, load} = useMedia(sample('horse'), readImage, clear);
  const detectors = models.filter((m) => m.relate);
  const det = detectors.find((m) => m.id === detector);
  const rel = catalog.find((m) => m.id === relation);
  const bytes = det?.download_bytes?.free;
  const data = useMemo(
    () =>
      result && {
        ...result,
        relation_threshold: threshold,
        relations: result.relation_candidates
          .filter((r) => r.score >= threshold)
          .slice(0, result.relation_limit),
      },
    [threshold, result],
  );
  const selected = data?.relations.findIndex((r) => r.id === selectedId) ?? -1;
  const view = useMemo(
    () => data && evidence(data, reviews, selected, relatedOnly),
    [data, reviews, selected, relatedOnly],
  );
  useLayoutEffect(() => {
    if (active && media) {
      paint(canvas.current, media.image, data, view);
    }
  }, [active, media, data, view]);

  async function getModels() {
    try {
      setCatalog((await request('/api/relate/models')).models);
    } catch {
      toast('模型列表读取失败，请检查本地服务');
    }
  }
  useEffect(() => {
    getModels();
  }, []);
  usePoll(busy ? '/api/relate/models' : null, 1500, ({progress, download}) => {
    if (download) {
      setProgress(downloadProgress(download));
    } else if (progress) {
      setProgress(progress);
    }
  });

  function clear() {
    setResult(null);
    setReviews({});
    select(null);
    setFilter('all');
    setStatus('待分析');
  }
  function adjust(value) {
    setThreshold(value);
    if (!data) {
      return;
    }
    if (data.relations[selected]?.score < value) {
      select(null);
    }
    setStatus('已即时筛选');
  }
  function review(id, state) {
    setReviews({...reviews, [id]: state});
    if (state === 'dismissed' && selectedId === id) {
      select(null);
    }
  }
  async function analyze() {
    clear();
    setBusy(true);
    setStatus('正在分析');
    setProgress('正在准备模型，首次运行可能需要下载权重');
    try {
      const form = new FormData();
      form.append('file', media.blob, 'scene.jpg');
      form.append('relation_model_id', relation);
      form.append('threshold', threshold);
      form.append('model_id', detector);
      const result = await request('/api/relate', form);
      setResult({
        ...result,
        analyzed_at: new Date().toISOString(),
        filename: media.name,
      });
      setStatus('分析完成');
    } catch (e) {
      setStatus('分析失败');
      toast(e.message);
    } finally {
      setBusy(false);
      refresh();
      getModels();
    }
  }
  async function save() {
    try {
      await exportEvidence(
        canvas.current,
        media.blob,
        data,
        reviews,
        selected,
        relatedOnly,
      );
      toast('证据包已导出');
    } catch (e) {
      toast(e.message);
    }
  }

  return (
    <main id="relate-view" className={active ? '' : 'hidden'}>
      <section className="intro">
        <div>
          <h1>Relate Anything</h1>
          <p>先定位实体，再逐条核查它们之间的关系。</p>
        </div>
        <div className="rel-models" aria-label="推理模型选择">
          <div className="rel-model-card">
            <div>
              <label htmlFor="rel-model">
                检测模型 <small>ENTITY DETECTOR</small>
              </label>
              <select
                id="rel-model"
                value={detector}
                disabled={busy}
                onChange={(e) => {
                  setDetector(e.target.value);
                  clear();
                }}
              >
                <ModelOptions
                  models={detectors}
                  label={(m) =>
                    m.label + (m.language === 'zh' ? '-Uni' : ' · Prompt-Free')
                  }
                />
              </select>
              <small id="rel-detector-state">
                {det?.pf_installed
                  ? '本机 CPU · 无提示权重已就绪'
                  : bytes
                    ? `首次分析下载约 ${fileSize(bytes)}`
                    : det?.auto_download
                      ? '本机 CPU · 首次分析自动下载权重'
                      : '请运行 setup-detection.command'}
              </small>
            </div>
          </div>
          <div className="rel-model-card">
            <div>
              <label htmlFor="rel-relation-model">
                RelSGG 模型 <small>RELATION MODEL</small>
              </label>
              <select
                id="rel-relation-model"
                value={relation}
                disabled={busy}
                onChange={(e) => {
                  setRelation(e.target.value);
                  clear();
                }}
              >
                <ModelOptions models={catalog} label={(m) => m.id} />
              </select>
              <small id="rel-relation-state">
                {rel
                  ? rel.description +
                    ' · ' +
                    rel.backend +
                    ' · ' +
                    (rel.installed ? '已下载' : '首次分析自动下载')
                  : '模型状态读取中'}
              </small>
            </div>
          </div>
          <div className="rel-model-card rel-threshold-card">
            <Slider
              id="rel-threshold"
              label="关系置信度阈值"
              step={0.01}
              value={threshold}
              disabled={busy}
              onChange={adjust}
            />
          </div>
        </div>
      </section>
      <div className="rel-workspace">
        <section className="panel rel-viewer">
          <div className="panel-heading">
            <ImageHeading
              media={media}
              nameId="rel-file-name"
              sizeId="rel-resolution"
            />
            <div className="rel-view-actions">
              <Enlarge source={canvas} media={media} title="Relate Anything" />
              <label className="toggle">
                <input
                  type="checkbox"
                  id="rel-related-only"
                  checked={relatedOnly}
                  disabled={busy}
                  onChange={(e) => setRelatedOnly(e.target.checked)}
                />
                <span />
                仅显示关联实体
              </label>
              <button
                id="rel-show-all"
                className="text-button"
                disabled={!data}
                onClick={() => select(null)}
              >
                全部标注
              </button>
              <span id="rel-status" className="tag">
                {status}
              </span>
            </div>
          </div>
          <div className="viewer-toolbar">
            <div className="toolbar-left">
              <button
                id="rel-run"
                className="primary"
                disabled={busy || !!pending || !media || !rel || !det}
                onClick={analyze}
              >
                分析关系
              </button>
              <Upload
                id="rel-upload"
                inputId="rel-file"
                disabled={busy}
                onFile={(file) => load({file})}
              />
              <Examples
                id="rel-example"
                options={examples}
                value={(pending || media)?.example}
                onChange={(name) => load(sample(name))}
                disabled={busy}
              />
            </div>
          </div>
          <div className="rel-stage">
            <canvas
              ref={canvas}
              id="rel-canvas"
              width={media?.width}
              height={media?.height}
              aria-label="关系证据图像"
            />
            {busy && (
              <Loading id="rel-loading" title="检测目标 → 理解关系">
                <span id="rel-progress">{progress}</span>
              </Loading>
            )}
            <div className="rel-image-note">
              <span id="rel-annotation-note">
                {!view
                  ? '全部标注 · 点击关系可聚焦查看'
                  : view.focus
                    ? `聚焦关系 ${selected + 1} · 再次点击该关系返回总览`
                    : `${relatedOnly ? '仅关联实体' : '全部标注'} · ${view.visible.length} / ${data.detections.length} 个实体 · ${view.displayedRelations.length} 条关系`}
              </span>
            </div>
          </div>
          <Summary data={data} visible={view?.visible} reviews={reviews} />
        </section>
        <Review
          {...{data, selected, select, filter, setFilter, reviews}}
          onReview={review}
          onExport={save}
        />
      </div>
      <footer>
        <span>
          <i />
          LOCAL-FIRST RELATION WORKSPACE
        </span>
        <span>
          Powered by RelateAnything <b>·</b> 本地真实推理
        </span>
      </footer>
    </main>
  );
}
