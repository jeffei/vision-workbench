const statuses = {pending: '待复核', confirmed: '已确认', dismissed: '已排除'};

export function Summary({data, visible, reviews}) {
  const count =
    data?.relations.filter((r) => reviews[r.id] && reviews[r.id] !== 'pending')
      .length || 0;
  return (
    <div id="rel-summary" className="rel-summary">
      <div
        className="rel-entity-metric"
        tabIndex={0}
        aria-label="检测目标，悬停或聚焦查看实体列表"
      >
        <strong id="rel-objects">{data?.detections.length ?? '—'}</strong>
        <span>检测目标 ⓘ</span>
        <div className="rel-entity-popover">
          <div className="panel-heading">
            <b>识别到的实体</b>
            <span id="rel-entity-count" className="tiny-label">
              {data && `${visible.length} / ${data.detections.length} `}ENTITIES
            </span>
          </div>
          <div id="rel-entities" className="rel-pad rel-entity-tags">
            {visible?.length ? (
              visible.map((d) => (
                <span key={d.index}>
                  {d.label} #{d.index + 1} · {(d.confidence * 100).toFixed(0)}%
                </span>
              ))
            ) : (
              <small>
                {data
                  ? '当前没有符合显示条件的实体'
                  : '分析后显示实体与检测置信度'}
              </small>
            )}
          </div>
        </div>
      </div>
      <div>
        <strong id="rel-count">{data?.relations.length ?? '—'}</strong>
        <span>关系线索</span>
      </div>
      <div>
        <strong id="rel-reviewed">{count}</strong>
        <span>已复核</span>
      </div>
      <div>
        <strong id="rel-time">
          {data ? (data.total_ms / 1000).toFixed(2) : '—'}
        </strong>
        <span>端到端耗时 / s</span>
      </div>
    </div>
  );
}

export function Review({
  data,
  selected,
  select,
  filter,
  setFilter,
  reviews,
  onReview,
  onExport,
}) {
  const cards = data?.relations
    .map((r, i) => ({r, i, state: reviews[r.id] || 'pending'}))
    .filter(({state}) => filter === 'all' || filter === state);
  return (
    <section className="panel rel-results">
      <div className="panel-heading">
        <div>
          <b>关系结果与复核</b>
          <span className="subtle">
            {' 点击线索高亮证据 · 更换图片或模型前请导出复核记录'}
          </span>
        </div>
        <button
          id="rel-export"
          className="text-button"
          disabled={!data}
          onClick={onExport}
        >
          导出证据包 ZIP ↗
        </button>
      </div>
      <div className="rel-filter">
        {Object.entries({all: '全部', ...statuses}).map(([id, label]) => (
          <button
            key={id}
            className={filter === id ? 'active' : ''}
            data-rel-filter={id}
            onClick={() => setFilter(id)}
          >
            {label}
          </button>
        ))}
        <span id="rel-result-note">
          {data
            ? `关系推理 ${(data.relation_ms / 1000).toFixed(2)} s · ${data.objects_truncated ? '已截取前 32 个目标 · ' : ''}${data.relation_backend}`
            : '当前配置尚未分析'}
        </span>
      </div>
      <div id="rel-list" className="rel-list">
        {!cards?.length && (
          <p className="empty">
            {!data
              ? '上传图片或选择官方示例，点击「分析关系」。'
              : data.relations.length
                ? '此状态下暂无记录。'
                : '当前目标与阈值下未发现关系线索。可检查目标框、调整阈值，或更换图片后重新分析。'}
          </p>
        )}
        {cards?.map(({r, i, state}) => (
          <div
            key={r.id}
            className={'rel-card' + (selected === i ? ' selected' : '')}
          >
            <button
              className="rel-evidence"
              aria-pressed={selected === i}
              aria-label={`查看关系 ${i + 1} 的证据`}
              onClick={() =>
                select(selected === i || state === 'dismissed' ? null : r.id)
              }
            >
              <div className="rel-triplet">
                <b>
                  {data.detections[r.subject].label} #{r.subject + 1}
                </b>
                <em>→ {r.predicate} →</em>
                <b>
                  {data.detections[r.object].label} #{r.object + 1}
                </b>
              </div>
              <div className="rel-card-meta">
                <span>
                  {r.predicate} · 线索 {String(i + 1).padStart(2, '0')}
                </span>
                <span>关系置信度 {(r.score * 100).toFixed(1)}%</span>
              </div>
            </button>
            <div className="rel-review">
              <button
                data-state="confirmed"
                onClick={() => onReview(r.id, 'confirmed')}
              >
                ✓ 确认关系
              </button>
              <button
                data-state="dismissed"
                onClick={() => onReview(r.id, 'dismissed')}
              >
                × 排除
              </button>
              <button
                data-state="pending"
                title="恢复待复核"
                onClick={() => onReview(r.id, 'pending')}
              >
                重置
              </button>
              <span>{statuses[state]}</span>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
