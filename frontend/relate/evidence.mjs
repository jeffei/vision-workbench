import JSZip from '../../web/vendor/jszip.min.js';
import {download, toBlob} from '../shared/media.mjs';

/** Preserves detection indices so relation endpoints survive review filters. */
export function evidence(data, reviews, selected, relatedOnly) {
  const displayedRelations = data.relations.filter(
    (r) => reviews[r.id] !== 'dismissed',
  );
  const linked = new Set(
    displayedRelations.flatMap((r) => [r.subject, r.object]),
  );
  const visible = data.detections
    .map((d, index) => ({...d, index}))
    .filter((d) => !relatedOnly || linked.has(d.index));
  return {visible, displayedRelations, focus: data.relations[selected]};
}

export function paint(canvas, image, data, view) {
  const ctx = canvas.getContext('2d');
  ctx.drawImage(image, 0, 0);
  if (!data) {
    return;
  }
  const {visible, displayedRelations, focus: t} = view;
  const scale = Math.max(canvas.width / 1000, 0.65);
  const colors = [
    '#50e5c2',
    '#c2a4ff',
    '#58bdff',
    '#f5cf70',
    '#fa86a2',
    '#9bde73',
  ];
  visible.forEach((d) => {
    const i = d.index;
    const active = t && (i === t.subject || i === t.object);
    const color = t
      ? i === t.subject
        ? '#50e5c2'
        : i === t.object
          ? '#c2a4ff'
          : '#8b9aaa'
      : colors[i % colors.length];
    const [x, y, x2, y2] = d.box;
    ctx.strokeStyle = color;
    ctx.lineWidth = (active ? 4 : 2) * scale;
    ctx.globalAlpha = t && !active ? 0.3 : 1;
    ctx.strokeRect(x, y, x2 - x, y2 - y);
    if (active || !t) {
      ctx.font = `600 ${16 * scale}px sans-serif`;
      const text = `${d.label} #${i + 1}`;
      const w = ctx.measureText(text).width + 12 * scale;
      const top = Math.max(0, y - 25 * scale);
      ctx.fillStyle = color;
      ctx.fillRect(x, top, w, 25 * scale);
      ctx.fillStyle = '#08101a';
      ctx.fillText(text, x + 6 * scale, top + 18 * scale);
    }
    ctx.globalAlpha = 1;
  });
  // Group predicates by directed pair to prevent overlapping labels.
  const pairs = new Map();
  (t ? [t] : displayedRelations).forEach((r) => {
    const key = r.subject + ':' + r.object;
    if (!pairs.has(key)) {
      pairs.set(key, {...r, names: []});
    }
    pairs.get(key).names.push(r.predicate);
  });
  pairs.forEach((r) => {
    const center = (d) => [
      (d.box[0] + d.box[2]) / 2,
      (d.box[1] + d.box[3]) / 2,
    ];
    const [x, y] = center(data.detections[r.subject]);
    const [u, v] = center(data.detections[r.object]);
    const a = Math.atan2(v - y, u - x);
    ctx.strokeStyle = '#d8c9ff';
    ctx.fillStyle = '#d8c9ff';
    ctx.lineWidth = 3 * scale;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(u, v);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(u, v);
    ctx.lineTo(
      u - 16 * scale * Math.cos(a - 0.45),
      v - 16 * scale * Math.sin(a - 0.45),
    );
    ctx.lineTo(
      u - 16 * scale * Math.cos(a + 0.45),
      v - 16 * scale * Math.sin(a + 0.45),
    );
    ctx.fill();
    ctx.font = `600 ${15 * scale}px sans-serif`;
    r.names.forEach((name, j) => {
      const w = ctx.measureText(name).width + 20 * scale;
      const left = Math.max(0, Math.min(canvas.width - w, (x + u - w) / 2));
      const top = Math.max(
        0,
        Math.min(
          canvas.height - 25 * scale,
          (y + v) / 2 - 20 * scale + j * 26 * scale,
        ),
      );
      ctx.fillStyle = '#201931ee';
      ctx.fillRect(left, top, w, 25 * scale);
      ctx.fillStyle = '#e3d5ff';
      ctx.fillText(name, left + 10 * scale, top + 18 * scale);
    });
  });
}

export async function exportEvidence(
  canvas,
  blob,
  data,
  reviews,
  selected,
  relatedOnly,
) {
  const review = (r) => ({...r, review: reviews[r.id] || 'pending'});
  const zip = new JSZip();
  zip.file(
    'source-image.' +
      ({'image/png': 'png', 'image/webp': 'webp'}[blob.type] || 'jpg'),
    blob,
  );
  zip.file('evidence.png', await toBlob(canvas));
  zip.file(
    'relations.json',
    JSON.stringify(
      {
        ...data,
        relation_candidates: data.relation_candidates.map(review),
        relations: data.relations.map(review),
        related_entities_only: relatedOnly,
        annotation_view: selected < 0 ? 'all' : 'focused',
        evidence_relation_index: selected < 0 ? null : selected,
      },
      null,
      2,
    ),
  );
  zip.file(
    'README.txt',
    '原始图像 source-image.*；当前高亮截图 evidence.png；关系、目标框、模型、阈值、耗时和人工复核状态见 relations.json。坐标为原图像素 XYXY。关系为模型预测，确认仅代表人工确认该关系，不代表违规结论。复核状态只保存在当前页面，刷新前请导出。\n',
  );
  download(await zip.generateAsync({type: 'blob'}), `relate-${Date.now()}.zip`);
}
