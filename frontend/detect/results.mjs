const palette = [
  '#50e5c2',
  '#58bdff',
  '#d39aff',
  '#f5cf70',
  '#fa86a2',
  '#9bde73',
];

export function classColor(id) {
  return palette[id % palette.length];
}

export function paint(canvas, source, result, boxes) {
  const ctx = canvas.getContext('2d');
  if (!source) {
    return;
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(source, 0, 0, canvas.width, canvas.height);

  if (!result || !boxes) {
    return;
  }
  const dets = result.detections || [];
  const scale = Math.max(
    1,
    canvas.width / (canvas.clientWidth || canvas.width),
    canvas.height / (canvas.clientHeight || canvas.height),
  );
  ctx.font = `bold ${12 * scale}px sans-serif`;
  dets.forEach((d) => {
    const [x1, y1, x2, y2] = d.box;
    const color = classColor(d.class_id);
    ctx.strokeStyle = color;
    ctx.fillStyle = color + '22';
    ctx.lineWidth = 2;
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  });

  // Keep every box, giving higher-confidence labels first choice of space.
  const labels = [];
  const visual = result.prompt_mode === 'visual';
  const height = 18 * scale;
  for (const d of [...dets].sort((a, b) => b.confidence - a.confidence)) {
    const [x1, y1, x2, y2] = d.box;
    const name =
      result.prompt_mode === 'ref' && d.label.length > 20
        ? d.label.slice(0, 20) + '…'
        : d.label;
    const score = `${(d.confidence * 100).toFixed(0)}%`;
    const full = `${name} ${score}`;
    // Visual prompts share one class. Try other corners, then just the score.
    for (const label of visual ? [full, score] : [full]) {
      const width = ctx.measureText(label).width + 8 * scale;
      if (visual && width > canvas.width) {
        continue;
      }
      const left = Math.max(0, Math.min(x1, canvas.width - width));
      const above = Math.max(0, y1 - height);
      const positions = [[left, above]];
      if (visual) {
        const right = Math.max(0, x2 - width);
        const below = Math.min(y2, canvas.height - height);
        positions.push([right, above], [left, below], [right, below]);
      }
      const position = positions.find(
        ([x, y]) =>
          !labels.some(
            (r) =>
              x < r.right &&
              x + width > r.x &&
              y < r.bottom &&
              y + height > r.y,
          ),
      );
      if (!position) {
        continue;
      }
      const [x, y] = position;
      labels.push({x, y, right: x + width, bottom: y + height});
      ctx.fillStyle = classColor(d.class_id);
      ctx.fillRect(x, y, width, height);
      ctx.fillStyle = '#080d13';
      ctx.fillText(label, x + 4 * scale, y + 13 * scale);
      break;
    }
  }
}

/** Filters a copy for display or export, retaining the inference threshold. */
export function filterDetections(data, threshold, visualLabel = '') {
  const name = visualLabel.trim() || 'object0';
  const visual = data.prompt_mode === 'visual' || data.mode === 'visual';
  const detections = data.detections.filter((d) => d.confidence >= threshold);
  return {
    ...data,
    inference_threshold: data.inference_threshold ?? data.threshold,
    threshold,
    classes: visual ? [name] : data.classes,
    detections: visual
      ? detections.map((d) => ({...d, label: name}))
      : detections,
  };
}
