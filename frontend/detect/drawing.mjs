export function drawRegions(c, width, {regions, draft, drawingTool}) {
  c.save();
  const scale = width / 800;
  regions.forEach((r) => {
    c.strokeStyle = '#ffd47a';
    c.fillStyle = '#ffd47a33';
    c.lineWidth = Math.max(2, 2 * scale);
    if (!Array.isArray(r[0])) {
      const [x1, y1, x2, y2] = r;
      c.fillRect(x1, y1, x2 - x1, y2 - y1);
      c.strokeRect(x1, y1, x2 - x1, y2 - y1);
    } else {
      c.beginPath();
      r.forEach(([x, y], i) => (i === 0 ? c.moveTo(x, y) : c.lineTo(x, y)));
      c.closePath();
      c.fill();
      c.stroke();
      r.forEach(([x, y]) => {
        c.fillStyle = '#fff';
        c.beginPath();
        c.arc(x, y, Math.max(4, 4 * scale), 0, Math.PI * 2);
        c.fill();
      });
    }
  });
  if (draft) {
    c.strokeStyle = '#50e5c2';
    c.fillStyle = '#50e5c233';
    c.lineWidth = Math.max(2, 2 * scale);
    if (drawingTool === 'box') {
      const [x1, y1, x2, y2] = draft;
      c.fillRect(x1, y1, x2 - x1, y2 - y1);
      c.strokeRect(x1, y1, x2 - x1, y2 - y1);
    } else {
      c.beginPath();
      draft.forEach(([x, y], i) => (i === 0 ? c.moveTo(x, y) : c.lineTo(x, y)));
      if (draft.length >= 3) {
        c.closePath();
        c.fill();
      }
      c.stroke();
    }
  }
  c.restore();
}

/**
 * Simplifies both halves of a closed stroke without losing its major corners.
 *
 * @param {number[][]} points Ordered vertices in image pixels.
 * @param {number} tolerance Maximum distance to a simplified edge in pixels.
 * @return {number[][]} Vertices without a repeated closing point.
 */
export function simplifyContour(points, tolerance) {
  function distance(p, a, b) {
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const t =
      dx || dy
        ? Math.max(
            0,
            Math.min(
              1,
              ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy),
            ),
          )
        : 0;
    return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
  }
  function simplify(line) {
    let farthest = 0;
    let index = 0;
    for (let i = 1; i < line.length - 1; i++) {
      const d = distance(line[i], line[0], line[line.length - 1]);
      if (d > farthest) {
        farthest = d;
        index = i;
      }
    }
    if (farthest <= tolerance) {
      return [line[0], line[line.length - 1]];
    }
    return [
      ...simplify(line.slice(0, index + 1)).slice(0, -1),
      ...simplify(line.slice(index)),
    ];
  }
  const ring = points.slice();
  if (
    ring.length > 3 &&
    distance(ring[ring.length - 1], ring[0], ring[0]) < tolerance
  ) {
    ring.pop();
  }
  let split = 1;
  for (let i = 2; i < ring.length; i++) {
    if (
      distance(ring[i], ring[0], ring[0]) >
      distance(ring[split], ring[0], ring[0])
    ) {
      split = i;
    }
  }
  const result = [
    ...simplify(ring.slice(0, split + 1)).slice(0, -1),
    ...simplify([...ring.slice(split), ring[0]]).slice(0, -1),
  ];
  // Keep at least three points even for very small strokes.
  if (result.length < 3) {
    let third = ring.findIndex((_, i) => i !== 0 && i !== split);
    for (let i = 1; i < ring.length; i++) {
      if (
        i !== split &&
        distance(ring[i], ring[0], ring[split]) >
          distance(ring[third], ring[0], ring[split])
      ) {
        third = i;
      }
    }
    return [0, split, third].sort((a, b) => a - b).map((i) => ring[i]);
  }
  return result;
}

/**
 * Tracks drafts and committed regions in image coordinates. Pointer positions
 * are relative to the contained image, excluding the canvas letterboxing.
 */
export function createDrawing(drawingTool = 'box', regions = []) {
  let draft = null;
  let dragVertex = null;
  function snapshot() {
    return {regions, draft, drawingTool};
  }
  function undo() {
    if (draft) {
      draft.pop();
      if (!draft.length) {
        draft = null;
      }
    } else {
      regions.pop();
    }
  }
  function changeTool(tool) {
    if (tool === drawingTool) {
      return;
    }
    regions = regions.map((r) =>
      tool === 'shape'
        ? [
            [r[0], r[1]],
            [r[2], r[1]],
            [r[2], r[3]],
            [r[0], r[3]],
          ]
        : [
            Math.min(...r.map((p) => p[0])),
            Math.min(...r.map((p) => p[1])),
            Math.max(...r.map((p) => p[0])),
            Math.max(...r.map((p) => p[1])),
          ],
    );

    drawingTool = tool;
    draft = null;
  }
  function handlers(redraw) {
    let start = null;
    let pointer = null;
    let tracing = false;
    let draftLength = 0;
    function position(e, clamp = false) {
      const el = e.currentTarget;
      const r = el.getBoundingClientRect();
      const scale = Math.min(r.width / el.width, r.height / el.height);
      const x = (e.clientX - r.left - (r.width - el.width * scale) / 2) / scale;
      const y =
        (e.clientY - r.top - (r.height - el.height * scale) / 2) / scale;
      if (!clamp && (x < 0 || y < 0 || x > el.width || y > el.height)) {
        return null;
      }
      return {
        point: [
          Math.max(0, Math.min(el.width, x)),
          Math.max(0, Math.min(el.height, y)),
        ],
        radius: 10 / scale,
      };
    }
    function finishShape() {
      if (!draft || draft.length < 3) {
        return;
      }
      regions.push(draft);
      draft = null;
      redraw();
    }
    function onPointerDown(e) {
      if (e.button !== 0 || pointer !== null) {
        return;
      }
      const pos = position(e);
      if (!pos) {
        return;
      }
      const [x, y] = pos.point;
      tracing = false;
      draftLength = draft ? draft.length : 0;
      if (drawingTool === 'shape') {
        if (!draft) {
          for (let i = regions.length - 1; i >= 0; i--) {
            if (!Array.isArray(regions[i][0])) {
              continue;
            }
            const vertex = regions[i].findIndex(
              (p) => Math.hypot(p[0] - x, p[1] - y) <= pos.radius,
            );
            if (vertex !== -1) {
              dragVertex = {region: i, vertex};
              break;
            }
          }
        }
        if (!dragVertex) {
          if (
            draft &&
            draft.length >= 3 &&
            Math.hypot(draft[0][0] - x, draft[0][1] - y) <= pos.radius
          ) {
            finishShape();
            return;
          }
          if (e.detail === 2) {
            finishShape();
            return;
          }
          // Pointer events can report zero clicks even during a double-click.
          const last = draft?.at(-1);
          if (last && last[0] === x && last[1] === y) {
            return;
          }
          if (!draft) {
            draft = [];
          }
          draft.push([x, y]);
        }
      } else {
        start = [x, y];
        draft = [x, y, x, y];
      }
      pointer = e.pointerId;
      e.currentTarget.setPointerCapture(pointer);
      redraw();
    }
    function onPointerMove(e) {
      if (e.pointerId !== pointer) {
        return;
      }
      const {
        point: [x, y],
        radius,
      } = position(e, true);
      if (dragVertex) {
        regions[dragVertex.region][dragVertex.vertex] = [x, y];
      } else if (start) {
        draft = [
          Math.min(start[0], x),
          Math.min(start[1], y),
          Math.max(start[0], x),
          Math.max(start[1], y),
        ];
      } else if (drawingTool === 'shape' && draft) {
        const last = draft[draft.length - 1];
        // Sample every six screen pixels to keep the contour easy to edit.
        if (Math.hypot(x - last[0], y - last[1]) < radius * 0.6) {
          return;
        }
        draft.push([x, y]);
        tracing = true;
      } else {
        return;
      }
      redraw();
    }
    function release(e) {
      if (e.pointerId !== pointer) {
        return;
      }
      if (start && draft) {
        if (
          e.type !== 'pointercancel' &&
          draft[2] - draft[0] > 5 &&
          draft[3] - draft[1] > 5
        ) {
          regions.push(draft);
        }
        draft = null;
      }
      if (drawingTool === 'shape' && !dragVertex && draft) {
        if (e.type === 'pointercancel') {
          draft = draftLength ? draft.slice(0, draftLength) : null;
        } else if (tracing) {
          const {point, radius} = position(e, true);
          const last = draft[draft.length - 1];
          if (
            Math.hypot(point[0] - last[0], point[1] - last[1]) >
            radius * 0.2
          ) {
            draft.push(point);
          }
          if (draft.length >= 3) {
            draft = simplifyContour(draft, radius * 0.8);
            finishShape();
          } else {
            draft = null;
          }
        }
      }
      start = null;
      dragVertex = null;
      pointer = null;
      tracing = false;
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
      redraw();
    }
    return {
      onPointerDown,
      onPointerMove,
      onPointerUp: release,
      onPointerCancel: release,
      onDoubleClick: () => {
        if (drawingTool === 'shape') {
          finishShape();
        }
      },
    };
  }
  return {snapshot, handlers, undo, changeTool};
}
