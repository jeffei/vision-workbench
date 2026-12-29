import {useContext, useRef, useState} from 'react';
import {ToastContext} from '../shared/hooks';

const empty = {points: [], labels: [], box: null};

function position(e, clamp = false) {
  const canvas = e.currentTarget;
  const r = canvas.getBoundingClientRect();
  const s = Math.min(r.width / canvas.width, r.height / canvas.height);
  const x = (e.clientX - r.left - (r.width - canvas.width * s) / 2) / s;
  const y = (e.clientY - r.top - (r.height - canvas.height * s) / 2) / s;
  if (!clamp && (x < 0 || y < 0 || x >= canvas.width || y >= canvas.height)) {
    return null;
  }
  return [
    Math.max(0, Math.min(canvas.width - 1, x)),
    Math.max(0, Math.min(canvas.height - 1, y)),
  ];
}

export function drawPrompts(
  canvas,
  {points, labels, box},
  draft,
  video = false,
) {
  const ctx = canvas.getContext('2d');
  const rect = canvas.getBoundingClientRect();
  const scale = video
    ? 1
    : Math.min(rect.width / canvas.width, rect.height / canvas.height) || 1;
  points.forEach(([x, y], i) => {
    ctx.beginPath();
    ctx.arc(x, y, 5 / scale, 0, Math.PI * 2);
    ctx.fillStyle = labels[i] ? '#50e5c2' : '#ff739a';
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5 / scale;
    ctx.stroke();
  });
  const b = draft || box;
  if (b) {
    ctx.strokeStyle = '#ffd47a';
    ctx.lineWidth = 2 / scale;
    ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
  }
}

/** Keeps points and the optional box in the same coordinates as the media. */
export function usePrompts(mode, disabled, onEdit, beforeDraw, initialBox) {
  const toast = useContext(ToastContext);
  const [history, setHistory] = useState(() =>
    initialBox ? [{...empty, box: initialBox}] : [],
  );
  const [tool, setTool] = useState(mode === 'exemplar' ? 'box' : 'positive');
  const [draft, setDraft] = useState(null);
  const start = useRef(null);
  const prompt = history.at(-1) || empty;
  function edit(next) {
    setHistory([...history, next]);
    onEdit();
  }
  function onPointerDown(e) {
    if (
      disabled ||
      !['prompt', 'exemplar'].includes(mode) ||
      e.button !== 0 ||
      start.current
    ) {
      return;
    }
    if (beforeDraw && !beforeDraw()) {
      return;
    }
    const point = position(e);
    if (!point) {
      return;
    }
    if (tool === 'box') {
      start.current = {point, id: e.pointerId};
      e.currentTarget.setPointerCapture(e.pointerId);
    } else {
      if (prompt.points.length >= 64) {
        return toast('最多添加 64 个提示点');
      }
      edit({
        ...prompt,
        points: [...prompt.points, point],
        labels: [...prompt.labels, tool === 'positive' ? 1 : 0],
      });
    }
  }
  function move(e) {
    if (start.current?.id !== e.pointerId) {
      return;
    }
    const [x, y] = start.current.point;
    const [r, b] = position(e, true);
    const box = [
      Math.min(x, r),
      Math.min(y, b),
      Math.max(x, r),
      Math.max(y, b),
    ];
    if (e.type === 'pointermove') {
      return setDraft(box);
    }
    start.current = null;
    setDraft(null);
    if (e.type === 'pointerup' && Math.abs(r - x) > 2 && Math.abs(b - y) > 2) {
      edit({...prompt, box});
    }
  }
  return {
    prompt,
    draft,
    tool,
    setTool,
    mode,
    disabled,
    canUndo: !!history.length,
    canClear: prompt !== empty,
    undo() {
      setHistory(history.slice(0, -1));
      onEdit();
    },
    clear() {
      edit(empty);
    },
    handlers: {
      onPointerDown,
      onPointerMove: move,
      onPointerUp: move,
      onPointerCancel: move,
    },
  };
}

export function PromptTools({controls, video = false}) {
  const {
    mode,
    prompt,
    tool,
    setTool,
    undo,
    clear,
    canUndo,
    canClear,
    disabled,
  } = controls;
  const prefix = video ? 'video-' : '';
  const id = video ? 'video-tool' : 'sam-tool';
  return (
    <div className="sam-prompt-tools" id={video ? undefined : 'spatial-tools'}>
      {(mode !== 'exemplar' || video) && (
        <>
          <label htmlFor={id}>提示工具</label>
          <select
            id={id}
            value={tool}
            disabled={disabled || mode === 'exemplar'}
            onChange={(e) => setTool(e.target.value)}
          >
            <option value="positive">＋ 保留目标点</option>
            <option value="negative">− 排除区域点</option>
            <option value="box">▧ 矩形框</option>
          </select>
        </>
      )}
      <button
        id={prefix + 'undo'}
        onClick={undo}
        disabled={disabled || !canUndo}
      >
        撤销提示
      </button>
      <button
        id={prefix + 'clear'}
        onClick={clear}
        disabled={disabled || !canClear}
      >
        清空提示
      </button>
      <span id={prefix + 'prompt-count'}>
        {mode === 'exemplar' && !video
          ? prompt.box
            ? '已框选示例'
            : '请在图中框选示例'
          : `${prompt.points.length} 个点 · ${prompt.box ? '已框选' : '无框选'}`}
      </span>
    </div>
  );
}
