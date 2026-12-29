import {useContext, useRef} from 'react';
import {ToastContext} from './hooks';

export function Slider({
  id,
  label,
  value,
  onChange,
  hint = '即时筛选 · 无需重新推理',
  min = 0.05,
  max = 0.95,
  step = 0.05,
  disabled,
  percent,
  formatValue,
}) {
  return (
    <>
      <div className="threshold">
        <label htmlFor={id}>{label}</label>
        <output id={id + '-value'} htmlFor={id}>
          {formatValue
            ? formatValue(value)
            : percent
              ? Math.round(value * 100) + '%'
              : value.toFixed(2)}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <small>{hint}</small>
    </>
  );
}

export function Upload({
  id,
  inputId,
  onFile,
  disabled,
  accept = 'image/jpeg,image/png,image/webp',
  children = '导入素材',
  className = 'secondary',
}) {
  const input = useRef(null);
  const toast = useContext(ToastContext);
  return (
    <>
      <button
        id={id}
        className={className}
        disabled={disabled}
        onClick={() => input.current.click()}
      >
        {children}
      </button>
      <input
        ref={input}
        id={inputId}
        type="file"
        hidden
        accept={accept}
        disabled={disabled}
        onChange={(e) => {
          const file = e.target.files[0];
          e.target.value = '';
          if (!file) {
            return;
          }
          if (file.type.startsWith('image/') && file.size > 20 * 1024 * 1024) {
            return toast('图片不能超过 20 MB');
          }
          onFile(file);
        }}
      />
    </>
  );
}

export function Examples({id, value, onChange, options, disabled}) {
  return (
    <>
      <label htmlFor={id} className="subtle">
        官方示例
      </label>
      <select
        id={id}
        value={value ?? ''}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
      >
        <option value="" hidden disabled></option>
        {Object.entries(options).map(([key, title]) => (
          <option key={key} value={key}>
            {title}
          </option>
        ))}
      </select>
    </>
  );
}

export function ModelOptions({models, label = (m) => m.label}) {
  const groups = new Map();
  for (const m of models) {
    const group = m.id.startsWith('relsgg-')
      ? m.id.startsWith('relsgg-vit')
        ? 'RelSGG · ViT'
        : 'RelSGG · ConvNeXt'
      : m.label.slice(0, m.label.lastIndexOf('-'));
    if (!groups.has(group)) {
      groups.set(group, []);
    }
    groups.get(group).push(m);
  }
  return Array.from(groups, ([family, items]) => (
    <optgroup key={family} label={family}>
      {items.map((m) => (
        <option key={m.id} value={m.id}>
          {label(m)}
        </option>
      ))}
    </optgroup>
  ));
}

export function Loading({id, title, children}) {
  return (
    <div id={id} className="loading">
      <span className="spinner" />
      <b>{title}</b>
      <small>{children}</small>
    </div>
  );
}

export function ImageHeading({media, nameId, sizeId}) {
  return (
    <div className="heading-title">
      <b id={nameId}>{media?.name}</b>
      <span className="subtle" id={sizeId}>
        {media ? `${media.width} × ${media.height}` : '—'}
      </span>
    </div>
  );
}

export function Enlarge({source, media, title, disabled}) {
  const dialog = useRef(null);
  const preview = useRef(null);
  const backdrop = useRef(false);
  function open() {
    const canvas = preview.current;
    canvas.width = source.current.width;
    canvas.height = source.current.height;
    canvas.getContext('2d').drawImage(source.current, 0, 0);
    dialog.current.showModal();
  }
  function outside(e) {
    const r = dialog.current.getBoundingClientRect();
    return (
      e.target === dialog.current &&
      (e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom)
    );
  }
  return (
    <>
      <button
        className="text-button enlarge-image"
        disabled={!media || disabled}
        onClick={open}
      >
        放大查看
      </button>
      <dialog
        ref={dialog}
        className="image-viewer"
        aria-label={title + ' · 放大查看'}
        onPointerDown={(e) => {
          backdrop.current = outside(e);
        }}
        onClick={(e) => {
          if (backdrop.current && outside(e)) {
            dialog.current.close();
          }
        }}
        onClose={() => {
          preview.current.width = preview.current.height = 0;
        }}
      >
        <div className="image-viewer-heading">
          <div>
            <b>{title} · 放大查看</b>
            <small>
              {media?.name} · {media?.width} × {media?.height} · 当前画面快照
            </small>
          </div>
          <button
            type="button"
            aria-label="关闭放大窗口"
            onClick={() => dialog.current.close()}
          >
            关闭 ×
          </button>
        </div>
        <canvas ref={preview} aria-label="放大的图像与结果标注" />
      </dialog>
    </>
  );
}
