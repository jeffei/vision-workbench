import {useLayoutEffect, useMemo, useReducer, useRef} from 'react';
import {Upload} from '../shared/Controls';
import {drawRegions} from './drawing.mjs';

export default function ReferenceEditor({
  drawing,
  image,
  external,
  video,
  busy,
  onSource,
  onUpload,
  onClear,
}) {
  const dialog = useRef(null);
  const thumb = useRef(null);
  const editor = useRef(null);
  const [, redraw] = useReducer((n) => n + 1, 0);
  const handlers = useMemo(() => drawing.handlers(redraw), [drawing]);
  const state = drawing.snapshot();
  const count = state.regions.length;
  const shape = state.drawingTool === 'shape';
  useLayoutEffect(() => {
    for (const canvas of [thumb.current, editor.current]) {
      if (canvas === editor.current && !dialog.current.open) {
        continue;
      }
      canvas.width = image?.width || 0;
      canvas.height = image?.height || 0;
      if (!image) {
        continue;
      }
      const ctx = canvas.getContext('2d');
      ctx.drawImage(image, 0, 0);
      drawRegions(ctx, canvas.width, state);
    }
  });
  const events = image && !busy ? handlers : {};
  return (
    <section id="reference-panel">
      <div className="panel-heading">
        <b>视觉参考图</b>
        <button
          id="enlarge-reference"
          className="text-button"
          disabled={!image || busy}
          onClick={() => {
            dialog.current.showModal();
            redraw();
          }}
        >
          放大标注 ↗
        </button>
      </div>
      <div
        id="reference-preview"
        className={'reference-preview' + (image ? ' has-image' : '')}
      >
        <canvas
          ref={thumb}
          id="ref-thumb"
          aria-label="参考图缩略图，可直接框选或手绘"
          {...events}
        />
        {external && (
          <Upload
            id="upload-reference"
            inputId="reference-file"
            onFile={onUpload}
            disabled={busy}
          >
            {image ? '更换参考图片' : '选择参考图片'}
          </Upload>
        )}
      </div>
      <div className="visual-selects">
        <label>
          标注方式
          <select
            id="drawing-tool"
            value={state.drawingTool}
            disabled={busy}
            onChange={(e) => {
              drawing.changeTool(e.target.value);
              redraw();
            }}
          >
            <option value="box">矩形框</option>
            <option value="shape">手绘轮廓</option>
          </select>
        </label>
        <label>
          参考图来源
          <select
            id="reference-source"
            disabled={busy}
            value={external ? 'imported' : 'current'}
            onChange={(e) => onSource(e.target.value === 'imported')}
          >
            <option value="current">使用本图</option>
            <option value="imported">导入参考图</option>
          </select>
        </label>
      </div>
      <div className="visual-actions">
        <button
          id="undo-region"
          disabled={busy}
          onClick={() => {
            drawing.undo();
            redraw();
          }}
        >
          撤销
        </button>
        <button id="clear-regions" disabled={busy} onClick={onClear}>
          清空
        </button>
      </div>
      <p id="region-status">
        {count
          ? `已标注 ${count} 个区域 · 同一目标类${shape ? ' · 拖动圆点调整轮廓' : ''}`
          : '尚未标注目标'}
        {shape && ' · 按住鼠标描画，松开自动闭合；也可逐点点击'}
      </p>
      <p className="visual-help" id="reference-note">
        {external
          ? image
            ? '跨图检测：使用导入参考图中的标注寻找目标。'
            : '请点击「选择参考图片」导入图片，再标注目标。'
          : video
            ? '视频参考帧：以当前帧的标注寻找后续帧中的相似目标。'
            : '同图检测：在当前素材中寻找相似目标。'}
      </p>
      <dialog id="ref-dialog" ref={dialog}>
        <div className="panel-heading">
          <b>标注参考图</b>
          <small>按住鼠标描画，松开精简为多边形；拖动圆点微调</small>
          <button id="close-ref" onClick={() => dialog.current.close()}>
            完成 ✓
          </button>
        </div>
        <canvas
          ref={editor}
          id="ref-editor"
          aria-label="放大参考图标注画布"
          {...events}
        />
      </dialog>
    </section>
  );
}
