"""Independent official SAM workspace; does not import or replace Ultralytics."""
import base64
import hashlib
import gc
import io
import json
import math
import os
import multiprocessing
import signal
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import subprocess
import tempfile
from pathlib import Path
from typing import Annotated
import sys
import time

from PIL import Image

from .sam_catalog import MODELS

# The isolated EoMT worker imports this package without FastAPI installed.
ROOT = Path(__file__).resolve().parents[1]
_sam2_worker = None
_predictor = None
_image_key = None
_active_model = None
SAM3_CHECKPOINT = ROOT / 'models/sam3.pt'
SAM3_DEPS = ROOT / 'vendor/sam3-deps'
MODEL_NAMES = {'sam3': 'SAM 3', **{key: model.name for key, model in MODELS.items()}}
progress = ''


def parse_prompts(raw, size, mode):
    from fastapi import HTTPException
    try:
        value = json.loads(raw)
        points, labels, box = value.get('points', []), value.get('labels', []), value.get('box')
        w, h = size
        def number(v):
            return type(v) in (int, float) and math.isfinite(v)
        if not isinstance(points, list) or not isinstance(labels, list) or len(points) != len(labels) or len(points) > 64:
            raise ValueError()
        for p, label in zip(points, labels):
            if not isinstance(p, list) or len(p) != 2 or not all(number(x) for x in p) or not (0 <= p[0] < w and 0 <= p[1] < h) or type(label) is not int or label not in (0, 1):
                raise ValueError()
        if box is not None:
            if not isinstance(box, list) or len(box) != 4 or not all(number(x) for x in box) or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
                raise ValueError()
        if mode == 'exemplar' and (points or box is None):
            raise HTTPException(400, '视觉示例需要一个矩形框，请框选一个完整目标')
        if mode == 'prompt' and not points and box is None:
            raise ValueError()
        return points, labels, box
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(400, '请添加有效的前景点、背景点或矩形框（最多 64 个点）')


def encode_mask(mask, score, index):
    import numpy as np
    y, x = np.where(mask)
    if not len(x):
        return None
    buffer = io.BytesIO()
    Image.fromarray(mask.astype('uint8') * 255).save(buffer, format='PNG')
    return {'id': index, 'score': round(float(score), 4), 'area': int(mask.sum()),
            'box': [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1],
            'png': base64.b64encode(buffer.getvalue()).decode('ascii')}


def sam3_ready():
    return SAM3_CHECKPOINT.is_file() and (SAM3_DEPS / 'ultralytics/models/sam/build_sam3.py').is_file()


def _worker_env(directory, model_id):
    # Workers run in a temporary directory. SAM 3 needs its own Ultralytics before the project.
    paths = (str(SAM3_DEPS), str(ROOT)) if model_id == 'sam3' else (str(ROOT), os.getenv('PYTHONPATH'))
    return dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)),
                YOLO_AUTOINSTALL='false', YOLO_CONFIG_DIR=directory)


def sam3_prompts(parsed):
    points, labels, box = parsed
    # One object with multiple points, not a batch of separate objects.
    prompts = {'points': [points], 'labels': [labels]} if points else {}
    if box:
        prompts['bboxes'] = [box]
    return prompts


def predict_sam3(image, mode, text, parsed=None):
    global progress
    from fastapi import HTTPException
    if not sam3_ready():
        raise HTTPException(503, '请运行 setup-sam3.command 并准备 models/sam3.pt')
    _release_image_model()
    started = time.perf_counter()
    progress = {'auto': 'SAM 3 正在自动扫描整张图片', 'prompt': 'SAM 3 正在分割指定目标',
                'exemplar': 'SAM 3 正在查找与示例相似的目标', 'text': 'SAM 3 正在匹配文本与图像'}[mode]
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / 'input.png'
        output = Path(directory) / 'result.json'
        image.save(source)
        subprocess.run([sys.executable, '-m', 'segmentation.sam3_infer', str(source), json.dumps(parsed) if parsed else text, str(output), mode],
                       cwd=directory, env=_worker_env(directory, 'sam3'), check=True)
        result = json.loads(output.read_text())
    return {**result, 'width': image.width, 'height': image.height, 'model': 'SAM 3',
            'model_id': 'sam3', 'mode': mode, 'text': text,
            'elapsed_ms': round((time.perf_counter() - started) * 1000)}


def _init_sam2():
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    sys.path[:0] = [str(ROOT / 'vendor/sam2-deps'), str(ROOT / 'vendor/sam2')]


def _stop_sam2():
    global _sam2_worker, _active_model
    if _sam2_worker is not None:
        _sam2_worker.shutdown()
        _sam2_worker = _active_model = None


def _release_image_model():
    global _predictor, _image_key, _active_model
    _stop_sam2()
    _predictor = _image_key = _active_model = None
    gc.collect()


def predict(image, mode, prompts, model_id='sam-vit-b'):
    global _sam2_worker, _active_model, progress
    from fastapi import HTTPException
    if not MODELS[model_id].sam2:
        _stop_sam2()
        return _predict_local(image, mode, prompts, model_id)
    started = time.perf_counter()
    if _sam2_worker is None:
        _release_image_model()
        _sam2_worker = ProcessPoolExecutor(1, mp_context=multiprocessing.get_context('spawn'),
                                           initializer=_init_sam2)
    progress = 'SAM 2 正在自动分割整张图片' if mode == 'auto' else 'SAM 2 正在根据提示生成候选掩膜'
    try:
        result = _sam2_worker.submit(_predict_local, image, mode, prompts, model_id).result()
    except BrokenProcessPool:
        _stop_sam2()
        raise HTTPException(500, 'SAM 2 子进程异常退出，请重试')
    _active_model = model_id
    result['elapsed_ms'] = round((time.perf_counter() - started) * 1000)
    return result


def _prepare(model_id, confirmed):
    global progress
    model = MODELS[model_id]
    if not model.installed():
        progress = f'正在下载 {model.name} 权重（{model.size / 1e6:.0f} MB）'
    model.ensure(model_id, confirmed)


def _predict_local(image, mode, prompts, model_id):
    global _predictor, _image_key, progress, _active_model
    import numpy as np
    import torch
    started = time.perf_counter()
    torch.set_num_threads(4)
    model = MODELS[model_id]
    if model.sam2:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        generator_class = SAM2AutomaticMaskGenerator
    else:
        path = str(ROOT / 'vendor/segment-anything')
        if path not in sys.path:
            sys.path.insert(0, path)
        from segment_anything import SamPredictor, SamAutomaticMaskGenerator, sam_model_registry
        generator_class = SamAutomaticMaskGenerator
    if _predictor is None or _active_model != model_id:
        progress = '正在加载 ' + MODEL_NAMES[model_id]
        _predictor = None
        _image_key = None
        _active_model = None
        gc.collect()
        if model.sam2:
            _predictor = SAM2ImagePredictor(build_sam2(model.config, str(model.path), device='cpu'))
        else:
            _predictor = SamPredictor(sam_model_registry[model.config](checkpoint=str(model.path)).eval().to('cpu'))
        _active_model = model_id
    pixels = np.array(image)
    key = hashlib.sha256(pixels.tobytes() + str(image.size).encode()).hexdigest()
    with torch.inference_mode():
        if mode == 'auto':
            progress = '正在自动分割（CPU 模式可能需要数分钟）'
            _image_key = None
            generator = generator_class(_predictor.model, points_per_side=8, points_per_batch=8, crop_n_layers=0)
            candidates = sorted(generator.generate(pixels), key=lambda m: m['predicted_iou'], reverse=True)
            records = [(m['segmentation'], m['predicted_iou']) for m in candidates[:40]]
            total = len(candidates)
        else:
            if _image_key != key:
                progress = '正在编码图像；同图后续提示将复用编码'
                _image_key = None
                _predictor.set_image(pixels)
                _image_key = key
            progress = '正在根据提示生成候选掩膜'
            points, labels, box = prompts
            masks, scores, _ = _predictor.predict(
                point_coords=np.array(points) if points else None,
                point_labels=np.array(labels) if labels else None,
                box=np.array(box) if box else None, multimask_output=True)
            records = sorted(zip(masks, scores), key=lambda x: float(x[1]), reverse=True)
            total = len(records)
        masks = [encode_mask(mask, score, i + 1) for i, (mask, score) in enumerate(records)]
    return {'width': image.width, 'height': image.height, 'model': MODEL_NAMES[model_id], 'model_id': model_id, 'mode': mode,
            'elapsed_ms': round((time.perf_counter() - started) * 1000),
            'masks': [m for m in masks if m], 'truncated': total > 40}


def create_router(inference_lock, read_image):
    from fastapi import APIRouter, File, Form, HTTPException, UploadFile
    router = APIRouter(prefix='/api/segment')

    @router.get('/status')
    def status():
        return {'installed': MODELS['sam-vit-b'].installed(), 'loaded': _active_model is not None,
                'model': MODEL_NAMES.get(_active_model, 'SAM ViT-B'), 'device': 'CPU', 'progress': progress,
                'models': [
                    {'id': 'sam3', 'ready': sam3_ready(), 'note': '请运行 setup-sam3.command 并准备 sam3.pt'},
                    *(model.status(key) for key, model in MODELS.items())]}

    @router.post('/video')
    def track(frames: list[UploadFile] = File(...), model_id: str = Form(...),
              prompts: str = Form('{}'), text: str = Form(''),
              strategy: str = Form('locked'), threshold: float = Form(0.5),
              confirm_download: str = Form(''), prompt_mode: Annotated[str, Form()] = 'text'):
        global progress
        if (model_id != 'sam3' and (model_id not in MODELS or not MODELS[model_id].sam2)) or not 2 <= len(frames) <= 12:
            raise HTTPException(400, '请选择 SAM 2 或 SAM 3，并提供 2 至 12 帧画面')
        text = text.strip()
        if model_id != 'sam3':
            prompt_mode = 'prompt'
        elif prompt_mode not in ('text', 'prompt', 'exemplar'):
            raise HTTPException(400, '无效的 SAM 3 视频提示方式')
        elif prompt_mode != 'text' and strategy != 'locked':
            raise HTTPException(400, '点框和视觉示例仅支持首帧锁定跟踪')
        if prompt_mode == 'text' and not 1 <= len(text) <= 100:
            raise HTTPException(400, '请输入目标描述（最多 100 个字符）')
        if model_id == 'sam3' and (strategy not in ('locked', 'dynamic') or not 0.05 <= threshold <= 0.95):
            raise HTTPException(400, '请选择有效的跟踪策略和 0.05 至 0.95 之间的检测阈值')
        if model_id == 'sam3' and not sam3_ready():
            raise HTTPException(503, '请先安装所选模型及其依赖')
        if not inference_lock.acquire(blocking=False):
            raise HTTPException(409, '当前有模型正在推理，请稍后重试')
        try:
            started = time.perf_counter()
            with tempfile.TemporaryDirectory() as directory:
                folder = Path(directory)
                for index, upload in enumerate(frames):
                    image = read_image(upload)
                    if index == 0:
                        size = image.size
                        parsed = parse_prompts(prompts, size, prompt_mode) if prompt_mode != 'text' else None
                        if parsed and not parsed[2] and 1 not in parsed[1]:
                            raise HTTPException(400, '首帧需要保留目标点或矩形框')
                    if image.size != size or any(n < 16 or n > 640 or n % 2 for n in size):
                        raise HTTPException(400, '视频帧尺寸须一致，宽高为 16 至 640 之间的偶数')
                    image.save(folder / f'{index:05d}.jpg', quality=95)
                if model_id != 'sam3':
                    _prepare(model_id, confirm_download)
                _release_image_model()
                (folder / 'request.json').write_text(json.dumps({
                    'model': model_id, 'prompt_mode': prompt_mode, 'prompts': parsed, 'text': text, 'size': size,
                    'strategy': strategy, 'threshold': threshold}))
                progress = '正在跟踪视频目标'
                subprocess.run([sys.executable, '-m', 'segmentation.sam_video_infer'],
                               cwd=directory, env=_worker_env(directory, model_id), check=True, timeout=900)
                result = json.loads((folder / 'result.json').read_text())
                if len(result) != len(frames):
                    raise HTTPException(500, '跟踪结果帧数与输入不一致')
                return {'frames': result, 'elapsed_ms': round((time.perf_counter() - started) * 1000)}
        except subprocess.TimeoutExpired:
            raise HTTPException(504, '跟踪超时，请缩短视频后重试')
        except subprocess.CalledProcessError:
            raise HTTPException(500, '视频跟踪失败，请检查终端日志和模型安装状态')
        finally:
            progress = ''
            inference_lock.release()

    @router.post('')
    def segment(file: UploadFile = File(...), mode: str = Form('prompt'), prompts: str = Form('{}'), model_id: str = Form('sam-vit-b'), text: str = Form(''), confirm_download: str = Form('')):
        global progress
        if model_id not in MODEL_NAMES:
            raise HTTPException(400, '请选择有效的分割模型')
        if model_id == 'sam3':
            if mode not in ('text', 'auto', 'prompt', 'exemplar'):
                raise HTTPException(400, '无效的 SAM 3 图片分割模式')
            text = text.strip() if mode == 'text' else ''
            if mode == 'text' and not 1 <= len(text) <= 100:
                raise HTTPException(400, 'SAM 3 需要 1 至 100 个字符的目标描述')
        elif mode not in ('prompt', 'auto'):
            raise HTTPException(400, '无效的分割模式')
        image = read_image(file)
        if max(image.size) > 1600:
            raise HTTPException(400, '分割图片最长边不能超过 1600 像素')
        parsed = parse_prompts(prompts, image.size, mode) if mode in ('prompt', 'exemplar') else None
        if not inference_lock.acquire(blocking=False):
            raise HTTPException(409, '当前有模型正在推理，请稍后重试')
        try:
            if model_id == 'sam3':
                return predict_sam3(image, mode, text, parsed)
            _prepare(model_id, confirm_download)
            return predict(image, mode, parsed, model_id)
        except HTTPException:
            raise
        except Exception:
            import logging
            logging.exception('SAM inference failed')
            raise HTTPException(500, '分割失败，请检查终端日志及 SAM 安装状态')
        finally:
            progress = ''
            inference_lock.release()
    return router
