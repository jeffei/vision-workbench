"""Local vision workbench. All predictions stay on this machine."""

import io
import json
import math
import threading
import time
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

import detection
from detection import DEFAULT_MODEL, ROOT, predict

app = FastAPI(title="视界 · 智能视觉演示中心")
lock = threading.Lock()


def visual_prompts(raw, size):
    """Converts reference-image regions to YOLOE visual prompts.

    Args:
        raw: JSON containing a drawing kind and one or more regions.
        size: Width and height of the image on which the user drew.

    Returns:
        Class IDs paired with XYXY boxes or one binary mask containing the
        union of all polygons. All regions describe the same target class.

    Raises:
        HTTPException: A region is malformed, empty or outside the image.
    """
    import numpy as np

    try:
        value = json.loads(raw)
        kind, regions = value["kind"], value["regions"]
        if (
            kind not in ("box", "shape")
            or not isinstance(regions, list)
            or not 1 <= len(regions) <= 20
        ):
            raise ValueError()
        width, height = size
        for region in regions:
            if not isinstance(region, list):
                raise ValueError()
            if kind == "box":
                if len(region) != 4:
                    raise ValueError()
                x1, y1, x2, y2 = region
                if not all(
                    isinstance(v, (int, float)) and math.isfinite(v)
                    for v in region
                ):
                    raise ValueError()
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise ValueError()
            else:
                if not 3 <= len(region) <= 5000:
                    raise ValueError()
                for point in region:
                    if not isinstance(point, list) or len(point) != 2:
                        raise ValueError()
                    x, y = point
                    if not all(
                        isinstance(v, (int, float)) and math.isfinite(v)
                        for v in point
                    ):
                        raise ValueError()
                    if not (0 <= x <= width and 0 <= y <= height):
                        raise ValueError()
        if kind == "box":
            return {
                "bboxes": np.array(regions, dtype=np.float32),
                "cls": np.zeros(len(regions), dtype=int),
            }
        mask = Image.new("L", size)
        draw = ImageDraw.Draw(mask)
        for region in regions:
            draw.polygon([tuple(p) for p in region], fill=1)
        if not mask.getbbox():
            raise ValueError()
        return {"masks": np.asarray(mask)[None], "cls": np.array([0])}
    except (ValueError, KeyError, TypeError, IndexError):
        raise HTTPException(
            400, "请在参考图片上绘制有效的矩形框或闭合轮廓（最多 20 个区域）"
        )


def read_image(upload):
    """Decodes a size-limited upload as RGB after applying EXIF orientation."""
    content = upload.file.read(20 * 1024 * 1024 + 1)
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(413, "图片不能超过 20 MB")
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(content)))
        if image.width * image.height > 24_000_000:
            raise HTTPException(413, "图片不能超过 2400 万像素")
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "无法读取图片，请使用 JPG、PNG 或 WebP")


@app.get("/api/health")
def health():
    return {
        "ready": all(
            path.is_file()
            for path in detection.required_files(DEFAULT_MODEL)["text"]
        ),
        "loaded": detection.loaded(),
        "model": detection.MODELS[DEFAULT_MODEL],
        "device": "CPU",
        "models": detection.catalog(),
        "download": detection.weights.progress(),
        "prompt_free_ready": (ROOT / "models/yoloe-v8s-seg-pf.pt").exists(),
        "vocabulary_cached": (
            ROOT / "models/yoloe-v8s-ram-embeddings.pt"
        ).exists(),
    }


# Validate the selected prompt mode before acquiring the inference lock.
@app.post("/api/detect")
def detect(  # pylint: disable=missing-function-docstring
    file: UploadFile = File(...),
    classes: Optional[str] = Form(None),
    confidence: float = Form(0.60),
    prompt_mode: str = Form("text"),
    visual: str = Form(""),
    reference: Optional[UploadFile] = File(None),
    model_id: str = Form(DEFAULT_MODEL),
    query: str = Form(""),
):
    if model_id not in detection.MODELS:
        raise HTTPException(400, "请选择列表中的检测模型")
    if prompt_mode not in detection.required_files(model_id):
        raise HTTPException(400, "该检测模型不支持此提示模式")
    if classes is None:
        classes = (
            "人,公共汽车,汽车"
            if model_id in detection.WEDETECT
            else "person,bus,car"
        )
    names = (
        list(
            dict.fromkeys(
                x.strip()
                for x in classes.replace("，", ",").split(",")
                if x.strip()
            )
        )
        if prompt_mode == "text"
        else []
    )
    if prompt_mode == "text" and (
        not names or len(names) > 30 or any(len(x) > 80 for x in names)
    ):
        raise HTTPException(
            400, "请输入 1–30 个目标名称，每个名称不超过 80 字符"
        )
    if prompt_mode == "ref":
        query = query.strip()
        if (
            not query
            or len(query) > 256
            or "<object>" in query
            or "<|" in query
        ):
            raise HTTPException(
                400,
                "请输入一条中英文目标描述（最多 256 字符，不含模型控制标记）",
            )
        names = [query]
    if not 0.05 <= confidence <= 0.95:
        raise HTTPException(400, "置信度需在 0.05–0.95 之间")
    image = read_image(file)
    if prompt_mode == "ref" and max(image.size) > 200 * min(image.size):
        raise HTTPException(400, "WeDetect-Ref 需要图片长宽比在 200:1 以内")
    ref_image = (
        read_image(reference) if prompt_mode == "visual" and reference else None
    )
    prompts = (
        visual_prompts(visual, (ref_image or image).size)
        if prompt_mode == "visual"
        else None
    )
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "模型正在处理另一帧，请稍后重试")
    try:
        return predict(
            image, names, confidence, prompt_mode, prompts, ref_image, model_id
        )
    except HTTPException:
        raise
    except Exception:
        import logging

        logging.exception("Detection failed")
        raise HTTPException(
            500, "推理失败，请查看终端日志，确认模型与依赖已安装"
        )
    finally:
        lock.release()


@app.get("/api/relate/models")
def relation_models():
    import relation

    return {
        "models": relation.catalog(),
        "default": relation.DEFAULT_RELATION_MODEL,
        "progress": relation.progress,
        "download": detection.weights.progress(),
    }


# Keep entity detection and relation scoring under the same inference lock.
@app.post("/api/relate")
def relate(  # pylint: disable=missing-function-docstring
    file: UploadFile = File(...),
    threshold: float = Form(0.56),
    model_id: str = Form(DEFAULT_MODEL),
    relation_model_id: str = Form("relsgg-vits16plus"),
):
    import relation

    if (
        relation_model_id not in relation.RELATION_MODELS
        or model_id not in detection.MODELS
    ):
        raise HTTPException(400, "请选择有效的检测模型与 RelSGG 模型")
    if "free" not in detection.required_files(model_id):
        raise HTTPException(400, "关系分析需要支持无提示检测的模型")
    if not math.isfinite(threshold) or not 0.05 <= threshold <= 0.95:
        raise HTTPException(400, "关系阈值需在 0.05–0.95 之间")
    image = read_image(file)
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "模型正在处理另一项任务，请稍后重试")
    try:
        started = time.perf_counter()
        relation.progress = "正在自动检测实体（首次运行可能下载权重或构建词表）"
        entities = predict(
            image, [], 0.25, prompt_mode="free", model_id=model_id
        )
        result = relation.infer_relations(
            image, entities, relation_model_id, threshold
        )
        result["total_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return result
    except HTTPException:
        raise
    except Exception:
        import logging

        logging.exception("RelateAnything inference failed")
        raise HTTPException(
            500, "关系推理失败，请查看终端日志及关系模型安装说明"
        )
    finally:
        relation.progress = ""
        lock.release()


from segmentation import create_router as create_segment_router

app.include_router(create_segment_router(lock, read_image))

from segmentation.eomt_api import create_router as create_eomt_router

app.include_router(create_eomt_router(lock, read_image))

app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
