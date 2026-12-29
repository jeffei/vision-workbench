"""Detect Anything model catalog and shared detection output."""

from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import time

from fastapi import HTTPException

from . import weights

ROOT = Path(__file__).resolve().parents[1]
MOBILECLIP_BLT = ROOT / "models/mobileclip_blt.pt"
DEFAULT_MODEL = "yoloe-v8s"
LEGACY_MODELS = {
    f"yoloe-{family}{size}": f"YOLOE-{family}-{size.upper()}"
    for family in ("v8", "11")
    for size in ("s", "m", "l")
}
YOLOE_26 = {f"yoloe-26{size}": f"YOLOE-26-{size.upper()}" for size in "nsmlx"}
WEDETECT = {
    f"wedetect-{size}": f"WeDetect-{size.title()}"
    for size in ("tiny", "base", "large")
}
WEDETECT_REF = "wedetect-ref-2b"
MODELS = {
    **LEGACY_MODELS,
    **YOLOE_26,
    **WEDETECT,
    WEDETECT_REF: "WeDetect-Ref-2B",
}
_worker = None
_worker_ref = False


def text_encoder_dir(variant):
    """Returns the local XLM-R directory for a WeDetect variant."""
    return (
        ROOT
        / "vendor/wedetect"
        / ("xlm-roberta-large" if variant == "large" else "xlm-roberta-base")
    )


def required_files(model_id):
    """Maps supported prompt modes to their runtime files and checkpoints."""
    models = ROOT / "models"
    deps = ROOT / "vendor/detect-deps"
    if model_id == WEDETECT_REF:
        vendor = ROOT / "vendor/wedetect"
        deps = ROOT / "vendor/wedetect-ref-deps"
        files = [
            vendor / "wedetect_anything/models.py",
            vendor / "wedetect_ref/models/qwen3vl_referring.py",
            deps / "transformers/models/qwen3_vl/modeling_qwen3_vl.py",
            deps / "tokenizers/__init__.py",
            deps / "safetensors/__init__.py",
            models / "wedetect/wedetect_base_uni.pth",
        ]
        return {
            "ref": files
            + [models / "wedetect/ref-2b" / name for name in weights.REF_FILES]
        }
    if model_id in WEDETECT:
        vendor = ROOT / "vendor/wedetect"
        variant = model_id.split("-")[1]
        encoder = text_encoder_dir(variant)
        shared = [vendor / "wedetect_anything/models.py"]
        modes = {
            "text": shared
            + [
                models / f"wedetect/wedetect_{variant}.pth",
                vendor / "deploy/test_coco_pytorch.py",
                encoder / "config.json",
                encoder / "tokenizer.json",
                deps / "transformers/__init__.py",
                deps / "mmengine/__init__.py",
                deps / "pycocotools/__init__.py",
                deps / "tokenizers/__init__.py",
            ]
        }
        if variant != "tiny":
            modes["free"] = shared + [
                models / f"wedetect/wedetect_{variant}_uni.pth",
                vendor / "wedetect_anything/infer_anything.py",
                vendor / "wedetect_anything/prompt_free.npy",
                vendor / "wedetect_anything/prompt_free_vocab.py",
            ]
        return modes
    base = models / f"{model_id}-seg.pt"
    free = models / f"{model_id}-seg-pf.pt"
    if model_id in YOLOE_26:
        runtime = deps / "ultralytics/__init__.py"
        return {
            "text": [runtime, base, models / "mobileclip2_b.ts"],
            "visual": [runtime, base],
            "free": [runtime, free],
        }
    return {
        "text": [base, MOBILECLIP_BLT],
        "visual": [base],
        "free": [base, free],
    }


def catalog():
    """Reports readiness and missing download sizes for each model and mode."""
    items = []
    for key, label in MODELS.items():
        files = required_files(key)
        sizes = {
            mode: weights.missing_bytes(paths) for mode, paths in files.items()
        }
        ready = [mode for mode, size in sizes.items() if size == 0]
        items.append(
            {
                "id": key,
                "label": label,
                "modes": list(files),
                "ready_modes": ready,
                "language": (
                    "zh-en"
                    if key == WEDETECT_REF
                    else "zh" if key in WEDETECT else "en"
                ),
                "download_bytes": sizes,
                "installed": "text" in ready or "ref" in ready,
                "pf_installed": "free" in ready,
                "relate": "free" in files,
                "auto_download": key in LEGACY_MODELS
                or None not in sizes.values(),
            }
        )
    return items


def loaded():
    """Checks whether a legacy detector or an isolated worker is resident."""
    from . import yoloe

    return yoloe.model is not None or _worker is not None


def _init_worker(ref):
    # Only the child sees the newer package under the same import name.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    deps = "wedetect-ref-deps" if ref else "detect-deps"
    sys.path[:0] = [str(ROOT / "vendor" / deps), str(ROOT / "vendor/wedetect")]
    os.chdir(ROOT / "models")
    os.environ.update(
        YOLO_CONFIG_DIR=str(ROOT / "models/.config"),
        YOLO_AUTOINSTALL="false",
        YOLO_OFFLINE="true",
        HF_HUB_OFFLINE="1",
    )
    import torch

    torch.set_num_threads(4)


def _run(model_id, image, names, confidence, prompt_mode, prompts, reference):
    import torch

    with torch.inference_mode():
        if model_id == WEDETECT_REF:
            from . import wedetect_ref

            return wedetect_ref.predict(image, names, confidence)
        if model_id in WEDETECT:
            from . import wedetect

            return wedetect.predict(
                image, names, confidence, prompt_mode, model_id.split("-")[1]
            )
        from . import yoloe

        return yoloe.predict_26(
            image, names, confidence, prompt_mode, prompts, reference, model_id
        )


def predict(
    image,
    names,
    confidence,
    prompt_mode="text",
    prompts=None,
    reference=None,
    model_id=DEFAULT_MODEL,
):
    """Runs a detector and normalizes its output for the workbench.

    Args:
        image: Target RGB image.
        names: Class names or a single referring expression.
        confidence: Minimum score passed to the detector.
        prompt_mode: One of the modes supported by the selected model.
        prompts: Validated visual geometry, if applicable.
        reference: Optional image containing the visual prompt.
        model_id: Key in the local detector catalog.

    Returns:
        Pixel-space detections, class names, timing and model metadata.
    """
    global _worker, _worker_ref
    start = time.perf_counter()
    ref = model_id == WEDETECT_REF
    if _worker is not None and (
        model_id in LEGACY_MODELS or ref != _worker_ref
    ):
        _worker.shutdown()
        _worker = None
    if model_id in LEGACY_MODELS:
        from . import yoloe

        result = yoloe.predict_legacy(
            image, names, confidence, prompt_mode, prompts, reference, model_id
        )
    else:
        weights.ensure(required_files(model_id)[prompt_mode])
        if _worker is None:
            _worker_ref = ref
            _worker = ProcessPoolExecutor(
                1,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker,
                initargs=(ref,),
            )
        try:
            result = _worker.submit(
                _run,
                model_id,
                image,
                names,
                confidence,
                prompt_mode,
                prompts,
                reference,
            ).result()
        except BrokenProcessPool:
            _worker.shutdown()
            _worker = None
            raise

    classes, rows, inference_ms = result
    detections = [
        {
            "label": classes[i],
            "class_id": i,
            "confidence": round(score, 4),
            "box": [round(x, 2) for x in box],
        }
        for i, score, box in rows
    ]
    label = MODELS[model_id]
    if prompt_mode == "free":
        label += "-Uni" if model_id in WEDETECT else "-PF"
    return {
        "width": image.width,
        "height": image.height,
        "detections": detections,
        "inference_ms": round(inference_ms, 1),
        "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
        "model": label,
        "model_id": model_id,
        "device": "CPU",
        "source": "local_inference",
        "prompt_mode": prompt_mode,
        "classes": classes,
        "threshold": confidence,
        "visual_usage": (
            "cross-image"
            if reference is not None
            else "intra-image" if prompt_mode == "visual" else None
        ),
    }
