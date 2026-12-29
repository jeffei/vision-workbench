"""RelateAnything models with backend-specific vocabulary and calibration."""

from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import gc
import multiprocessing
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from fastapi import HTTPException

from detection.weights import download_verified, sha256_file

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor/relate-anything"
DIST = SOURCE / "deploy/dist"
RELATION_MODELS = {
    "relsgg-vits16": "ViT-S/16 · 46.1 M",
    "relsgg-vits16plus": "ViT-S/16+ · 53.2 M",
    "relsgg-vitb16": "ViT-B/16 · 113.8 M",
    "relsgg-convnext-tiny": "ConvNeXt-T · 58.6 M",
    "relsgg-convnext-small": "ConvNeXt-S · 80.2 M",
    "relsgg-convnext-base": "ConvNeXt-B · 123.5 M",
    "relsgg-convnext-large": "ConvNeXt-L · 245.7 M",
}
# Pinned revisions, sizes and LFS digests for released checkpoints.
TORCH_MODELS = {
    "relsgg-vits16": (
        "282652489584b156d533e704bdbf51bca66f3a90",
        228719315,
        "e0c236553c90fb90e8e8c277f7640d801c2cf58652f5007235e8b029e556aad6",
    ),
    "relsgg-vitb16": (
        "7d3d92880b846e3af900258b0eded9830acc4dda",
        499351763,
        "9c27a8054d59477ee1235c9568d6b0a7c3c35ab5d886e2018b9ae8adce3cbb2d",
    ),
}
TORCH_DEPS = ROOT / "vendor/relate-deps"
DEFAULT_RELATION_MODEL = "relsgg-vits16plus"
# Official project demo actions included in all seven local predicate banks.
DEMO_ACTIONS = [
    "feeding",
    "leading",
    "pushing",
    "climbing",
    "cutting",
    "petting",
]
worker = None
head = None
active_model = None
progress = ""


def checkpoint(model_id):
    """Returns the local checkpoint path for the selected relation backend."""
    models = ROOT / "models/relsgg"
    if model_id in TORCH_MODELS:
        return models / f"{model_id}.pth"
    return models / model_id / "relateanything.onnx"


def backend(model_id):
    """Returns the inference backend for a catalog entry."""
    return "PyTorch" if model_id in TORCH_MODELS else "ONNX"


def catalog():
    """Lists relation models and their local availability."""
    return [
        {
            "id": mid,
            "description": description,
            "supported": True,
            "backend": backend(mid),
            "installed": checkpoint(mid).is_file(),
            "url": f"https://huggingface.co/maelic/{mid}",
        }
        for mid, description in RELATION_MODELS.items()
    ]


def ensure_bundle(model_id):
    """Prepares the checkpoint and metadata directory for a relation model."""
    global progress
    if model_id not in RELATION_MODELS:
        raise HTTPException(400, "请选择有效的 RelSGG 模型")
    path = checkpoint(model_id)
    if model_id in TORCH_MODELS:
        if not (TORCH_DEPS / "transformers/__init__.py").is_file():
            raise HTTPException(
                503, "请运行 setup-relate.command 安装 RelSGG 的 PyTorch 依赖"
            )
        revision, size, digest = TORCH_MODELS[model_id]
        if not path.is_file():
            progress = f"正在下载 {model_id} / model.pth"
            url = f"https://huggingface.co/maelic/{model_id}/resolve/{revision}/model.pth"
            download_verified(path, url, size, digest)
        return DIST / model_id
    # The upstream ONNX loader reads the JSON next to the graph.
    bundle = path.parent
    bundle.mkdir(parents=True, exist_ok=True)
    for name in ("predicate_bank.npz", "relateanything.json", path.name):
        if (bundle / name).is_file():
            continue
        source = DIST / model_id / name
        temporary = bundle / (name + ".part")
        try:
            if source.is_file():
                if name == path.name:
                    # Reuse a checkpoint cached by an earlier installation.
                    shutil.move(source, path)
                    continue
                shutil.copyfile(source, temporary)
            else:
                progress = f"正在下载 {model_id} / {name}"
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "2",
                        "--connect-timeout",
                        "20",
                        "--max-time",
                        "900",
                        f"https://huggingface.co/maelic/{model_id}/resolve/main/{name}",
                        "-o",
                        str(temporary),
                    ],
                    check=True,
                )
            temporary.replace(bundle / name)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise HTTPException(
                503, f"{model_id} 下载失败，请检查网络后重试"
            ) from exc
    return bundle


def _init_torch_worker():
    # YOLOE imports a different huggingface_hub version in the server process.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    sys.path.insert(0, str(TORCH_DEPS))
    import torch

    torch.set_num_threads(4)


def infer_relations(image, detection, model_id, threshold):
    """Scores object pairs using the selected relation model.

    Args:
        image: RGB image used for detection.
        detection: Detector result with pixel-space boxes and confidence scores.
        model_id: Key in the relation model catalog.
        threshold: Minimum score for the initially visible relations.

    Returns:
        Detections in the order referenced by subject and object indices, along
        with the full candidate list and the limited set of visible relations.
    """
    global worker, head, active_model, progress
    ensure_bundle(model_id)
    progress = f"正在分析关系 · {model_id} · {backend(model_id)}"
    if model_id in TORCH_MODELS:
        if worker is None:
            head = active_model = None
            gc.collect()
            worker = ProcessPoolExecutor(
                1,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_torch_worker,
            )
        try:
            return worker.submit(
                _infer, image, detection, model_id, threshold
            ).result()
        except BrokenProcessPool:
            worker.shutdown()
            worker = None
            raise
    if worker is not None:
        worker.shutdown()
        worker = None
    return _infer(image, detection, model_id, threshold)


def _infer(image, detection, model_id, threshold):
    global head, active_model
    import numpy as np

    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    from deploy.runtime import OnnxRelationHead
    from deploy.postprocess import ThresholdConfig, decode

    if active_model != model_id:
        head = active_model = None
        gc.collect()
        path = checkpoint(model_id)
        if model_id in TORCH_MODELS:
            from .relation_torch import BankRelationHead

            if sha256_file(path) != TORCH_MODELS[model_id][2]:
                raise ValueError(f"Invalid RelSGG checkpoint: {path.name}")
            head = BankRelationHead(path, DIST / model_id)
        else:
            head = OnnxRelationHead(
                str(path), str(path.parent / "predicate_bank.npz"), threads=2
            )
        head.set_predicates(head.predicates + DEMO_ACTIONS)
        active_model = model_id
    objects = sorted(
        detection["detections"], key=lambda d: d["confidence"], reverse=True
    )[: head.max_boxes]
    started = time.perf_counter()
    candidates = []
    if len(objects) >= 2:
        boxes = np.asarray([d["box"] for d in objects], dtype=np.float32)
        raw = head(np.asarray(image)[:, :, ::-1], boxes)
        cfg = ThresholdConfig(
            threshold=0.0,
            topk=raw[0].size,
            max_per_pair=2,
            calib_a=head.contract.calib_a,
            calib_b=head.contract.calib_b,
        )
        triplets = decode(
            *raw,
            head.predicates,
            cfg,
            boxes_xyxy=boxes,
            box_scores=np.asarray([d["confidence"] for d in objects]),
            box_labels=[d["label"] for d in objects],
        )
        candidates = [
            {
                "id": i,
                "subject": int(t.subject_idx),
                "predicate": t.predicate,
                "object": int(t.object_idx),
                "score": float(t.score),
            }
            for i, t in enumerate(triplets)
        ]
    relations = [r for r in candidates if r["score"] >= threshold][:24]
    return {
        **detection,
        "detections": objects,
        "relations": relations,
        "relation_candidates": candidates,
        "relation_limit": 24,
        "relation_ms": round((time.perf_counter() - started) * 1000, 1),
        "relation_model": model_id,
        "relation_backend": backend(model_id) + " / CPU",
        "relation_threshold": threshold,
        "predicates": list(head.predicates),
        "calibration": {"a": head.contract.calib_a, "b": head.contract.calib_b},
        "objects_truncated": len(detection["detections"]) > len(objects),
    }
