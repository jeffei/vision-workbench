"""Check each inference runtime without loading weights."""

import argparse
from importlib import metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor"
# Check the pinned packages in their own directory so a global copy cannot hide
# a missing install.
RUNTIMES = {
    "base": ("", ""),
    "detection": (
        "detect-deps",
        "ultralytics==8.4.262 transformers==4.46.3 huggingface-hub==0.26.5 "
        "tokenizers==0.20.3 "
        "sentencepiece==0.2.0 pycocotools==2.0.10 mmengine-lite==0.10.7 "
        "addict==2.4.0 "
        "termcolor==2.5.0 yapf==0.43.0 platformdirs==4.3.8 tomli==2.2.1",
    ),
    "ref": (
        "wedetect-ref-deps",
        "transformers==4.57.1 huggingface-hub==0.36.2 tokenizers==0.22.2 "
        "safetensors==0.7.0",
    ),
    "relate": (
        "relate-deps",
        "transformers==4.56.1 huggingface-hub==0.36.2 tokenizers==0.22.2",
    ),
    "segment": ("", ""),
    "sam2": ("sam2-deps", "hydra-core==1.3.2 iopath==0.1.10 omegaconf==2.3.1"),
    "sam3": ("sam3-deps", "ultralytics==8.4.50"),
    "eomt": ("", "timm==1.0.15 transformers==4.56.1 numpy<2 pillow"),
}


def check_version(spec, directory=None):
    """Checks a version constraint and optional installation directory."""
    from packaging.requirements import Requirement

    req = Requirement(spec)
    dist = metadata.distribution(req.name)
    location = Path(dist.locate_file("")).resolve()
    if directory and location != directory.resolve():
        raise RuntimeError(f"{req.name} 来自 {location}，应来自 {directory}")
    if not req.specifier.contains(dist.version):
        raise RuntimeError(f"需要 {spec}，实际为 {dist.version} ({location})")


def check_declared(name, distributions):
    """Reports dependency conflicts for the active platform."""
    from packaging.requirements import Requirement

    for dist in distributions:
        for spec in dist.requires or ():
            req = Requirement(spec)
            if req.marker and not req.marker.evaluate():
                continue
            try:
                version = metadata.version(req.name)
            except metadata.PackageNotFoundError:
                version = None
            if version is None or version not in req.specifier:
                print(
                    f"[警告] {name} 的 {dist.metadata['Name']} 声明需要 "
                    f"{req.name}{req.specifier}，"
                    f"实际为 {version or '未安装'}",
                    flush=True,
                )


def check(name):
    """Checks the selected runtime's imports and native operators."""
    folder, pins = RUNTIMES[name]
    directory = VENDOR / folder if folder else None
    if directory:
        sys.path.insert(0, str(directory))
    if name == "eomt":
        if sys.version_info[:2] != (3, 11):
            raise RuntimeError("EoMT 需要 Python 3.11")
        shared = ["torch==2.2.2", "torchvision==0.17.2"]
    else:
        shared = [
            line
            for line in (ROOT / "requirements.txt").read_text().splitlines()
            if line and not line.startswith(("-e ", "#"))
        ]
    for spec in shared:
        check_version(spec)
    for spec in pins.split():
        check_version(spec, directory)

    if directory:
        check_declared(name, metadata.distributions(path=[str(directory)]))
    elif name in ("base", "eomt"):
        check_declared(name, metadata.distributions())

    # Probe the inference APIs, including native TorchVision operators.
    import torch
    from torchvision.ops import nms

    nms(torch.zeros(1, 4), torch.ones(1), 0.5)
    if name == "base":
        import fastapi
        import uvicorn
        import clip
        from ultralytics import YOLOE
        from detection.mobileclip_encoder import MobileCLIPBLT

        if (
            not Path(sys.modules["ultralytics"].__file__)
            .resolve()
            .is_relative_to(VENDOR / "yoloe")
        ):
            raise RuntimeError("基础环境必须加载 vendor/yoloe 中的 Ultralytics")
    elif name in ("detection", "ref"):
        sys.path.insert(1, str(VENDOR / "wedetect"))
        if name == "ref":
            from detection.wedetect_ref import (
                Qwen3VLGroundingForConditionalGeneration,
            )
        else:
            from ultralytics import YOLOE
            from deploy.test_coco_pytorch import SimpleYOLOWorldDetector
            from wedetect_anything.models import XLMRobertaLanguageBackbone
            from wedetect_anything import infer_anything
    elif name == "relate":
        sys.path.insert(0, str(VENDOR / "relate-anything"))
        import onnxruntime
        from deploy.runtime import OnnxRelationHead
        from relation.relation_torch import BankRelationHead
        from transformers import AutoModel, DINOv3ViTModel
    elif name == "segment":
        sys.path.insert(0, str(VENDOR / "segment-anything"))
        from segment_anything import SamPredictor, SamAutomaticMaskGenerator
    elif name == "sam2":
        sys.path.insert(1, str(VENDOR / "sam2"))
        from sam2.build_sam import build_sam2, build_sam2_video_predictor
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.sam2_video_predictor import SAM2VideoPredictor
    elif name == "sam3":
        from open_clip.tokenizer import tokenize
        from segmentation.sam3_infer import AutomaticSAM3
        from ultralytics.models.sam.predict import (
            SAM3VideoPredictor,
            SAM3VideoSemanticPredictor,
        )
        from ultralytics.models.sam import build_sam3

        if (
            "from open_clip.tokenizer import tokenize"
            not in Path(build_sam3.__file__).read_text()
        ):
            raise RuntimeError("缺少 SAM 3 CPU 补丁")
    elif name == "eomt":
        from segmentation.eomt_infer import EoMT, ViT


def main():
    """Runs each requested runtime check in a fresh interpreter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "modules", nargs="*", metavar="MODULE", help=", ".join(RUNTIMES)
    )
    failed = False
    for name in parser.parse_args().modules or RUNTIMES:
        if name not in RUNTIMES:
            parser.error(f"未知模块 {name}")
        python = (
            ROOT / (".venv-eomt" if name == "eomt" else ".venv") / "bin/python"
        )
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(
                os.environ,
                HF_HUB_OFFLINE="1",
                YOLO_AUTOINSTALL="false",
                YOLO_OFFLINE="true",
                YOLO_CONFIG_DIR=tmp,
            )
            if (
                python.is_file()
                and subprocess.run(
                    [
                        python,
                        "-c",
                        "import check_deps, sys; check_deps.check(sys.argv[1])",
                        name,
                    ],
                    cwd=ROOT,
                    env=env,
                ).returncode
                == 0
            ):
                print(f"[关键依赖通过] {name}", flush=True)
            else:
                script = {"base": "setup", "ref": "setup-detection"}.get(
                    name, "setup-" + name
                )
                print(
                    f"[失败] {name}，请检查 {python} 和 {script}.command",
                    flush=True,
                )
                failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
