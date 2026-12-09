from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'models/eomt'
PYTHON = ROOT / '.venv-eomt/bin/python'
SOURCE = ROOT / 'vendor/eomt'
SMALL = 'dinov3-vits16-pretrain-lvd1689m'
LARGE = 'dinov3-vitl16-pretrain-lvd1689m'
BASE_BYTES = {SMALL: 86406384, LARGE: 1212559808}
# Official EoMT DINOv3 model zoo. The last field is the HF LFS object size.
TASKS = {
    'panoptic': ('coco_panoptic_eomt_small_640_dinov3', SMALL, 640, 133, 200, 3, 93511359),
    'semantic': ('ade_semantic_eomt_large_512_dinov3', LARGE, 512, 150, 100, 4, 1259947220),
    'instance': ('coco_instance_eomt_large_640_dinov3', LARGE, 640, 80, 200, 4, 1260070031),
}


def base_installed(base):
    folder = WEIGHTS / base
    weights = folder / 'model.safetensors'
    return (folder / 'config.json').is_file() and weights.is_file() and weights.stat().st_size == BASE_BYTES[base]


def missing_files(task):
    delta, base, *_, size = TASKS[task]
    missing = []
    if not (PYTHON.parent.parent / '.runtime-ready').is_file() or not PYTHON.is_file() or not (SOURCE / 'models/eomt.py').is_file():
        missing.append('EoMT 独立运行环境')
    if not base_installed(base):
        missing.append(base)
    checkpoint = WEIGHTS / delta / 'pytorch_model.bin'
    if not checkpoint.is_file() or checkpoint.stat().st_size != size:
        missing.append(delta)
    return missing
