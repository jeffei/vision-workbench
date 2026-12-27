#!/bin/zsh
set -eu
cd "$(dirname "$0")"
uv venv --allow-existing --python 3.11 .venv-eomt
uv pip install --python .venv-eomt/bin/python torch==2.2.2 torchvision==0.17.2 timm==1.0.15 transformers==4.56.1 'numpy<2' pillow
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
rev=aa017c34afbe023de9462b17ae6067b52fef9867
curl -fLsS --retry 3 "https://codeload.github.com/tue-mps/eomt/tar.gz/$rev" -o "$stage/source.tar.gz"
tar -xzf "$stage/source.tar.gz" -C "$stage"
mkdir -p vendor/eomt
cp -R "$stage/eomt-$rev/models" "$stage/eomt-$rev/LICENSE" vendor/eomt/
.venv-eomt/bin/python -c 'from segmentation.eomt_infer import EoMT, ViT'
touch .venv-eomt/.runtime-ready
.venv-eomt/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
from segmentation.eomt_catalog import TASKS, WEIGHTS, base_installed
for base in dict.fromkeys(spec[1] for spec in TASKS.values()):
    if base_installed(base):
        continue
    for name in ['config.json', 'model.safetensors']:
        hf_hub_download('facebook/' + base, name, local_dir=WEIGHTS / base)
for delta, *_, size in TASKS.values():
    dest = WEIGHTS / delta / 'pytorch_model.bin'
    if dest.is_file() and dest.stat().st_size == size:
        continue
    hf_hub_download('tue-mps/' + delta, 'pytorch_model.bin', local_dir=WEIGHTS / delta)
PY
