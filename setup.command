#!/bin/zsh
set -e
cd "$(dirname "$0")"
if ! command -v uv >/dev/null; then
  echo '请先安装 uv：https://docs.astral.sh/uv/getting-started/installation/'
  exit 1
fi
npm ci
npm run build
git submodule update --init --recursive
uv venv --python python3 .venv
uv pip install --python .venv/bin/python 'setuptools<81' wheel
uv pip install --python .venv/bin/python --no-build-isolation -r requirements.txt
.venv/bin/python check_deps.py base
mkdir -p models
if [[ ! -f models/yoloe-v8s-seg.pt ]]; then
  curl -fL --retry 2 \
    https://huggingface.co/jameslahm/yoloe/resolve/main/yoloe-v8s-seg.pt \
    -o models/yoloe-v8s-seg.pt.part
  mv models/yoloe-v8s-seg.pt.part models/yoloe-v8s-seg.pt
fi
if [[ ! -f models/mobileclip_blt.pt ]]; then
  if [[ -f mobileclip_blt.pt && ! -L mobileclip_blt.pt ]]; then
    mv mobileclip_blt.pt models/mobileclip_blt.pt
  else
    curl -fL --retry 2 \
      https://docs-assets.developer.apple.com/ml-research/datasets/mobileclip/mobileclip_blt.pt \
      -o models/mobileclip_blt.pt.part
    mv models/mobileclip_blt.pt.part models/mobileclip_blt.pt
  fi
fi
# Remove only the compatibility link created by older installers.
if [[ -L mobileclip_blt.pt && \
    "$(readlink mobileclip_blt.pt)" == models/mobileclip_blt.pt ]]; then
  unlink mobileclip_blt.pt
fi
echo '安装完成，请双击 start.command 启动。'
