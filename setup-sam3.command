#!/bin/zsh
set -eu
cd "$(dirname "$0")"
uv pip install --python .venv/bin/python --target vendor/sam3-deps \
  --reinstall --no-deps 'ultralytics==8.4.50'
patch -s -d vendor/sam3-deps -p1 < segmentation/sam3-cpu.patch
.venv/bin/python check_deps.py sam3
echo 'SAM 3 CPU 推理依赖已就绪。请将获批下载的 sam3.pt 放在 models 目录。'
