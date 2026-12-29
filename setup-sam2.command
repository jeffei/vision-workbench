#!/bin/zsh
set -e
cd "$(dirname "$0")"
git submodule update --init --recursive -- vendor/sam2
uv pip install --python .venv/bin/python --target vendor/sam2-deps \
  'hydra-core==1.3.2' 'iopath==0.1.10' 'omegaconf==2.3.1'
.venv/bin/python check_deps.py sam2
echo 'SAM 2.1 依赖已就绪。权重在首次运行所选模型时下载。'
