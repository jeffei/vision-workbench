#!/bin/zsh
set -e
cd "$(dirname "$0")"
git submodule update --init --recursive -- vendor/segment-anything
.venv/bin/python check_deps.py segment
echo 'SAM ViT-B / ViT-L / ViT-H 依赖已就绪。权重在首次运行所选模型时下载。'
