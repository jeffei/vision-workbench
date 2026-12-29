#!/bin/zsh
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo '请先运行项目根目录下的 setup.command。'
  exit 1
fi

# Reuse PyTorch, torchvision, NumPy and CLIP without replacing THU-MIG.
uv pip install --python .venv/bin/python \
  --target vendor/detect-deps --no-deps \
  ultralytics==8.4.262 transformers==4.46.3 huggingface-hub==0.26.5 \
  tokenizers==0.20.3 sentencepiece==0.2.0 pycocotools==2.0.10 \
  mmengine-lite==0.10.7 addict==2.4.0 termcolor==2.5.0 yapf==0.43.0 \
  platformdirs==4.3.8 tomli==2.2.1
# Qwen3-VL needs a newer Transformers version than the WeDetect text tower.
uv pip install --python .venv/bin/python \
  --target vendor/wedetect-ref-deps --no-deps \
  transformers==4.57.1 huggingface-hub==0.36.2 tokenizers==0.22.2 \
  safetensors==0.7.0

# Downloads URL $1 to path $2 and checks it against SHA-256 digest $3.
download_detector_file() {
  local url="$1" dest="$2" digest="$3"
  if [[ -f "$dest" ]] && \
      echo "$digest  $dest" | shasum -a 256 --check --status; then
    return
  fi
  mkdir -p "$(dirname "$dest")"
  echo "正在下载 $dest"
  curl -fL --retry 3 --connect-timeout 20 -C - "$url" -o "$dest.part"
  if ! echo "$digest  $dest.part" | shasum -a 256 --check; then
    echo "文件校验失败，请移除 $dest.part 后重试。"
    exit 1
  fi
  mv "$dest.part" "$dest"
}

wechat=https://raw.githubusercontent.com/WeChatCV/WeDetect/42c34c6742a22f26280bb0e59f95a701baee1a32

while read -r digest file; do
  download_detector_file "$wechat/$file" "vendor/wedetect/$file" "$digest"
done <<'FILES'
faa5c5a8365d1684b921ddaf189e266c9635525631aea5ba5c6377625830a2cc deploy/test_coco_pytorch.py
20b25a5615a17d65842d36a2f54e9debb81b90968837220fb42ea4485f43d6b5 wedetect_ref/models/qwen3vl_referring.py
f60f3e691c8df692f74f0703935a04f08f00780c55a448e22e1ad0ed48fa2027 wedetect_anything/models.py
5ae80a21df11aeac299f457340e7a5e2b0d68d160c46c812809e15e79b3188e9 wedetect_anything/infer_anything.py
b521ead2f366f6a0d652e5787ab5409e91f3374e60f662a5e0680e3d570c3cfe wedetect_anything/prompt_free_vocab.py
9760d469869e87f49871063e1857f24747dbae22979f880d577527da7213c371 wedetect_anything/prompt_free.npy
618c004597964d75b68497181ca769a69ea5719524c812edb81cfd74d9014656 xlm-roberta-base/config.json
ec7c3a99c58a38ebb702a2297f1c4586944e841b5eb29d201ff87e0f9c9abe0e xlm-roberta-large/config.json
cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865 xlm-roberta-base/sentencepiece.bpe.model
a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c xlm-roberta-base/tokenizer.json
FILES
# Both official XLM-R variants use identical tokenizer files.
for file in sentencepiece.bpe.model tokenizer.json; do
  ln -sfn "../xlm-roberta-base/$file" "vendor/wedetect/xlm-roberta-large/$file"
done
.venv/bin/python check_deps.py detection ref
echo 'YOLOE-26 和 WeDetect 依赖已就绪。首次检测时将下载所选模式的权重。'
