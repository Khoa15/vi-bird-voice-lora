#!/usr/bin/env bash
# Whole pipeline on one CUDA GPU (a free Colab T4 is enough).
set -euo pipefail
N=${N:-300}; RUN=${RUN:-vi_bird}; HERE=$(pwd)

[ -d VieNeu-TTS ] || git clone https://github.com/pnnbao97/VieNeu-TTS.git
git -C VieNeu-TTS checkout -q a7dc51b5fb306b415216a9064e71dbaff2d2bc3e   # pinned upstream
command -v uv >/dev/null || pip install -q uv
cd VieNeu-TTS && uv sync --extra finetune
mkdir -p "$HERE/results"

# 1. real data: N clips of one speaker + a held-out ref clip
uv run --with datasets python "$HERE/get_data.py" --n "$N" --out finetune/dataset

# 1b. bird-like voice: pitch the real clips up (text unchanged)
uv run --with librosa python "$HERE/birdify.py" finetune/dataset --steps "${STEPS:-9}"

# 2. text -> phonemes, audio -> codec codes + speaker embedding (CPU/ONNX)
uv run python finetune/prepare_dataset.py --dataset-dir finetune/dataset

# 3. LoRA train (bf16 only on Ampere+; T4 runs fp32)
BF=$(uv run python -c "import torch;print(torch.cuda.get_device_capability()[0]>=8)")
FLAG=""; [ "$BF" = "True" ] || FLAG="--no-bf16"
uv run python finetune/train_lora.py --data finetune/dataset/train.parquet --run "$RUN" \
  --epochs 5 --eval-every 20 --merge $FLAG 2>&1 | tee "$HERE/results/train.out"
cp "finetune/output/$RUN/train_log.jsonl" "$HERE/results/"

# 4. pack the voice, then before/after on the same sentences
uv run python finetune/make_voice.py --audio finetune/dataset/ref.wav --name "$RUN" \
  --out "finetune/output/$RUN/merged" --default
uv run python "$HERE/eval.py" --ref finetune/dataset/ref.wav --model "finetune/output/$RUN/merged" \
  --voice "$RUN" --out "$HERE/results"
grep "\[eval\]" "$HERE/results/train.out"
