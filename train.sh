#!/usr/bin/env bash
# Fine-tune STAIR (or the DSI baseline) locally on Apple Silicon with mlx-lm.
#
# usage: ./train.sh DATA_DIR [stair|dsi] [MODEL] [EPOCHS] [MAX_SEQ_LEN]
#   ./train.sh data/pharm stair mlx-community/Qwen2.5-1.5B-Instruct-4bit 3 4096
#   ./train.sh data/pharm dsi   mlx-community/Qwen2.5-1.5B-Instruct-4bit 3 512
# env overrides: BATCH (default 1), LAYERS (default 16; -1 = all layers)
#
# Checkpoints are saved about twice per epoch. Pick the best one on dev with
#   python -m stair.evaluate --data DATA_DIR --backend mlx --sweep adapters/... --split dev
# which is the paper's "early stopping on dev Recall@1", done after training.
set -euo pipefail

DATA=${1:?dataset dir}
FMT=${2:-stair}
MODEL=${3:-mlx-community/Qwen2.5-1.5B-Instruct-4bit}
EPOCHS=${4:-3}
MAXLEN=${5:-4096}
BATCH=${BATCH:-1}
LAYERS=${LAYERS:-16}

N=$(wc -l < "$DATA/$FMT/train.jsonl")
ITERS=$(( (EPOCHS * N + BATCH - 1) / BATCH ))
SAVE=$(( N / BATCH / 2 )); [ "$SAVE" -lt 50 ] && SAVE=50
OUT="adapters/$(basename "$DATA")-$FMT"

echo "train rows: $N | epochs: $EPOCHS | iters: $ITERS | checkpoint every $SAVE"
mlx_lm.lora -c lora_config.yaml \
  --model "$MODEL" --train --data "$DATA/$FMT" \
  --iters "$ITERS" --batch-size "$BATCH" --num-layers "$LAYERS" \
  --max-seq-length "$MAXLEN" --save-every "$SAVE" --steps-per-eval "$SAVE" \
  --mask-prompt --grad-checkpoint --adapter-path "$OUT"
echo "adapter saved to $OUT"
