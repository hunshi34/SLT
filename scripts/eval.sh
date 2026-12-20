#!/bin/bash
# usage: CKPT=<checkpoint dir> TOKENIZER=<base model dir> MAXN=<compressor max_n> [GPUS=0,1] [THR=0.0] bash scripts/eval.sh
# CKPT holds target_model/ (full weights or LoRA adapter), draft_model/ (draft + gate), compress_model.pt
set -e
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1}
export PATH=$(dirname "$(which python)"):$PATH      # flashinfer JIT needs ninja from the env
NG=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
python -m torch.distributed.run --standalone --nproc_per_node=$NG eval_vllm.py \
  --ckpt "$CKPT" ${TOKENIZER:+--tokenizer "$TOKENIZER"} --max-n ${MAXN:-5} \
  --gate-threshold ${THR:-0.0} --max-new-tokens 512 ${OUT:+--out "$OUT"} "$@"
