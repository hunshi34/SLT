#!/bin/bash
# usage: LG=<workdir>/Latent-GRPO MODEL=<policy dir> HEADS=<dir with routed_head.pt, gate_head.pt> DATA=<dir with *-test.jsonl> [GPUS=0] bash eval.sh
# DATA: the four test files of https://huggingface.co/datasets/DJCheng/Latent-Reasoning-Data
set -e
export SGLANG_IS_FLASHINFER_AVAILABLE=false TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1   # triton attention backend
export PYTHONPATH=$LG/sglang_latent_reasoning_pkg/python
cd $LG
EVAL_ROUTED_HEAD_PATH=$HEADS/routed_head.pt EVAL_GATE_HEAD_PATH=$HEADS/gate_head.pt EVAL_GATE_TEMPERATURE=1.0 \
python eval/eval_low_tasks_sglang_gate.py --model_path $MODEL --output_path ${OUT:-$PWD/eval_latent_grpo_slt.json} --gpu_ids ${GPUS:-0} \
  --gsm8k_aug_path $DATA/GSM8k-Aug-test.jsonl --gsm8k_hard_path $DATA/GSM8k-Hard-test.jsonl \
  --svamp_path $DATA/Svamp-test.jsonl --multiarith_path $DATA/Multiarith-test.jsonl \
  --max_new_tokens 128 --temperature 0.6 --top_p 0.95 --max_topk 10 --num_runs 5
