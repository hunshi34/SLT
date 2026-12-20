#!/bin/bash
# Download the SFT training set (GSM8k-Aug-train.jsonl, 385,531 rows) and the base model name for reference.
# usage: bash prepare_sft_data.sh <data dir> [python]
D=${1:?data dir}; PY=${2:-python}
mkdir -p $D
$PY - "$D" <<'PY'
import sys, os, urllib.request
p = os.path.join(sys.argv[1], "GSM8k-Aug-train.jsonl")
if not (os.path.exists(p) and os.path.getsize(p) > 0):
    urllib.request.urlretrieve("https://huggingface.co/datasets/DJCheng/Latent-Reasoning-Data/resolve/main/GSM8k-Aug-train.jsonl", p + ".part")
    os.rename(p + ".part", p)
print(p, sum(1 for _ in open(p)), "rows")
PY
# base model: meta-llama/Llama-3.2-1B-Instruct (or the identical unsloth/Llama-3.2-1B-Instruct); the directory name must contain "llama".
