#!/bin/bash
# Download the Latent-GRPO RL data (parquet) and the four evaluation files.
# usage: bash prepare_rl_data.sh <data dir> [python]
D=${1:?data dir}; PY=${2:-python}
mkdir -p $D
$PY - "$D" <<'PY'
import sys, os, urllib.request
d = sys.argv[1]
files = {"DJCheng/Latent-GRPO-Data": ["GSM8k-Aug-oss-dup-all.parquet", "GSM8k-Aug-test.parquet"],
         "DJCheng/Latent-Reasoning-Data": ["GSM8k-Aug-test.jsonl", "GSM8k-Hard-test.jsonl", "Svamp-test.jsonl", "Multiarith-test.jsonl"]}
for repo, names in files.items():
    for n in names:
        p = os.path.join(d, n)
        if os.path.exists(p) and os.path.getsize(p) > 0: continue
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/{repo}/resolve/main/{n}", p + ".part")
        os.rename(p + ".part", p); print("got", n, os.path.getsize(p))
PY
