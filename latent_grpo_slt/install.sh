#!/bin/bash
# Latent-GRPO-SLT inference setup: upstream Latent-GRPO at the commit SLT was built on + the SLT overlay
# (gate-controlled latent/explicit steps in the custom SGLang engine) + the evaluation environment.
# usage: bash install.sh <workdir> [python]     (python: a fresh Python 3.11 interpreter / env)
set -e
W=${1:?workdir}; PY=${2:-python}; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p $W && cd $W
if [ ! -d Latent-GRPO ]; then
  git clone https://github.com/DJC-GO-SOLO/Latent-GRPO.git
  git -C Latent-GRPO checkout c0994fb781a2d180662bb522d8ff3e8638dcf56d
fi
cp -R $HERE/overlay/. Latent-GRPO/
# environment (pinned versions; CUDA 12.8)
$PY -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
$PY -m pip install transformers==4.51.1 accelerate==1.10.1 torch_memory_saver==0.0.8 uvloop==0.21.0 jsonlines math_verify
$PY -m pip install "https://github.com/sgl-project/whl/releases/download/v0.1.1/sgl_kernel-0.1.1%2Bcu128-cp39-abi3-manylinux2014_x86_64.whl" --no-deps || true
$PY -m pip install -e Latent-GRPO/sglang_latent_reasoning_pkg/python --no-deps
$PY -m pip install compressed-tensors datasets fastapi hf_transfer huggingface_hub interegular "llguidance>=0.7.11,<0.8.0" \
  orjson packaging pillow "prometheus-client>=0.20.0" psutil pydantic pynvml python-multipart "pyzmq>=25.1.2" \
  torchao==0.9.0 uvicorn xgrammar==0.1.17 "cuda-python<13" "outlines>=0.0.44,<=0.1.11" partial_json_parser einops
$PY -m pip install transformers==4.51.1       # keep this version: newer transformers changes the results
echo INSTALL_DONE
