#!/bin/bash
# Training environment on top of install.sh (run install.sh first, same workdir and python):
# adds verl 0.4 (editable, from the upstream checkout), flash-attn, ray, and copies the training overlay.
# usage: bash install_train.sh <workdir> [python]
set -e
W=${1:?workdir}; PY=${2:-python}; HERE=$(cd "$(dirname "$0")" && pwd)
cd $W
cp -R $HERE/rl/overlay/. Latent-GRPO/
# keep the inference environment's versions: without these pins pip moves torch / transformers / numpy to newer releases
cat > constraints.txt <<C
torch==2.7.1
torchvision==0.22.1
triton==3.3.1
numpy==2.3.3
transformers==4.51.1
datasets==4.1.1
huggingface_hub<1.0
peft==0.15.2
tensordict<=0.6.2
compressed-tensors==0.9.4
C
$PY -m pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl" --no-deps
$PY -m pip install flashinfer-python==0.2.3 --no-deps || true      # imported by sglang, not used (triton backend)
$PY -m pip install -e Latent-GRPO/verl-0.4.x --no-deps
$PY -m pip install -c constraints.txt codetiming dill hydra-core numpy pandas peft "pyarrow>=19.0.0" pybind11 pylatexenc "ray[default]==2.49.2" \
  tensordict torchdata ipython cachetools openai setproctitle wandb tensorboard==2.20.0 deepspeed==0.17.0 datasets huggingface_hub transformers
echo INSTALL_TRAIN_DONE
