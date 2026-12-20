#!/bin/bash
# SFT code: upstream Latent-SFT (pinned commit) + the SLT overlay. Run after install.sh / install_train.sh (same python).
# usage: bash install_sft.sh <workdir> [python]
set -e
W=${1:?workdir}; PY=${2:-python}; HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p $W && cd $W
if [ ! -d Latent-SFT ]; then
  git clone https://github.com/DJC-GO-SOLO/Latent-SFT.git
  git -C Latent-SFT checkout 06bafd6adab4f39b5365a1f4f905ad5ddcef7e67
fi
cp -R $HERE/sft/overlay/Latent-SFT/. Latent-SFT/
# same pins as install_train.sh (written there); without them pip moves torch / transformers / triton
[ -f constraints.txt ] || printf 'torch==2.7.1\ntorchvision==0.22.1\ntriton==3.3.1\nnumpy==2.3.3\ntransformers==4.51.1\ndatasets==4.1.1\nhuggingface_hub<1.0\npeft==0.15.2\ncompressed-tensors==0.9.4\n' > constraints.txt
$PY -m pip install -c constraints.txt peft deepspeed==0.17.0 datasets scikit-learn pylatexenc==2.10
$PY -m pip install --no-deps latex2sympy2==1.9.1 word2number==1.1      # (their antlr pin would break hydra)
echo INSTALL_SFT_DONE
