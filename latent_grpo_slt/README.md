# Latent-GRPO-SLT

SLT's selective compression instantiated inside a latent-reasoning model. [Latent-GRPO](https://github.com/DJC-GO-SOLO/Latent-GRPO) reasons in vocabulary space: at every thinking step the model feeds back a probability-weighted mixture of its top-k token embeddings instead of a sampled token. Latent-GRPO-SLT adds a learned compression gate that decides, step by step, whether that step stays a latent mixture or is written as an explicit token, and trains the policy with RL.

This folder is an **overlay on the upstream Latent-GRPO repository** (commit `c0994fb`): the gate is implemented in its custom SGLang engine (`sglang_latent_reasoning_pkg`), and `eval/eval_low_tasks_sglang_gate.py` evaluates a policy with its gate. `train/` holds the training code: an overlay on [Latent-SFT](https://github.com/DJC-GO-SOLO/Latent-SFT) (commit `06bafd6`) for the SFT stage and the verl overlay plus launcher for the RL stage.

## Setup

```bash
bash install.sh /path/to/workdir python3.11
```

This clones Latent-GRPO at `c0994fb`, copies `overlay/` over it, and installs the inference environment (PyTorch 2.7.1 + CUDA 12.8, transformers 4.51.1, the custom SGLang in editable mode). Keep `transformers==4.51.1`; newer versions change the results.

## Evaluation

```bash
LG=/path/to/workdir/Latent-GRPO MODEL=/path/to/policy HEADS=/path/to/heads DATA=/path/to/data GPUS=0 bash eval.sh
```

- `MODEL`: the RL policy (HF format); `HEADS`: directory with `routed_head.pt` and `gate_head.pt`. The released checkpoint has both: `hf download xiiiiiihuiiiii/Latent-GRPO-SLT-Llama-3.2-1B-GSM8K-Aug --local-dir ckpt`, then `MODEL=ckpt HEADS=ckpt/heads` ([model page](https://huggingface.co/xiiiiiihuiiiii/Latent-GRPO-SLT-Llama-3.2-1B-GSM8K-Aug)).
- `DATA`: the four test files (`GSM8k-Aug-test.jsonl`, `GSM8k-Hard-test.jsonl`, `Svamp-test.jsonl`, `Multiarith-test.jsonl`) from [DJCheng/Latent-Reasoning-Data](https://huggingface.co/datasets/DJCheng/Latent-Reasoning-Data).
- Protocol of Latent-GRPO: up to 128 new tokens, temperature 0.6, top-p 0.95, top-10 latent mixture, average over 5 runs. Attention runs on the Triton backend (`SGLANG_IS_FLASHINFER_AVAILABLE=false`).
- The reported length is the number of thinking steps before `</think>` (latent and explicit steps each count once; `</think>` and the answer are not counted), averaged over non-truncated samples.

## Training

The two training stages below reproduce the released policy from the Llama-3.2-1B-Instruct base model. Both stages use the paper's setting: GSM8k-Aug, latent mixture of top-10 tokens, segment lengths k in {1, 2, 3}.

```bash
bash install.sh /path/to/workdir python3.11            # inference environment (see Setup)
bash train/install_train.sh /path/to/workdir python3.11 # + verl, flash-attn, ray, RL overlay
bash train/install_sft.sh   /path/to/workdir python3.11 # + Latent-SFT and the SFT overlay
```

### SFT (`train/sft/run_sft.sh`)

`run_sft.sh` collects the settings of the SFT runs (stage-1 epochs 5/8/8 for encoder/decoder/joint, 60-epoch cosine schedule for the student with the epoch-42 checkpoint used) in one launcher; run directories must have `llama` in their names (the code selects the Llama prompt from the path), which the launcher already does.

```bash
bash train/sft/prepare_sft_data.sh /path/to/data        # GSM8k-Aug-train.jsonl (385,531 rows)
export LS=/path/to/workdir/Latent-SFT BASE=/path/to/Llama-3.2-1B-Instruct DATA=/path/to/data/GSM8k-Aug-train.jsonl WORK=/path/to/sft_out
for s in enc dec union labels stage2 gate; do STEP=$s bash train/sft/run_sft.sh; done
```

| step | what it does | code |
|---|---|---|
| `enc`, `dec`, `union` | Latent-SFT stage 1 (encoder, decoder, joint) with segment lengths drawn from {1, 2, 3} at 1:2:2, per-k routed expert heads on the vocabulary projection | `script/run_distill_stage1_*.py`, `src/stage1/data_mixed.py`, `src/modeling/modeling_stage1.py` |
| `labels` | teacher soft labels (top-10) for 10 independent segmentations of every training row | `generate_soft_label_mix.py`, `pack_soft_label_sets.py` |
| `stage2` | student trained to produce the mixed latent/explicit chain by itself (CE on explicit tokens, KL on latent steps, Gumbel noise); the last 20,000 rows are held out | `script/run_distill_stage2_mix.py`, `src/modeling/modeling_stage2_mix.py` |
| `gate` | on the held-out rows, the student-side oracle scores k in {1, 2, 3} at every segment boundary; the gate head is fit post hoc on the frozen student; assembles the policy directory (merged student, `routed_head.pt`, `gate_head.pt`) | `oracle_student_local.py`, `train_gate_posthoc.py` |

Global batch 512 (8 per GPU x gradient accumulation), LoRA rank 64, lr 1e-4 (stage 1) / 3e-4 (stage 2), cosine schedule. The checkpoint taken from each step (`CK_ENC`, `CK_DEC`, `CK_UNION`, `CK_S2`) defaults to the one used for the reported model; the intermediate-checkpoint evaluation that picked them is not part of this release. The launcher prints the policy and head paths at the end.

### RL (`train/rl/run_rl.sh`)

```bash
bash train/rl/prepare_rl_data.sh /path/to/data
export LG=/path/to/workdir/Latent-GRPO MODEL=/path/to/policy_hf HEADS=/path/to/heads DATA=/path/to/data
STAGE=nograd   OUT=/path/to/rl/nograd   bash train/rl/run_rl.sh                                          # 2,500 steps
STAGE=lagrange OUT=/path/to/rl/lagrange RESUME=/path/to/rl/nograd/global_step_2500   bash train/rl/run_rl.sh
STAGE=accfull  OUT=/path/to/rl/accfull  RESUME=/path/to/rl/lagrange/global_step_6960 bash train/rl/run_rl.sh
```

GRPO with n=8, learning rate 1e-6, at most 128 new tokens, temperature 0.6, top-p 0.95, streaming dynamic sampling (the sampler keeps requesting until 64 groups with mixed correct/incorrect answers are collected), no KL term (`use_kl_loss=False`, as in the launcher the model was trained with). Stage `nograd` samples k with the gate but keeps it out of the policy gradient; `lagrange` trains the gate and the policy together with reward = accuracy - lambda x explicit fraction (lambda adapted towards the target latent ratio); `accfull` continues with accuracy-only reward. One GPU per run; checkpoints every 40 steps, resumable. To evaluate a checkpoint, export the policy and collect the heads:

```bash
python train/rl/export_policy.py --ckpt $OUT/global_step_N/actor --hf_path $MODEL --out /path/to/policy_N      # single-GPU checkpoints; for several GPUs use Latent-GRPO/transformer_fsdp_to_safentensor.py
mkdir -p /path/to/heads_N && cp $HEADS/routed_head.pt $OUT/global_step_N/actor/gate_head.pt /path/to/heads_N/    # then run eval.sh with MODEL=/path/to/policy_N HEADS=/path/to/heads_N
```

## Results (Llama-3.2-1B, GSM8k-Aug)

Results reported in the paper. Accuracy (%) / reasoning length.

| | GSM8k | GSM-Hard | SVAMP | MultiArith |
|---|---|---|---|---|
| Latent-GRPO-SLT | 77.07 / 15.50 | 17.97 / 15.40 | 61.54 / 8.00 | 99.07 / 8.60 |

## Acknowledgements

The files in `overlay/` are modified versions of files from [Latent-GRPO](https://github.com/DJC-GO-SOLO/Latent-GRPO) (MIT License, Copyright (c) 2025 Zhi Zheng), which itself builds on [SGLang](https://github.com/sgl-project/sglang). The files in `train/rl/overlay/` are modified versions of [verl](https://github.com/volcengine/verl) files as shipped in Latent-GRPO (Apache License 2.0, license headers kept in the files), and the files in `train/sft/overlay/` are modified or new files for [Latent-SFT](https://github.com/DJC-GO-SOLO/Latent-SFT) (MIT License, Copyright (c) 2026 Latent-SFT Authors).
