# Latent-GRPO-SLT

SLT's selective compression instantiated inside a latent-reasoning model. [Latent-GRPO](https://github.com/DJC-GO-SOLO/Latent-GRPO) reasons in vocabulary space: at every thinking step the model feeds back a probability-weighted mixture of its top-k token embeddings instead of a sampled token. Latent-GRPO-SLT adds a learned compression gate that decides, step by step, whether that step stays a latent mixture or is written as an explicit token, and trains the policy with RL.

This folder is an **overlay on the upstream Latent-GRPO repository** (commit `c0994fb`): the gate is implemented in its custom SGLang engine (`sglang_latent_reasoning_pkg`), and `eval/eval_low_tasks_sglang_gate.py` evaluates a policy with its gate.

## Setup

```bash
bash install.sh /path/to/workdir python3.11
```

This clones Latent-GRPO at `c0994fb`, copies `overlay/` over it, and installs the inference environment (PyTorch 2.7.1 + CUDA 12.8, transformers 4.51.1, the custom SGLang in editable mode). Keep `transformers==4.51.1`; newer versions change the results.

## Evaluation

```bash
LG=/path/to/workdir/Latent-GRPO MODEL=/path/to/policy HEADS=/path/to/heads DATA=/path/to/data GPUS=0 bash eval.sh
```

- `MODEL`: the RL policy (HF format); `HEADS`: directory with `routed_head.pt` and `gate_head.pt`.
- `DATA`: the four test files (`GSM8k-Aug-test.jsonl`, `GSM8k-Hard-test.jsonl`, `Svamp-test.jsonl`, `Multiarith-test.jsonl`) from [DJCheng/Latent-Reasoning-Data](https://huggingface.co/datasets/DJCheng/Latent-Reasoning-Data).
- Protocol of Latent-GRPO: up to 128 new tokens, temperature 0.6, top-p 0.95, top-10 latent mixture, average over 5 runs. Attention runs on the Triton backend (`SGLANG_IS_FLASHINFER_AVAILABLE=false`).
- The reported length is the number of thinking steps before `</think>` (latent and explicit steps each count once; `</think>` and the answer are not counted), averaged over non-truncated samples.

## Results (Llama-3.2-1B, GSM8k-Aug)

Results reported in the paper. Accuracy (%) / reasoning length.

| | GSM8k | GSM-Hard | SVAMP | MultiArith |
|---|---|---|---|---|
| Latent-GRPO-SLT | 77.07 / 15.50 | 17.97 / 15.40 | 61.54 / 8.00 | 99.07 / 8.60 |

## Acknowledgements

The files in `overlay/` are modified versions of files from [Latent-GRPO](https://github.com/DJC-GO-SOLO/Latent-GRPO) (MIT License, Copyright (c) 2025 Zhi Zheng), which itself builds on [SGLang](https://github.com/sgl-project/sglang).
