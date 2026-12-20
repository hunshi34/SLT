# SLT: Selective Latent Thinking

**Selective Latent Thinking: Adaptive Compression of LLM Reasoning Chains**

Explicit chain-of-thought (CoT) makes LLMs reason better but is expensive: every intermediate step is a decoded token. Latent reasoning methods shorten the chain by thinking in continuous vectors, but they treat the whole chain as uniformly compressible, so precision-critical steps (numbers, operators) get squeezed into latents and accuracy drops.

**SLT compresses selectively.** At every reasoning step a lightweight decoder drafts the next few tokens, a confidence gate keeps the longest prefix it trusts, and a latent compressor turns that prefix into **one** latent token that is fed back to the LLM. When nothing is trusted, SLT simply writes the next token explicitly. The result is a single trajectory that interleaves latent tokens (redundant spans) and explicit tokens (precision-critical spans).

- Which spans get compressed matters: with the same compressor, compressing arbitrary spans drops Qwen3-4B on GSM-Hard from 54.7% to 17.3%, while keeping numerical tokens explicit retains 51.8%.
- On Llama-3.2-1B, SLT cuts explicit reasoning length by 58.4% at a 2.8-point accuracy cost relative to explicit CoT.
- The selective gate also plugs into existing latent-reasoning models (Latent-SFT / Latent-GRPO) and improves their accuracy–length trade-off.

<p align="center"><img src="assets/slt_overview.png" width="900"/></p>

**(a) Inference** — draft → gate → compress → inject. **(b) Stage 1** trains the latent compressor (LoRA on the LLM) to replace multi-token spans with a single latent. **(c) Stage 2** trains the draft decoder and the gate on the frozen LLM. **(d) Stage 3** optimizes the whole policy with trajectory-level GRPO, rewarding correct answers with shorter trajectories.

## What is in this repository

This release contains the **inference / evaluation code** for SLT and for Latent-GRPO-SLT ([`latent_grpo_slt/`](latent_grpo_slt), SLT's gate inside Latent-GRPO). The SFT and RL training code of Latent-GRPO-SLT is in [`latent_grpo_slt/train/`](latent_grpo_slt/train); training code for SLT will follow.

```
eval_vllm.py         evaluation entry point (greedy decoding, deterministic gate)
scripts/eval.sh      launcher (one process per GPU)
slt/engine.py        vLLM target engine with per-step input-embedding injection + multi-layer hidden states for the feature decoder
slt/rollout_vllm.py  the SLT decoding loop: draft -> gate -> compress -> inject, batched over prompts
slt/model.py         latent compressor (ThoughtCompressor)
slt/fi_draft.py      draft-model KV cache for batched decoding
specforge/           feature-decoder model code (adapted from SpecForge, MIT)
data/                GSM8k (1319), GSM-Hard (1319), SVAMP (1000), MultiArith (180) test sets
latent_grpo_slt/     Latent-GRPO-SLT: overlay on Latent-GRPO's custom SGLang engine + evaluation (see its README)
```

The target LLM runs inside an in-process vLLM engine; the draft model, the gate and the compressor run in PyTorch on the same GPU. Accepted spans are injected into vLLM as input embeddings, so the target keeps its paged KV cache and batched decoding.

## Installation

Tested with Python 3.10 and CUDA 12.8.

```bash
pip install -r requirements.txt
```

`flashinfer` compiles kernels on first use and needs `ninja` on `PATH` (`scripts/eval.sh` adds the environment's `bin/` to `PATH`).

## Evaluation

A checkpoint is one directory:

```
CKPT/
  target_model/       the LLM (full weights, or a LoRA adapter whose adapter_config.json names its base model)
  draft_model/        feature decoder + confidence_head_new.safetensors (the gate)
  compress_model.pt   latent compressor
```

```bash
CKPT=/path/to/ckpt TOKENIZER=/path/to/base_model MAXN=7 GPUS=0,1 bash scripts/eval.sh
```

| variable | meaning |
|---|---|
| `CKPT` | checkpoint directory (layout above) |
| `TOKENIZER` | directory with the tokenizer and chat template (RL checkpoints do not store one) |
| `MAXN` | maximum span length the compressor was trained with (7 for Llama-3.2-1B, 5 for Qwen3-4B) |
| `GPUS` | GPUs to use; the test sets are split across them |
| `THR` | gate threshold, default `0.0` (used for all results below) |
| `OUT` | optional path for a JSON file with the results |

Each benchmark prints one line: accuracy (%) and the average reasoning length — the number of LLM forward steps in the thinking phase, where a latent token counts as one step (prompt prefill included; the step that consumes `</think>` and the answer are not counted).

The Llama-3.2-1B chat template inserts the current date into the system prompt, so results can move by a few tenths of a point from day to day.

## Results

Results reported in the paper (gate threshold 0.0). Accuracy (%) / reasoning length.

| Model | Training data | GSM8k | GSM-Hard | SVAMP | MultiArith |
|---|---|---|---|---|---|
| Llama-3.2-1B, SLT-RL | GSM8k-Aug | 47.23 / 13.23 | 10.77 / 21.03 | 60.80 / 5.86 | 98.89 / 5.68 |
| Llama-3.2-1B, SLT-RL | GSM8k-Aug-NL | 46.47 / 32.09 | 11.52 / 43.35 | 61.60 / 13.88 | 96.67 / 14.18 |
| Qwen3-4B, SLT-RL | GSM8k-Aug-NL | 75.28 / 38.36 | 35.10 / 63.90 | 81.10 / 14.75 | 99.44 / 15.70 |

## Checkpoints

Model checkpoints will be released on Hugging Face.

## Acknowledgements

The design of our feature decoder follows [EAGLE-3](https://arxiv.org/abs/2503.01840); its model code is adapted from [SpecForge](https://github.com/sgl-project/SpecForge) (MIT License). The target engine is built on [vLLM](https://github.com/vllm-project/vllm). Latent-GRPO-SLT modifies the custom SGLang engine of [Latent-GRPO](https://github.com/DJC-GO-SOLO/Latent-GRPO) (MIT License).

## License

MIT (see [LICENSE](LICENSE)).
