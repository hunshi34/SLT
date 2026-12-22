<div align="center">

# Selective Latent Thinking

### Adaptive Compression of LLM Reasoning Chains

**Hui Xie**<sup>1,\*</sup> · **[Jie Liu](https://jliu4ai.github.io/)**<sup>1,\*,†</sup> · **Ziyue Qiao**<sup>2</sup> · **Joaquin Vanschoren**<sup>1</sup>

<sup>1</sup>Eindhoven University of Technology &nbsp;&nbsp; <sup>2</sup>Great Bay University<br>
<sub><sup>\*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author</sub>

**ICLR 2027**

[![Paper](https://img.shields.io/badge/arXiv-2605.25745-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.25745)
[![Project page](https://img.shields.io/badge/Project-Page-17804c?style=for-the-badge&logo=googlechrome&logoColor=white)](https://hunshi34.github.io/SLT/)
[![License](https://img.shields.io/badge/License-MIT-3d55a8?style=for-the-badge)](LICENSE)

<img src="assets/teaser.svg" width="100%" alt="The same reasoning chain written out in full (25 steps) and with SLT (12 steps): predictable spans such as 'So she will spend' are folded into one latent vector each, while the numbers stay as written tokens.">

</div>

## TL;DR

Latent reasoning shortens chain-of-thought by thinking in vectors, but it usually treats the whole chain as equally compressible, so exact values get squeezed into a vector along with the filler around them. **SLT decides span by span.** Predictable stretches become a single latent vector; steps that need precision, such as the numbers, stay as ordinary tokens in the same chain.

<table>
<tr>
<td align="center" width="25%"><h3>58.4%</h3>shorter reasoning</td>
<td align="center" width="25%"><h3>2.8 pts</h3>accuracy cost</td>
<td align="center" width="25%"><h3>1.6–1.7×</h3>throughput</td>
<td align="center" width="25%"><h3>+5.6 pts</h3>on Latent-GRPO</td>
</tr>
</table>

<sub>Llama-3.2-1B versus explicit CoT (54.07% vs. 56.87% accuracy); throughput includes the decoder and compressor; the last number is Latent-GRPO with and without SLT's gate.</sub>

## What you compress matters more than how

Two controlled tests on Qwen3-4B, accuracy on GSM-Hard. Only the choice of spans changes.

| Test | Spans compressed | Accuracy |
|---|---|:---:|
| Fixed compressor | none (explicit CoT) | 54.7% |
| | random spans | 17.3% |
| | **everything except the numbers** | **51.8%** |
| Learned gate<br><sub>after RL, first 200 questions</sub> | none | 54.5% |
| | spans the gate rejects | 24.0% |
| | **spans the gate accepts** | **42.0%** |

Being selective also helps existing latent-reasoning models (Llama-3.2-1B-Instruct on GSM8k-Aug, average over four benchmarks):

| Model | Accuracy | Reasoning length |
|---|:---:|:---:|
| Latent-SFT | 50.46% | 12.22 |
| Latent-SFT **+ SLT** | **53.09%** | 12.22 |
| Latent-GRPO | 58.32% | 13.65 |
| Latent-GRPO **+ SLT** | **63.91%** | 11.88 |

## How it works

<p align="center"><img src="assets/slt_overview.png" width="100%" alt="Overview of SLT: inference step and the three training stages."></p>

At every step a light **feature decoder** drafts the next few tokens, a **confidence gate** keeps the longest prefix it trusts, and a **latent compressor** turns that prefix into one latent vector that is fed back to the LLM. If nothing is trusted, the model writes the next token out.

Training has three stages: **(b)** learn to compress spans (LoRA on the LLM plus the compressor), **(c)** learn which drafted steps are reliable (decoder and gate on the frozen LLM), **(d)** optimize the whole trajectory with GRPO, rewarding correct answers reached in fewer steps.

## Results

Accuracy (%) / reasoning length, as reported in the paper (gate threshold 0.0).

| Model | Training data | GSM8k | GSM-Hard | SVAMP | MultiArith |
|---|---|:---:|:---:|:---:|:---:|
| Llama-3.2-1B, SLT-RL | GSM8k-Aug | 47.23 / 13.23 | 10.77 / 21.03 | 60.80 / 5.86 | 98.89 / 5.68 |
| Llama-3.2-1B, SLT-RL | GSM8k-Aug-NL | 46.47 / 32.09 | 11.52 / 43.35 | 61.60 / 13.88 | 96.67 / 14.18 |
| Qwen3-4B, SLT-RL | GSM8k-Aug-NL | 75.28 / 38.36 | 35.10 / 63.90 | 81.10 / 14.75 | 99.44 / 15.70 |

Comparisons with explicit CoT, Coconut, CoLaR, RoT and TokenSkip are on the [project page](https://hunshi34.github.io/SLT/#results).

## Checkpoints

| Model | Training data | Hugging Face | `MAXN` |
|---|---|---|:---:|
| Llama-3.2-1B, SLT-RL | GSM8k-Aug | [SLT-Llama-3.2-1B-GSM8K-Aug](https://huggingface.co/xiiiiiihuiiiii/SLT-Llama-3.2-1B-GSM8K-Aug) | 7 |
| Llama-3.2-1B, SLT-RL | GSM8k-Aug-NL | [SLT-Llama-3.2-1B-GSM8K-Aug-NL](https://huggingface.co/xiiiiiihuiiiii/SLT-Llama-3.2-1B-GSM8K-Aug-NL) | 7 |
| Qwen3-4B, SLT-RL | GSM8k-Aug-NL | [SLT-Qwen3-4B-GSM8K-Aug-NL](https://huggingface.co/xiiiiiihuiiiii/SLT-Qwen3-4B-GSM8K-Aug-NL) | 5 |
| Llama-3.2-1B, Latent-GRPO-SLT | GSM8k-Aug | [Latent-GRPO-SLT-Llama-3.2-1B-GSM8K-Aug](https://huggingface.co/xiiiiiihuiiiii/Latent-GRPO-SLT-Llama-3.2-1B-GSM8K-Aug) | – |

The Latent-GRPO-SLT checkpoint runs with the code in [`latent_grpo_slt/`](latent_grpo_slt).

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
hf download xiiiiiihuiiiii/SLT-Llama-3.2-1B-GSM8K-Aug --local-dir ckpt
CKPT=ckpt MAXN=7 GPUS=0,1 bash scripts/eval.sh
```

| Variable | Meaning |
|---|---|
| `CKPT` | checkpoint directory (layout above) |
| `TOKENIZER` | optional directory with the tokenizer and chat template, for checkpoints that do not include one (the Hugging Face checkpoints do) |
| `MAXN` | maximum span length the compressor was trained with (7 for Llama-3.2-1B, 5 for Qwen3-4B) |
| `GPUS` | GPUs to use; the test sets are split across them |
| `THR` | gate threshold, default `0.0` (used for the results above) |
| `OUT` | optional path for a JSON file with the results |

Each benchmark prints one line: accuracy (%) and the average reasoning length, i.e. the number of LLM forward steps in the thinking phase, where a latent token counts as one step (prompt prefill included; the step that consumes `</think>` and the answer are not counted).

The Llama-3.2-1B chat template inserts the current date into the system prompt, so results can move by a few tenths of a point from day to day.

## Repository

This release contains the inference and evaluation code for SLT and for Latent-GRPO-SLT ([`latent_grpo_slt/`](latent_grpo_slt), SLT's gate inside Latent-GRPO). The SFT and RL training code of Latent-GRPO-SLT is in [`latent_grpo_slt/train/`](latent_grpo_slt/train); training code for SLT will follow. Model checkpoints are on Hugging Face (see [Checkpoints](#checkpoints)).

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
docs/                project page
```

The target LLM runs inside an in-process vLLM engine; the draft model, the gate and the compressor run in PyTorch on the same GPU. Accepted spans are injected into vLLM as input embeddings, so the target keeps its paged KV cache and batched decoding.

## Citation

```bibtex
@inproceedings{xie2027selective,
  title     = {Selective Latent Thinking: Adaptive Compression of {LLM} Reasoning Chains},
  author    = {Xie, Hui and Liu, Jie and Qiao, Ziyue and Vanschoren, Joaquin},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgements

The design of our feature decoder follows [EAGLE-3](https://arxiv.org/abs/2503.01840); its model code is adapted from [SpecForge](https://github.com/sgl-project/SpecForge) (MIT License). The target engine is built on [vLLM](https://github.com/vllm-project/vllm). Latent-GRPO-SLT modifies the custom SGLang engine of [Latent-GRPO](https://github.com/DJC-GO-SOLO/Latent-GRPO) (MIT License).

## License

MIT (see [LICENSE](LICENSE)).
