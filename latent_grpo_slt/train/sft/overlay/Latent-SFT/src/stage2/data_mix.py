"""Stage2 data for the mix (dynamic k, k1_mode=explicit) line.

Soft labels come from N dice sets produced by generate_soft_label_mix.py and packed by
pack_soft_label_sets.py into soft_label_root/packed/set_XX.pt:
    probs   [M, K]  bf16    teacher top-K probs for every latent (all rows of the set, concatenated)
    indices [M, K]  int32   teacher top-K token ids
    ks      [S]     int16   segment lengths for every row, concatenated
    m_off   [N+1]   int64   row -> latent slice
    k_off   [N+1]   int64   row -> ks slice

Per row the think region is rebuilt from ks: a segment with k>=2 is one latent slot (input =
teacher soft-label embedding, supervised by KL on the position that predicts it), a k=1 segment
is its explicit token on the main track (input = token embedding, supervised by CE like the answer).
At every access a set is drawn uniformly at random (torch RNG, seeded per worker/epoch by HF).
"""
import logging
import os
import random

import torch
from torch.utils.data import Dataset

from .data import read_jsonl, _validate_example

logger = logging.getLogger(__name__)


def strip_think(cot: str) -> str:
    if cot.startswith("<think>"):
        cot = cot[len("<think>"):]
    if cot.endswith("</think>"):
        cot = cot[:-len("</think>")]
    return cot


def apply_gumbel_noise(topk_probs, noise_scale=1.0, gumbel_temperature=1.0):
    eps = 1e-10
    log_probs = torch.log(topk_probs.float() + eps)
    gumbels = -torch.empty_like(log_probs).exponential_().log()
    gumbels = (noise_scale * gumbels).clamp(-1.5, 3.0)
    noisy = torch.softmax((log_probs + gumbels) / gumbel_temperature, dim=-1)
    return noisy.to(topk_probs.dtype)


def apply_gumbel_noise_safe(topk_probs, topk_indices, latent_end_token_id, noise_scale=1.0,
                            gumbel_temperature=1.0, max_attempts=100):
    noisy = topk_probs
    for _ in range(max_attempts):
        noisy = apply_gumbel_noise(topk_probs, noise_scale, gumbel_temperature)
        top1 = topk_indices.gather(-1, noisy.argmax(dim=-1, keepdim=True)).squeeze(-1)
        if not (top1 == latent_end_token_id).any():
            return noisy
    return noisy


class Stage2MixDataset(Dataset):
    def __init__(self, path, soft_label_root, n_sets, model,
                 add_gumbel_noise=False, gumbel_temperature=1.0, noise_scale=1.0,
                 set_ids=None, holdout_start=0, holdout_n=0):
        self.data = read_jsonl(path)
        self.total_len = len(self.data)
        self.model = model
        self.add_gumbel_noise = add_gumbel_noise
        self.gumbel_temperature = gumbel_temperature
        self.noise_scale = noise_scale
        ids = list(set_ids) if set_ids is not None else list(range(n_sets))
        self.sets = []
        for s in ids:
            p = os.path.join(soft_label_root, "packed", f"set_{s:02d}.pt")
            d = torch.load(p, map_location="cpu", weights_only=True)
            n_rows = d["m_off"].numel() - 1
            if n_rows != self.total_len:
                raise ValueError(f"{p}: rows {n_rows} != data {self.total_len}")
            self.sets.append(d)
            logger.info("loaded %s: latents=%d segs=%d", p, d["probs"].shape[0], d["ks"].numel())
        self.n_sets = len(self.sets)
        # rows [holdout_start, holdout_start + holdout_n) are never trained on (kept for the student-side oracle / gate)
        self.index = [i for i in range(self.total_len) if not (holdout_start <= i < holdout_start + holdout_n)]
        logger.info("Stage2MixDataset: %d rows, %d dice sets, gumbel=%s", self.total_len, self.n_sets, add_gumbel_noise)

    def __len__(self):
        return len(self.index)

    def _get(self, s, idx):
        d = self.sets[s]
        a, b = int(d["m_off"][idx]), int(d["m_off"][idx + 1])
        c, e = int(d["k_off"][idx]), int(d["k_off"][idx + 1])
        return d["probs"][a:b], d["indices"][a:b].long(), d["ks"][c:e].tolist()

    def __getitem__(self, idx):
        idx = self.index[idx]
        s = int(torch.randint(self.n_sets, (1,))) if self.n_sets > 1 else 0
        probs, indices, ks = self._get(s, idx)
        if self.add_gumbel_noise and probs.shape[0] > 0:
            probs = apply_gumbel_noise_safe(probs, indices, self.model.latent_token_ids[1][0],
                                            self.noise_scale, self.gumbel_temperature)
        return tokenize_mix(self.data[idx], self.model, probs, indices, ks, idx)


def tokenize_mix(examples, model, probs, indices, ks, idx):
    problem, cot_answer = _validate_example(examples, idx)
    cot = strip_think(examples["cot"] if "cot" in examples else examples["solution"])
    tok = model.tokenizer
    name = model.latent_model_path.lower()
    if "llama" in name:
        input_prefix = (f"<|start_header_id|>user<|end_header_id|>\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n{problem}<|eot_id|>"
                        "<|start_header_id|>assistant<|end_header_id|>\n\n")
        input_suffix = cot_answer + "<|eot_id|>"
    elif "deepseek" in name:
        messages = [{"role": "user", "content": "Please reason step by step, and put your final answer within \\boxed{}.\n" + problem}]
        input_prefix = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False) + "<｜Assistant｜>"
        input_suffix = cot_answer + "<｜end▁of▁sentence｜>"
    elif "qwen" in name:
        messages = [{"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
                    {"role": "user", "content": problem}]
        input_prefix = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        input_suffix = cot_answer + tok.eos_token
    else:
        raise ValueError("Unsupported model type")

    kw = dict(truncation=False, padding=False, add_special_tokens=False, return_attention_mask=False)
    prefix_ids = tok(input_prefix, **kw)["input_ids"]
    suffix_ids = tok(input_suffix, **kw)["input_ids"]
    cot_ids = tok(cot, **kw)["input_ids"]
    if sum(ks) != len(cot_ids):
        raise ValueError(f"layout mismatch idx {idx}: sum(ks)={sum(ks)} cot_tokens={len(cot_ids)}")

    main, lab_main, lat_rel, lat_ks, gate_rel, gate_k = [], [], [], [], [], []
    off = 0
    # k1_mode 由 soft label 本身决定, 不设开关: 条数 == 段数 -> k1_mode=latent(k=1 也是 latent 槽, KL 走裸头);
    # 条数 == k>=2 的段数 -> k1_mode=explicit(k=1 为明文 token, CE)。两者只在没有 k=1 段时重合, 此时布局相同。
    k_lat_min = 1 if probs.shape[0] == len(ks) else 2
    for k in ks:
        # gate 决策位置: 预测该段第一个 main 元素的那个位置(与 H100 版一致)
        gate_rel.append(len(main)); gate_k.append(int(k))
        if k >= k_lat_min:
            lat_rel.append(len(main)); lat_ks.append(int(k))
            main.append(-100); lab_main.append(-100)
        else:
            main.append(cot_ids[off]); lab_main.append(cot_ids[off])
        off += k
    if len(lat_rel) != probs.shape[0]:
        raise ValueError(f"latent count mismatch idx {idx}: layout {len(lat_rel)} vs stored {probs.shape[0]}")

    t_open, t_close = model.latent_token_ids[0], model.latent_token_ids[1]
    base = len(prefix_ids) + len(t_open)
    input_ids = prefix_ids + t_open + main + t_close + suffix_ids
    labels = [-100] * len(prefix_ids) + [-100] * len(t_open) + lab_main + t_close + suffix_ids
    latent_pos = [base + r for r in lat_rel]
    # gate_pos: 决定下一段 k 的那个位置的 hidden state(首段即 <think> 处)
    gate_pos = [base + r - 1 for r in gate_rel]
    return {
        "input_ids": input_ids,
        "labels": labels,
        "latent_pos": latent_pos,
        "latent_probs": probs,
        "latent_indices": indices,
        "latent_ks": lat_ks,
        "gate_pos": gate_pos,
        "gate_k": gate_k,
        "n_explicit": len(main) - len(lat_rel),
    }


class DataCollatorMix:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def _pad(self, seqs, fill):
        m = max(len(x) for x in seqs)
        out = torch.full((len(seqs), m), fill, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        return out

    def __call__(self, examples):
        input_ids = self._pad([e["input_ids"] for e in examples], self.pad_token_id)
        labels = self._pad([e["labels"] for e in examples], -100)
        attention_mask = (input_ids != self.pad_token_id).long()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "latent_pos": [e["latent_pos"] for e in examples],
            "latent_probs": [e["latent_probs"] for e in examples],
            "latent_indices": [e["latent_indices"] for e in examples],
            "latent_ks": [e["latent_ks"] for e in examples],
            "gate_pos": [e["gate_pos"] for e in examples],
            "gate_k": [e["gate_k"] for e in examples],
        }
