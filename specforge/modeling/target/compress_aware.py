# coding=utf-8
"""
Compression-aware Eagle3 target-data generation.

Motivation
----------
Vanilla Stage-2 (`HFEagle3TargetModel.generate_eagle3_data`) runs the target on the
*clean, fully-explicit* token sequence, so the confidence gate (trained jointly in
`specforge/core/eagle3.py`) never sees the hidden-state distribution that occurs at
inference *after* a span has been replaced by a compressed latent. That forces the
separate offline `GRPO/cls_train.py` refinement.

This module folds Stage-1's compression into Stage-2's hidden harvesting: for each
sample we *sparsely* replace `<think>` spans with a single latent produced by the
(frozen) Stage-1 `ThoughtCompressor`, run the target on the hybrid `inputs_embeds`,
and capture the same aux layers. The resulting hidden states / target logits are
compression-aware, so the joint gate trains in-distribution and no offline classifier
pass is needed.

Only the DATA GENERATION changes. `OnlineEagle3Model.forward` (L_vocab + L_gate) runs
unchanged on the returned Eagle3TargetOutput.

Design choices (see conversation):
  * SPARSE injection (a modest fraction of the think region) so most positions keep a
    dense per-token teacher for the draft's L_vocab; a latent early in the sequence
    still makes the whole downstream tail compression-aware for the gate.
  * The latent slot itself (and, optionally, the immediately following boundary token)
    is EXCLUDED from the loss, so we never rely on getting the compressed-boundary
    off-by-one alignment exactly right — the downstream tail, which uses standard
    EAGLE alignment on real tokens with compression-aware hidden, carries the signal.
  * `generate_eagle3_data` stays `@torch.no_grad()`, so the compressor is inherently
    frozen (no gradient flows into it), matching "don't co-train the compressor".
"""

import random
from typing import List, Optional, Tuple

import torch

from specforge.utils import padding
from specforge.modeling.target.eagle3_target_model import (
    Eagle3TargetOutput,
    HFEagle3TargetModel,
)

# Reuse the exact Stage-1 compressor definition (llama backbone).
from models.llama_spec_compress import ThoughtCompressor


def load_thought_compressor(
    adapter_path: str,
    hidden_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    num_layers: int = 2,
    n_heads: int = 32,
) -> ThoughtCompressor:
    """Load the frozen Stage-1 ThoughtCompressor from a PEFT adapter safetensors file.

    The adapter stores compressor weights under
    `base_model.model.thought_compressor.*` (see checkpoint-15030/adapter_model.safetensors).
    `max_n` is inferred from the saved `pos_embed` shape.
    """
    from safetensors.torch import load_file

    sd = load_file(adapter_path)
    prefix_candidates = [
        "base_model.model.model.thought_compressor.",
        "base_model.model.thought_compressor.",
        "model.thought_compressor.",
        "thought_compressor.",
    ]
    comp_sd = {}
    used_prefix = None
    for pfx in prefix_candidates:
        hit = {k[len(pfx):]: v for k, v in sd.items() if k.startswith(pfx)}
        if hit:
            comp_sd = hit
            used_prefix = pfx
            break
    if not comp_sd:
        raise ValueError(
            f"No thought_compressor.* weights found in {adapter_path}. "
            f"Available sample keys: {list(sd.keys())[:5]}"
        )

    # Infer max_n from pos_embed: shape (1, max_n, hidden)
    if "pos_embed" not in comp_sd:
        raise ValueError("compressor state_dict missing 'pos_embed'")
    max_n = comp_sd["pos_embed"].shape[1]

    compressor = ThoughtCompressor(
        hidden_size=hidden_size, num_layers=num_layers, n_heads=n_heads, max_n=max_n
    )
    missing, unexpected = compressor.load_state_dict(comp_sd, strict=False)
    if missing:
        print(f"[compress_aware] compressor missing keys: {missing}")
    if unexpected:
        print(f"[compress_aware] compressor unexpected keys: {unexpected}")
    compressor = compressor.to(device=device, dtype=dtype).eval()
    for p in compressor.parameters():
        p.requires_grad_(False)
    print(
        f"[compress_aware] loaded ThoughtCompressor (prefix='{used_prefix}', "
        f"max_n={max_n}, hidden={hidden_size})"
    )
    return compressor


class CompressAwareHFEagle3TargetModel(HFEagle3TargetModel):
    """HF target wrapper whose `generate_eagle3_data` runs on sparsely-compressed
    hybrid sequences, yielding compression-aware hidden states + target logits."""

    def __init__(
        self,
        model: torch.nn.Module,
        compressor: ThoughtCompressor,
        think_start_id=None,
        think_end_id=None,
        answer_marker_ids=None,
        max_n: int = 5,
        compress_ratio: float = 0.25,
        min_span: int = 2,
        max_span: int = 5,
        mask_boundary: bool = True,
        pad_token_id: int = 0,
        seed: int = 0,
    ):
        super().__init__(model)
        self.compressor = compressor
        self.think_start_id = int(think_start_id) if think_start_id is not None else None
        self.think_end_id = int(think_end_id) if think_end_id is not None else None
        # answer-marker mode (TokenSkip gamma=0.5: no <think> token). When set, the
        # compressible reasoning is [assistant_start, answer_marker) instead of the <think> span.
        self.answer_marker_ids = list(answer_marker_ids) if answer_marker_ids else None
        self.max_n = int(max_n)
        self.compress_ratio = float(compress_ratio)
        self.min_span = int(min_span)
        self.max_span = int(min(max_span, max_n))
        self.mask_boundary = bool(mask_boundary)
        self.pad_token_id = int(pad_token_id)
        self._rng = random.Random(seed)
        # counters exposed for smoke-test / logging
        self.last_num_latents = 0
        self.last_orig_len = 0
        self.last_hybrid_len = 0

    # ------------------------------------------------------------------
    # per-sample hybrid construction
    # ------------------------------------------------------------------
    @staticmethod
    def _find_subseq(ids_row, sub, start):
        """First index >= start where token-id list `sub` occurs in ids_row; else len(ids_row)."""
        n, m = len(ids_row), len(sub)
        if m == 0:
            return n
        for i in range(max(start, 0), n - m + 1):
            if ids_row[i:i + m] == sub:
                return i
        return n

    def _select_spans(self, s_idx: int, e_idx: int) -> dict:
        """Greedily place non-overlapping spans (len in [min_span,max_span]) inside
        the think region [s_idx, e_idx), covering ~compress_ratio of it. Returns a
        {abs_start: length} block map. Mirrors sft_qwen_com's selection logic."""
        block_map = {}
        valid_len = e_idx - s_idx
        if valid_len < self.min_span:
            return block_map
        occupied = [False] * valid_len
        candidates = list(range(0, valid_len - 1))
        self._rng.shuffle(candidates)
        target_tokens = int(valid_len * self.compress_ratio)
        placed = 0
        for offset in candidates:
            if placed >= target_tokens:
                break
            if occupied[offset]:
                continue
            max_possible = min(self.max_span, valid_len - offset)
            for check_l in range(1, max_possible + 1):
                if occupied[offset + check_l - 1]:
                    max_possible = check_l - 1
                    break
            if max_possible < self.min_span:
                continue
            curr_len = self._rng.randint(self.min_span, max_possible)
            block_map[s_idx + offset] = curr_len
            for k in range(curr_len):
                occupied[offset + k] = True
            placed += curr_len
        return block_map

    # ------------------------------------------------------------------
    # main entry (drop-in replacement, compression-aware)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate_eagle3_data(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> Eagle3TargetOutput:
        device = next(self.model.parameters()).device
        bsz = input_ids.shape[0]

        ids_cpu = input_ids.detach().cpu().tolist()
        lm_cpu = loss_mask.detach().cpu().tolist()
        am_cpu = attention_mask.detach().cpu().tolist()
        orig_len = len(ids_cpu[0])

        hyb_ids_list, hyb_lm_list, hyb_blocks, hyb_pos_list = [], [], [], []
        n_latents_total = 0
        for b in range(bsz):
            # strip right padding using attention_mask so think-region search is exact
            row_len = int(sum(am_cpu[b]))
            ids_row = ids_cpu[b][:row_len]
            lm_row = lm_cpu[b][:row_len]
            hids, hlm, blocks, positions = self._build_one_with_pos(ids_row, lm_row)
            hyb_ids_list.append(hids)
            hyb_lm_list.append(hlm)
            hyb_blocks.append(blocks)
            hyb_pos_list.append(positions)
            n_latents_total += len(blocks)

        max_len = max(len(x) for x in hyb_ids_list)

        hyb_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        hyb_am = torch.zeros((bsz, max_len), dtype=attention_mask.dtype)
        hyb_lm = torch.zeros((bsz, max_len), dtype=loss_mask.dtype)
        thought_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        for b in range(bsz):
            L = len(hyb_ids_list[b])
            hyb_ids[b, :L] = torch.tensor(hyb_ids_list[b], dtype=torch.long)
            hyb_am[b, :L] = 1
            hyb_lm[b, :L] = torch.tensor(hyb_lm_list[b], dtype=loss_mask.dtype)
            for p in hyb_pos_list[b]:
                thought_mask[b, p] = True

        hyb_ids = hyb_ids.to(device)
        hyb_am = hyb_am.to(device)
        thought_mask = thought_mask.to(device)

        # --- embeddings + latent injection ---
        embed = self.model.get_input_embeddings()
        inputs_embeds = embed(hyb_ids)

        if n_latents_total > 0:
            all_blocks, all_masks = [], []
            for b in range(bsz):
                for (blk, msk) in hyb_blocks[b]:
                    all_blocks.append(blk)
                    all_masks.append(msk)
            blk_ids = torch.tensor(all_blocks, dtype=torch.long, device=device)  # [K, max_n]
            blk_msk = torch.tensor(all_masks, dtype=torch.float, device=device)  # [K, max_n]
            blk_embeds = embed(blk_ids)
            # ThoughtCompressor internally upcasts the mask to fp32 (mixed dtype); under
            # HF Trainer stage-1 this was absorbed by autocast, so reproduce that here.
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                latents = self.compressor(blk_embeds, blk_msk)  # [K, 1, d]
            latents = latents.reshape(-1, latents.size(-1)).to(inputs_embeds.dtype)
            n_slots = int(thought_mask.sum().item())
            assert n_slots == latents.size(0), (
                f"latent slots {n_slots} != latents {latents.size(0)}"
            )
            inputs_embeds = inputs_embeds.masked_scatter(
                thought_mask.unsqueeze(-1), latents
            )

        # --- target forward with aux-layer hooks (same layers as vanilla wrapper) ---
        captured = {}
        handles = []

        def get_hook(layer_idx):
            def hook(module, inp, out):
                captured[layer_idx] = out[0] if isinstance(out, tuple) else out
            return hook

        layers = self._get_transformer_layers()
        target_indices = self.aux_hidden_states_layers
        for lidx in target_indices:
            handles.append(layers[lidx].register_forward_hook(get_hook(lidx)))
        try:
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=hyb_am,
                output_hidden_states=False,
                output_attentions=False,
                use_cache=False,
            )
        finally:
            for h in handles:
                h.remove()

        if len(captured) != 3:
            raise RuntimeError(f"Expected 3 aux layers, captured {len(captured)}")
        hidden_states = torch.cat(
            [captured[target_indices[0]], captured[target_indices[1]], captured[target_indices[2]]],
            dim=-1,
        )

        target = outputs.logits
        target = padding(target, left=False)
        hyb_ids = padding(hyb_ids, left=False)
        hyb_lm = hyb_lm[..., None].to(target.device)

        self.last_num_latents = n_latents_total
        self.last_orig_len = orig_len
        self.last_hybrid_len = max_len

        return Eagle3TargetOutput(
            hidden_states=hidden_states,
            target=target,
            loss_mask=hyb_lm,
            input_ids=hyb_ids,
            attention_mask=hyb_am,
            # latent slots, same (unshifted) frame as loss_mask; used by the TTT loop to
            # mask any prediction whose unroll window crosses a compressed latent.
            latent_mask=thought_mask[..., None],
        )

    def _build_one_with_pos(self, ids_row, lm_row):
        """Same as _build_one but also returns the list of latent-slot positions."""
        n_total = len(ids_row)
        if self.answer_marker_ids is not None:
            # no-<think> mode: compressible reasoning = [assistant_start, answer_marker).
            # assistant_start = first supervised (loss_mask==1) token; e_idx = marker pos
            # (or end -> compress the whole assistant when the marker is absent/truncated).
            s_idx = next((i for i, m in enumerate(lm_row) if m), n_total)
            e_idx = self._find_subseq(ids_row, self.answer_marker_ids, s_idx)
            block_map = self._select_spans(s_idx, e_idx) if s_idx < e_idx else {}
        else:
            try:
                s_idx = ids_row.index(self.think_start_id) + 1
            except ValueError:
                s_idx = n_total
            try:
                e_idx = ids_row.index(self.think_end_id, s_idx)
                te_found = True
            except ValueError:
                e_idx = n_total
                te_found = False
            block_map = self._select_spans(s_idx, e_idx) if (te_found and s_idx < e_idx) else {}

        hybrid_ids, hybrid_lm, blocks, positions = [], [], [], []
        just_compressed = False
        idx = 0
        while idx < n_total:
            if idx in block_map:
                curr_len = block_map[idx]
                raw_block = ids_row[idx: idx + curr_len]
                pad = self.max_n - len(raw_block)
                blocks.append(
                    (raw_block + [self.pad_token_id] * pad, [1] * len(raw_block) + [0] * pad)
                )
                positions.append(len(hybrid_ids))
                hybrid_ids.append(raw_block[0])
                hybrid_lm.append(0)
                just_compressed = True
                idx += curr_len
            else:
                hybrid_ids.append(ids_row[idx])
                lm = lm_row[idx]
                if just_compressed and self.mask_boundary:
                    lm = 0
                hybrid_lm.append(lm)
                just_compressed = False
                idx += 1
        return hybrid_ids, hybrid_lm, blocks, positions
