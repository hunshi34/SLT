import os
"""
vLLM-backed BATCHED rollout. Rolls out P prompts x group_size copies = B concurrent
sequences in ONE vLLM batch (to saturate vLLM throughput), with the draft model /
confidence head / compressor in PyTorch. Trajectory records are byte-compatible with
SpecForgeRLSystem.forward.

Different prompts have different lengths. The TARGET runs in vLLM (true per-request length,
no padding). The DRAFT runs in a batched PyTorch DynamicCache, which needs a UNIFORM length,
so the draft side is LEFT-padded to Lmax:
  * pad_off[b] = Lmax - len(prompt_b)            (left pad width for sequence b)
  * a draft KV cache index `c` maps to TRUE RoPE position `c - pad_off[b]` (per sequence),
    so the draft's positions match vLLM's true target positions exactly;
  * every attention mask blocks keys with index < pad_off[b] (the left-pad region).
With P=1 and equal-length prompts, pad_off=0 and this reduces to the simple uniform case.

Returns a FLAT list of B trajectories in prompt-contiguous order: sequence index
p*group_size + g belongs to prompt p. The caller slices [p*G:(p+1)*G] for per-group
(GRPO) advantage normalization.
"""
import torch
import time as _time
_comp_dump=[0]
from torch.distributions import Categorical, Bernoulli
from transformers import DynamicCache

from rollout import clone_dynamic_cache


def _neg(dtype):
    return torch.finfo(dtype).min


def _prefill_mask(Lmax, pad_off, dtype, device):
    """[B,1,Lmax,Lmax] additive: allow key j for query i iff j<=i (causal) and j>=pad_off[b]."""
    idx = torch.arange(Lmax, device=device)
    causal = idx[None, :, None] >= idx[None, None, :]            # [1,L,L]  (j<=i)
    notpad = idx[None, None, :] >= pad_off[:, None, None]        # [B,1,L]
    allowed = causal & notpad                                   # [B,L,L]
    return torch.where(allowed, 0.0, _neg(dtype)).unsqueeze(1).to(dtype)


def _decode_mask(cache_idx, pad_off, dtype, device):
    """[B,1,1,cache_idx+1] additive for a single query token at cache index cache_idx:
    attends all prior keys except the left-pad region (key < pad_off[b])."""
    j = torch.arange(cache_idx + 1, device=device)
    notpad = j[None, :] >= pad_off[:, None]                      # [B, kv]
    return torch.where(notpad, 0.0, _neg(dtype))[:, None, None, :].to(dtype)


@torch.inference_mode()
def generate_trajectories_vllm(engine, draft_model, compress_model, tokenizer,
                               prompt_ids_list, args,
                               temperature=0.8, gate_temperature=0.5, draft_temperature=None):
    """prompt_ids_list: list of P prompts (each a token-id list, incl. '<think>\\n').
    temperature       : target sampling temperature
    gate_temperature  : confidence-head (keep/drop) gating temperature
    draft_temperature : draft-LM sampling temperature (defaults to temperature/2, the original).
    Produces P*group_size trajectories (flat, prompt-contiguous)."""
    device = engine.device
    dtype = torch.bfloat16
    draft_temp = draft_temperature if draft_temperature is not None else temperature / 2
    embed_tokens = engine.vmodel.model.embed_tokens
    G = args.group_size
    P = len(prompt_ids_list)
    B = P * G

    THINK_END_ID = tokenizer.convert_tokens_to_ids("</think>")
    if THINK_END_ID is None:
        THINK_END_ID = tokenizer.encode("</think>", add_special_tokens=False)[0]
    # first special/control token id (was hardcoded 32000 = Llama base-vocab boundary; WRONG for
    # Qwen/R1 whose vocab is 151936 and specials start ~151643). Never speculate/compress specials.
    _hi_special = [i for i in (tokenizer.all_special_ids or []) if isinstance(i, int) and i >= 100000]
    SPECIAL_TOKEN_MIN = min(_hi_special) if _hi_special else 151643
    print(f"[ROLLOUT] SPECIAL_TOKEN_MIN={SPECIAL_TOKEN_MIN} THINK_END_ID={THINK_END_ID} eos={tokenizer.eos_token_id}", flush=True)
    # draft reduced-vocab quirk: it emits " Hampshire" (d2t) when it means </think>. The WORKING
    # eval remaps HAMPSHIRE_ID->THINK_END_ID on every draft token; the RL rollout dropped this ->
    # draft </think> was mis-treated as normal token -> reasoning never ends -> garbled gen. Restore it.
    HAMPSHIRE_ID = tokenizer.encode(" Hampshire", add_special_tokens=False)[0]
    MAX_COMPRESS_LEN = getattr(args, "max_compress_len", 5)
    MAX_THINK = int(os.environ.get("MAX_THINK_STEPS", str(getattr(args, "max_think_steps", 256))))

    # expand prompts: sequence p*G+g -> prompt p
    seq_prompts = [list(prompt_ids_list[p]) for p in range(P) for _ in range(G)]
    prompt_lens = torch.tensor([len(s) for s in seq_prompts], device=device, dtype=torch.long)
    Lmax = int(prompt_lens.max().item())
    pad_off = Lmax - prompt_lens                                # [B]
    max_tokens = args.max_new_tokens + 8

    # ============================== Prefill ==============================
    logits, aux_full = engine.prefill(seq_prompts, max_tokens=max_tokens)   # [B,V], [B,Lmax,A]
    # argmax when temp<=0 (greedy eval), else sample
    if temperature and temperature > 0:
        current_target_id = Categorical(logits=logits / temperature).sample().unsqueeze(1)  # [B,1]
    else:
        current_target_id = torch.argmax(logits, dim=-1, keepdim=True)  # [B,1]

    # left-padded draft prefill inputs
    A = aux_full.shape[-1]
    draft_ids = torch.zeros(B, Lmax, dtype=torch.long, device=device)
    draft_aux = torch.zeros(B, Lmax, A, dtype=dtype, device=device)
    for b in range(B):
        r = int(prompt_lens[b].item())
        o = int(pad_off[b].item())
        ids_b = seq_prompts[b][1:] + [current_target_id[b, 0].item()]        # eagle shift, len r
        draft_ids[b, o:Lmax] = torch.tensor(ids_b, device=device, dtype=torch.long)
        draft_aux[b, o:Lmax] = aux_full[b, :r]
    prefill_pos = (torch.arange(Lmax, device=device)[None, :] - pad_off[:, None]).clamp(min=0)
    prefill_mask = _prefill_mask(Lmax, pad_off, dtype, device)

    draft_kv = DynamicCache()
    draft_out_hs = draft_model.backbone(
        input_embeds=draft_model.embed_input_ids(draft_ids),
        hidden_states=draft_model.project_hidden_states(draft_aux),
        past_key_values=draft_kv, position_ids=prefill_pos, attention_mask=prefill_mask,
        cache_hidden=None, use_cache=True,
    )
    current_draft_hs = draft_out_hs[:, -1:, :]      # last col = last real token (left-pad -> Lmax-1)
    # reorder left-pad prefill KV -> right-pad FIDraftCache (valid [0,real_len)) for flashinfer
    # GQA flash-decode. Done once (per-b loop, not hot). decode+refine below skip SDPA entirely.
    from fi_draft import build_from_dynamic
    _Lcap = int(os.environ.get("MAX_MODEL_LEN", "4096")) + args.ttt_length + 8
    draft_kv = build_from_dynamic(draft_kv, pad_off, _Lcap)

    history = [[] for _ in range(B)]
    generated_ids = current_target_id.clone()
    is_thinking = torch.ones(B, dtype=torch.bool, device=device)
    is_finished = torch.zeros(B, dtype=torch.bool, device=device)
    think_steps = torch.zeros(B, dtype=torch.long, device=device)
    total_compressed_tokens = torch.zeros(B, dtype=torch.long, device=device)

    _PROF = os.environ.get("ROLLOUT_PROF") == "1"
    _pt = {'draft': 0.0, 'compress': 0.0, 'decode': 0.0, 'refine': 0.0}
    step_data = []   # batched per-step snapshots; history dicts built AFTER the loop (hot path stays per-b-free)
    def _tick():
        if _PROF:
            torch.cuda.synchronize()
            return _time.time()
        return 0.0

    # ====================== autoregressive + speculation ======================
    for _ in range(args.max_new_tokens):
        if is_finished.all():
            break
        _t0 = _tick()

        base_action = current_target_id.clone()
        think_steps += is_thinking.long()

        n_matches = torch.zeros(B, dtype=torch.long, device=device)
        spec_tokens, raw_spec_tokens = [], []
        keep_ks, active_ks = [], []   # collect per-k [B] tensors; ONE .cpu() after the loop (was B*ttt .item())
        think_end_hit = torch.zeros(B, dtype=torch.bool, device=device)  # draft spoke </think> this step
        active_mask = is_thinking & (~is_finished)

        # --- 1. batched K-step draft speculation (left-pad aware) ---
        if active_mask.any():
            temp_draft_kv = draft_kv.clone()   # FIDraftCache deep-clone (speculation must not touch main KV)
            d_hs = current_draft_hs
            for k in range(args.ttt_length):
                if not active_mask.any():
                    break
                _d_logits_raw = draft_model.compute_logits(d_hs)[:, -1, :]
                if draft_temp and draft_temp > 0:
                    raw_d_action = Categorical(logits=_d_logits_raw / draft_temp).sample()
                else:
                    raw_d_action = torch.argmax(_d_logits_raw, dim=-1)
                d_action = draft_model.d2t[raw_d_action] + raw_d_action
                d_action = torch.where(d_action == HAMPSHIRE_ID,
                                       torch.full_like(d_action, THINK_END_ID), d_action)  # match eval
                spec_tokens.append(d_action.unsqueeze(1))
                raw_spec_tokens.append(raw_d_action.unsqueeze(1))

                raw_conf_logit = draft_model.confidence_head(d_hs[:, -1, :]) / gate_temperature
                safe_probs = torch.clamp(torch.sigmoid(raw_conf_logit).squeeze(-1), 1e-5, 1 - 1e-5)
                if os.environ.get('GATE_DETERMINISTIC', '0') == '1':
                    # GATE_LOGIT_THRESHOLD: keep only if conf logit > thr. 0 == old behaviour
                    # (probs>0.5). Raising it makes the gate stricter -> fewer kept tokens ->
                    # MAT toward 1.0 (less compression), to trade compression for accuracy.
                    _gthr = float(os.environ.get('GATE_LOGIT_THRESHOLD', '0'))
                    keep_action = (raw_conf_logit.squeeze(-1) > _gthr).float()
                else:
                    keep_action = Bernoulli(probs=safe_probs).sample().squeeze(-1)

                invalid = d_action >= SPECIAL_TOKEN_MIN
                is_think_end = (d_action == THINK_END_ID)
                was_active = active_mask.clone()
                think_end_hit = think_end_hit | (was_active & is_think_end)
                active_mask = active_mask & (keep_action == 1.0) & (~invalid) & (~is_think_end)
                n_matches += active_mask.long()
                keep_ks.append(keep_action)      # [B]  -> batched to CPU after the loop
                active_ks.append(was_active)     # [B]

                d_embed = draft_model.embed_input_ids(d_action.unsqueeze(1))
                pos = temp_draft_kv.real_len.unsqueeze(1)      # real pos (pre-append); flashinfer masks via last_page_len
                d_hs = draft_model.backbone(
                    input_embeds=d_embed, hidden_states=d_hs, past_key_values=temp_draft_kv,
                    position_ids=pos, attention_mask=None, cache_hidden=None, use_cache=True)

        draft_actions_tensor = torch.cat(spec_tokens, dim=1) if spec_tokens else \
            torch.empty((B, 0), dtype=torch.long, device=device)
        raw_draft_actions_tensor = torch.cat(raw_spec_tokens, dim=1) if raw_spec_tokens else \
            torch.empty((B, 0), dtype=torch.long, device=device)
        total_compressed_tokens += n_matches
        # ONE host sync for all keep/active flags this step (replaces the per-(b,k) .item() calls)
        if keep_ks:
            keep_cpu = torch.stack(keep_ks, 1).cpu().tolist()       # [B][K] float (0.0/1.0)
            active_cpu = torch.stack(active_ks, 1).cpu().tolist()   # [B][K] bool
        else:
            keep_cpu = active_cpu = None

        # --- 2. compressor: per-seq target input embedding (prompt-length independent) ---
        _t1 = _tick(); _pt['draft'] += (_t1 - _t0) if _PROF else 0.0
        input_embed = embed_tokens(current_target_id.squeeze(1)).to(dtype)       # [B,hidden]
        has_comp = (n_matches > 0)
        if bool(has_comp.any()):                                                 # ONE host sync (was B .item())
            nm_c = n_matches.clamp(max=MAX_COMPRESS_LEN - 1)
            compress_ids = torch.zeros((B, MAX_COMPRESS_LEN), dtype=torch.long, device=device)
            compress_mask = torch.zeros((B, MAX_COMPRESS_LEN), dtype=torch.float, device=device)
            compress_ids[:, 0] = current_target_id.squeeze(1)
            compress_mask[:, 0] = has_comp.float()
            W = min(draft_actions_tensor.shape[1], MAX_COMPRESS_LEN - 1)
            if W > 0:
                fill = torch.arange(W, device=device)[None, :] < nm_c[:, None]   # [B,W]
                compress_ids[:, 1:1 + W] = torch.where(fill, draft_actions_tensor[:, :W], 0)
                compress_mask[:, 1:1 + W] = fill.float()
            comp_out = compress_model(embed_tokens(compress_ids).to(dtype), compress_mask)  # [B,1,H]
            input_embed = torch.where(has_comp[:, None], comp_out[:, 0], input_embed)       # keep no-comp rows

        # --- 3. target step on vLLM ---
        _t2 = _tick(); _pt['compress'] += (_t2 - _t1) if _PROF else 0.0
        logits, aux_last = engine.decode_step(input_embed, active_mask=~is_finished)  # [B,V],[B,A]
        _t3 = _tick(); _pt['decode'] += (_t3 - _t2) if _PROF else 0.0
        target_logits = (logits / temperature) if (temperature and temperature > 0) else logits.clone()
        force_end = think_steps >= MAX_THINK
        if force_end.any():
            target_logits[force_end] = -1e4
            target_logits[force_end, THINK_END_ID] = 1e4
        if temperature and temperature > 0:
            next_target_id = Categorical(logits=target_logits).sample().unsqueeze(1)
        else:
            next_target_id = torch.argmax(target_logits, dim=-1, keepdim=True)
        # match eval: draft speculating </think> ENDS thinking. Force-emit </think> so it is recorded
        # in generated_ids AND the record loop flips is_thinking->False (else </think> gets compressed
        # away / never target-output, is_thinking stays True forever -> no answer, no eos).
        _end_now = think_end_hit & is_thinking & (~is_finished)
        if _end_now.any():
            next_target_id = torch.where(_end_now.unsqueeze(1),
                                         torch.full_like(next_target_id, THINK_END_ID), next_target_id)

        # --- 4. draft refine (absorb target last-token aux) ---
        refine_hs = draft_model.project_hidden_states(aux_last.unsqueeze(1))
        refine_pos = draft_kv.real_len.unsqueeze(1)            # real pos (pre-append)
        refine_out_hs = draft_model.backbone(
            input_embeds=draft_model.embed_input_ids(next_target_id), hidden_states=refine_hs,
            past_key_values=draft_kv, position_ids=refine_pos, attention_mask=None,
            cache_hidden=None, use_cache=True)
        current_draft_hs = refine_out_hs[:, -1:, :]
        _t4 = _tick(); _pt['refine'] += (_t4 - _t3) if _PROF else 0.0

        # --- 5. record + update (BATCHED; per-seq history built after the loop) ---
        current_target_id = next_target_id
        generated_ids = torch.cat([generated_ids, current_target_id], dim=1)
        tgt = current_target_id.squeeze(1)
        active_now = ~is_finished                     # seqs that record a step this iter (snapshot BEFORE eos update)
        # keep batched tensor references (no per-b clone in the hot path); is_thinking snapshot BEFORE </think> flip
        step_data.append((base_action, current_target_id, draft_actions_tensor, raw_draft_actions_tensor,
                          is_thinking.clone(), n_matches.clone(), active_now, keep_cpu, active_cpu))
        eos_now = (tgt == tokenizer.eos_token_id) & active_now
        tend_now = (tgt == THINK_END_ID) & active_now
        newly_finished = eos_now.nonzero(as_tuple=True)[0].tolist()
        is_finished = is_finished | eos_now
        is_thinking = is_thinking & (~tend_now)
        if newly_finished:
            engine.finish_seqs(newly_finished)

    # build per-seq history from the batched per-step snapshots (all per-b work is OUT of the hot loop now)
    for (ba, ta, da, ra, ith, nm, act, kc, ac) in step_data:
        ith_l = ith.tolist(); nm_l = nm.tolist(); act_l = act.tolist()
        for b in range(B):
            if not act_l[b]:
                continue
            rec = {"base_action": ba[b:b + 1], "target_action": ta[b:b + 1], "is_thinking": ith_l[b]}
            if ith_l[b]:
                conf_b = [kc[b][k] for k in range(len(kc[b])) if ac[b][k]] if kc is not None else []
                rec.update({"draft_actions": da[b:b + 1], "raw_draft_actions": ra[b:b + 1],
                            "conf_actions": conf_b, "n_matches": nm_l[b]})
            else:
                rec.update({"n_matches": 0})
            history[b].append(rec)

    if _PROF:
        _tot = sum(_pt.values()) + 1e-9
        print(f"[ROLLOUT_PROF] draft={_pt['draft']:.1f}s({_pt['draft']/_tot:.0%}) "
              f"compress={_pt['compress']:.1f}s({_pt['compress']/_tot:.0%}) "
              f"decode={_pt['decode']:.1f}s({_pt['decode']/_tot:.0%}) "
              f"refine={_pt['refine']:.1f}s({_pt['refine']/_tot:.0%}) total={_tot:.1f}s", flush=True)

    engine.finish_all()

    # ============================== package ==============================
    trajectories = []
    for b in range(B):
        eos_pos = (generated_ids[b] == tokenizer.eos_token_id).nonzero()
        end_idx = eos_pos[0].item() if len(eos_pos) > 0 else generated_ids.shape[1]
        full_text = tokenizer.decode(generated_ids[b, :end_idx], skip_special_tokens=False)
        if b < 8 and os.environ.get("ROLLOUT_DUMP", "0") == "1":
            gi = generated_ids[0]
            n_eos = int((gi == tokenizer.eos_token_id).sum().item())
            n_think_end = int((gi == THINK_END_ID).sum().item())
            raw = tokenizer.decode(gi[:end_idx], skip_special_tokens=False)
            print(f"[RAWDUMP] total_gen={gi.shape[0]} end_idx={end_idx} n_eos={n_eos} n_think_end={n_think_end}", flush=True)
            print(f"[RAWDUMP] first20_ids={gi[:20].tolist()}", flush=True)
            print(f"[RAWDUMP] last20_ids={gi[-20:].tolist()}", flush=True)
            print(f"[RAWDUMP] decode_head={raw[:400]!r}", flush=True)
            print(f"[RAWDUMP] decode_tail={raw[-400:]!r}", flush=True)
            _ansd = full_text.split("</think>")[-1]
            print(f"[ANSDUMP] b={b} terminated={len(eos_pos)>0} steps={end_idx-1} has_think={'</think>' in full_text} ans={_ansd[:180]!r}", flush=True)
        ans_str = full_text.split("</think>")[-1].replace("<|eot_id|>", "") if "</think>" in full_text else full_text
        trajectories.append({
            "history": history[b][:end_idx - 1],
            "ans_str": ans_str,
            "steps": end_idx - 1,
            "prefill_target_action": generated_ids[b, 0].item(),
            "compressed_tokens": total_compressed_tokens[b].item(),
            "think_steps": int(think_steps[b].item()),
        })
    return trajectories
