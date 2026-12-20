"""Teacher soft-label generation for the mix (dynamic k) stage2.

Mirrors eval/eval_union_hf_batch.py's MIX_K1_MODE path exactly:
  * dice over k_choices with k_weights (default 1,2,3 @ 1:2:2), seeded per (set_id, problem)
  * encoder text = prefix + <think> + [seg + <compress>] for EVERY segment (k=1 included) + </think>
  * compress-position hidden state -> RoutedLMHead(k) -> top-K -> (probs, indices)
  * k1_mode=explicit: k=1 segments are explicit tokens on the main track -> no soft label stored
    k1_mode=latent  : every segment (k=1 via the bare head) gets a soft label

Each row is saved as a 3-tuple (probs[m,K] bf16, indices[m,K] int64, ks[n_segs] int16); ks is the
segment layout (sum(ks) == #cot tokens) that stage2 needs to rebuild the main track.
Files are named batch_<global_start>_<global_end>.pt so shards need no merge step.
"""
import os, sys, json, zlib, random, argparse, time

_cur = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _cur)

import torch
import torch.nn.functional as F
from tqdm import tqdm

from src.modeling.modeling_stage1 import LatentSFTStage1Union
import src.stage1.data_mixed as dm


def read_jsonl(p):
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def right_pad_2d(seqs, fill, dtype=torch.long):
    m = max(len(s) for s in seqs)
    return torch.tensor([s + [fill] * (m - len(s)) for s in seqs], dtype=dtype)


def build_latent_token_induction_mask(input_ids, special_token_ids, pad_token_id, dtype):
    B, T = input_ids.shape
    dev = input_ids.device
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev)).unsqueeze(0).expand(B, -1, -1)
    is_special = torch.isin(input_ids, torch.tensor(special_token_ids, device=dev))
    row_gt_col = torch.arange(T, device=dev).view(-1, 1) > torch.arange(T, device=dev).view(1, -1)
    forbid = is_special.unsqueeze(1) & row_gt_col.unsqueeze(0)
    not_pad = input_ids != pad_token_id
    pad_ok = not_pad.unsqueeze(-1) & not_pad.unsqueeze(-2)
    keep = (causal & ~forbid & pad_ok).unsqueeze(1)
    add = torch.zeros_like(keep, dtype=dtype)
    return add.masked_fill(~keep, torch.finfo(dtype).min)


def load_ks_dir(ks_path):
    """oracle_k_labels_dice.py 的输出: ks_<start>_<end>.pt (list of int tensors) -> {global_row: [k...]}"""
    table = {}
    for fn in sorted(os.listdir(ks_path)):
        if not (fn.startswith("ks_") and fn.endswith(".pt")):
            continue
        a = int(fn[3:-3].split("_")[0])
        chunk = torch.load(os.path.join(ks_path, fn), map_location="cpu", weights_only=True)
        for i, t in enumerate(chunk):
            table[a + i] = [int(x) for x in t.tolist()]
    return table


def prepare(ex, model, encoder_path, set_id, k_choices, k_weights, ks_override=None):
    # prompt 模板必须和 stage1 训练侧(src/stage1/data.py)逐字一致,
    # 否则 teacher 看到的前缀和学生训练时不同,soft label 整体偏移。
    _p = encoder_path.lower()
    if "qwen" in _p:
        messages = [
            {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
            {"role": "user", "content": ex["problem"]},
        ]
        cot_prefix = model.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
    elif "llama" in _p:
        cot_prefix = (f"<|start_header_id|>user<|end_header_id|>\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.\n{ex['problem']}<|eot_id|>"
                      "<|start_header_id|>assistant<|end_header_id|>\n\n")
    else:
        raise ValueError(f"prompt template not wired for {encoder_path}")
    cot = ex["cot"] if "cot" in ex else ex["solution"]
    if cot.startswith("<think>"):
        cot = cot[len("<think>"):]
    if cot.endswith("</think>"):
        cot = cot[:-len("</think>")]
    tok = model.tokenizer
    pre_ids = tok(cot_prefix, truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)["input_ids"]
    cot_ids = tok(cot, truncation=False, padding=False, return_attention_mask=False, add_special_tokens=False)["input_ids"]
    if ks_override is not None:
        # oracle(内容相关)布局: 按给定段长精确切分 CoT, 取代 dice 随机切分
        assert sum(ks_override) == len(cot_ids), f"oracle ks sum {sum(ks_override)} != cot tokens {len(cot_ids)}"
        segs, off = [], 0
        for k in ks_override:
            segs.append(cot_ids[off:off + k]); off += k
    else:
        rng = random.Random(zlib.crc32(f"{set_id}:{ex['problem']}".encode("utf-8")))
        segs = dm.split_segments_weighted(cot_ids, k_choices, k_weights, rng=rng)
    suffix, n_segs = dm.build_encoder_cot_allsegs(segs, model.compress_token_id)
    ids = pre_ids + model.latent_token_ids[0] + suffix + model.latent_token_ids[1]
    ks = [len(s) for s in segs]
    assert sum(ks) == len(cot_ids) and n_segs == len(ks)
    return ids, ks, cot_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder_model_path", required=True)
    ap.add_argument("--decoder_model_path", required=True)
    ap.add_argument("--lora_path", required=True, help="union checkpoint-N/lora_adapter (contains routed_head.pt)")
    ap.add_argument("--save_path", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--set_id", type=int, default=0, help="dice set id; seeds the layout per (set_id, problem)")
    ap.add_argument("--global_offset", type=int, default=0, help="row index of data_path[0] in the full training set")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--k_choices", default="1,2,3")
    ap.add_argument("--k_weights", default="1,2,2")
    ap.add_argument("--ks_path", default=None, help="oracle_k 输出目录; 用内容相关布局取代 dice")
    ap.add_argument("--k1_mode", default="explicit", choices=["explicit", "latent"])
    ap.add_argument("--expert_ks", default="2,3")
    ap.add_argument("--lora_rank", type=int, default=64)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--chunk_size", type=int, default=1000)
    ap.add_argument("--spot_check", type=int, default=2)
    args = ap.parse_args()
    ks_table = load_ks_dir(args.ks_path) if args.ks_path else None

    k_choices = tuple(int(x) for x in args.k_choices.split(","))
    k_weights = tuple(float(x) for x in args.k_weights.split(","))
    expert_ks = tuple(int(x) for x in args.expert_ks.split(","))
    device = torch.device("cuda:0")

    rh = os.path.join(args.lora_path, "routed_head.pt")
    assert os.path.exists(rh), f"missing {rh}"
    model = LatentSFTStage1Union(encoder_name_or_path=args.encoder_model_path,
                                 decoder_name_or_path=args.decoder_model_path,
                                 lora_path=args.lora_path, lora_tune=True, bfloat16=True,
                                 use_flash_attention_2=False, training=False,
                                 lora_rank=args.lora_rank, routed_head_path=rh,
                                 expert_ks=expert_ks).to(device)
    model.eval()
    assert getattr(model, "routed_lm_head", None) is not None, "routed head not loaded"
    print(f"[gen-mix] routed head from {rh} experts={model.routed_lm_head.expert_ks} k1_mode={args.k1_mode} "
          f"k_choices={k_choices} k_weights={k_weights} set_id={args.set_id}", flush=True)

    pad_id = model.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = model.tokenizer.eos_token_id

    data = read_jsonl(args.data_path)
    data = data[args.start:] if args.limit < 0 else data[args.start:args.start + args.limit]
    base = args.global_offset + args.start
    print(f"[gen-mix] rows={len(data)} global range [{base}, {base + len(data)})", flush=True)

    rows, t0 = [], time.time()
    n_lat, n_seg, n_k1, n_cot = 0, 0, 0, 0
    Wr = model.routed_lm_head.weight
    with torch.no_grad():
        for s in tqdm(range(0, len(data), args.batch_size), desc="gen"):
            batch = data[s:s + args.batch_size]
            prepped = [prepare(ex, model, args.encoder_model_path, args.set_id, k_choices, k_weights,
                               ks_override=(ks_table[base + s + j] if ks_table is not None else None))
                       for j, ex in enumerate(batch)]
            cot_t = right_pad_2d([p[0] for p in prepped], pad_id).to(device)
            mask = build_latent_token_induction_mask(cot_t, [model.compress_token_id], pad_id, torch.bfloat16)
            h = model._compress(cot_t, mask)
            cmask = cot_t == model.compress_token_id
            for b, (ids, ks, cot_ids) in enumerate(prepped):
                idx = cmask[b].nonzero(as_tuple=False).squeeze(-1)
                kt = torch.tensor(ks, dtype=torch.long, device=device)
                assert idx.numel() == kt.numel(), f"row {base + s + b}: compress {idx.numel()} != segs {kt.numel()}"
                if args.k1_mode == "explicit":
                    keep = kt >= 2
                    idx, kt = idx[keep], kt[keep]
                if idx.numel() > 0:
                    logits = model.routed_lm_head(h[b, idx].to(dtype=Wr.dtype), kt)
                    tl, ti = torch.topk(logits, k=args.topk, dim=-1)
                    tp = torch.softmax(tl.float(), dim=-1).to(Wr.dtype)
                else:
                    tp = torch.zeros(0, args.topk, dtype=Wr.dtype)
                    ti = torch.zeros(0, args.topk, dtype=torch.long)
                rows.append((tp.cpu().clone(), ti.cpu().clone(), torch.tensor(ks, dtype=torch.int16)))
                n_lat += int(idx.numel()); n_seg += len(ks); n_k1 += sum(1 for k in ks if k == 1); n_cot += len(cot_ids)

    os.makedirs(args.save_path, exist_ok=True)
    for i in range(0, len(rows), args.chunk_size):
        chunk = rows[i:i + args.chunk_size]
        torch.save(chunk, os.path.join(args.save_path, f"batch_{base + i}_{base + i + len(chunk)}.pt"))
    el = time.time() - t0
    N = max(len(rows), 1)
    print(f"[gen-mix] done rows={len(rows)} files={(len(rows) + args.chunk_size - 1) // args.chunk_size} "
          f"elapsed={el:.0f}s ({el / N * 1000:.1f} ms/row)", flush=True)
    print(f"[gen-mix] per row: cot_tokens={n_cot / N:.2f} segs={n_seg / N:.2f} k1_segs={n_k1 / N:.2f} "
          f"soft_labels={n_lat / N:.2f}  k1_frac={n_k1 / max(n_seg, 1):.3f}", flush=True)

    tok = model.tokenizer
    for r in range(min(args.spot_check, len(rows))):
        ex = data[r]
        _, ks, cot_ids = prepare(ex, model, args.encoder_model_path, args.set_id, k_choices, k_weights,
                                 ks_override=(ks_table[base + r] if ks_table is not None else None))
        tp, ti, ks_t = rows[r]
        assert ks_t.tolist() == ks
        print(f"--- spot row {base + r}: ks={ks}  stored latents={tp.shape[0]}")
        off, li = 0, 0
        for k in ks:
            seg_txt = tok.decode(cot_ids[off:off + k])
            if k >= 2 or args.k1_mode == "latent":
                top3 = [(tok.decode([int(ti[li, j])]), round(float(tp[li, j]), 3)) for j in range(3)]
                print(f"    seg k={k} {seg_txt!r:20s} -> latent top3 {top3}")
                li += 1
            else:
                print(f"    seg k={k} {seg_txt!r:20s} -> explicit token")
            off += k
        assert li == tp.shape[0]


if __name__ == "__main__":
    main()
