"""Student-side local oracle for the k-gate (mix line).

The teacher-side continuation oracle (oracle_k_labels.py) turned out flat and confounded: the stage1
decoder is better calibrated on compressed than on all-explicit context, |delta| < 0.03 nats for 80% of
positions. What actually costs accuracy at inference is the STUDENT's own output: its expert-k latent
(top-10 mixture of its own logits) or its greedy explicit token, and how well the model continues after
consuming it. So the oracle simulates exactly that, locally, on a frozen stage2 student:

  at every segment boundary p of a teacher-forced dice layout (prefix = main track with the teacher's
  soft-label embeddings, in-distribution for the student), for every candidate k in {1,2,3} that fits:
      branch input  e_k = embed(argmax bare logits at p)                 (k = 1, the student's token)
                    e_k = sum_topK softmax(expert_k logits at p) * E     (k >= 2, the student's latent)
      score_k = mean CE of the ground-truth continuation after the branch:
                    t_{i+k}   predicted from e_k            (</think> if the segment ends the CoT)
                    t_{i+k+1} predicted from t_{i+k}        (if it exists)
  Same target type for every k; the only thing that differs is what the student produced.
  k* = argmin_k  score_k + lambda * cost_k,  cost = (1, 0.5, 0) for k = (1, 2, 3); lambda is the
  compression knob (calibrated later on the stored scores, no re-run needed).

Stores, per row: gate positions, segment starts, the three scores and the boundary hidden states h_p
(so a gate head can be trained post hoc on the frozen student). Files: <save_path>/loc_<start>_<end>.pt
"""
import os, sys, json, argparse, time, types

_cur = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _cur)

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from src.modeling.routed_head import RoutedLMHead
from src.modeling.modeling_stage2 import weighted_embedding_from_topk
from src.stage2.data_mix import Stage2MixDataset, tokenize_mix
from generate_soft_label_mix import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student_hf", required=True, help="merged hf dir of the stage2 student (e.g. checkpoint-60240/hf)")
    ap.add_argument("--routed_head", required=True, help="checkpoint-60240/lora_adapter/routed_head.pt")
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--soft_label_root", required=True, help="dir with packed/set_XX.pt (dice layouts, prefix)")
    ap.add_argument("--set_id", type=int, default=0)
    ap.add_argument("--save_path", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=-1)
    ap.add_argument("--expert_ks", default="2,3")
    ap.add_argument("--lora_rank", type=int, default=64)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--batch_rows", type=int, default=8)
    ap.add_argument("--chunk_size", type=int, default=1000)
    args = ap.parse_args()
    device = torch.device("cuda:0")
    expert_ks = tuple(int(x) for x in args.expert_ks.split(","))

    model = AutoModelForCausalLM.from_pretrained(args.student_hf, torch_dtype=torch.bfloat16, use_cache=False).to(device).eval()
    tok = AutoTokenizer.from_pretrained(args.student_hf)
    embed = model.model.embed_tokens
    W = embed.weight.detach()
    routed = RoutedLMHead(W, expert_ks=expert_ks, r=args.lora_rank, alpha=2 * args.lora_rank).to(device)
    missing, unexpected = routed.load_state_dict(torch.load(args.routed_head, map_location="cpu", weights_only=True), strict=False)
    assert not unexpected, unexpected
    routed.eval()
    lt = tok(["<think>", "</think>"], add_special_tokens=False)["input_ids"]
    stop_id = lt[1][0]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    print(f"[loc] student={args.student_hf} experts={expert_ks} stop_id={stop_id}", flush=True)

    # data + dice layout (set_id) via the stage2 tokenizer; a light stand-in for the model object it expects
    stub = types.SimpleNamespace(tokenizer=tok, latent_model_path=args.student_hf, latent_token_ids=lt)
    ds = Stage2MixDataset(args.data_path, args.soft_label_root, n_sets=1, model=stub, add_gumbel_noise=False, set_ids=[args.set_id])
    N = len(ds.data)
    end = N if args.limit < 0 else min(N, args.start + args.limit)
    rows_idx = list(range(args.start, end))
    print(f"[loc] rows [{args.start}, {end}) of {N}", flush=True)

    out_rows, t0 = [], time.time()
    n_cand = {1: 0, 2: 0, 3: 0}
    with torch.no_grad():
        for s in tqdm(range(0, len(rows_idx), args.batch_rows), desc="loc"):
            idxs = rows_idx[s:s + args.batch_rows]
            items = []
            for idx in idxs:
                probs, indices, ks = ds._get(0, idx)
                it = tokenize_mix(ds.data[idx], stub, probs, indices, ks, idx)
                it["ks"] = ks; it["idx"] = idx
                cot = ds.data[idx]["cot"] if "cot" in ds.data[idx] else ds.data[idx]["solution"]
                cot = cot[len("<think>"):] if cot.startswith("<think>") else cot
                cot = cot[:-len("</think>")] if cot.endswith("</think>") else cot
                it["cot_ids"] = tok(cot, add_special_tokens=False, return_attention_mask=False)["input_ids"]
                items.append(it)
            # --- prefix forward: teacher-forced dice layout, teacher latents in the slots ---
            T = max(len(it["input_ids"]) for it in items)
            ids = torch.full((len(items), T), pad_id, dtype=torch.long)
            am = torch.zeros((len(items), T), dtype=torch.long)
            for b, it in enumerate(items):
                x = torch.tensor(it["input_ids"], dtype=torch.long)
                ids[b, :len(x)] = x.masked_fill(x == -100, pad_id); am[b, :len(x)] = 1
            ids, am = ids.to(device), am.to(device)
            emb = embed(ids)
            for b, it in enumerate(items):
                if len(it["latent_pos"]) > 0:
                    x = weighted_embedding_from_topk(it["latent_probs"].to(device), it["latent_indices"].to(device), embed).to(emb.dtype)
                    emb[b, torch.as_tensor(it["latent_pos"], device=device)] = x
            # prefix forward: 逐行带 KV cache。原写法对每个候选都把 prefix[:p+1] 重新 forward
            # 一遍 —— 一行有 ~1400 个 boundary x 3 个 k = 4100 个候选, 每个候选重算平均 2000 个
            # token 的 28 层, 所以一个 batch_rows=8 的 it 要 600 s。prefix 在 causal 下与候选无关,
            # 整行 forward 一次拿到的 K/V 与 "只 forward 到 p+1" 得到的前 p+1 个 K/V 逐元素相同,
            # 所以候选只需要在 cache 上多推 1~2 个 token。数值同一条路径, 不是近似。
            cand_chunk = int(os.environ.get("LOC_CAND_CHUNK", "64"))
            hdim = W.shape[1]
            # prefix 仍按原版一次 batch forward(逐行 forward 会换 GEMM tile, bf16 下 h 能差到 4.5,
            # 进而让 argmin 翻 2.8%)。只是多要一份 K/V, 按行切出来给候选用。
            ob = model.model(inputs_embeds=emb, attention_mask=am, use_cache=True)
            H = ob.last_hidden_state                            # [B, T, h] post-norm, 同原版
            _pkv = ob.past_key_values
            kv_all = [(l.keys, l.values) for l in _pkv.layers] if hasattr(_pkv, "layers") else list(zip(_pkv.key_cache, _pkv.value_cache))   # transformers 5 / 4.51
            for b, it in enumerate(items):
                hb = H[b]
                kv = [(k[b:b + 1], v[b:b + 1]) for k, v in kv_all]
                ks, cot_ids, n = it["ks"], it["cot_ids"], len(it["cot_ids"])
                gpos = it["gate_pos"]
                starts, off = [], 0
                for k in ks:
                    starts.append(off); off += k
                # --- 候选清单 + 批量算 e_k(原来每个候选一次 [1,1536]x[152064,1536] 的小 matmul) ---
                sel = []          # (j, k, p, tail)
                for j, p in enumerate(gpos):
                    i = starts[j]
                    for k in (1, 2, 3):
                        if i + k > n:
                            continue
                        c0 = cot_ids[i + k] if i + k < n else stop_id
                        c1 = cot_ids[i + k + 1] if i + k + 1 < n else None
                        sel.append((j, k, p, [c0] + ([c1] if c1 is not None else [])))
                        n_cand[k] += 1
                if not sel:
                    out_rows.append(dict(idx=it["idx"], gate_pos=gpos, starts=starts, ks=ks, n=n, scores={},
                                         h=hb[gpos].to(torch.bfloat16).cpu()))
                    del kv
                    continue
                EK = torch.empty((len(sel), hdim), dtype=emb.dtype, device=device)
                for c in range(0, len(sel), 1024):
                    sub = sel[c:c + 1024]
                    hs = hb[torch.as_tensor([t[2] for t in sub], device=device)].to(W.dtype)
                    kk = torch.as_tensor([t[1] for t in sub], device=device)
                    lg = routed(hs, kk)                          # k=1 分支就是 bare head F.linear(h, W)
                    is1 = (kk == 1)
                    tl, ti = torch.topk(lg, k=args.topk, dim=-1)
                    tp = torch.softmax(tl.float(), dim=-1).to(W.dtype)
                    e = (F.embedding(ti, W) * tp.unsqueeze(-1)).sum(dim=1)
                    if bool(is1.any()):
                        e[is1] = embed(lg[is1].argmax(dim=-1)).to(e.dtype)
                    EK[c:c + len(sub)] = e.to(emb.dtype)
                    del lg, tl, ti, tp, e
                # --- 候选 forward: 在 cache 上推 1~2 个 token ---
                scores = {}
                for c in range(0, len(sel), cand_chunk):
                    sub = sel[c:c + cand_chunk]
                    M = len(sub)
                    pmax = max(t[2] for t in sub)                # gpos 递增, 块内前缀只需到 pmax
                    Lnew = max(len(t[3]) for t in sub)
                    X = torch.zeros((M, Lnew, hdim), dtype=emb.dtype, device=device)
                    A = torch.zeros((M, pmax + 1 + Lnew), dtype=torch.long, device=device)
                    POS = torch.zeros((M, Lnew), dtype=torch.long, device=device)
                    for q, (j, k, p, tail) in enumerate(sub):
                        X[q, 0] = EK[c + q]
                        if len(tail) > 1:
                            X[q, 1] = embed(torch.as_tensor([tail[0]], device=device))[0].to(emb.dtype)
                        A[q, :p + 1] = 1
                        A[q, pmax + 1:pmax + 1 + len(tail)] = 1
                        for h_i in range(Lnew):
                            POS[q, h_i] = p + 1 + h_i
                    cache = DynamicCache()
                    for li, (kt, vt) in enumerate(kv):
                        cache.update(kt[:, :, :pmax + 1, :].expand(M, -1, -1, -1).contiguous(),
                                     vt[:, :, :pmax + 1, :].expand(M, -1, -1, -1).contiguous(), li)
                    hn = model.model(inputs_embeds=X, attention_mask=A, position_ids=POS,
                                     past_key_values=cache, use_cache=True).last_hidden_state   # [M, Lnew, h]
                    qs, hs_i, tg = [], [], []
                    for q, (j, k, p, tail) in enumerate(sub):
                        for h_i, tgt in enumerate(tail):
                            qs.append(q); hs_i.append(h_i); tg.append(tgt)
                    h_sel = hn[torch.as_tensor(qs, device=device), torch.as_tensor(hs_i, device=device)]
                    # 这个 student 的 lm_head 与 embed_tokens 不共享(tie_word_embeddings=False,
                    # max|W - lm_head.W| = 1.91), 打分必须走真正的 lm_head —— 用 W 会把 CE 从 3.25
                    # 抬到 27.0。RoutedLMHead 的 base 仍用 W: routed_head.pt 的 LoRA 就是在 W 上训的。
                    lg2 = model.lm_head(h_sel).float()
                    ces = F.cross_entropy(lg2, torch.as_tensor(tg, device=device), reduction="none").tolist()
                    acc = {}
                    for m, q in enumerate(qs):
                        acc.setdefault(q, []).append(ces[m])
                    for q, (j, k, p, tail) in enumerate(sub):
                        scores.setdefault(j, {})[k] = sum(acc[q]) / len(acc[q])
                    del cache, hn, h_sel, lg2, X, A, POS
                out_rows.append(dict(idx=it["idx"], gate_pos=gpos, starts=starts, ks=ks, n=n, scores=scores,
                                     h=hb[gpos].to(torch.bfloat16).cpu()))
                del kv, hb, EK

    os.makedirs(args.save_path, exist_ok=True)
    for i in range(0, len(out_rows), args.chunk_size):
        chunk = out_rows[i:i + args.chunk_size]
        a = chunk[0]["idx"]; z = chunk[-1]["idx"] + 1
        torch.save(chunk, os.path.join(args.save_path, f"loc_{a}_{z}.pt"))
    el = time.time() - t0
    print(f"[loc] done rows={len(out_rows)} elapsed={el:.0f}s ({el / max(len(out_rows), 1) * 1000:.0f} ms/row) candidates={n_cand}", flush=True)
    # quick look: score distribution per k and how often each k is the argmin without any length cost
    import collections
    agg = collections.defaultdict(list); win = collections.Counter(); tot = 0
    for r in out_rows:
        for j, sc in r["scores"].items():
            for k, v in sc.items():
                agg[k].append(v)
            if len(sc) == 3:
                win[min(sc, key=sc.get)] += 1; tot += 1
    for k in sorted(agg):
        t = torch.tensor(agg[k]); q = torch.quantile(t, torch.tensor([0.25, 0.5, 0.75]))
        print(f"  score k={k}: n={t.numel()} mean={t.mean():.3f} q25/50/75={[round(x, 3) for x in q.tolist()]}", flush=True)
    if tot:
        print(f"  argmin (no length cost) among boundaries with all 3 candidates: " + " ".join(f"k{k}={win[k] / tot:.3f}" for k in (1, 2, 3)), flush=True)
    d21 = torch.tensor([sc[2] - sc[1] for r in out_rows for sc in r["scores"].values() if 1 in sc and 2 in sc])
    d31 = torch.tensor([sc[3] - sc[1] for r in out_rows for sc in r["scores"].values() if 1 in sc and 3 in sc])
    for name, d in (("score2-score1", d21), ("score3-score1", d31)):
        if d.numel():
            q = torch.quantile(d, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
            print(f"  {name}: mean={d.mean():.3f} q10/25/50/75/90={[round(x, 3) for x in q.tolist()]}", flush=True)


if __name__ == "__main__":
    main()
