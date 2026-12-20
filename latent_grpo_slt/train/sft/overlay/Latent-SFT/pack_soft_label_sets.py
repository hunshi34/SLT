"""Pack each dice set (soft_label_mix1/set_XX/batch_*.pt, rows of (probs, indices, ks)) into one
flat file soft_label_mix1/packed/set_XX.pt and verify the layout against the training jsonl:
for every row, sum(ks) must equal the tokenized CoT length (same tokenizer / same <think> stripping
as stage2's tokenize_mix) and #latents must equal #(k>=2) segments."""
import argparse, glob, json, os, re, sys, time
import torch
from transformers import AutoTokenizer


def start_idx(f):
    return int(re.search(r"batch_(\d+)_(\d+)\.pt$", f).group(1))


def strip_think(c):
    if c.startswith("<think>"): c = c[len("<think>"):]
    if c.endswith("</think>"): c = c[:-len("</think>")]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--data_path", required=True)
    ap.add_argument("--tokenizer_path", required=True)
    ap.add_argument("--sets", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--topk", type=int, default=10)
    a = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.tokenizer_path)
    cots = []
    with open(a.data_path, "r", encoding="utf-8") as f:
        for l in f:
            if l.strip():
                ex = json.loads(l)
                cots.append(strip_think(ex["cot"] if "cot" in ex else ex["solution"]))
    N = len(cots)
    lens = []
    B = 4096
    for i in range(0, N, B):
        enc = tok(cots[i:i + B], add_special_tokens=False, return_attention_mask=False, truncation=False, padding=False)["input_ids"]
        lens.extend(len(x) for x in enc)
    lens = torch.tensor(lens, dtype=torch.long)
    print(f"[pack] rows={N} tokenized in {time.time() - t0:.0f}s mean_cot_tokens={lens.float().mean():.2f}", flush=True)

    os.makedirs(os.path.join(a.root, "packed"), exist_ok=True)
    for s in [int(x) for x in a.sets.split(",")]:
        t1 = time.time()
        files = sorted(glob.glob(os.path.join(a.root, f"set_{s:02d}", "batch_*.pt")), key=start_idx)
        probs_l, idx_l, ks_l, m_off, k_off = [], [], [], [0], [0]
        n_rows = 0
        for fpath in files:
            chunk = torch.load(fpath, map_location="cpu", weights_only=True)
            for p, i, k in chunk:
                assert p.shape == i.shape and p.shape[1] == a.topk and p.dtype == torch.bfloat16
                assert k.dtype == torch.int16 and p.shape[0] in (int((k >= 2).sum()), k.numel())  # explicit 或 k1_mode=latent
                probs_l.append(p); idx_l.append(i.to(torch.int32)); ks_l.append(k)
                m_off.append(m_off[-1] + p.shape[0]); k_off.append(k_off[-1] + k.numel())
                n_rows += 1
        assert n_rows == N, f"set {s}: rows {n_rows} != {N}"
        ks_all = torch.cat(ks_l, 0)
        k_off_t = torch.tensor(k_off, dtype=torch.long)
        seg_sum = torch.zeros(N, dtype=torch.long)
        seg_sum.index_add_(0, torch.repeat_interleave(torch.arange(N), (k_off_t[1:] - k_off_t[:-1])), ks_all.long())
        bad = (seg_sum != lens).nonzero(as_tuple=True)[0]
        assert bad.numel() == 0, f"set {s}: {bad.numel()} rows with sum(ks) != cot tokens, first {bad[:5].tolist()}"
        packed = {"probs": torch.cat(probs_l, 0), "indices": torch.cat(idx_l, 0), "ks": ks_all,
                  "m_off": torch.tensor(m_off, dtype=torch.long), "k_off": k_off_t}
        out = os.path.join(a.root, "packed", f"set_{s:02d}.pt")
        torch.save(packed, out)
        print(f"[pack] set_{s:02d}: files={len(files)} rows={N} latents={packed['probs'].shape[0]} segs={ks_all.numel()} "
              f"k1_frac={(ks_all == 1).float().mean():.3f} -> {out} ({os.path.getsize(out) / 1e6:.0f} MB) in {time.time() - t1:.0f}s", flush=True)
    print(f"[pack] ALL_OK total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
