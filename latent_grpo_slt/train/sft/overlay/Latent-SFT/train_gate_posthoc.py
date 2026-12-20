"""Post-hoc k-gate on a frozen stage2 student, from oracle_student_local.py outputs.

Labels: k* = argmin_k score_k + lambda * cost_k  (cost = 1, 0.5, 0 for k = 1, 2, 3); lambda is chosen so
that the mean k of the labels hits --target_mean_k (a compression budget, like a capacity factor).
Features: the boundary hidden states h_p stored by the oracle (the student's lm_head input at the
deciding position). Model: GateHead (same class the stage2 student and the eval script use).
Rows are split 90/10 by row index for a held-out accuracy check against the majority-class baseline.
Writes <out_dir>/gate_head.pt (loadable by eval_latent_model_mix_hf_batch.py via GATE_HEAD_PATH).
"""
import os, sys, glob, argparse, math, random

_cur = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _cur)

import torch
import torch.nn.functional as F
from src.modeling.modeling_stage2_mix import GateHead

COST = {1: 1.0, 2: 0.5, 3: 0.0}


def labels_for_lambda(rows, lam):
    H, Y = [], []
    for r in rows:
        for j, sc in r["scores"].items():
            if 1 not in sc:
                continue
            k = min(sc, key=lambda kk: sc[kk] + lam * COST[kk])
            H.append(r["h"][j]); Y.append(k)
    return H, Y


def mean_k(Y):
    return sum(Y) / max(len(Y), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loc_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--target_mean_k", type=float, default=2.2)
    ap.add_argument("--lam", type=float, default=None, help="skip the calibration and use this lambda")
    ap.add_argument("--gate_hidden", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); random.seed(args.seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    rows = []
    for f in sorted(glob.glob(os.path.join(args.loc_dir, "loc_*.pt"))):
        rows.extend(torch.load(f, map_location="cpu", weights_only=False))
    rows = [r for r in rows if r["scores"]]
    print(f"[gate] rows={len(rows)} boundaries={sum(len(r['scores']) for r in rows)}", flush=True)

    # score statistics on this (held-out) data
    for k in (1, 2, 3):
        t = torch.tensor([sc[k] for r in rows for sc in r["scores"].values() if k in sc])
        q = torch.quantile(t, torch.tensor([0.25, 0.5, 0.75, 0.9]))
        print(f"  score k={k}: n={t.numel()} mean={t.mean():.3f} q25/50/75/90={[round(x, 3) for x in q.tolist()]}", flush=True)
    for a, b in ((2, 1), (3, 1), (3, 2)):
        d = torch.tensor([sc[a] - sc[b] for r in rows for sc in r["scores"].values() if a in sc and b in sc])
        if d.numel():
            q = torch.quantile(d, torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9]))
            print(f"  score{a}-score{b}: mean={d.mean():.3f} q10/25/50/75/90={[round(x, 3) for x in q.tolist()]}  frac>0.1={float((d > 0.1).float().mean()):.3f} frac<-0.1={float((d < -0.1).float().mean()):.3f}", flush=True)

    # lambda calibration
    if args.lam is None:
        print("[gate] lambda grid -> mean k / label fractions", flush=True)
        best, best_gap = None, 1e9
        for lam in [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]:
            _, Y = labels_for_lambda(rows, lam)
            mk = mean_k(Y); n = len(Y)
            fr = {k: Y.count(k) / n for k in (1, 2, 3)}
            print(f"  lam={lam:5.2f} mean_k={mk:.3f} k1={fr[1]:.3f} k2={fr[2]:.3f} k3={fr[3]:.3f}", flush=True)
            if abs(mk - args.target_mean_k) < best_gap:
                best, best_gap = lam, abs(mk - args.target_mean_k)
        lam = best
        print(f"[gate] chosen lambda={lam} (target mean k {args.target_mean_k})", flush=True)
    else:
        lam = args.lam

    # split by row, build tensors
    idx = list(range(len(rows))); random.shuffle(idx)
    n_val = max(1, len(idx) // 10)
    val_rows = [rows[i] for i in idx[:n_val]]; tr_rows = [rows[i] for i in idx[n_val:]]
    Htr, Ytr = labels_for_lambda(tr_rows, lam); Hva, Yva = labels_for_lambda(val_rows, lam)
    gate = GateHead(Htr[0].shape[-1], classes=(1, 2, 3), gate_hidden=args.gate_hidden, dtype=torch.float32).to(dev)
    Xtr = torch.stack(Htr).float().to(dev); ytr = gate.labels_from_k(Ytr, dev)
    Xva = torch.stack(Hva).float().to(dev); yva = gate.labels_from_k(Yva, dev)
    maj = max(set(Ytr), key=Ytr.count); maj_acc = Yva.count(maj) / len(Yva)
    print(f"[gate] train={len(Ytr)} val={len(Yva)} label mean_k train={mean_k(Ytr):.3f} val={mean_k(Yva):.3f} majority={maj} baseline_acc={maj_acc:.3f}", flush=True)

    opt = torch.optim.AdamW(gate.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(ytr) / args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    for ep in range(args.epochs):
        gate.train(); perm = torch.randperm(len(ytr), device=dev); tot = 0.0
        for s in range(0, len(ytr), args.batch):
            b = perm[s:s + args.batch]
            loss = F.cross_entropy(gate(Xtr[b]), ytr[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        gate.eval()
        with torch.no_grad():
            lv = gate(Xva); va_loss = F.cross_entropy(lv, yva).item(); va_acc = (lv.argmax(-1) == yva).float().mean().item()
            pred_k = torch.tensor([gate.classes[i] for i in lv.argmax(-1).tolist()], dtype=torch.float)
            conf = torch.zeros(3, 3, dtype=torch.long)
            for p, t in zip(lv.argmax(-1).tolist(), yva.tolist()):
                conf[t, p] += 1
        print(f"  ep {ep + 1:2d} train_loss={tot / len(ytr):.4f} val_loss={va_loss:.4f} val_acc={va_acc:.3f} pred_mean_k={pred_k.mean():.3f} "
              f"confusion(rows=true k1..3, cols=pred)={conf.tolist()}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    sd = {k: v.to(torch.bfloat16) for k, v in gate.state_dict().items()}
    torch.save(sd, os.path.join(args.out_dir, "gate_head.pt"))
    with open(os.path.join(args.out_dir, "gate_meta.txt"), "w") as f:
        f.write(f"lambda={lam} target_mean_k={args.target_mean_k} rows={len(rows)} train={len(Ytr)} val={len(Yva)} val_acc={va_acc:.4f} baseline={maj_acc:.4f}\n")
    print(f"[gate] saved {os.path.join(args.out_dir, 'gate_head.pt')}", flush=True)


if __name__ == "__main__":
    main()
