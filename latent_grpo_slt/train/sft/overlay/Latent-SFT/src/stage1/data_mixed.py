"""Mixed-track layout for dynamic 1~3 compression.

Segments drawn with size 1 stay EXPLICIT in the main track (no compress token,
bare-head CE, attended by everything downstream); segments of size >= 2 become a
latent with the usual dead-end branch supervision.

Per-position roles:
    0 = prefix (prompt + <think>)
    1 = latent placeholder (-100), main track
    2 = explicit CoT token,      main track
    3 = branch token (segment text to be decoded)
    4 = suffix (</think> + answer), main track

Visibility (LTSuM-mixed):
    main (1/2/4): prompt + every earlier MAIN element + self. Never any branch.
    branch (3):   nearest preceding latent + explicit main tokens after that
                  latent + intra-branch causal prefix + self. Nothing else -
                  the latent stays the only bridge for compressed content.
"""
import random
import torch


def split_segments(ids, k_choices=(1, 2, 3), rng=None):
    if rng is None:
        rng = random
    segs, i, n = [], 0, len(ids)
    while i < n:
        k = rng.choice(k_choices)
        segs.append(ids[i:i + k])
        i += k
    return segs


def build_encoder_cot_mixed(segs, compress_token_id):
    """Encoder-side text: compress token only after size>=2 segments."""
    out, n_latent = [], 0
    for seg in segs:
        out.extend(seg)
        if len(seg) >= 2:
            out.append(compress_token_id)
            n_latent += 1
    return out, n_latent


def build_decoder_inner_mixed(segs):
    """Flattened decoder inner sequence (between <think> and </think>).

    Forward layout, same convention as the fixed-k path: the branch that follows
    main element j is segment j+1; segment 1 with size>=2 is dropped (nothing
    decodes it), while an explicit segment 1 stays in the track.
    Returns inner_ids, labels, roles, anchor(list, index of the branch anchor
    main position or -1), latent_k (own segment size per latent, order-aligned
    with encoder compress tokens).
    """
    inner, labels, roles, anchor, latent_k = [], [], [], [], []
    for j, seg in enumerate(segs):
        if len(seg) >= 2:
            latent_k.append(len(seg))
            inner.append(-100); labels.append(-100); roles.append(1); anchor.append(-1)
        else:
            t = seg[0]
            inner.append(t); labels.append(t); roles.append(2); anchor.append(-1)
        mi = len(inner) - 1
        if j + 1 < len(segs) and len(segs[j + 1]) >= 2:
            for t in segs[j + 1]:
                inner.append(t); labels.append(t); roles.append(3); anchor.append(mi)
    return inner, labels, roles, anchor, latent_k


def dual_track_position_ids_mixed(roles, anchor):
    pos = [0] * len(roles)
    main_pos = -1
    for i, r in enumerate(roles):
        if r == 0:
            pos[i] = i
            main_pos = i
        elif r in (1, 2, 4):
            main_pos += 1
            pos[i] = main_pos
        else:  # branch: continue from its anchor
            if i > 0 and roles[i - 1] == 3 and anchor[i - 1] == anchor[i]:
                pos[i] = pos[i - 1] + 1
            else:
                pos[i] = pos[anchor[i]] + 1
    return pos


def ltsum_mixed(roles, anchor):
    T = len(roles)
    m = torch.zeros((T, T), dtype=torch.bool)
    main_before = []          # indices of roles 0/1/2 seen so far
    latent_before = []        # indices of role 1
    for i, r in enumerate(roles):
        if r == 0:
            for j in main_before:
                m[i, j] = True
            m[i, i] = True
        elif r in (1, 2, 4):
            for j in main_before:
                m[i, j] = True
            if r == 4:  # suffix is causal among itself too
                for j in range(i):
                    if roles[j] == 4:
                        m[i, j] = True
            m[i, i] = True
        else:  # branch
            a = anchor[i]
            if roles[a] == 1:
                base_latent = a
            else:
                base_latent = max((j for j in latent_before if j < a), default=None)
            if base_latent is not None:
                m[i, base_latent] = True
                start = base_latent
            else:
                start = -1
            # explicit main tokens between that latent and the branch (anchor included if explicit)
            for j in range(start + 1, a + 1):
                if roles[j] == 2:
                    m[i, j] = True
            # intra-branch causal prefix
            j = i - 1
            while j >= 0 and roles[j] == 3 and anchor[j] == anchor[i]:
                m[i, j] = True
                j -= 1
            m[i, i] = True
        if r in (0, 1, 2):
            main_before.append(i)
        if r == 1:
            latent_before.append(i)
    return m


def split_segments_weighted(ids, k_choices=(1, 2, 3), weights=(0.5, 1.0, 1.0), rng=None):
    if rng is None:
        rng = random
    segs, i, n = [], 0, len(ids)
    while i < n:
        k = rng.choices(list(k_choices), weights=list(weights))[0]
        segs.append(ids[i:i + k])
        i += k
    return segs


def build_decoder_inner_recon(segs):
    """[latent][its own segment as branch] interleaved; k=1 -> explicit main token.

    Returns inner_ids, roles, anchor (branch -> index of its own latent),
    latent_k (own segment size per latent, order-aligned with the encoder's
    compress tokens).
    roles: 1=latent(main) 2=explicit(main) 3=branch
    """
    inner, roles, anchor, latent_k = [], [], [], []
    for seg in segs:
        if len(seg) >= 2:
            latent_k.append(len(seg))
            inner.append(-100); roles.append(1); anchor.append(-1)
            li = len(inner) - 1
            for t in seg:
                inner.append(t); roles.append(3); anchor.append(li)
        else:
            inner.append(seg[0]); roles.append(2); anchor.append(-1)
    return inner, roles, anchor, latent_k


def positions_recon(full_roles, full_anchor):
    """prompt literal; mains consecutive; suffix continues; branch chain numbered
    after the end of the suffix (collision-free within every visible set)."""
    n = len(full_roles)
    pos = [0] * n
    main_pos = -1
    n_branch_before = 0
    total_non_branch = sum(1 for r in full_roles if r != 3)
    chain_base = total_non_branch  # first free integer after prompt+mains+suffix
    for i, r in enumerate(full_roles):
        if r == 0:
            pos[i] = i
            main_pos = i
        elif r in (1, 2, 4):
            main_pos += 1
            pos[i] = main_pos
        else:
            pos[i] = chain_base + n_branch_before
            n_branch_before += 1
    return pos


def ltsum_recon(full_roles, full_anchor):
    """bool [T,T] mask per the finalized visibility spec."""
    T = len(full_roles)
    m = torch.zeros((T, T), dtype=torch.bool)
    mains = []          # indices with role 0/1/2
    chain = []          # branch indices in order
    for i, r in enumerate(full_roles):
        if r == 0 or r in (1, 2):
            for j in mains:
                m[i, j] = True
            m[i, i] = True
        elif r == 4:
            for j in mains:
                m[i, j] = True
            for j in range(i):
                if full_roles[j] == 4:
                    m[i, j] = True
            m[i, i] = True
        else:  # branch: earlier branch chain + own latent + self
            for j in chain:
                m[i, j] = True
            m[i, full_anchor[i]] = True
            m[i, i] = True
        if r in (0, 1, 2):
            mains.append(i)
        if r == 3:
            chain.append(i)
    return m


def build_pairs_recon(full_ids, full_roles, full_anchor, think_end_pos):
    """Final user-ruled spec (2026-09-01):
      latent_j                 -> first token of its OWN segment
      within a segment         -> branch token i -> branch token i+1 (never across segments)
      LAST branch token overall-> </think>  (decode-chain tail; the only stop pair)
      explicit tokens          -> pure input: never a target, never a predictor
      answer region            -> internal shift
      no other main-track supervision in stage1 (actions belong to stage2)
    """
    pairs = []
    n = len(full_roles)
    i = 0
    while i < n:
        if full_roles[i] == 1:
            js = [j for j in range(i + 1, n) if full_roles[j] == 3 and full_anchor[j] == i]
            prev = i
            for j in js:
                pairs.append((prev, full_ids[j]))
                prev = j
        i += 1
    # user ruling: the LAST CoT element (explicit or decode token) predicts </think>
    content = [i for i, r in enumerate(full_roles) if r in (2, 3)]
    if content:
        pairs.append((content[-1], full_ids[think_end_pos]))
    suf = [i for i, r in enumerate(full_roles) if r == 4]
    for a, b in zip(suf, suf[1:]):
        pairs.append((a, full_ids[b]))
    return pairs



# =====================================================================
# Continuation layout (user-ruled 2026-09-03): the official semantics
# generalized to mixed k.
#   main_j (latent if |seg_j|>=2 else the explicit token) decodes seg_{j+1}:
#     main_j -> seg_{j+1}[0]; then k-1 filler tokens (seg_{j+1}[0..k-2]) each
#     predicting the next token. A size-1 next segment needs no filler.
#   fillers see ONLY their anchor main element + intra prefix; nobody sees them.
#   mains see prompt + previous mains. answer sees prompt + all mains.
#   the LAST main element predicts </think>.  seg_1 is never decoded.
# =====================================================================
def build_decoder_inner_cont(segs):
    inner, roles, anchor, latent_k, pairs, mains = [], [], [], [], [], []
    for j, seg in enumerate(segs):
        if len(seg) >= 2:
            latent_k.append(len(seg)); inner.append(-100); roles.append(1)
        else:
            inner.append(seg[0]); roles.append(2)
        anchor.append(-1)
        mj = len(inner) - 1; mains.append(mj)
        if j + 1 < len(segs):
            nxt = segs[j + 1]
            pairs.append((mj, nxt[0]))
            for i in range(len(nxt) - 1):
                inner.append(nxt[i]); roles.append(3); anchor.append(mj)
                pairs.append((len(inner) - 1, nxt[i + 1]))
    return inner, roles, anchor, latent_k, pairs, (mains[-1] if mains else -1)


def positions_cont(full_roles, full_anchor):
    n = len(full_roles); pos = [0] * n; main_pos = -1; intra = {}
    for i, r in enumerate(full_roles):
        if r == 0:
            pos[i] = i; main_pos = i
        elif r in (1, 2, 4):
            main_pos += 1; pos[i] = main_pos
        else:
            a = full_anchor[i]; intra[a] = intra.get(a, 0) + 1
            pos[i] = pos[a] + intra[a]
    return pos


def ltsum_cont(full_roles, full_anchor):
    """与原实现逐位等价的向量化版本。

    原版对每个 (i, j) 单独做 m[i, j] = True,T~3900 时约 270 万次单元素 tensor 写入,
    单条要 4.6~9.4 秒,collator 一个 batch 18 秒,成为训练的主要瓶颈(forward 只占 19s/step)。
    这里先用 Python list 收集索引,最后一次 advanced indexing 写入;
    role==4 分支的 `for j in range(i) if roles[j]==4` 线性扫描改为维护已见的 role-4 位置列表。
    等价性验证:12 组随机用例(T=1..2000)torch.equal 全 True;T=3889 时 9.42s -> 0.293s。
    """
    T = len(full_roles)
    m = torch.zeros((T, T), dtype=torch.bool)
    rows = []
    cols = []
    mains = []
    r4 = []
    intra = {}
    for i, r in enumerate(full_roles):
        if r in (0, 1, 2):
            if mains:
                rows.extend([i] * len(mains)); cols.extend(mains)
            rows.append(i); cols.append(i)
            mains.append(i)
        elif r == 4:
            if mains:
                rows.extend([i] * len(mains)); cols.extend(mains)
            if r4:
                rows.extend([i] * len(r4)); cols.extend(r4)
            rows.append(i); cols.append(i)
            r4.append(i)
        else:
            a = full_anchor[i]
            rows.append(i); cols.append(a)
            lst = intra.get(a)
            if lst:
                rows.extend([i] * len(lst)); cols.extend(lst)
            rows.append(i); cols.append(i)
            intra.setdefault(a, []).append(i)
    if rows:
        m[torch.tensor(rows, dtype=torch.long), torch.tensor(cols, dtype=torch.long)] = True
    return m



# ---------------------------------------------------------------------
# Variant (user-ruled 2026-09-04): decoder main track = latents only.
# k=1 segments stay as plain text on the ENCODER side and are merged into
# the following size>=2 segment for decoding. A trailing run of k=1 tokens
# gets its own compress token (official odd-tail convention), routed as k=2.
# ---------------------------------------------------------------------
def merge_k1_groups(segs):
    groups, ks, buf = [], [], []
    for seg in segs:
        if len(seg) >= 2:
            groups.append(buf + list(seg)); ks.append(len(seg)); buf = []
        else:
            buf.extend(seg)
    if buf:
        groups.append(buf); ks.append(2)
    return groups, ks


def build_encoder_cot_groups(groups, compress_token_id):
    out = []
    for g in groups:
        out.extend(g); out.append(compress_token_id)
    return out, len(groups)


def build_decoder_inner_cont_alllatent(groups, ks):
    """cont layout with every main element a latent: main_j decodes group_{j+1}
    (len-1 fillers). The caller adds last_main -> </think>. group_1 is not decoded."""
    inner, roles, anchor, pairs, mains = [], [], [], [], []
    for j, g in enumerate(groups):
        inner.append(-100); roles.append(1); anchor.append(-1)
        mj = len(inner) - 1; mains.append(mj)
        if j + 1 < len(groups):
            nxt = groups[j + 1]
            pairs.append((mj, nxt[0]))
            for i in range(len(nxt) - 1):
                inner.append(nxt[i]); roles.append(3); anchor.append(mj)
                pairs.append((len(inner) - 1, nxt[i + 1]))
    return inner, roles, anchor, list(ks), pairs, (mains[-1] if mains else -1)


def build_encoder_cot_allsegs(segs, compress_token_id):
    """Encoder text with a compress token after EVERY segment (k=1 included):
    every segment boundary is marked, so 'since the previous compress token' == 'my segment'."""
    out = []
    for seg in segs:
        out.extend(seg); out.append(compress_token_id)
    return out, len(segs)
