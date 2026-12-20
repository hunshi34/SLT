"""latent_attn.py — encoder 侧 attention 的加速实现(重排方案)。

原可见性(build_latent_token_induction_mask):
    visible(i,j) = (i>=j) AND NOT(is_comp[j] AND i>j) AND pad_ok
即"看到之前所有非压缩符 + 自己"。

上一版把压缩符从 K/V 里 gather 出来再拆两次调用,每层要做
6 次 gather + 4 次 repeat_interleave(GQA 4头→28头,数据放大 7 倍)+ 2 次 cat + 2 次 scatter,
搬运开销远超省下来的算力 —— 压缩符只占 ~0.6% 的列,本来就没算力可省。

这一版把重排提到 token 层面,在 _compress 里一次做完,28 层共用:
    序列重排成 [正常 token… | 压缩符… | pad…],position_ids 传原位置(RoPE 不变)
    → 正常区天然是标准 causal(整块 full block,跳掉上三角一半)
    → 压缩区只有几十行,看段内正常 token + 自己
attention 本体因此退化成一次 flex 调用,零 gather / 零 scatter / 零 cat,
GQA 由 enable_gqa 交给 kernel,不物理复制 K/V。
"""
from functools import partial

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

torch._dynamo.config.cache_size_limit = max(
    256, getattr(torch._dynamo.config, "cache_size_limit", 8))

ALIGN = 256        # 序列长度对齐,压住 (T 变化 → torch.compile 重编译) 的种类数

_flex = None
_CTX = {}          # 每个 batch 由 _compress 设置一次,28 层共用
_BM_CACHE = {}


def _get_flex():
    global _flex
    if _flex is None:
        _flex = torch.compile(
            partial(flex_attention, kernel_options={"BACKEND": "FLASH"}), dynamic=False)
    return _flex


def build_perm(is_comp: torch.Tensor, valid: torch.Tensor):
    """返回 perm[B,T]:perm[b,j] = 重排后第 j 个位置取自原序列的哪一个下标。

    排序键 正常=0 / 压缩=1 / pad=2,stable 排序保持各段内部的原相对顺序,
    因此正常区内 ki<=qi 就等价于原序列的 causal。
    """
    B, T = is_comp.shape
    norm_m = (~is_comp) & valid
    comp_m = is_comp & valid
    key = torch.where(valid, is_comp.long(), torch.full_like(is_comp, 2, dtype=torch.long))
    perm = torch.argsort(key, dim=1, stable=True)
    n_valid = norm_m.sum(1).to(torch.int32)
    # 原序列位置 p 之前的正常 token 数;它们重排后正好占 [0, norm_prefix[p])
    norm_prefix = norm_m.cumsum(1).to(torch.int32)
    cbound = torch.gather(norm_prefix, 1, perm)
    comp_p = torch.gather(comp_m, 1, perm)          # 重排后哪些行是压缩符
    cbound = torch.where(comp_p, cbound, torch.zeros_like(cbound))   # pad 行只看自己
    return perm, n_valid, cbound


def set_ctx(perm, n_valid, cbound):
    B, T = perm.shape
    dev = perm.device
    key = (B, T, int(n_valid.sum()), int(cbound.sum()))
    if key not in _BM_CACHE:
        def mm(b, h, qi, ki):
            nv = n_valid[b]
            q_norm = qi < nv
            a = (ki <= qi) & (ki < nv)                       # 正常区:causal
            c = (ki < cbound[b, qi]) | (ki == qi)            # 压缩区:段内正常 + 自己
            return (q_norm & a) | ((~q_norm) & c)

        bm = create_block_mask(mm, B, None, T, T, device=dev, BLOCK_SIZE=(256, 128))
        _BM_CACHE.clear()
        _BM_CACHE[key] = bm
    _CTX["bm"] = _BM_CACHE[key]
    _CTX["T"] = T


def clear_ctx():
    _CTX.clear()


def latent_split_attention(module, query, key, value, attention_mask=None,
                           scaling=None, dropout=0.0, **kwargs):
    """query/key/value: [B,H,T,D] -> ([B,T,H,D], None),与 sdpa_attention_forward 一致。"""
    if not _CTX:
        raise RuntimeError("latent_split_attention 需要先 set_ctx()")
    H = query.shape[1]
    scale = scaling if scaling is not None else query.shape[-1] ** -0.5
    o = _get_flex()(query, key, value, block_mask=_CTX["bm"], scale=scale,
                    enable_gqa=(key.shape[1] != H))
    return o.transpose(1, 2).contiguous(), None


def register():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS["latent_split"] = latent_split_attention
    return "latent_split"
# === decoder 侧:ltsum_cont 的三轨道可见性直接做成 mask_mod ===
# 原实现在 collator 主进程里逐条跑 ltsum_cont(0.29s/条)再填一个 [B,1,T,T] bf16 稠密张量
# (T=4054 时 131MB/micro-batch),16 个 micro-batch 合计 ~18.5s,且 num_workers=0 时
# 完全不与 GPU 重叠。这里只把 roles/anchor([B,T] int) 送上 GPU,可见性现算。
#   role 0/1/2 (main) : 之前所有 main + 自己
#   role 4    (r4)    : 之前所有 main + 之前所有 r4 + 自己
#   其他      (intra) : 自己的 anchor + 同 anchor 的之前 intra + 自己
# 等价性:对 ltsum_cont 做 12 组随机用例 torch.equal 全 True。

_CTX_DEC = {}
_BM_DEC_CACHE = {}


def build_dec_perm(roles, anchor, valid):
    """decoder 侧重排:[main | r4 | intra(按 anchor 分组) | pad]。

    原顺序下三条轨道散布在整条序列上,block_mask 量出来是 312 个计算块、full block 为 0,
    每块都要逐元素跑 mask_mod。重排后 intra 聚成块对角、main 成为标准 causal:
    计算块降到 110(-65%),其中 89% 是 full(整块跳过判定)。
    """
    B, T = roles.shape
    dev = roles.device
    key = torch.where(~valid, 3,
          torch.where(roles <= 2, 0, torch.where(roles == 4, 1, 2))).to(torch.int64)
    idx = torch.arange(T, device=dev).view(1, T)
    # intra 段内再按 anchor 分组,组内保持原相对顺序
    grp = torch.where(key == 2, anchor.clamp(min=0).to(torch.int64), torch.zeros_like(key))
    order = key * (T * T) + grp * T + idx
    perm = torch.argsort(order, dim=1, stable=True)
    inv = torch.argsort(perm, dim=1)

    rp = torch.gather(roles, 1, perm)
    vp = torch.gather(valid, 1, perm)
    # r4 行能看到的 main 个数 = 原序列中它之前的 main 数(重排后就是 main 区的前 mbound 个)
    main_prefix = ((roles <= 2) & valid).cumsum(1) - ((roles <= 2) & valid).to(torch.int64)
    mbound = torch.gather(main_prefix, 1, perm).to(torch.int32)
    # anchor 映射到重排后的位置
    anc_orig = torch.gather(anchor, 1, perm)
    arank = torch.gather(inv, 1, anc_orig.clamp(min=0))
    arank = torch.where(anc_orig >= 0, arank, torch.full_like(arank, -1)).to(torch.int32)
    # 同组判定直接用重排后的 anchor 原值(同组则相同)
    agrp = torch.where(anc_orig >= 0, anc_orig, torch.full_like(anc_orig, -1))
    return perm, inv, rp, vp, mbound, arank, agrp


def set_dec_ctx(perm, inv, rp, vp, mbound, arank, agrp):
    B, T = rp.shape
    key = (B, T, int(mbound.sum()), int(arank.sum()), int(vp.sum()))
    if key not in _BM_DEC_CACHE:
        def mm(b, h, qi, ki):
            rq = rp[b, qi]; rk = rp[b, ki]
            mq = rq <= 2; r4q = rq == 4; iq = (~mq) & (~r4q)
            mk = rk <= 2; r4k = rk == 4; ik = (~mk) & (~r4k)
            self_ = ki == qi
            prev = ki < qi
            main_ok = mq & (self_ | (mk & prev))
            r4_ok = r4q & (self_ | (mk & (ki < mbound[b, qi])) | (r4k & prev))
            # anchor 那一项在 ltsum_cont 里是无条件的(cols.append(a),不看 a 的 role),
            # 加 mk 限制会在"序列开头就是 intra、mains still empty、anchor 落到非 main"时算错
            intra_ok = iq & (self_ | (ki == arank[b, qi])
                             | (ik & (agrp[b, ki] == agrp[b, qi]) & prev))
            vis = (main_ok | r4_ok | intra_ok) & vp[b, ki] & vp[b, qi]
            return vis | self_

        bm = create_block_mask(mm, B, None, T, T, device=rp.device, BLOCK_SIZE=(256, 128))
        _BM_DEC_CACHE.clear()
        _BM_DEC_CACHE[key] = bm
    _CTX_DEC["bm"] = _BM_DEC_CACHE[key]


def latent_dec_attention(module, query, key, value, attention_mask=None,
                         scaling=None, dropout=0.0, **kwargs):
    if not _CTX_DEC:
        raise RuntimeError("latent_dec_attention 需要先 set_dec_ctx()")
    H = query.shape[1]
    scale = scaling if scaling is not None else query.shape[-1] ** -0.5
    o = _get_flex()(query, key, value, block_mask=_CTX_DEC["bm"], scale=scale,
                    enable_gqa=(key.shape[1] != H))
    return o.transpose(1, 2).contiguous(), None


def register_dec():
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    ALL_ATTENTION_FUNCTIONS["latent_dec"] = latent_dec_attention
    return "latent_dec"


# ---------- 官方 layout(repro)decoder 的 supervision mask,逐元素等价于 data.py 的
# build_latent_token_supervision_mask_vectorized(非 pad 行),在 GPU 上用 mask_mod 表达 ----------
def build_sup_mask_mod(input_ids, think_end_ids, pad_token_id, special_id=-100):
    B, T = input_ids.shape
    dev = input_ids.device
    is_sp = input_ids == special_id
    is_pad = (input_ids == pad_token_id) if pad_token_id is not None else torch.zeros_like(is_sp)
    full = torch.full((B,), T, device=dev, dtype=torch.long)
    fs = torch.where(is_sp.any(1), is_sp.to(torch.int8).argmax(1).long(), full)
    L = len(think_end_ids)
    if L > 0 and T >= L:
        te = torch.tensor(think_end_ids, device=dev)
        m = (input_ids.unfold(1, L, 1) == te).all(-1)
        lp = torch.where(m.any(1), m.to(torch.int8).argmax(1).long(), full)
    else:
        lp = full
    seg = torch.cumsum(is_sp.to(torch.int32), 1)
    def mm(b, h, q, k):
        fsb = fs[b]; lpb = lp[b]
        spq = is_sp[b, q]; spk = is_sp[b, k]
        padq = is_pad[b, q]; padk = is_pad[b, k]
        k_init = k < fsb
        causal = k <= q
        init_q = q < fsb
        final_q = q >= lpb
        mid_q = (~init_q) & (~final_q) & (~spq)
        r_init = init_q & causal & k_init                                   # 1-2 初始段因果
        r_sp = spq & ((k == q) | k_init | (spk & (k < q)))                  # 6 latent:自己+初始段+更早的 latent
        r_final = final_q & ((causal & (k >= lpb)) | k_init | spk)          # 5 </think> 之后
        r_mid = mid_q & causal & (k >= fsb) & (k < lpb) & (seg[b, k] == seg[b, q])   # 3-4 latent 之间的显式段
        ok = (r_init | r_sp | r_final | r_mid) & (~padq) & (~padk)          # 7 pad 行列全屏蔽
        return ok | (padq & (k == q))   # pad 行只留自身,避免 FA4 整行全遮出 NaN;pad 行不进 loss、无后续行看它
    return mm

def set_sup_ctx(input_ids, think_end_ids, pad_token_id, special_id=-100):
    B, T = input_ids.shape
    mm = build_sup_mask_mod(input_ids, think_end_ids, pad_token_id, special_id)
    _CTX_DEC["bm"] = create_block_mask(mm, B, None, T, T, device=input_ids.device, BLOCK_SIZE=(256, 128))
