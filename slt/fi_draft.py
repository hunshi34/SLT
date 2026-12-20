"""flashinfer-backed draft KV cache for rollout decode. Replaces SDPA's O(kv_len) per-step
attention (~10ms@4096) with GQA flash-decode (~0.76ms). Layout: right-pad NHD [B, Lcap, nKV, hd],
valid tokens in [0, real_len[b]) -> flashinfer last_page_len == real_len (parity-verified vs the
SDPA additive mask). Only the rollout (no_grad) path uses this; backward keeps SDPA (parity ok).
"""
import math
import torch

_WS = None
_WRAPPER = None


def _wrapper():
    global _WS, _WRAPPER
    if _WRAPPER is None:
        import flashinfer
        _WS = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        _WRAPPER = flashinfer.BatchDecodeWithPagedKVCacheWrapper(_WS, "NHD", use_tensor_cores=True)
    return _WRAPPER


def flashinfer_decode(q_bnhd, dk, dv, real_len):
    """q_bnhd [B,nH,hd]; dk/dv [B,Lcap,nKV,hd] (single page/seq, page_size=Lcap);
    real_len [B] = #valid tokens (incl. the just-appended one). Returns [B,nH,hd]."""
    B, nH, hd = q_bnhd.shape
    Lcap = dk.shape[1]
    nKV = dk.shape[2]
    dev = q_bnhd.device
    indptr = torch.arange(0, B + 1, device=dev, dtype=torch.int32)     # 1 page per seq
    indices = torch.arange(0, B, device=dev, dtype=torch.int32)
    last = real_len.to(torch.int32)
    wr = _wrapper()
    wr.plan(indptr, indices, last, nH, nKV, hd, Lcap,
            q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
            sm_scale=1.0 / math.sqrt(hd))
    return wr.run(q_bnhd, (dk, dv))


class FIDraftCache:
    """Right-pad NHD draft KV for flashinfer decode. Marker type: LlamaStandardAttention.forward
    detects it and routes q_len==1 to flashinfer instead of SDPA."""
    def __init__(self, dk, dv, real_len):
        self.dk = dk              # [B, Lcap, nKV, hd]
        self.dv = dv
        self.real_len = real_len  # [B] long

    @classmethod
    def empty(cls, B, Lcap, nKV, hd, device, dtype):
        return cls(torch.zeros(B, Lcap, nKV, hd, device=device, dtype=dtype),
                   torch.zeros(B, Lcap, nKV, hd, device=device, dtype=dtype),
                   torch.zeros(B, device=device, dtype=torch.long))

    def decode_append(self, k, v):
        """k,v [B,nKV,1,hd] (post-rotary). Scatter to real_len[b], then real_len += 1.
        Clamp guards FINISHED seqs: refine appends every step to the whole batch, so an
        early-finished short seq's real_len keeps growing past Lcap. Active seqs stay <=
        MAX_MODEL_LEN < Lcap so they never clamp; finished seqs just overwrite the last slot
        (their attention output is never recorded), and last_page_len stays <= page_size."""
        B = k.shape[0]
        cap = self.dk.shape[1]
        ar = torch.arange(B, device=k.device)
        idx = self.real_len.clamp(max=cap - 1)
        self.dk[ar, idx] = k[:, :, 0, :]
        self.dv[ar, idx] = v[:, :, 0, :]
        self.real_len = (self.real_len + 1).clamp(max=cap)

    def clone(self):
        return FIDraftCache(self.dk.clone(), self.dv.clone(), self.real_len.clone())


def _layer_kv(cache):
    L = cache.layers[0]
    for kn, vn in (("keys", "values"), ("key_cache", "value_cache")):
        k = getattr(L, kn, None)
        if k is not None:
            return k, getattr(L, vn)
    raise AttributeError(f"cannot find KV on {type(L)}: {dir(L)}")


def build_from_dynamic(draft_kv, pad_off, Lcap):
    """Reorder a left-pad DynamicCache (valid [pad_off,Lmax)) into a right-pad FIDraftCache
    (valid [0,real)). Done ONCE after prefill; per-b loop is fine (not on the hot path)."""
    k, v = _layer_kv(draft_kv)                       # [B, nKV, Lmax, hd]
    B, nKV, Lmax, hd = k.shape
    fi = FIDraftCache.empty(B, Lcap, nKV, hd, k.device, k.dtype)
    pad = pad_off.tolist()
    for b in range(B):
        o = int(pad[b]); rl = Lmax - o
        fi.dk[b, :rl] = k[b, :, o:Lmax, :].transpose(0, 1)   # [rl, nKV, hd]
        fi.dv[b, :rl] = v[b, :, o:Lmax, :].transpose(0, 1)
    fi.real_len = (Lmax - pad_off).long()
    return fi
