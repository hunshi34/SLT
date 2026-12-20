import logging
import os
from torch._tensor import Tensor
from typing import List

import torch
import torch.distributed as dist
from torch import nn

from sglang.srt.distributed import get_tensor_model_parallel_group
from sglang.srt.layers.dp_attention import get_attention_tp_group
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import global_server_args_dict
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.utils import crash_on_warnings, get_bool_env_var, is_cuda
import torch.nn.functional as F

if is_cuda():
    from sgl_kernel import (
        min_p_sampling_from_probs,
        top_k_renorm_prob,
        top_k_top_p_sampling_from_probs,
        top_p_renorm_prob,
    )


logger = logging.getLogger(__name__)

if os.environ.get("LAT_SYNC_DEBUG") == "1":
    import warnings as _w, traceback as _tb, collections as _co

    _SYNC_HIT = _co.Counter()

    def _showwarning(message, category, filename, lineno, file=None, line=None):
        st = _tb.extract_stack()[:-1]
        key = " <- ".join("%s:%d:%s" % (f.filename.split("/")[-1], f.lineno, f.name) for f in st[-6:])
        _SYNC_HIT[key] += 1
        if sum(_SYNC_HIT.values()) % 2000 == 0:
            print("[SYNC] 累计 %d 次, 前 12 个来源:" % sum(_SYNC_HIT.values()), flush=True)
            for k, v in _SYNC_HIT.most_common(12):
                print("   %6d  %s" % (v, k), flush=True)

    _w.showwarning = _showwarning
    _w.simplefilter("always")
    torch.cuda.set_sync_debug_mode(1)


SYNC_TOKEN_IDS_ACROSS_TP = get_bool_env_var("SYNC_TOKEN_IDS_ACROSS_TP")

# 纯观测: latent sampler 每个 decode step 在 [batch, 152064] 上做 18 个全 vocab 操作
# (全排序/全长 cumsum/全 vocab 指数随机数/3 次 topk/2 次 softmax)。
# 每步实测 ~96ms, 其中 update_latent_info 占 21ms, 权重+KV 读取理论只需 ~8ms —— 余下 60+ms 疑在此。
# GPU 异步, 不同步测不准; 但每步都同步会破坏流水线, 所以每 PROF_EVERY 步精确测一次。
import time as _sp_time

_SP_PROF = [0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0]  # [调用数, pre, sort段, gumbel段, topk段, 精测次数, topk2048, cumsum+mask, 回退]
_SP_EVERY = int(os.environ.get("LAT_SP_EVERY", "100"))

# top_p(nucleus)只由概率最大的那一小撮 token 决定, 无需对 152064 全排序。
# _TOPP_K 是一次取多少个候选; 若第 K 个仍落在 nucleus 内(说明 K 不够), 回退全排序保证逐元素一致。
_TOPP_K = int(os.environ.get("LAT_TOPP_K", "2048"))  # 候选数, 可调; 不够时按行回退全排序, 结果逐元素不变
# 评测专用: 不设=原样按 gate 概率采样 k(RL 走这条, 行为不变); "gate"=gate argmax
# (对齐 Latent-SFT 评测的 k_policy=gate); "1"/"2"/"3"=每步固定 k。
_K_POLICY = os.environ.get("LATENT_K_POLICY", "").strip()
# k=1 的推理方式: explicit(默认, 与 k1_mode=explicit 训练的旧模型一致, k=1 采成明文 token)
# latent(k1_mode=latent 训练的新模型, k=1 也输出裸头 top-k 软分布)
_K1_MODE = os.environ.get("LATENT_K1_MODE", "explicit").strip()
print(f"[k1-mode] LATENT_K1_MODE={_K1_MODE}", flush=True)
# "dice": 每步每行按 LATENT_K_WEIGHTS(对应 k=1,2,3)独立抽 k, 与 stage2 训练数据的随机切分同分布。
_K_WEIGHTS = [float(x) for x in os.environ.get("LATENT_K_WEIGHTS", "1,2,2").split(",") if x.strip()]
_LATENT_CAP = int(os.environ.get("LATENT_MAX_STEPS", "2048"))
_TOPP_STAT = [0, 0, 0, 0]  # [总步数, 回退全排序, 免排序救下, 候选内topk]


def _sp_mark(flag):
    if flag:
        torch.cuda.synchronize()
        return _sp_time.perf_counter()
    return 0.0

class Sampler(nn.Module):
    def __init__(self):
        super().__init__()
        self.use_nan_detection = global_server_args_dict["enable_nan_detection"]
        self.tp_sync_group = get_tensor_model_parallel_group().device_group

        if global_server_args_dict["enable_dp_attention"]:
            self.tp_sync_group = get_attention_tp_group().device_group

    def forward(
        self,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
        return_logprob: bool,
        top_logprobs_nums: List[int],
        token_ids_logprobs: List[List[int]],
        # ==========
        # begin of latent reasoning
        # ==========
        enable_latent: bool = False,
        # ==========
        # end of latent reasoning
        # ==========
    ):
        """Run a sampler & compute logprobs and update logits_output accordingly.

        Args:
            logits_output: The logits from the model forward
            sampling_info: Metadata for sampling
            return_logprob: If set, store the output logprob information to
                logits_output
            top_logprobs_nums: Number of top lobprobs per sequence in a batch
            batch_next_token_ids: next token IDs. If set, skip sampling and only
                compute output logprobs It is used for speculative decoding which
                performs sampling in draft workers.
        """
        logits = logits_output.next_token_logits
        _cand_ti = None   # latent 分支算出的 top-K 候选下标, 供后面的常规采样复用
        _km_covered = False
        # ==========
        # begin of latent reaonsing
        # ==========
        if enable_latent:
            # 原来每步 .any().item() 回读显存 = 一次整队同步; 该值纯粹来自 sampling_params,
            # 改读 SamplingBatchInfo 的 CPU 镜像(from_schedule_batch/filter/merge 同步维护), 取值相同。
            add_noise_gumbel_softmax = sampling_info.cpu_any_gumbel
            # ==== gated latent reasoning (milestone 1) ====
            routed = getattr(self, "routed", None)
            k_choice = None
            if routed is not None:
                lm = sampling_info.latent_modes
                h = logits_output.hidden_states
                assert h is not None and h.shape[0] == logits.shape[0], "gated latent: hidden_states missing (capture LAST)"
                bare_top1 = logits.argmax(dim=-1)
                stop = lm & (bare_top1 == routed["end_id"])          # </think> decided by the bare head, as in eval
                hf = h.float()
                g = torch.nn.functional.gelu(hf @ routed["gW1"].t() + routed["gb1"]) @ routed["gW2"].t() + routed["gb2"]
                if _K_POLICY in ("1", "2", "3"):
                    k_sampled = torch.full_like(bare_top1, int(_K_POLICY))
                elif _K_POLICY == "gate":
                    k_sampled = g.argmax(dim=-1) + 1
                elif _K_POLICY == "dice":
                    _kw = getattr(self, "_k_w_t", None)
                    if _kw is None or _kw.device != bare_top1.device:
                        _kw = torch.tensor(_K_WEIGHTS, dtype=torch.float32, device=bare_top1.device)
                        self._k_w_t = _kw
                    k_sampled = torch.multinomial(_kw.expand(bare_top1.shape[0], -1), 1).squeeze(-1) + 1
                else:
                    k_sampled = torch.multinomial(torch.softmax(g / routed["gate_temp"], dim=-1), 1).squeeze(-1) + 1
                k_choice = torch.where(lm & ~stop, k_sampled, torch.zeros_like(k_sampled))   # 0: answer phase / stop
                for ek in (2, 3):
                    rows = (k_choice == ek).nonzero(as_tuple=True)[0]
                    if rows.numel():
                        delta = (h[rows].to(torch.bfloat16) @ routed["A"][ek].t()) @ routed["B"][ek].t()
                        logits[rows] += (delta * routed["scale"]).to(logits.dtype)
            
            if add_noise_gumbel_softmax:
                _sp_on = (_SP_PROF[0] % _SP_EVERY == 0)
                _SP_PROF[0] += 1
                _sp_t0 = _sp_mark(_sp_on)
                logits_f32 = logits.float()
                
                probs = logits_f32.softmax(dim=-1)
                _sp_t1 = _sp_mark(_sp_on)
                top_p_val = sampling_info.top_ps.view(-1, 1)
                # 原实现对整个 vocab(152064)做全排序 + 全长 cumsum, 实测 15.8ms/步(batch=971),
                # 是 sampler 里最贵的一段。但 nucleus 只由概率最大的那一小撮决定, 而且后面只取
                # max_topk 个, 被 mask 成 -inf 的位置不可能入选。所以先取 top-K 候选:
                # 只要第 K 个已经落在 nucleus 之外(_km[:, -1] 全 False), nucleus 就完整落在 top-K 内,
                # mask 与全排序逐元素一致; 否则(分布过平)回退全排序。
                # [Constraint] 仍保证至少 max_topk 个候选有效("When Top-P < Top-K, take Top-K")。
                _K = min(_TOPP_K, probs.shape[-1])
                _tp, _ti = torch.topk(probs, _K, dim=-1)
                _cand_ti = _ti
                _sp_ta = _sp_mark(_sp_on)
                _km = (torch.cumsum(_tp, dim=-1) - _tp) < top_p_val
                _km[:, :sampling_info.max_topk] = True
                _TOPP_STAT[0] += 1
                # 逐行判定: 原来用 .all() 做全批判定, batch 一大就必有某行分布过平,
                # 于是整批回退全排序(实测 batch=145 时 2.8ms, batch=390 时 14.6ms)。
                # 改成只对"确实需要"的行做全排序: K 内 mask 对所有行照算, 事后只修正那几行。
                # 三个判定(哪些行需要全排序修正 mask / 候选够不够定胜负)本来是三次
                # .any()/.item()/.all(), 每次都把 CPU 阻塞到 GPU 队列排空, 实测每次约 2ms 气泡。
                # 它们都只依赖 _tp/_km, 这里合并成一次回读。
                _mk = int(sampling_info.max_topk)
                _ns = sampling_info.cpu_noise_scale0
                _thr = 4.5 * _ns + 1e-6
                if _K > _mk:
                    _gap = (_tp[:, _mk - 1].clamp_min(1e-30).log()
                            - _tp[:, -1].clamp_min(1e-30).log())
                    _far = _gap > _thr          # gap 够大 => 候选之外不可能入选
                    _rows_need = _km[:, -1] & (~_far)
                    _dec = torch.stack(
                        (_rows_need.sum().to(torch.int64), _far.all().to(torch.int64),
                         _km[:, -1].any().to(torch.int64))
                    ).tolist()
                    _n_need, _cand_ok = int(_dec[0]), bool(_dec[1])
                    # 第 K 个候选是否还落在 nucleus 内(逐行 or 一下)。T=1 下都不在,
                    # 那么温度 <=1 的更尖锐分布上更不可能在 —— 后面常规采样的
                    # nucleus 分母就不必再做一次 .any() 同步。
                    _km_covered = (int(_dec[2]) == 0)
                else:
                    _rows_need = _km[:, -1]
                    _n_need = int(_rows_need.sum()) if _rows_need.numel() else 0
                    _cand_ok = False
                _TOPP_STAT[0] += 0
                _sp_tb = _sp_mark(_sp_on)
                use_one_sided_gumbel_noise = sampling_info.use_one_sided_gumbel_noise.view(-1, 1)
                if _cand_ok:
                    # 整段留在 [B,K] 候选空间里做, 不再物化 [B,152064] 的 mask / masked_fill /
                    # 噪声 / 打分(原来这四步每步 ~2.6ms, 外加一块 445MB 的临时显存)。
                    # 判据与原来的 _cand_ok 完全一样: gumbel 被 clamp(-1.5,3)*noise_scale,
                    # 翻盘幅度最多 4.5*scale; 第 K 名的 log_prob 比第 max_topk 名低超过这个幅度时,
                    # 候选之外的 token 不可能进入最终 top-max_topk, 它们的噪声也就从不可观测。
                    # 因此噪声只在候选上抽(抽取个数变了, 每个位置仍是同分布的 Gumbel)。
                    # log 概率用 log(_tp) 取代 log_softmax 的对应列, 相对误差在 1e-7 量级。
                    _lp_k = _tp.clamp_min(1e-45).log()
                    _g_k = -torch.empty_like(_tp).exponential_().log()
                    _g_k = _g_k.clamp(-1.5, 3)
                    if sampling_info.cpu_any_one_sided:
                        _g_k = torch.where(use_one_sided_gumbel_noise, _g_k - (-1.5), _g_k)
                    _g_k = sampling_info.noise_scales[0] * _g_k
                    _sc_k = torch.where(_km, _lp_k, torch.full_like(_lp_k, float("-inf"))) + _g_k
                    _sp_t2 = _sp_mark(_sp_on)
                    _sp_t3 = _sp_t2
                    topk_gumbels, _pos_k = torch.topk(_sc_k, k=sampling_info.max_topk, dim=-1)
                    topk_indices = _ti.gather(-1, _pos_k)
                    gumbel_noise_topk = _g_k.gather(-1, _pos_k)
                    _TOPP_STAT[3] += 1
                else:
                    full_log_probs = logits_f32.log_softmax(dim=-1)
                    if _n_need == 0:
                        mask = torch.zeros_like(logits_f32, dtype=torch.bool).scatter_(1, _ti, _km)
                        _TOPP_STAT[2] += 1
                    else:
                        # 先按 K 内 mask 铺满, 再只对 _rows_need 那几行用全排序结果覆盖
                        mask = torch.zeros_like(logits_f32, dtype=torch.bool).scatter_(1, _ti, _km)
                        _idx_need = _rows_need.nonzero(as_tuple=True)[0]
                        _sub = probs.index_select(0, _idx_need)
                        _sp, _si = torch.sort(_sub, descending=True, dim=-1)
                        _sm = (torch.cumsum(_sp, dim=-1) - _sp) < top_p_val.index_select(0, _idx_need)
                        _sm[:, :sampling_info.max_topk] = True
                        _submask = torch.zeros_like(_sub, dtype=torch.bool).scatter_(1, _si, _sm)
                        mask[_idx_need] = _submask
                        _TOPP_STAT[1] += 1
                        if _TOPP_STAT[1] % 200 == 0:
                            print("[TOPP] 逐行全排序 %d 次, 本步需排序行数 %d, 免排序 %d 步, 候选内topk %d 步"
                                  % (_TOPP_STAT[1], _n_need, _TOPP_STAT[2], _TOPP_STAT[3]), flush=True)
                    sampling_log_probs = full_log_probs.masked_fill(~mask, float("-inf"))
                    _sp_t2 = _sp_mark(_sp_on)
                    gumbels = -torch.empty_like(sampling_log_probs).exponential_().log()
                    gumbels = gumbels.clamp(-1.5, 3)
                    if sampling_info.cpu_any_one_sided:
                        gumbels = torch.where(use_one_sided_gumbel_noise, gumbels - (-1.5), gumbels)
                    gumbels = sampling_info.noise_scales[0] * gumbels
                    _sp_t3 = _sp_mark(_sp_on)
                    topk_gumbels_scores = sampling_log_probs + gumbels
                    topk_gumbels, topk_indices = torch.topk(
                        topk_gumbels_scores, k=sampling_info.max_topk, dim=-1
                    )
                    gumbel_noise_topk = gumbels.gather(-1, topk_indices)



                topk_probs = (topk_gumbels / sampling_info.gumbel_softmax_temperatures[0]).softmax(-1)   

                log_prob_noise_topk = (-gumbel_noise_topk - (-gumbel_noise_topk).exp()).sum(-1) / sampling_info.max_topk

                logits_output.topk_gumbels = topk_gumbels # gumbels
                # logits_output.topk_original_probs = torch.gather(logits_output.topk_original_probs, dim=1, index=sorted_idx)
                logits_output.topk_probs = topk_probs #gumbel probs
                logits_output.topk_indices = topk_indices


                # 原来在全 vocab 上再做一次 topk(实测 mbtopk 1.66ms + gather 0.74ms/步)。
                # _ti 是 topk(probs=softmax(logits_f32)) 的下标, softmax 是严格单调变换,
                # 所以 logits_f32 的 top-max_topk 就是 _ti 的前 max_topk 列(并列除外), 直接切片。
                topk_indices = _ti[:, : sampling_info.max_topk]
                topk_logits = logits_f32.gather(-1, topk_indices)


                if k_choice is not None:
                    mask = sampling_info.latent_modes & (k_choice >= 2) & sampling_info.add_noise_gumbel_softmax
                else:
                    mask = (sampling_info.latent_modes == True) & (topk_indices[:,0] != getattr(self, "latent_end_id", 524)) & sampling_info.add_noise_gumbel_softmax
                logits_output.topk_probs[:] = torch.where(
                    mask.unsqueeze(-1),
                    logits_output.topk_probs,
                    torch.softmax(topk_logits, dim=-1),
                )
                logits_output.topk_indices[:] = torch.where(
                    mask.unsqueeze(-1),
                    logits_output.topk_indices,
                    topk_indices,
                )
                latent_probs = torch.softmax(logits/sampling_info.temperatures[0], dim=-1)
                # 原来在全 vocab 上又做一次 topk(实测 topk+gather 段共 10.5ms/步)。
                # latent_probs = softmax(logits/temp) 是 logits 的单调递增变换, top-k 下标集合与
                # 上面 topk(logits_f32) 得到的 topk_indices 相同(topk_indices 在这之间未被改写);
                # 即使 bf16 的 logits/temp 产生并列, 并列意味着取值相等, gather 出来的 values 序列仍一致。
                topk_original_probs = latent_probs.gather(-1, topk_indices)
                logits_output.topk_original_probs = topk_original_probs
                logits_output.topk_original_indices = topk_indices
                if _sp_on:
                    _sp_t4 = _sp_mark(True)
                    _SP_PROF[1] += _sp_t1 - _sp_t0
                    _SP_PROF[2] += _sp_t2 - _sp_t1
                    _SP_PROF[3] += _sp_t3 - _sp_t2
                    _SP_PROF[4] += _sp_t4 - _sp_t3
                    _SP_PROF[6] += _sp_ta - _sp_t1
                    _SP_PROF[7] += _sp_tb - _sp_ta
                    _SP_PROF[8] += _sp_t2 - _sp_tb
                    _SP_PROF[5] += 1
                    if _SP_PROF[5] % int(os.environ.get("LAT_SP_PRINT", "5")) == 0:
                        _n = _SP_PROF[5]
                        print("[SAMPLER] batch=%d vocab=%d 精测 %d 步均值(ms): "
                              "float+2softmax %.1f | [topk%d %.1f + cumsum/mask %.1f + 回退 %.1f] | gumbel全vocab %.1f | topk+gather %.1f | 合计 %.1f"
                              % (logits.shape[0], logits.shape[-1], _n,
                                 _SP_PROF[1] / _n * 1e3, _K,
                                 _SP_PROF[6] / _n * 1e3, _SP_PROF[7] / _n * 1e3, _SP_PROF[8] / _n * 1e3,
                                 _SP_PROF[3] / _n * 1e3, _SP_PROF[4] / _n * 1e3,
                                 (_SP_PROF[1] + _SP_PROF[2] + _SP_PROF[3] + _SP_PROF[4]) / _n * 1e3),
                              flush=True)
            else:
                topk_logits, topk_indices = torch.topk(logits, k=sampling_info.max_topk, dim=-1)
                logits_output.topk_gumbels  = topk_logits.clone()
                logits_output.topk_probs = torch.softmax(topk_logits, dim=-1)
                logits_output.topk_original_probs,_ =  torch.topk(torch.softmax(logits/sampling_info.temperatures[0], dim=-1), k=sampling_info.max_topk, dim=-1)
                logits_output.topk_indices = topk_indices
                logits_output.topk_original_indices = topk_indices.clone()


            # ==== think 链封顶(GPU 侧, 无 D2H 同步) ====
            _th = getattr(sampling_info, "latent_modes", None)
            if _LATENT_CAP > 0 and _th is not None:
                _cap_end = getattr(self, "_cap_end_id", None)
                if _cap_end is None:
                    _cap_end = int(routed["end_id"]) if routed is not None else int(
                        getattr(self, "latent_end_id", 524))
                    self._cap_end_id = _cap_end
                _st = sampling_info.latent_steps
                _over = _th & (_st >= _LATENT_CAP)
                _ti_o = logits_output.topk_indices
                _tp_o = logits_output.topk_probs
                _ov1 = _over.unsqueeze(-1)
                _col = torch.arange(_ti_o.shape[-1], device=_ti_o.device).unsqueeze(0)
                logits_output.topk_indices = torch.where(
                    _ov1, torch.where(_col == 0, torch.full_like(_ti_o, _cap_end),
                                      torch.full_like(_ti_o, -100)), _ti_o)
                logits_output.topk_probs = torch.where(
                    _ov1, torch.where(_col == 0, torch.ones_like(_tp_o),
                                      torch.zeros_like(_tp_o)), _tp_o)
                _still = _th & (logits_output.topk_indices[:, 0] != _cap_end)
                sampling_info.latent_steps = _st + _still.to(_st.dtype)
                sampling_info.thinking = _still

            latent_batch_next_token_ids = logits_output.topk_indices[:,0]
            
        # ==========
        # end of latent reaonsing
        # ==========

        # Apply the custom logit processors if registered in the sampling info.
        if sampling_info.has_custom_logit_processor:
            self._apply_custom_logit_processor(logits, sampling_info)

        if self.use_nan_detection and torch.any(torch.isnan(logits)):
            logger.warning("Detected errors during sampling! NaN in the logits.")
            logits = torch.where(
                torch.isnan(logits), torch.full_like(logits, -1e5), logits
            )
            if crash_on_warnings():
                raise ValueError("Detected errors during sampling! NaN in the logits.")

        

        _nucleus_sum = _nucleus_thr = None
        if sampling_info.is_all_greedy:
            # Use torch.argmax if all requests use greedy sampling
            batch_next_token_ids = torch.argmax(logits, -1)
            if return_logprob:
                logprobs = torch.nn.functional.log_softmax(logits, dim=-1)
        else:
            # Post process logits
            logits.div_(sampling_info.temperatures)
            logits[:] = torch.softmax(logits, dim=-1)
            probs = logits
            del logits

            if global_server_args_dict["sampling_backend"] == "flashinfer":
                if return_logprob:
                    # NOTE: the top_p_renorm_prob from flashinfer has numerical problems,
                    # https://github.com/flashinfer-ai/flashinfer/issues/708
                    # so we use the torch implementation.

                    # clamp to avoid -inf
                    logprobs = torch.log(
                        top_p_normalize_probs_torch(probs, sampling_info.top_ps)
                    ).clamp(min=torch.finfo(probs.dtype).min)

                max_top_k_round, batch_size = 32, probs.shape[0]
                if sampling_info.need_min_p_sampling:
                    probs = top_k_renorm_prob(probs, sampling_info.top_ks)
                    probs = top_p_renorm_prob(probs, sampling_info.top_ps)
                    batch_next_token_ids = min_p_sampling_from_probs(
                        probs, sampling_info.min_ps
                    )
                else:
                    # Check Nan will throw exception, only check when crash_on_warnings is True
                    check_nan = self.use_nan_detection and crash_on_warnings()
                    batch_next_token_ids = top_k_top_p_sampling_from_probs(
                        probs,
                        sampling_info.top_ks,
                        sampling_info.top_ps,
                        filter_apply_order="joint",
                        check_nan=check_nan,
                    )

            elif global_server_args_dict["sampling_backend"] == "pytorch":
                # A slower fallback implementation with torch native operations.
                _kmax = sampling_info.cpu_top_k_max
                _use_cand = (
                    _cand_ti is not None
                    and _kmax > 0
                    and _cand_ti.shape[-1] >= _kmax
                )
                if _use_cand:
                    batch_next_token_ids, _nucleus_sum, _nucleus_thr = _cand_topk_sample(
                        probs,
                        _cand_ti,
                        sampling_info.top_ks,
                        sampling_info.top_ps,
                        sampling_info.min_ps,
                        sampling_info.need_min_p_sampling,
                        _kmax,
                        return_logprob,
                        _km_covered and sampling_info.cpu_temp_max <= 1.0,
                    )
                    logprobs = None
                else:
                    batch_next_token_ids = top_k_top_p_min_p_sampling_from_probs_torch(
                        probs,
                        sampling_info.top_ks,
                        sampling_info.top_ps,
                        sampling_info.min_ps,
                        sampling_info.need_min_p_sampling,
                    )
                    if return_logprob:
                        # clamp to avoid -inf
                        logprobs = torch.log(
                            top_p_normalize_probs_torch(probs, sampling_info.top_ps)
                        ).clamp(min=torch.finfo(probs.dtype).min)
            else:
                raise ValueError(
                    f"Invalid sampling backend: {global_server_args_dict['sampling_backend']}"
                )

        if enable_latent and k_choice is not None:
            # explicit think step (k=1): keep the temperature-sampled token, store it as a one-hot "latent"
            use_latent = sampling_info.latent_modes & ((k_choice != 1) | (_K1_MODE == "latent"))
            batch_next_token_ids[:] = torch.where(use_latent, latent_batch_next_token_ids, batch_next_token_ids)
            rows = (sampling_info.latent_modes & (k_choice == 1) & (_K1_MODE != "latent")).nonzero(as_tuple=True)[0]
            if rows.numel():
                tok = batch_next_token_ids[rows]
                logits_output.topk_indices[rows] = -100
                logits_output.topk_indices[rows, 0] = tok.to(logits_output.topk_indices.dtype)
                logits_output.topk_probs[rows] = 0.0
                logits_output.topk_probs[rows, 0] = 1.0
                if logits_output.topk_gumbels is not None:
                    logits_output.topk_gumbels[rows] = 0.0
            # record k in the last slot of topk_original_indices (exported to the trainer, unused elsewhere)
            logits_output.topk_original_indices[:, -1] = k_choice.to(logits_output.topk_original_indices.dtype)
        else:
            # 新增分支:enable_latent=False 时 latent_batch_next_token_ids 未赋值(作者未跑过该路径),
            # 直接沿用正常采样得到的 token;enable_latent=True 时与原逻辑逐字节等价。
            if enable_latent:
                batch_next_token_ids[:] = torch.where(
                    sampling_info.latent_modes,
                    latent_batch_next_token_ids,
                    batch_next_token_ids,
                )
        # Attach logprobs to logits_output (in-place modification)
        if return_logprob:
            # if any(x > 0 for x in top_logprobs_nums):
            #     (
            #         logits_output.next_token_top_logprobs_val,
            #         logits_output.next_token_top_logprobs_idx,
            #     ) = get_top_logprobs(logprobs, top_logprobs_nums)

            # if any(x is not None for x in token_ids_logprobs):
            #     (
            #         logits_output.next_token_token_ids_logprobs_val,
            #         logits_output.next_token_token_ids_logprobs_idx,
            #     ) = get_token_ids_logprobs(logprobs, token_ids_logprobs)

            # logits_output.next_token_logprobs = logprobs[
            #     torch.arange(len(batch_next_token_ids), device=sampling_info.device),
            #     batch_next_token_ids,
            # ]
            if _nucleus_sum is not None:
                # 与原实现同序: 概率先按 nucleus 清零再归一, 之后取 log 并 clamp。
                # nucleus 之外 -> 0 -> log(0) -> finfo.min, 与 top_p_normalize_probs_torch 一致。
                _p_sel = probs.gather(-1, batch_next_token_ids.long().view(-1, 1)).view(-1)
                _p_sel = torch.where(
                    _p_sel >= _nucleus_thr, _p_sel, torch.zeros_like(_p_sel)
                )
                _lp_sel = torch.log(_p_sel / _nucleus_sum).clamp(
                    min=torch.finfo(probs.dtype).min
                )
            else:
                _lp_sel = logprobs[
                    torch.arange(len(batch_next_token_ids), device=sampling_info.device),
                    batch_next_token_ids,
                ]
            if enable_latent and sampling_info.cpu_any_gumbel:
                logits_output.next_token_gumbel_logprobs = log_prob_noise_topk
                logits_output.next_token_logprobs = _lp_sel
            else:
                logits_output.next_token_gumbel_logprobs = logits_output.next_token_logprobs = _lp_sel

        if SYNC_TOKEN_IDS_ACROSS_TP or sampling_info.grammars:
            # For performance reasons, SGLang does not sync the final token IDs across TP ranks by default.
            # This saves one all-reduce, but the correctness of this approach depends on the determinism of several operators:
            # the last all-reduce, the last lm_head matmul, and all sampling kernels.
            # These kernels are deterministic in most cases, but there are some rare instances where they are not deterministic.
            # In such cases, enable this env variable to prevent hanging due to TP ranks becoming desynchronized.
            # When using xgrammar, this becomes more likely so we also do the sync when grammar is used.

            torch.distributed.all_reduce(
                batch_next_token_ids,
                op=dist.ReduceOp.MIN,
                group=self.tp_sync_group,
            )

        return batch_next_token_ids


       
    def _apply_custom_logit_processor(
        self, logits: torch.Tensor, sampling_batch_info: SamplingBatchInfo
    ):
        """Apply custom logit processors to the logits.
        This function will modify the logits in-place."""

        assert logits.shape[0] == len(sampling_batch_info), (
            f"The batch size of logits ({logits.shape[0]}) does not match the batch size of "
            f"sampling_batch_info ({len(sampling_batch_info)})"
        )

        for _, (
            processor,
            batch_mask,
        ) in sampling_batch_info.custom_logit_processor.items():
            # Get the batch indices that need to be processed
            batch_indices = batch_mask.nonzero(as_tuple=True)[0]

            assert batch_mask.shape[0] == len(sampling_batch_info), (
                f"The number of batch mask ({batch_mask.shape[0]}) does not match the number of "
                f"sampling_batch_info ({len(sampling_batch_info)})"
            )

            # Apply the processor to the logits
            logits[batch_mask] = processor(
                logits[batch_mask],
                [sampling_batch_info.custom_params[i] for i in batch_indices],
            )

            logger.debug(
                f"Custom logit processor {processor.__class__.__name__} is applied."
            )


def _cand_topk_sample(
    probs: torch.Tensor,
    cand_idx: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    need_min_p_sampling: bool,
    k_max: int,
    want_logprob: bool,
    skip_fallback: bool = False,
):
    # 在已有的 top-K 候选上做 top-k/top-p 采样, 并直接给出所选 token 的 nucleus 归一 logprob。
    # 替代 top_k_top_p_min_p_sampling_from_probs_torch + top_p_normalize_probs_torch:
    # 原实现对 [B, 152064] 做两次全排序 + 两次全长 cumsum, 实测每 decode 步 11.3ms(排序)
    # + 1.5ms(cumsum) + 若干全词表 elementwise, 是 decode 里最贵的一段。可以去掉是因为
    #   * 采样那步紧接着把排位 >= top_k 的位置清零 => 只有前 max(top_k) 个可能非零,
    #     对前 k_max 列做 cumsum/清零与"全排序后截断到 k_max"逐元素一致;
    #   * torch.multinomial(num_samples=1) 每行只抽一个均匀数, 与张量宽度无关, 且行和相同
    #     (其余位置本来就是 0) => RNG 序列与选中的 token 都不变;
    #   * logprob 只有"被选中那个 token"那一个数会被读走, 原来却为此物化整块 [B,V] 归一化概率再 log。
    # cand_idx 来自 topk(softmax(logits)), softmax 是严格单调变换、与温度无关,
    # 所以同一组下标对任意温度下的概率都是降序的 top-K(并列除外)。
    pc = probs.gather(-1, cand_idx)          # [B, K] 降序
    ps = pc[:, :k_max].contiguous()
    idx = cand_idx[:, :k_max]
    probs_sum = torch.cumsum(ps, dim=-1)
    ps[
        torch.arange(0, k_max, device=probs.device).view(1, -1)
        >= top_ks.view(-1, 1)
    ] = 0.0
    ps[(probs_sum - ps) > top_ps.view(-1, 1)] = 0.0
    if need_min_p_sampling:
        min_p_thresholds = ps[:, 0] * min_ps
        ps[ps < min_p_thresholds.view(-1, 1)] = 0.0

    sampled_index = torch.multinomial(ps, num_samples=1)
    batch_next_token_ids = torch.gather(
        idx.to(torch.int32), dim=1, index=sampled_index
    ).view(-1)

    nsum = thr = None
    if want_logprob:
        # nucleus(只按 top_p, 不含 top_k)的归一分母, 以及 nucleus 的概率下界
        csum = torch.cumsum(pc, dim=-1)
        keep = (csum - pc) <= top_ps.view(-1, 1)
        nsum = (pc * keep).sum(dim=-1)
        # 第 K 个候选仍在 nucleus 内 => 候选不够, 该行分母偏小; 用全排序补算这几行,
        # 保证与原实现一致。真实 rollout(温度 0.6 + top_p 0.95)下几乎不触发。
        _need = keep[:, -1]
        if (not skip_fallback) and bool(_need.any()):
            _rows = _need.nonzero(as_tuple=True)[0]
            _sub = probs.index_select(0, _rows)
            _sp, _ = torch.sort(_sub, descending=True, dim=-1)
            _sc = torch.cumsum(_sp, dim=-1)
            _sp = _sp * ((_sc - _sp) <= top_ps.index_select(0, _rows).view(-1, 1))
            nsum = nsum.index_copy(0, _rows, _sp.sum(dim=-1))
        thr = torch.where(keep, pc, torch.full_like(pc, float("inf"))).amin(dim=-1)
    return batch_next_token_ids, nsum, thr


def top_k_top_p_min_p_sampling_from_probs_torch(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: torch.Tensor,
    need_min_p_sampling: bool,
):
    """A top-k, top-p and min-p sampling implementation with native pytorch operations."""
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    probs_sort[
        torch.arange(0, probs.shape[-1], device=probs.device).view(1, -1)
        >= top_ks.view(-1, 1)
    ] = 0.0
    probs_sort[(probs_sum - probs_sort) > top_ps.view(-1, 1)] = 0.0

    if need_min_p_sampling:
        min_p_thresholds = probs_sort[:, 0] * min_ps
        probs_sort[probs_sort < min_p_thresholds.view(-1, 1)] = 0.0

    sampled_index = torch.multinomial(probs_sort, num_samples=1)
    # int32 range is enough to represent the token ids
    probs_idx = probs_idx.to(torch.int32)
    batch_next_token_ids = torch.gather(probs_idx, dim=1, index=sampled_index).view(-1)
    return batch_next_token_ids


def top_p_normalize_probs_torch(
    probs: torch.Tensor,
    top_ps: torch.Tensor,
):
    # See also top_k_top_p_min_p_sampling_from_probs_torch
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    probs_sort[(probs_sum - probs_sort) > top_ps.view(-1, 1)] = 0.0
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
    return torch.zeros_like(probs_sort).scatter_(-1, probs_idx, probs_sort)


def get_top_logprobs(logprobs: torch.Tensor, top_logprobs_nums: List[int]):
    assert len(top_logprobs_nums) == logprobs.shape[0], (
        len(top_logprobs_nums),
        logprobs.shape[0],
    )
    max_k = max(top_logprobs_nums)
    ret = logprobs.topk(max_k, dim=1)
    values = ret.values.tolist()
    indices = ret.indices.tolist()

    output_top_logprobs_val = []
    output_top_logprobs_idx = []
    for i, k in enumerate(top_logprobs_nums):
        output_top_logprobs_val.append(values[i][:k])
        output_top_logprobs_idx.append(indices[i][:k])
    return output_top_logprobs_val, output_top_logprobs_idx


def get_token_ids_logprobs(logprobs: torch.Tensor, token_ids_logprobs: List[List[int]]):
    output_token_ids_logprobs_val = []
    output_token_ids_logprobs_idx = []
    for i, token_ids in enumerate(token_ids_logprobs):
        if token_ids is not None:
            output_token_ids_logprobs_val.append(logprobs[i, token_ids].tolist())
            output_token_ids_logprobs_idx.append(token_ids)
        else:
            output_token_ids_logprobs_val.append([])
            output_token_ids_logprobs_idx.append([])

    return output_token_ids_logprobs_val, output_token_ids_logprobs_idx