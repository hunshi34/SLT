import logging
import json
from dataclasses import dataclass
from typing import Dict, Optional
import os
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch import nn, Tensor
from .routed_head import RoutedLMHead
from peft import LoraConfig, get_peft_model, PeftModel, TaskType, prepare_model_for_kbit_training
from transformers.file_utils import ModelOutput
from typing import Optional, Tuple, List
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, AutoModel
from torch.distributions import MultivariateNormal

import torch.distributed as dist

logger = logging.getLogger(__name__)

@dataclass
class CompressOutput(ModelOutput):
    loss: Optional[Tensor] = None
    logits: Optional[Tensor] = None

def softmax_over_embedding(
    x: torch.Tensor,                 # [seq, h]
    embedding: nn.Embedding,         # weight: [vocab, h]
    temperature: float = 1.0,
    use_cosine: bool = False,
    eps: float = 1e-12,
):
    W = embedding.weight.detach()                     # [vocab, h]
    x = x.to(dtype=W.dtype, device=W.device)

    if use_cosine:
        x_n = F.normalize(x, p=2, dim=-1, eps=eps)
        W_n = F.normalize(W, p=2, dim=-1, eps=eps)
        logits = F.linear(x_n, W_n)          # [seq, vocab]
    else:
        logits = F.linear(x, W)              # [seq, vocab]

    if temperature != 1.0:
        logits = logits / temperature

    probs = torch.softmax(logits.float(), dim=-1).to(W.dtype)  # [seq, vocab]
    new_x = probs @ W                                          # [seq, h]

    return new_x, probs

def softmax_over_embedding_topk(
    x: torch.Tensor,                 # [seq, h]
    embedding: nn.Embedding,         # weight: [vocab, h] —— mixing 用(取回向量喂给 decoder)
    top_k: int = 50,                 
    temperature: float = 1.0,
    use_cosine: bool = False,
    eps: float = 1e-12,
    readout=None,                    # 给定时用它算 logits(untied 模型必须传 lm_head)
):
    W = embedding.weight.detach()    # [vocab, h] mixing 矩阵
    # readout 矩阵:tied 模型下与 W 相同;untied(Qwen)必须用 lm_head,
    # 否则是在拿从未当过分类器的 embed 去算 token 分布。
    W_read = (readout.weight if readout is not None else embedding.weight).detach()
    x = x.to(dtype=W_read.dtype, device=W_read.device)
    if use_cosine:
        x_n = F.normalize(x, p=2, dim=-1, eps=eps)
        W_n = F.normalize(W_read, p=2, dim=-1, eps=eps)
        logits = F.linear(x_n, W_n)          # [seq, vocab]
    else:
        logits = F.linear(x, W_read)         # [seq, vocab]

    # topk_logits: [seq, k], topk_indices: [seq, k]
    if top_k < logits.size(-1):
        topk_logits, topk_indices = torch.topk(logits, k=top_k, dim=-1)
    else:
        topk_logits, topk_indices = logits, None

    if temperature != 1.0:
        topk_logits = topk_logits / temperature
    
    topk_probs = torch.softmax(topk_logits.float(), dim=-1).to(W.dtype)  # [seq, k],转回 mixing 矩阵的 dtype

    if topk_indices is not None:
        # W: [vocab, h], indices: [seq, k] -> topk_emb: [seq, k, h]
        topk_emb = F.embedding(topk_indices, W)
        # topk_probs: [seq, k] -> [seq, k, 1] (为了广播)
        # topk_emb:   [seq, k, h]
        # sum(dim=1): [seq, h]
        new_x = (topk_emb * topk_probs.unsqueeze(-1)).sum(dim=1)
        
        return new_x, topk_probs, topk_indices
    else:
        new_x = topk_probs @ W
        return new_x, topk_probs, None


def _is_main_process() -> bool:
    """Return True when running in a non-distributed context or on the rank-0 process."""
    return (not dist.is_available()) or (not dist.is_initialized()) or (dist.get_rank() == 0)


def _get_decoder_embed_tokens(decoder):
    """Return the decoder's input embedding module regardless of PEFT wrapping.

    When ``lora_tune=True`` the decoder is wrapped by ``PeftModel`` and the
    embedding lives at ``decoder.model.model.embed_tokens``; otherwise it is
    at ``decoder.model.embed_tokens``. This helper hides the difference so
    callers can stay agnostic of the LoRA setting.
    """
    if isinstance(decoder, PeftModel):
        return decoder.model.model.embed_tokens
    return decoder.model.embed_tokens


_LSA = os.environ.get("LATENT_SPLIT_ATTN") == "1"
_LDA = os.environ.get("LATENT_DEC_ATTN") == "1"
# 注册要能单开 encoder 侧:官方 layout(无 cont_layout)不产生 dec_roles,
# 只能设 LATENT_SPLIT_ATTN=1;而 _LSA_NAME 原先写在 _LDA 块里,单开会 NameError。
if _LSA or _LDA:
    from .latent_attn import (register as _lsa_register, set_ctx as _lsa_set,
                              clear_ctx as _lsa_clear, build_perm as _lsa_perm,
                              ALIGN as _LSA_ALIGN)
    _LSA_NAME = _lsa_register()
if _LDA:
    from .latent_attn import (register_dec as _lda_register, set_dec_ctx as _lda_set,
                              build_dec_perm as _lda_perm)
    _LDA_NAME = _lda_register()
# 官方 layout(无 cont_layout)只开 LATENT_SPLIT_ATTN 时,decoder 用 repro 自己的 supervision mask_mod
_LSUP = _LSA and not _LDA
if _LSUP:
    from .latent_attn import register_dec as _sup_register, set_sup_ctx as _sup_set
    _LDA_NAME = _sup_register()


def _get_decoder_lm_head(decoder):
    """Return the decoder's output head (lm_head) regardless of PEFT wrapping.

    Mirrors ``_get_decoder_embed_tokens``. Note the path has one fewer ``model``
    level than the input embedding: for ``XForCausalLM`` the head is at
    ``decoder.lm_head`` while the embedding is at ``decoder.model.embed_tokens``.
    Needed for untied models (Qwen2.5-Math-7B has tie_word_embeddings=False),
    where decoding a hidden state into a token distribution must use lm_head,
    not the input embedding matrix.
    """
    if isinstance(decoder, PeftModel):
        return decoder.model.lm_head
    return decoder.lm_head


class LatentSFTStage1Encoder(nn.Module):
    """Stage-1 Encoder training wrapper.

    Architecture
    ------------
    * ``encoder`` — an AutoModel loaded from ``encoder_name_or_path`` and extended
      with a single learnable ``<|compress_token|>``. Its hidden states at the
      compress positions are projected onto the decoder vocabulary via a
      (top-k) softmax interpolation over the decoder embedding table
      (see ``softmax_over_embedding_topk``).
    * ``decoder`` — a frozen AutoModelForCausalLM used only to compute the
      language modeling loss. Its embedding table provides the basis for the
      superposition embedding that replaces latent-token positions.

    LoRA target modules
    -------------------
    ``embed_tokens`` is intentionally included in ``target_modules`` because the
    tokenizer adds a new ``<|compress_token|>`` and the encoder therefore needs
    to learn a representation for it; the LoRA adapters on ``embed_tokens``
    provide the trainable parameters for this new token while the rest of the
    vocabulary stays close to the pretrained embedding.
    """

    def __init__(self,
        encoder_name_or_path: str = None,  
        decoder_name_or_path: str = None,
        bfloat16: bool = False, 
        use_flash_attention_2: bool = False, 
        lora_tune: bool = False, 
        lora_path: str = None, 
        lora_rank: int = 32, 
        lora_dropout: float = 0.1, 
        save_path: str = None,
        topk_interpolation: int = 5,
        training: bool = True,
        routed_head: bool = False,
        **kwargs
    ):
        super().__init__()
        self.encoder_name_or_path = encoder_name_or_path
        self.decoder_name_or_path = decoder_name_or_path
        # NOTE: we intentionally use sdpa instead of flash-attention-2 here.
        # The training code relies on a custom (non-causal) attention mask for
        # the latent-token induction / supervision masks, which flash-attn-2
        # does not support.
        self.encoder = AutoModel.from_pretrained(
            self.encoder_name_or_path,
            attn_implementation=(_LSA_NAME if _LSA else 'sdpa'),
            use_cache=False,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if bfloat16 else torch.float16
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.encoder_name_or_path)
        self.compress_token = '<|compress_token|>'
        self.topk_interpolation = topk_interpolation  
        
        if training: 
            if self.tokenizer.pad_token is None:
                if 'deepseek' in decoder_name_or_path.lower() or 'qwen' in decoder_name_or_path.lower():
                    self.tokenizer.pad_token = self.tokenizer.eos_token  # <|endoftext|>
                elif 'llama' in decoder_name_or_path.lower():
                    self.tokenizer.pad_token_id = 128001 # eos_token appears in LLaMA 3.2's command template, so a different token is used for padding
                else:
                    raise ValueError("Unsupported model type")
        
            special_tokens_dict = {'additional_special_tokens': [self.compress_token]} 
            self.tokenizer.add_special_tokens(special_tokens_dict)
            self.encoder.resize_token_embeddings(len(self.tokenizer))

        # Persist the base encoder (vocab-resized, pre-LoRA) exactly once on
        # the main process, and skip it when a previous run already wrote it
        # so that resuming training does not silently overwrite it.
        if training and _is_main_process() and save_path is not None:
            base_model_dir = os.path.join(save_path, 'base_model')
            if not os.path.exists(base_model_dir) or not os.listdir(base_model_dir):
                self.save(base_model_dir)

        self.compress_token_id = self.tokenizer.convert_tokens_to_ids(self.compress_token)
        
        self.latent_token_ids = self.tokenizer(['<think>','</think>'], add_special_tokens=False)['input_ids']
        
        self.lora_tune = lora_tune
        self.save_path = save_path

        if lora_tune:
            if lora_path is not None:
                self.encoder = PeftModel.from_pretrained(
                    self.encoder, lora_path
            )
            else:
                lora_cfg = LoraConfig(
                    r=lora_rank,
                    lora_alpha=lora_rank * 2,
                    # ``embed_tokens`` is included so that LoRA can learn the
                    # newly added ``<|compress_token|>`` embedding.
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj","embed_tokens"],
                    lora_dropout=lora_dropout,
                    bias="none",
                    task_type=TaskType.FEATURE_EXTRACTION,
                )
                
                self.encoder = get_peft_model(self.encoder, lora_cfg)

         
        self.decoder = AutoModelForCausalLM.from_pretrained(  self.decoder_name_or_path, 
            attn_implementation=(_LDA_NAME if (_LDA or _LSUP) else 'sdpa'),
            torch_dtype=torch.bfloat16 if bfloat16 else torch.float16,
            use_cache=True,
            trust_remote_code=True
        )
        self.init_decoder()

        self.routed_lm_head = None
        if routed_head:
            # readout 用 lm_head:Qwen2.5-Math-7B 是 untied(tie_word_embeddings=False),
            # embed_tokens 不能当输出头。llama 是 tied,两者同张量,故旧代码在 llama 上等价。
            base_w = _get_decoder_lm_head(self.decoder).weight
            self.routed_lm_head = RoutedLMHead(base_w, expert_ks=tuple(kwargs.get("expert_ks") or (2, 3)), r=lora_rank, alpha=lora_rank * 2)
            n_exp = sum(p.numel() for p in self.routed_lm_head.parameters())
            print(f"[routed_head] ENABLED experts=(2,3) r={lora_rank} trainable={n_exp/1e6:.1f}M", flush=True)
        
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100)

    def freeze_model(self, model):
        for _, param in model.named_parameters():
            param.requires_grad = False

    def print_trainable_parameters(self, model):
        trainable_parameters = 0
        all_param = 0
        for _, param in model.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_parameters += param.numel()
        print(f"trainable params: {trainable_parameters} || all params: {all_param} || trainable%: {100 * trainable_parameters / all_param}")

    def init_decoder(self):
        # The decoder participates only in forward passes (frozen); no need to
        # enable gradient checkpointing on it.
        self.freeze_model(self.decoder)
        self.decoder.eval()

    def gradient_checkpointing_enable(self, **kwargs):
        self.encoder.config.use_cache = False
        self.encoder.enable_input_require_grads()
        self.encoder.gradient_checkpointing_enable(**kwargs)


    def _compress(self, 
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None, 
    ):
        if _LSA:
            # 序列重排成 [正常 token | 压缩符 | pad],position_ids 传原位置(RoPE 不变)。
            # 重排只在这里做一次,28 层共用 —— attention 里因此零 gather/scatter。
            is_comp = input_ids == self.compress_token_id
            pad_id = self.tokenizer.pad_token_id
            valid = (input_ids != pad_id) if pad_id is not None else torch.ones_like(is_comp)
            B, T0 = input_ids.shape
            Tp = ((T0 + _LSA_ALIGN - 1) // _LSA_ALIGN) * _LSA_ALIGN
            if Tp > T0:                      # 对齐到 ALIGN,压住 torch.compile 的重编译种类
                pv = pad_id if pad_id is not None else 0
                input_ids = F.pad(input_ids, (0, Tp - T0), value=pv)
                is_comp = F.pad(is_comp, (0, Tp - T0), value=False)
                valid = F.pad(valid, (0, Tp - T0), value=False)
            perm, n_valid, cbound = _lsa_perm(is_comp, valid)
            ids_p = torch.gather(input_ids, 1, perm)
            # 注意:不能在 forward 后清 ctx —— encoder 开了 gradient checkpointing,
            # 反向时会重放 forward 并再次进入 attention。下一个 batch 的 set_ctx 会覆盖。
            if getattr(self, "_ckpt_cnt", None) is not None:
                self._ckpt_cnt[0] = 0        # 每个 batch 重新从第 0 层数起
            _lsa_set(perm, n_valid, cbound)
            compress_outputs = self.encoder(ids_p, attention_mask=None, position_ids=perm)
            hp = compress_outputs.last_hidden_state                  # [B,Tp,h] 重排序
            h = torch.zeros_like(hp).scatter(
                1, perm.unsqueeze(-1).expand(-1, -1, hp.shape[-1]), hp)
            return h[:, :T0]

        compress_outputs = self.encoder(input_ids, attention_mask = attention_mask)

        return compress_outputs.last_hidden_state


    def forward(
        self, 
        input_ids: torch.LongTensor = None, 
        attention_mask: Optional[torch.Tensor] = None,
        cot_ids: torch.LongTensor = None, 
        cot_attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        **kwargs
    ):

        import os as _os
        import time as _time
        _LSFT_T = _os.environ.get("LSFT_TIME") == "1"
        if _LSFT_T:
            _n = getattr(self, "_lsft_calls", 0)
            self._lsft_calls = _n + 1
            _LSFT_T = 80 <= _n < 96 and int(_os.environ.get("RANK", "0")) == 0
        if _LSFT_T:
            torch.cuda.synchronize(); _t0 = _time.time()

        compress_embedding = self._compress(cot_ids, cot_attention_mask)
        bs, _, _ = compress_embedding.shape
        if _LSFT_T:
            torch.cuda.synchronize()
            print("[T] encoder(_compress) %.2fs  cot_ids=%s" % (_time.time() - _t0, tuple(cot_ids.shape)), flush=True)
            _t0 = _time.time()
        
        compress_mask = (cot_ids ==  self.compress_token_id)
        
        decoder_mask = (input_ids == -100)  #bs:seq torch.BoolTensor
        # Do not mutate the caller's tensor in place; Trainer may reuse the
        # same batch across multiple forwards (e.g. gradient accumulation or
        # loss recomputation), in which case an in-place write would erase the
        # -100 markers for subsequent passes.
        input_ids = input_ids.clone()
        input_ids[decoder_mask] = self.tokenizer.pad_token_id # Temporarily use pad_token_id as a placeholder
        decoder_embed_tokens = _get_decoder_embed_tokens(self.decoder)
        decoder_lm_head = _get_decoder_lm_head(self.decoder)  # untied 模型:readout 必须走 lm_head
        inputs_embeds = decoder_embed_tokens(input_ids)  # [bs, seq, h]

        bs, seq_len, h = inputs_embeds.shape

        # === Scatter new_b back to [seq, h], stacking sample-wise ===
        emb_list = []
        for b in range(bs):
            compress_idx = compress_mask[b].nonzero(as_tuple=False).squeeze(-1)   # [m]
            decoder_idx  = decoder_mask[b].nonzero(as_tuple=False).squeeze(-1)    # [m]
            _k_keep = None
            try:
                _lk = latent_k
            except NameError:
                _lk = kwargs.get("latent_k")
            if kwargs.get("k1_skip") and _lk is not None and compress_idx.numel() > 0:
                _k_all = _lk[b][:compress_idx.shape[0]]
                _keep = _k_all >= 2
                compress_idx = compress_idx[_keep]
                _k_keep = _k_all[_keep]
            if compress_idx.numel() == 0:
                # No replacement needed; use the base directly
                emb_list.append(inputs_embeds[b])
                continue

            assert compress_idx.shape[0] == decoder_idx.shape[0], \
                f"Sample {b}: mismatch between number of compress_ids and -100 labels"

            # 1) Extract the segment to be mapped to the vocabulary (from encoder, requires gradient flow)
            x_b = compress_embedding[b, compress_idx]          # [m, h]

            # 2) Softmax over decoder's embedding.weight → expected embedding
            if self.routed_lm_head is not None:
                latent_k = kwargs.get("latent_k")
                assert latent_k is not None, "routed_head requires latent_k in the batch"
                k_b = _k_keep if _k_keep is not None else latent_k[b][:compress_idx.shape[0]]
                W = self.routed_lm_head.weight              # readout(lm_head)
                W_mix = decoder_embed_tokens.weight         # mixing 回 decoder 的输入嵌入空间
                logits_b = self.routed_lm_head(x_b.to(dtype=W.dtype, device=W.device), k_b)
                topk_logits, topk_indices = torch.topk(logits_b, k=self.topk_interpolation, dim=-1)
                topk_probs = torch.softmax(topk_logits.float(), dim=-1).to(W_mix.dtype)
                new_b = (F.embedding(topk_indices, W_mix) * topk_probs.unsqueeze(-1)).sum(dim=1)
            else:
                new_b, _, _ = softmax_over_embedding_topk(
                    x_b,
                    decoder_embed_tokens,
                    self.topk_interpolation,
                    temperature=1.0,
                    use_cosine=False,
                    readout=decoder_lm_head,
                )

            # 3) Use scatter with row indices to write new_b back into [seq, h]
            idx_exp = decoder_idx.unsqueeze(-1).expand(-1, h)  # [m, h]
            replaced = inputs_embeds[b].scatter(0, idx_exp, new_b)      # [seq, h]

            emb_list.append(replaced)

        inputs_embeds = torch.stack(emb_list, dim=0)           # [bs, seq, h]

        if _LSFT_T:
            torch.cuda.synchronize()
            print("[T] latent-replace loop %.2fs  inputs_embeds=%s" % (_time.time() - _t0, tuple(inputs_embeds.shape)), flush=True)
            _t0 = _time.time()

        _lda_inv = None
        if _LDA:
            # 与 encoder 同样的手段:序列重排成 [main | r4 | intra 分组 | pad],
            # 让 intra 聚成块对角、main 成为标准 causal。计算块 312->110,full 占比 0%->89%。
            # 注意 position_ids 要跟着 perm 走(decoder 的位置不是 0..T-1,不能直接传 perm)。
            _dp = _lda_perm(kwargs["dec_roles"], kwargs["dec_anchor"], kwargs["dec_valid"])
            _perm, _lda_inv = _dp[0], _dp[1]
            _lda_set(*_dp)
            _h = inputs_embeds.shape[-1]
            inputs_embeds = torch.gather(
                inputs_embeds, 1, _perm.unsqueeze(-1).expand(-1, -1, _h))
            _pos = torch.gather(position_ids, 1, _perm) if position_ids is not None else _perm
            # logits 是 [B,T,152064](~5GB),逆排比省下来的还贵 —— 改成把 pred_pos 映射过去
            decoder_outputs = self.decoder(inputs_embeds=inputs_embeds,
                attention_mask=None, position_ids=_pos)
        else:
            if _LSUP:
                _sup_set(input_ids.masked_fill(decoder_mask, -100), self.latent_token_ids[-1], self.tokenizer.pad_token_id)
                attention_mask = None
            decoder_outputs = self.decoder(inputs_embeds=inputs_embeds,
                attention_mask = attention_mask,
                position_ids = position_ids
            )

        logits = decoder_outputs.logits
        if _LSFT_T:
            torch.cuda.synchronize()
            print("[T] decoder fwd %.2fs  logits=%s %s" % (_time.time() - _t0, tuple(logits.shape), logits.dtype), flush=True)
            _t0 = _time.time()
            _LSFT_T_LOSS = True

        loss = None
        pred_pos = kwargs.get("pred_pos")
        if pred_pos is not None:
            pred_tgt = kwargs["pred_tgt"]
            flat_logits = []
            flat_tgt = []
            for b in range(bs):
                sel = pred_pos[b] >= 0
                _pp = pred_pos[b][sel]
                if _lda_inv is not None:      # logits 是重排序的,把取样位置一起映射过去
                    _pp = _lda_inv[b, _pp]
                flat_logits.append(logits[b, _pp])
                flat_tgt.append(pred_tgt[b][sel])
            flat_logits = torch.cat(flat_logits, dim=0)
            flat_tgt = torch.cat(flat_tgt, dim=0).to(flat_logits.device)
            loss = self.loss_fct(flat_logits.view(-1, self.decoder.config.vocab_size), flat_tgt.view(-1))
            if _LSFT_T:
                torch.cuda.synchronize()
                print("[T] loss %.2fs  flat_logits=%s" % (_time.time() - _t0, tuple(flat_logits.shape)), flush=True)
        elif labels is not None:
            # Shift so that tokens < n predict n
            # 只在有监督的位置算 CE(与 CrossEntropyLoss(ignore_index=-100, mean) 数值等价)。
            # 全序列 [B,T,V] 的 contiguous 拷贝 + fp32 log_softmax 在 mb=2、关 gc 时会 OOM。
            shift_labels = labels[..., 1:].to(logits.device)
            _sel = shift_labels != -100
            if _sel.any():
                loss = self.loss_fct(logits[..., :-1, :][_sel], shift_labels[_sel])
            else:
                loss = logits.sum() * 0.0

        return CompressOutput(
            loss=loss,
            logits=logits,
        )

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        # 作者原实现(本文件 279 行)只给 encoder 开、decoder 从不开 —— 所以 decoder 的完整
        # 激活一直占着显存,--gradient_checkpointing False 会把 encoder 那份也加进来而 OOM。
        # 这里把 encoder 从"每层都存"放宽成"隔 LATENT_CKPT_EVERY 层存一次",用显存换重算时间。
        kw = {"gradient_checkpointing_kwargs": gradient_checkpointing_kwargs} \
             if gradient_checkpointing_kwargs is not None else {}
        self.encoder.gradient_checkpointing_enable(**kw)
        # 作者原设计 decoder 不开 gc,它的完整激活一直占着显存(~55GB)。
        # LATENT_FULL_GC=1 把 decoder 也开上:显存大降,代价是反向多一遍 decoder 重算。
        _full = os.environ.get("LATENT_FULL_GC") == "1"
        if _full:
            self.decoder.gradient_checkpointing_enable(**kw)
        every = int(os.environ.get("LATENT_CKPT_EVERY", "1"))
        if every > 1:
            base_fn = self.encoder._gradient_checkpointing_func
            cnt = [0]
            def _sel(func, *a, **kw2):
                i = cnt[0]; cnt[0] += 1
                if i % every == 0:
                    return base_fn(func, *a, **kw2)
                return func(*a, **kw2)      # 这一层不 checkpoint:激活留着,反向不再重算
            self.encoder._gradient_checkpointing_func = _sel
            self._ckpt_cnt = cnt
        print("[ckpt] encoder=ON(every=%d) decoder=%s" % (every, "ON" if _full else "OFF"), flush=True)

    _LDA_HALF_CKPT = True

    def save(self, output_dir: str):
        state_dict = self.encoder.state_dict()
        state_dict = type(state_dict)(
            {k: v.clone().cpu() for k, v in state_dict.items()})
        self.encoder.save_pretrained(output_dir, state_dict=state_dict)
        if getattr(self, "routed_lm_head", None) is not None:
            torch.save(self.routed_lm_head.state_dict(), os.path.join(output_dir, "routed_head.pt"))

class LatentSFTStage1Decoder(nn.Module):
    def __init__(self,
        encoder_name_or_path: str = None,  
        decoder_name_or_path: str = None,
        bfloat16: bool = False, 
        use_flash_attention_2: bool = False, 
        lora_tune: bool = False, 
        lora_path: str = None, 
        lora_rank: int = 32, 
        lora_dropout: float = 0.1, 
        save_path: str = None,
        topk_interpolation: int = 10,
        training: bool = True,
        routed_head_path: str = None,
        **kwargs
    ):
        super().__init__()
        self.encoder_name_or_path = encoder_name_or_path
        self.decoder_name_or_path = decoder_name_or_path
        # NOTE: keep sdpa here; the custom latent induction mask is not
        # compatible with flash-attention-2.
        self.encoder = AutoModel.from_pretrained(
            self.encoder_name_or_path,
            attn_implementation=(_LSA_NAME if _LSA else 'sdpa'),
            use_cache=False,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if bfloat16 else torch.float16
        )
        self.freeze_model(self.encoder)
        self.encoder.eval()
        self.topk_interpolation = topk_interpolation  

        self.tokenizer = AutoTokenizer.from_pretrained(self.encoder_name_or_path )
        self.compress_token = '<|compress_token|>'   
        self.decoder = AutoModelForCausalLM.from_pretrained(  self.decoder_name_or_path, 
            attn_implementation=(_LDA_NAME if (_LDA or _LSUP) else 'sdpa'),
            torch_dtype=torch.bfloat16 if bfloat16 else torch.float16,
            use_cache=True,
            trust_remote_code=True
        )

        # Persist the base decoder exactly once on the main process; skip if a
        # previous run already wrote it so that resume does not silently
        # overwrite it.
        if training and _is_main_process() and save_path is not None:
            base_model_dir = os.path.join(save_path, 'base_model')
            if not os.path.exists(base_model_dir) or not os.listdir(base_model_dir):
                self.save(base_model_dir)

        self.compress_token_id = self.tokenizer.convert_tokens_to_ids(self.compress_token)
        self.latent_token_ids = self.tokenizer(['<think>','</think>'], add_special_tokens=False)['input_ids']

        self.lora_tune = lora_tune
        self.save_path = save_path

        if lora_tune:
            if lora_path is not None:
                self.decoder = PeftModel.from_pretrained(
                    self.decoder, lora_path
            )
            else:
                lora_cfg = LoraConfig(
                    r=lora_rank,
                    lora_alpha=lora_rank * 2,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    lora_dropout=lora_dropout,
                    bias="none",
                    task_type=TaskType.CAUSAL_LM,
                )
                
                self.decoder = get_peft_model(self.decoder, lora_cfg)

        self.routed_lm_head = None
        if routed_head_path is not None:
            # readout 用 lm_head:Qwen2.5-Math-7B 是 untied(tie_word_embeddings=False),
            # embed_tokens 不能当输出头。llama 是 tied,两者同张量,故旧代码在 llama 上等价。
            base_w = _get_decoder_lm_head(self.decoder).weight
            self.routed_lm_head = RoutedLMHead(base_w, expert_ks=tuple(kwargs.get("expert_ks") or (2, 3)), r=lora_rank, alpha=lora_rank * 2)
            sd = torch.load(routed_head_path, map_location="cpu", weights_only=True)
            missing, unexpected = self.routed_lm_head.load_state_dict(sd, strict=False)
            assert not unexpected, f"unexpected keys in routed head ckpt: {unexpected}"
            # frozen at this stage: the experts were trained with the (now frozen) encoder
            for prm in self.routed_lm_head.parameters():
                prm.requires_grad_(False)
            n_exp = sum(prm.numel() for prm in self.routed_lm_head.parameters())
            print(f"[routed_head] LOADED (frozen) from {routed_head_path} params={n_exp/1e6:.1f}M", flush=True)

        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100)


    def freeze_model(self, model):
        for _, param in model.named_parameters():
            param.requires_grad = False

    def print_trainable_parameters(self, model):
        trainable_parameters = 0
        all_param = 0
        for _, param in model.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_parameters += param.numel()
        print(f"trainable params: {trainable_parameters} || all params: {all_param} || trainable%: {100 * trainable_parameters / all_param}")

    def gradient_checkpointing_enable(self, **kwargs):
        self.decoder.config.use_cache = False
        self.decoder.enable_input_require_grads()
        self.decoder.gradient_checkpointing_enable(**kwargs)

    def _compress(self, 
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None, 
    ):
        
        if _LSA:
            # 与 Encoder 段同一套:重排成 [正常 token | 压缩符 | pad],position_ids 传原位置,
            # 28 层共用一次重排,attention 里零 gather。
            is_comp = input_ids == self.compress_token_id
            pad_id = self.tokenizer.pad_token_id
            valid = (input_ids != pad_id) if pad_id is not None else torch.ones_like(is_comp)
            B, T0 = input_ids.shape
            Tp = ((T0 + _LSA_ALIGN - 1) // _LSA_ALIGN) * _LSA_ALIGN
            if Tp > T0:
                pv = pad_id if pad_id is not None else 0
                input_ids = F.pad(input_ids, (0, Tp - T0), value=pv)
                is_comp = F.pad(is_comp, (0, Tp - T0), value=False)
                valid = F.pad(valid, (0, Tp - T0), value=False)
            perm, n_valid, cbound = _lsa_perm(is_comp, valid)
            ids_p = torch.gather(input_ids, 1, perm)
            _lsa_set(perm, n_valid, cbound)
            compress_outputs = self.encoder(ids_p, attention_mask=None, position_ids=perm)
            hp = compress_outputs.last_hidden_state
            h = torch.zeros_like(hp).scatter(
                1, perm.unsqueeze(-1).expand(-1, -1, hp.shape[-1]), hp)
            return h[:, :T0]

        compress_outputs = self.encoder(input_ids, attention_mask=attention_mask)

        return compress_outputs.last_hidden_state


    def forward(
        self, 
        input_ids: torch.LongTensor = None, 
        attention_mask: Optional[torch.Tensor] = None,
        cot_ids: torch.LongTensor = None, 
        cot_attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        **kwargs
    ):

        compress_embedding = self._compress(cot_ids, cot_attention_mask)
        bs, _, _ = compress_embedding.shape
        
        compress_mask = (cot_ids ==  self.compress_token_id) # bs:seq torch.BoolTensor
       
        decoder_mask = (input_ids == -100)  #bs:seq torch.BoolTensor

        # Clone to avoid mutating the caller's tensor across repeated forwards.
        input_ids = input_ids.clone()
        input_ids[decoder_mask] = self.tokenizer.pad_token_id 
        decoder_embed_tokens = _get_decoder_embed_tokens(self.decoder)
        decoder_lm_head = _get_decoder_lm_head(self.decoder)  # untied 模型:readout 必须走 lm_head
        inputs_embeds = decoder_embed_tokens(input_ids) 

        bs, seq_len, h = inputs_embeds.shape

        emb_list = []
        for b in range(bs):
            compress_idx = compress_mask[b].nonzero(as_tuple=False).squeeze(-1)   # [m]
            decoder_idx  = decoder_mask[b].nonzero(as_tuple=False).squeeze(-1)    # [m]
            _k_keep = None
            try:
                _lk = latent_k
            except NameError:
                _lk = kwargs.get("latent_k")
            if kwargs.get("k1_skip") and _lk is not None and compress_idx.numel() > 0:
                _k_all = _lk[b][:compress_idx.shape[0]]
                _keep = _k_all >= 2
                compress_idx = compress_idx[_keep]
                _k_keep = _k_all[_keep]
            if compress_idx.numel() == 0:
                emb_list.append(inputs_embeds[b])
                continue

            assert compress_idx.shape[0] == decoder_idx.shape[0], \
                f"Sample {b}: mismatch between number of compress_ids and -100 labels"

            if self.routed_lm_head is not None:
                latent_k = kwargs.get("latent_k")
                assert latent_k is not None, "routed_head requires latent_k in the batch"
                x_b = compress_embedding[b, compress_idx]
                k_b = _k_keep if _k_keep is not None else latent_k[b][:compress_idx.shape[0]]
                W = self.routed_lm_head.weight              # readout(lm_head)
                W_mix = decoder_embed_tokens.weight         # mixing 回 decoder 的输入嵌入空间
                logits_b = self.routed_lm_head(x_b.to(dtype=W.dtype, device=W.device), k_b)
                topk_logits, topk_indices = torch.topk(logits_b, k=self.topk_interpolation, dim=-1)
                topk_probs = torch.softmax(topk_logits.float(), dim=-1).to(W_mix.dtype)
                new_b = (F.embedding(topk_indices, W_mix) * topk_probs.unsqueeze(-1)).sum(dim=1)
            else:
                new_b, _, _ = softmax_over_embedding_topk(
                    compress_embedding[b, compress_idx],
                    decoder_embed_tokens,
                    top_k=self.topk_interpolation,
                    temperature=1.0,
                    use_cosine=False,
                    readout=decoder_lm_head,
                )

            idx_exp = decoder_idx.unsqueeze(-1).expand(-1, h)  # [m, h]
            replaced = inputs_embeds[b].scatter(0, idx_exp, new_b)      # [seq, h]

            emb_list.append(replaced)

        inputs_embeds = torch.stack(emb_list, dim=0)           # [bs, seq, h]

        _lda_inv = None
        if _LDA:
            _dp = _lda_perm(kwargs["dec_roles"], kwargs["dec_anchor"], kwargs["dec_valid"])
            _perm, _lda_inv = _dp[0], _dp[1]
            _lda_set(*_dp)
            _h = inputs_embeds.shape[-1]
            inputs_embeds = torch.gather(
                inputs_embeds, 1, _perm.unsqueeze(-1).expand(-1, -1, _h))
            _pos = torch.gather(position_ids, 1, _perm) if position_ids is not None else _perm
            decoder_outputs = self.decoder(inputs_embeds=inputs_embeds,
                attention_mask=None, position_ids=_pos)
        else:
            if _LSUP:
                _sup_set(input_ids.masked_fill(decoder_mask, -100), self.latent_token_ids[-1], self.tokenizer.pad_token_id)
                attention_mask = None
            decoder_outputs = self.decoder(inputs_embeds=inputs_embeds,
                attention_mask = attention_mask,
                position_ids = position_ids
            )

        logits = decoder_outputs.logits

        loss = None
        pred_pos = kwargs.get("pred_pos")
        if pred_pos is not None:
            # designed supervision pairs: loss = CE(logits[predictor], target token)
            pred_tgt = kwargs["pred_tgt"]
            flat_logits = []
            flat_tgt = []
            for b in range(bs):
                sel = pred_pos[b] >= 0
                _pp = pred_pos[b][sel]
                if _lda_inv is not None:
                    _pp = _lda_inv[b, _pp]
                flat_logits.append(logits[b, _pp])
                flat_tgt.append(pred_tgt[b][sel])
            flat_logits = torch.cat(flat_logits, dim=0)
            flat_tgt = torch.cat(flat_tgt, dim=0).to(flat_logits.device)
            loss = self.loss_fct(flat_logits.view(-1, self.decoder.config.vocab_size), flat_tgt.view(-1))
        elif labels is not None:
            # Shift so that tokens < n predict n
            # 只在有监督的位置算 CE(与 CrossEntropyLoss(ignore_index=-100, mean) 数值等价)。
            # 全序列 [B,T,V] 的 contiguous 拷贝 + fp32 log_softmax 在 mb=2、关 gc 时会 OOM。
            shift_labels = labels[..., 1:].to(logits.device)
            _sel = shift_labels != -100
            if _sel.any():
                loss = self.loss_fct(logits[..., :-1, :][_sel], shift_labels[_sel])
            else:
                loss = logits.sum() * 0.0

        return CompressOutput(
            loss=loss,
            logits=logits,
        )

    def save(self, output_dir: str):
        state_dict = self.decoder.state_dict()
        state_dict = type(state_dict)(
            {k: v.clone().cpu() for k, v in state_dict.items()})
        self.decoder.save_pretrained(output_dir, state_dict=state_dict)
        if getattr(self, "routed_lm_head", None) is not None:
            torch.save(self.routed_lm_head.state_dict(), os.path.join(output_dir, "routed_head.pt"))


class LatentSFTStage1Union(nn.Module):
    def __init__(self,
        encoder_name_or_path: str = None,  
        decoder_name_or_path: str = None,
        bfloat16: bool = False, 
        use_flash_attention_2: bool = False, 
        lora_tune: bool = False, 
        lora_path: str = None, 
        lora_rank: int = 32, 
        lora_dropout: float = 0.1, 
        save_path: str = None,
        topk_interpolation: int = 10,
        training: bool = True,
        routed_head_path: str = None,
        expert_ks=(2, 3),
        **kwargs
    ):
        super().__init__()
        self.encoder_name_or_path = encoder_name_or_path
        self.decoder_name_or_path = decoder_name_or_path
        # encoder 走和 stage1-encoder 段完全相同的 latent-split attention(FA4),
        # 否则 union 段会退回稠密 mask,既慢又和前两段的算子不一致。
        self.encoder = AutoModel.from_pretrained(
            self.encoder_name_or_path,
            attn_implementation=(_LSA_NAME if _LSA else 'sdpa'),
            use_cache=False,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if bfloat16 else torch.float16
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.encoder_name_or_path )
        self.compress_token = '<|compress_token|>'   
        self.decoder = AutoModelForCausalLM.from_pretrained(  self.decoder_name_or_path, 
            attn_implementation=(_LDA_NAME if (_LDA or _LSUP) else 'sdpa'),
            torch_dtype=torch.bfloat16 if bfloat16 else torch.float16,
            use_cache=True,
            trust_remote_code=True
        )
        self.topk_interpolation = topk_interpolation  

        self.compress_token_id = self.tokenizer.convert_tokens_to_ids(self.compress_token)
        self.latent_token_ids = self.tokenizer(['<think>','</think>'], add_special_tokens=False)['input_ids']
        
        self.lora_tune = lora_tune
        self.save_path = save_path
        

        if lora_tune:
            if lora_path is not None:
                # union 要在 encoder/decoder 段的 LoRA 上继续训:peft 默认 is_trainable=False 会把 LoRA 全冻住
                # (mix 线 union ckpt-1865 的 LoRA 与初始化逐张量完全相同;repro union 直接 empty parameter list)
                self.encoder = PeftModel.from_pretrained(
                    self.encoder, os.path.join(lora_path,'encoder_weight'), is_trainable=True
            )
                self.decoder = PeftModel.from_pretrained(
                    self.decoder, os.path.join(lora_path,'decoder_weight'), is_trainable=True
            )
                if int(os.environ.get('LOCAL_RANK', '0')) == 0:
                    for _n, _m in (('encoder', self.encoder), ('decoder', self.decoder)):
                        _t = sum(p.numel() for p in _m.parameters() if p.requires_grad)
                        print(f'[union] {_n} LoRA trainable params = {_t}', flush=True)
                
            else:
                encoder_lora_cfg = LoraConfig(
                    r=lora_rank,
                    lora_alpha=lora_rank * 2,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj","embed_tokens"],
                    lora_dropout=lora_dropout,
                    bias="none",
                    task_type=TaskType.FEATURE_EXTRACTION,
                )
                
                self.encoder = get_peft_model(self.encoder, encoder_lora_cfg)

                decoder_lora_cfg = LoraConfig(
                    r=lora_rank,
                    lora_alpha=lora_rank * 2,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    lora_dropout=lora_dropout,
                    bias="none",
                    task_type=TaskType.CAUSAL_LM,
                )
                
                self.decoder = get_peft_model(self.decoder, decoder_lora_cfg)

        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100)

        self.routed_lm_head = None
        if routed_head_path is not None:
            # readout 用 lm_head:Qwen2.5-Math-7B 是 untied(tie_word_embeddings=False),
            # embed_tokens 不能当输出头。llama 是 tied,两者同张量,故旧代码在 llama 上等价。
            base_w = _get_decoder_lm_head(self.decoder).weight
            self.routed_lm_head = RoutedLMHead(base_w, expert_ks=tuple(expert_ks or (2, 3)), r=lora_rank, alpha=lora_rank * 2)
            sd = torch.load(routed_head_path, map_location="cpu", weights_only=True)
            missing, unexpected = self.routed_lm_head.load_state_dict(sd, strict=False)
            assert not unexpected, f"unexpected keys in routed head ckpt: {unexpected}"
            self.routed_lm_head.requires_grad_(True)  # union: experts train jointly with both LoRAs
            print(f"[routed_head] UNION LOADED (trainable) from {routed_head_path}", flush=True)

    def freeze_model(self, model):
        for _, param in model.named_parameters():
            param.requires_grad = False

    def print_trainable_parameters(self, model):
        trainable_parameters = 0
        all_param = 0
        for _, param in model.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_parameters += param.numel()
        print(f"trainable params: {trainable_parameters} || all params: {all_param} || trainable%: {100 * trainable_parameters / all_param}")

    def gradient_checkpointing_enable(self, **kwargs):
        self.encoder.config.use_cache = False
        self.encoder.enable_input_require_grads()
        self.encoder.gradient_checkpointing_enable(**kwargs)

        self.decoder.config.use_cache = False
        self.decoder.enable_input_require_grads()
        self.decoder.gradient_checkpointing_enable(**kwargs)

    def _compress(self, 
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        if _LSA:
            # 与 Encoder 段同一套:重排成 [正常 token | 压缩符 | pad],position_ids 传原位置。
            is_comp = input_ids == self.compress_token_id
            pad_id = self.tokenizer.pad_token_id
            valid = (input_ids != pad_id) if pad_id is not None else torch.ones_like(is_comp)
            B, T0 = input_ids.shape
            Tp = ((T0 + _LSA_ALIGN - 1) // _LSA_ALIGN) * _LSA_ALIGN
            if Tp > T0:
                pv = pad_id if pad_id is not None else 0
                input_ids = F.pad(input_ids, (0, Tp - T0), value=pv)
                is_comp = F.pad(is_comp, (0, Tp - T0), value=False)
                valid = F.pad(valid, (0, Tp - T0), value=False)
            perm, n_valid, cbound = _lsa_perm(is_comp, valid)
            ids_p = torch.gather(input_ids, 1, perm)
            if getattr(self, "_ckpt_cnt", None) is not None:
                self._ckpt_cnt[0] = 0
            _lsa_set(perm, n_valid, cbound)
            compress_outputs = self.encoder(ids_p, attention_mask=None, position_ids=perm)
            hp = compress_outputs.last_hidden_state
            h = torch.zeros_like(hp).scatter(
                1, perm.unsqueeze(-1).expand(-1, -1, hp.shape[-1]), hp)
            return h[:, :T0]

        compress_outputs = self.encoder(input_ids, attention_mask = attention_mask)

        return compress_outputs.last_hidden_state

    def forward(
        self, 
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        cot_ids: torch.LongTensor = None, 
        cot_attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        **kwargs
    ):

        compress_embedding = self._compress(cot_ids, cot_attention_mask)
        bs, _, _ = compress_embedding.shape
        
        compress_mask = (cot_ids ==  self.compress_token_id) # bs:seq torch.BoolTensor
        
        decoder_mask = (input_ids == -100)  #bs:seq torch.BoolTensor

        # Clone to avoid mutating the caller's tensor across repeated forwards.
        input_ids = input_ids.clone()
        input_ids[decoder_mask] = self.tokenizer.pad_token_id 
        decoder_embed_tokens = _get_decoder_embed_tokens(self.decoder)
        decoder_lm_head = _get_decoder_lm_head(self.decoder)  # untied 模型:readout 必须走 lm_head
        base = decoder_embed_tokens(input_ids) # [bs, seq, h], requires_grad=False
        inputs_embeds = base.clone()  

        bs, seq_len, h = inputs_embeds.shape

        emb_list = []
        for b in range(bs):
            compress_idx = compress_mask[b].nonzero(as_tuple=False).squeeze(-1)   # [m]
            decoder_idx  = decoder_mask[b].nonzero(as_tuple=False).squeeze(-1)    # [m]
            _k_keep = None
            _lk = kwargs.get("latent_k")
            if kwargs.get("k1_skip") and _lk is not None and compress_idx.numel() > 0:
                _k_all = _lk[b][:compress_idx.shape[0]]
                _keep = _k_all >= 2
                compress_idx = compress_idx[_keep]
                _k_keep = _k_all[_keep]

            assert compress_idx.shape[0] == decoder_idx.shape[0], \
                f"Sample {b}: mismatch between number of compress_ids and -100 labels"

            if self.routed_lm_head is not None:
                assert _lk is not None, "routed_head requires latent_k in the batch"
                x_b = compress_embedding[b, compress_idx]
                k_b = _k_keep if _k_keep is not None else _lk[b][:compress_idx.shape[0]]
                Wr = self.routed_lm_head.weight             # readout(lm_head)
                Wr_mix = _get_decoder_embed_tokens(self.decoder).weight   # mixing 用 embed
                logits_b = self.routed_lm_head(x_b.to(dtype=Wr.dtype, device=Wr.device), k_b)
                topk_logits, topk_indices = torch.topk(logits_b, k=self.topk_interpolation, dim=-1)
                topk_probs = torch.softmax(topk_logits.float(), dim=-1).to(Wr.dtype)
                new_b = (F.embedding(topk_indices, Wr_mix) * topk_probs.unsqueeze(-1)).sum(dim=1)
            else:
                new_b, _, _ = softmax_over_embedding_topk(
                    compress_embedding[b, compress_idx]  ,
                    decoder_embed_tokens,
                    top_k=self.topk_interpolation,              
                    temperature=1.0,
                    use_cosine=False,
                    readout=decoder_lm_head,
                )                                                  # [m, h]

            idx_exp = decoder_idx.unsqueeze(-1).expand(-1, h)  # [m, h]
            replaced = base[b].scatter(0, idx_exp, new_b)      # [seq, h]

            emb_list.append(replaced)

        inputs_embeds = torch.stack(emb_list, dim=0)           # [bs, seq, h]

        _lda_inv = None
        if _LDA:
            # 与 Decoder 段同一套:按 [main|r4|intra] 重排,三轨道可见性交给 flex mask_mod。
            _dp = _lda_perm(kwargs["dec_roles"], kwargs["dec_anchor"], kwargs["dec_valid"])
            _perm, _lda_inv = _dp[0], _dp[1]
            _lda_set(*_dp)
            _h = inputs_embeds.shape[-1]
            inputs_embeds = torch.gather(
                inputs_embeds, 1, _perm.unsqueeze(-1).expand(-1, -1, _h))
            _pos = torch.gather(position_ids, 1, _perm) if position_ids is not None else _perm
            decoder_outputs = self.decoder(inputs_embeds=inputs_embeds,
                attention_mask=None, position_ids=_pos)
        else:
            if _LSUP:
                _sup_set(input_ids.masked_fill(decoder_mask, -100), self.latent_token_ids[-1], self.tokenizer.pad_token_id)
                attention_mask = None
            decoder_outputs = self.decoder(inputs_embeds=inputs_embeds,
                attention_mask = attention_mask,
                position_ids = position_ids
            )

        logits = decoder_outputs.logits

        loss = None
        pred_pos = kwargs.get("pred_pos")
        if pred_pos is not None:
            pred_tgt = kwargs["pred_tgt"]
            flat_logits = []
            flat_tgt = []
            for b in range(bs):
                sel = pred_pos[b] >= 0
                _pp = pred_pos[b][sel]
                if _lda_inv is not None:
                    _pp = _lda_inv[b, _pp]        # 监督位要映射到重排后的坐标
                flat_logits.append(logits[b, _pp])
                flat_tgt.append(pred_tgt[b][sel])
            flat_logits = torch.cat(flat_logits, dim=0)
            flat_tgt = torch.cat(flat_tgt, dim=0).to(flat_logits.device)
            loss = self.loss_fct(flat_logits.view(-1, self.decoder.config.vocab_size), flat_tgt.view(-1))
        elif labels is not None:
            # Shift so that tokens < n predict n
            # 只在有监督的位置算 CE(与 CrossEntropyLoss(ignore_index=-100, mean) 数值等价)。
            # 全序列 [B,T,V] 的 contiguous 拷贝 + fp32 log_softmax 在 mb=2、关 gc 时会 OOM。
            shift_labels = labels[..., 1:].to(logits.device)
            _sel = shift_labels != -100
            if _sel.any():
                loss = self.loss_fct(logits[..., :-1, :][_sel], shift_labels[_sel])
            else:
                loss = logits.sum() * 0.0

        return CompressOutput(
            loss=loss,
            logits=logits,
        )
    def save(self, output_dir: str):
        state_dict = self.encoder.state_dict()
        state_dict = type(state_dict)(
            {k: v.clone().cpu() for k, v in state_dict.items()})
        self.encoder.save_pretrained(output_dir+'/encoder_weight', state_dict=state_dict)

        state_dict = self.decoder.state_dict()
        state_dict = type(state_dict)(
            {k: v.clone().cpu() for k, v in state_dict.items()})
        self.decoder.save_pretrained(output_dir+'/decoder_weight', state_dict=state_dict)
        if getattr(self, "routed_lm_head", None) is not None:
            torch.save(self.routed_lm_head.state_dict(), os.path.join(output_dir, "routed_head.pt"))
