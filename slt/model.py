import torch
import torch.nn as nn
from torch.distributions import Categorical, Bernoulli
from transformers import DynamicCache
from safetensors.torch import load_file
import copy
# ==========================================
# 1. Thought Compressor
# ==========================================
class CompressorLayer(nn.Module):
    def __init__(self, hidden_size, n_heads, intermediate_size):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_size, n_heads, batch_first=True)
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, intermediate_size),
            nn.GELU(),
            nn.Linear(intermediate_size, hidden_size),
        )
        self.ln_2 = nn.LayerNorm(hidden_size)

    def forward(self, q, x, key_padding_mask=None):
        residual = q
        attn_out, _ = self.attn(query=self.ln_1(q), key=x, value=x, key_padding_mask=key_padding_mask)
        q = residual + attn_out
        q = q + self.ffn(self.ln_2(q))
        return q


class ThoughtCompressor(nn.Module):
    def __init__(self, hidden_size=2048, num_layers=2, n_heads=32, intermediate_size=6144, max_n=5):
        super().__init__()
        self.hidden_size = hidden_size
        self.pos_embed = nn.Parameter(torch.zeros(1, max_n, hidden_size))
        self.query_gen = nn.Linear(hidden_size, hidden_size, bias=True)
        self.layers = nn.ModuleList([
            CompressorLayer(hidden_size, n_heads, intermediate_size) for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(hidden_size)
        self.output_proj = nn.Linear(hidden_size, hidden_size)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.query_gen.weight, gain=0.01)
        nn.init.zeros_(self.query_gen.bias)
        nn.init.eye_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x, compress_mask):
        b, n, d = x.shape
        float_mask = compress_mask.unsqueeze(-1).float()
        content_avg = (x * float_mask).sum(dim=1) / (float_mask.sum(dim=1) + 1e-6)
        content_avg = content_avg.to(x.dtype)
        initial_q = self.query_gen(content_avg).unsqueeze(1)
        x = x + self.pos_embed[:, :n, :].expand(b, -1, -1)
        key_padding_mask = (compress_mask == 0)

        q = initial_q
        for layer in self.layers:
            q = layer(q, x, key_padding_mask=key_padding_mask)
        q = self.final_norm(q)
        out = self.output_proj(q)
        return out + initial_q

def crop_kv_cache(cache: DynamicCache, length: int):
    if cache is None: return None
    cache.crop(length)
    return cache

from transformers import DynamicCache

def clone_dynamic_cache(cache):
    """
    专为最新版 Transformers (>=4.40) 定制的 Cache 克隆函数。
    精准打击 `self.layers` 机制，完美避开乱七八糟的内部 Property 报错。
    """
    if cache is None: return None

    # 实例化一个新的空 Cache
    new_cache = cache.__class__()

    # ==========================================
    # 1. 最新版 (>= 4.4x): 处理 self.layers
    # ==========================================
    if hasattr(cache, "layers"):
        new_cache.layers = []
        for layer in cache.layers:
            # 浅拷贝 DynamicLayer 对象。
            # 里面的 Tensor 还是同一份引用（极其省显存），
            # 但如果在此副本上发生张量拼接（torch.cat），新张量只会绑定到新 layer 上！
            new_cache.layers.append(copy.copy(layer))

    # ==========================================
    # 2. 兼容老版本 (<= 4.3x): 处理普通 list
    # ==========================================
    elif hasattr(cache, "key_cache"):
        # 如果 key_cache 真实存在且不是 property
        if not isinstance(getattr(type(cache), "key_cache", None), property):
            new_cache.key_cache = list(cache.key_cache)
            new_cache.value_cache = list(cache.value_cache)

    # ==========================================
    # 3. 复制通用状态
    # ==========================================
    if hasattr(cache, "_seen_tokens"):
        new_cache._seen_tokens = cache._seen_tokens

    return new_cache
# ==========================================
# 2. RL System Wrapper (For DDP)
# ==========================================
def extract_eagle3_hidden_states(outputs, layer_ids):
    selected = [outputs.hidden_states[i + 1] for i in layer_ids]
    return torch.cat(selected, dim=-1)
def get_causal_mask(q_len, kv_len, device, dtype=torch.bfloat16):
    mask = torch.full((1, 1, q_len, kv_len), torch.finfo(dtype).min, device=device)
    for i in range(q_len):
        allowed_len = kv_len - q_len + i + 1
        mask[0, 0, i, :allowed_len] = 0.0
    return mask

class SpecForgeRLSystem(nn.Module):
    # [修改点 1]: 初始化时接收 aux_layer_ids
    def __init__(self, target_model, draft_model, compress_model, aux_layer_ids):
        super().__init__()
        self.target_model = target_model
        self.draft_model = draft_model
        self.compress_model = compress_model
        self.aux_layer_ids = aux_layer_ids

    def forward(self, input_ids, trajectories, advantages, temperature=0.8):
        B = len(trajectories)
        device = input_ids.device

        max_steps = max(len(traj["history"]) for traj in trajectories)
        if max_steps == 0:
            # 打印个警告，方便你以后排查
                print(f"Warning: Encountered a batch with max_steps=0 (empty trajectories).")
                # 返回一个附带梯度的 0 损失，防止 DDP 同步时卡死（需要 requires_grad）
                dummy_loss = sum(p.sum() for p in self.parameters() if p.requires_grad) * 0.0
                return dummy_loss
        prefill_len = input_ids.shape[1]

        # 严格对齐 Rollout 中使用的压缩长度
        MAX_COMPRESS_LEN = getattr(self.target_model.config, 'max_compress_len', 5)

        target_dim = self.target_model.config.hidden_size
        gen_embeds = torch.zeros((B, max_steps, target_dim), device=device, dtype=torch.bfloat16)
        target_mask = torch.zeros((B, prefill_len + max_steps), device=device, dtype=torch.bool)
        target_mask[:, :prefill_len] = True

        target_actions = torch.zeros((B, max_steps), device=device, dtype=torch.long)
        rl_log_probs = torch.zeros(B, device=device)
        advantages = torch.as_tensor(advantages, device=device, dtype=torch.float32)

        # ==========================================
        # Phase 3A: 积木拼装 (Target & Compressor)
        # ==========================================
        compress_inputs, compress_indices = [], []
        normal_ids, normal_indices = [], []

        for b in range(B):
            history = trajectories[b]["history"]
            for t in range(len(history)):
                step = history[t]
                target_mask[b, prefill_len + t] = True
                target_actions[b, t] = step['target_action'].item()

                if step['n_matches'] > 0:
                    m = step['n_matches']
                    comp_ids = torch.cat([step['base_action'], step['draft_actions'][:, :m]], dim=1)
                    compress_inputs.append(comp_ids)
                    compress_indices.append((b, t))
                else:
                    normal_ids.append(step['base_action'][0, 0].item())
                    normal_indices.append((b, t))

        gen_embeds_list = [[None for _ in range(max_steps)] for _ in range(B)]

        if len(normal_ids) > 0:
            norm_tensor = torch.tensor(normal_ids, device=device).unsqueeze(1)
            norm_embeds = self.target_model.get_input_embeddings()(norm_tensor)
            for idx, (b, t) in enumerate(normal_indices):
                gen_embeds_list[b][t] = norm_embeds[idx, 0, :]

        if len(compress_inputs) > 0:
            comp_tensor = torch.zeros((len(compress_inputs), MAX_COMPRESS_LEN), dtype=torch.long, device=device)
            comp_mask = torch.zeros((len(compress_inputs), MAX_COMPRESS_LEN), dtype=torch.float, device=device)
            for i, x in enumerate(compress_inputs):
                length = min(x.shape[1], MAX_COMPRESS_LEN)
                comp_tensor[i, :length] = x[0, :length]
                comp_mask[i, :length] = 1.0

            block_embeds = self.target_model.get_input_embeddings()(comp_tensor)
            comp_out = self.compress_model(block_embeds, comp_mask)
            for idx, (b, t) in enumerate(compress_indices):
                gen_embeds_list[b][t] = comp_out[idx, 0, :]

        dummy_embed = torch.zeros(target_dim, device=device, dtype=torch.bfloat16)
        b_embeds_tensors = []
        for b in range(B):
            step_tensors = []
            for t in range(max_steps):
                if gen_embeds_list[b][t] is not None:
                    step_tensors.append(gen_embeds_list[b][t])
                else:
                    step_tensors.append(dummy_embed)
            b_embeds_tensors.append(torch.stack(step_tensors, dim=0))
        gen_embeds = torch.stack(b_embeds_tensors, dim=0)

        # ==========================================
        # 4. Target 模型并行计算与策略梯度提取
        # ==========================================
        prefill_embeds = self.target_model.get_input_embeddings()(input_ids)
        full_embeds = torch.cat([prefill_embeds, gen_embeds], dim=1)

        target_out = self.target_model(
            inputs_embeds=full_embeds, attention_mask=target_mask,
            output_hidden_states=True, use_cache=False
        )
        del prefill_embeds, full_embeds
        # 获取 Target 模型对应每个 action 的 logits
        # 修正后的切片
        target_logits = target_out.logits[:, prefill_len: prefill_len + max_steps, :] / temperature
        # target_logits = target_out.logits[:, prefill_len - 1: prefill_len - 1 + max_steps, :] / temperature
        target_log_prob_dist = Categorical(logits=target_logits)
        target_step_log_probs = target_log_prob_dist.log_prob(target_actions)  # Shape: (B, max_steps)
        del target_logits
        # 过滤掉 Padding 的空白步，累加 Target 的策略梯度
        valid_step_mask = torch.zeros((B, max_steps), device=device, dtype=torch.bool)
        for b in range(B):
            valid_step_mask[b, :len(trajectories[b]["history"])] = True

        rl_log_probs += (target_step_log_probs * valid_step_mask).sum(dim=1)

        target_hs_all = extract_eagle3_hidden_states(target_out, self.aux_layer_ids)

        # ==========================================
        # Phase 3B: Draft 模型轻量回放计算 RL 梯度
        # ==========================================
        draft_kv = DynamicCache()
        prefill_target_actions = torch.tensor([traj["prefill_target_action"] for traj in trajectories], device=device)

        target_input_ids_for_draft = torch.cat([input_ids[:, 1:], prefill_target_actions.unsqueeze(1)], dim=1)
        draft_seq_len = target_input_ids_for_draft.shape[1]

        draft_mask = get_causal_mask(q_len=draft_seq_len, kv_len=draft_seq_len, device=device)
        draft_pos_ids = torch.arange(draft_seq_len, device=device).unsqueeze(0).expand(B, -1)

        draft_out_hs = self.draft_model.backbone(
            input_embeds=self.draft_model.embed_input_ids(target_input_ids_for_draft),
            hidden_states=self.draft_model.project_hidden_states(target_hs_all[:, :prefill_len, :]),
            past_key_values=draft_kv, position_ids=draft_pos_ids, attention_mask=draft_mask,
            cache_hidden=None, use_cache=True
        )
        current_draft_hs = draft_out_hs[:, -1:, :]
        
        for t in range(max_steps):
            
            is_active = [t < len(traj["history"]) for traj in trajectories]
            if not any(is_active): break

            is_thinking_list = [trajectories[b]["history"][t].get('is_thinking', False) if is_active[b] else False for b
                                in range(B)]
            is_thinking_tensor = torch.tensor(is_thinking_list, dtype=torch.bool, device=device)

            if is_thinking_tensor.any():
                d_hs = current_draft_hs
                temp_draft_kv = clone_dynamic_cache(draft_kv)

                valid_bs = is_thinking_tensor.nonzero(as_tuple=True)[0].tolist()
                K_steps = max(len(trajectories[b]["history"][t]['conf_actions']) for b in valid_bs)

                for k in range(K_steps):
                    d_logits = self.draft_model.compute_logits(d_hs)[:, -1, :] / temperature

                    raw_conf_logit = self.draft_model.confidence_head(d_hs[:, -1, :])
                    current_prob = torch.sigmoid(raw_conf_logit).squeeze(-1)
                    safe_probs = torch.clamp(current_prob, min=1e-5, max=1.0 - 1e-5)

                    k_draft_actions = torch.zeros(B, dtype=torch.long, device=device)
                    k_raw_draft_actions = torch.zeros(B, dtype=torch.long, device=device)  # 原始 Draft Token
                    k_conf_actions = torch.zeros(B, dtype=torch.float, device=device)
                    valid_k_mask = torch.zeros(B, dtype=torch.bool, device=device)

                    for b in range(B):
                        if is_active[b] and is_thinking_list[b]:
                            step_data = trajectories[b]["history"][t]
                            if k < len(step_data['conf_actions']):
                                k_draft_actions[b] = step_data['draft_actions'][0, k]
                                k_raw_draft_actions[b] = step_data['raw_draft_actions'][0, k]
                                k_conf_actions[b] = step_data['conf_actions'][k]
                                valid_k_mask[b] = True

                    # Confidence Head 的梯度
                    conf_log_probs = Bernoulli(probs=safe_probs).log_prob(k_conf_actions)
                    # Draft Language Model Head 的梯度 (必须使用未经映射的 raw actions)
                    draft_lm_log_probs = Categorical(logits=d_logits).log_prob(k_raw_draft_actions)

                    # 累加 Draft 和 Confidence 的总策略梯度
                    rl_log_probs += torch.where(valid_k_mask, conf_log_probs + draft_lm_log_probs, 0.0)

                    d_embed = self.draft_model.embed_input_ids(k_draft_actions.unsqueeze(1))
                    step_mask = get_causal_mask(q_len=1, kv_len=draft_seq_len + k + 1, device=device)
                    pos_ids = torch.tensor([[draft_seq_len + k]], device=device).expand(B, -1)

                    d_hs = self.draft_model.backbone(
                        input_embeds=d_embed, hidden_states=d_hs, past_key_values=temp_draft_kv,
                        position_ids=pos_ids, attention_mask=step_mask, cache_hidden=None, use_cache=True
                    )

            # ==========================================
            # --- 极速 Refine 刷新 (隐状态对齐) ---
            # ==========================================
            current_target_actions = target_actions[:, t].unsqueeze(1)
            refine_embeds = self.draft_model.embed_input_ids(current_target_actions)

            # target_hs_current = target_hs_all[:, prefill_len + t: prefill_len + t + 1, :].detach()
            target_hs_current = target_hs_all[:, prefill_len + t: prefill_len + t + 1, :]
            refine_hs = self.draft_model.project_hidden_states(target_hs_current)

            refine_mask = get_causal_mask(q_len=1, kv_len=draft_seq_len + 1, device=device)
            refine_pos = torch.tensor([[draft_seq_len]], device=device).expand(B, -1)

            refine_out_hs = self.draft_model.backbone(
                input_embeds=refine_embeds, hidden_states=refine_hs, past_key_values=draft_kv,
                position_ids=refine_pos, attention_mask=refine_mask, cache_hidden=None, use_cache=True
            )

            draft_seq_len += 1
            current_draft_hs = refine_out_hs[:, -1:, :]

        # RL 终极损失函数：联合所有模块对数概率的负梯度
        return - (rl_log_probs * advantages).sum()
    
    
    # def forward(self, input_ids, trajectory, advantage, temperature=1.0):
    #     target_kv = DynamicCache()
    #     draft_kv = DynamicCache()
    #     total_log_probs = 0.0
    #     device = input_ids.device
    #
    #     # ==========================================
    #     # 1. 回放 Target Prefill 并计算第一步的 log_prob
    #     # ==========================================
    #     target_outputs = self.target_model(
    #         input_ids=input_ids, use_cache=True, past_key_values=target_kv, output_hidden_states=True
    #     )
    #     target_logits = target_outputs.logits[:, -1, :] / temperature
    #     target_dist = Categorical(logits=target_logits)
    #
    #     # 强制从 trajectory 里拿 Rollout 时的第一个 token，加入梯度图
    #     prefill_target_action = torch.tensor([trajectory["prefill_target_action"]], device=device)
    #     total_log_probs += target_dist.log_prob(prefill_target_action)
    #     current_target_id = prefill_target_action.unsqueeze(1)
    #
    #     target_hs_all = extract_eagle3_hidden_states(target_outputs, self.aux_layer_ids)
    #
    #     # ==========================================
    #     # 2. 回放 Draft Prefill
    #     # ==========================================
    #     target_input_ids_for_draft = torch.cat([input_ids[:, 1:], current_target_id], dim=1)
    #     draft_seq_len = target_input_ids_for_draft.shape[1]
    #
    #     draft_mask = get_causal_mask(q_len=draft_seq_len, kv_len=draft_seq_len, device=device)
    #     draft_pos_ids = torch.arange(draft_seq_len, device=device).unsqueeze(0)
    #
    #     draft_out_hs = self.draft_model.backbone(
    #         input_embeds=self.draft_model.embed_input_ids(target_input_ids_for_draft),
    #         hidden_states=self.draft_model.project_hidden_states(target_hs_all),
    #         past_key_values=draft_kv,
    #         position_ids=draft_pos_ids,
    #         cache_hidden=None,
    #         attention_mask=draft_mask,
    #         use_cache=True
    #     )
    #     current_draft_hs = draft_out_hs[:, -1:, :]
    #
    #     # ==========================================
    #     # 3. 按照历史记录强行推进
    #     # ==========================================
    #     for step_data in trajectory["history"]:
    #         if step_data['is_thinking']:
    #             d_hs = current_draft_hs
    #             n_matches = step_data['n_matches']
    #             temp_draft_kv = clone_dynamic_cache(draft_kv)
    #             # 回放 Draft 的 k 步推测
    #             for k in range(len(step_data['conf_actions'])):
    #                 d_logits = self.draft_model.compute_logits(d_hs)[:, -1, :] / temperature
    #                 d_dist = Categorical(logits=d_logits)
    #                 saved_d_action = step_data['draft_actions'][:, k]
    #                 total_log_probs += d_dist.log_prob(saved_d_action)
    #
    #                 conf_logit = self.draft_model.confidence_head(d_hs[:, -1, :])
    #                 conf_dist = Bernoulli(logits=conf_logit)
    #                 saved_keep = torch.tensor([[step_data['conf_actions'][k]]], device=device, dtype=torch.float)
    #                 total_log_probs += conf_dist.log_prob(saved_keep).squeeze()
    #
    #                 if saved_keep.item() == 1.0 and k < len(step_data['conf_actions']) - 1:
    #                     d_embed = self.draft_model.embed_input_ids(saved_d_action.unsqueeze(1))
    #                     step_mask = get_causal_mask(q_len=1, kv_len=draft_seq_len + k + 1, device=device)
    #                     pos_ids = torch.tensor([[draft_seq_len + k]], device=device)
    #                     d_hs = self.draft_model.backbone(
    #                         input_embeds=d_embed, hidden_states=d_hs, past_key_values=temp_draft_kv,
    #                         position_ids=pos_ids, attention_mask=step_mask,cache_hidden=None, use_cache=True
    #                     )
    #                 else:
    #                     break
    #
    #             # draft_kv = crop_kv_cache(draft_kv, draft_seq_len)
    #
    #             # 回放 Compress
    #             if n_matches > 0:
    #                 compress_ids = torch.cat([current_target_id, step_data['draft_actions'][:, :n_matches]], dim=1)
    #                 block_embeds = self.target_model.get_input_embeddings()(compress_ids)
    #                 input_embed = self.compress_model(block_embeds,
    #                                                   torch.ones((1, compress_ids.shape[1]), device=device))
    #             else:
    #                 input_embed = self.target_model.get_input_embeddings()(current_target_id)
    #
    #             # 回放 Target
    #             target_out = self.target_model(
    #                 inputs_embeds=input_embed, past_key_values=target_kv, output_hidden_states=True
    #             )
    #             target_logits = target_out.logits[:, -1, :] / temperature
    #             target_dist = Categorical(logits=target_logits)
    #             total_log_probs += target_dist.log_prob(step_data['target_action'].squeeze(-1))
    #
    #             # [修复] 回放 Draft 状态刷新 (严格喂入辅助特征层)
    #             new_target_hs_all = extract_eagle3_hidden_states(target_out, self.aux_layer_ids)
    #             refine_hs = self.draft_model.project_hidden_states(new_target_hs_all[:, -1:, :])
    #
    #             refine_mask = get_causal_mask(q_len=1, kv_len=draft_seq_len + 1, device=device)
    #             refine_pos = torch.tensor([[draft_seq_len]], device=device)
    #
    #             refine_out_hs = self.draft_model.backbone(
    #                 input_embeds=input_embed, hidden_states=refine_hs, past_key_values=draft_kv,
    #                 position_ids=refine_pos, attention_mask=refine_mask,cache_hidden=None, use_cache=True
    #             )
    #             draft_seq_len += 1
    #             current_draft_hs = refine_out_hs[:, -1:, :]
    #
    #         else:
    #             input_embed = self.target_model.get_input_embeddings()(current_target_id)
    #             target_out = self.target_model(
    #                 inputs_embeds=input_embed, past_key_values=target_kv, output_hidden_states=True
    #             )
    #             target_logits = target_out.logits[:, -1, :] / temperature
    #             target_dist = Categorical(logits=target_logits)
    #             total_log_probs += target_dist.log_prob(step_data['target_action'].squeeze(-1))
    #
    #         current_target_id = step_data['target_action']
    #
    #     return - (advantage * total_log_probs)
def load_compress_model_weights(model, path):
    print(f">>> Loading Compressor weights from {path}...")
    
    # 1. 兼容 .pt 和 .safetensors 两种格式
    if path.endswith(".pt"):
        state_dict = torch.load(path, map_location="cpu")
    else:
        state_dict = load_file(path)
        
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key.replace("base_model.model.model.thought_compressor.", "").replace(
            "base_model.model.thought_compressor.", "")
        new_state_dict[new_key] = value
        
    # 2. 加载权重并获取返回结果
    load_result = model.load_state_dict(new_state_dict, strict=False)
    
    # 3. 检查并打印 missing_keys 和 unexpected_keys
    if len(load_result.missing_keys) > 0:
        print(f">>> [WARNING] Missing keys: {load_result.missing_keys}")
        
    if len(load_result.missing_keys) == 0 and len(load_result.unexpected_keys) == 0:
        print(">>> [INFO] All compressor weights loaded successfully!")
