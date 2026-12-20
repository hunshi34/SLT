import torch
from torch.distributions import Categorical, Bernoulli
from transformers import DynamicCache


def crop_kv_cache(cache: DynamicCache, length: int):
    if cache is None: return None
    cache.crop(length)
    return cache


def get_causal_mask(q_len, kv_len, device, dtype=torch.bfloat16):
    mask = torch.full((1, 1, q_len, kv_len), torch.finfo(dtype).min, device=device)
    for i in range(q_len):
        allowed_len = kv_len - q_len + i + 1
        mask[0, 0, i, :allowed_len] = 0.0
    return mask
# [新增]: Eagle 专用的隐状态提取逻辑 (注意 i+1)
def extract_eagle3_hidden_states(outputs, layer_ids):
    selected = [outputs.hidden_states[i+1] for i in layer_ids]
    return torch.cat(selected, dim=-1)


import copy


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
@torch.no_grad()
def generate_trajectories(system_module, tokenizer, input_ids, args, temperature=1.0):
    system_module.eval()
    trajectories = []
    device = input_ids.device

    THINK_END_ID = tokenizer.convert_tokens_to_ids("</think>")
    if THINK_END_ID is None:
        THINK_END_ID = tokenizer.encode("</think>", add_special_tokens=False)[0]

    for _ in range(args.group_size):
        target_kv = DynamicCache()
        draft_kv = DynamicCache()

        # ==========================================
        # 1. Target Prefill
        # ==========================================
        target_outputs = system_module.target_model(
            input_ids=input_ids, use_cache=True, past_key_values=target_kv, output_hidden_states=True
        )
        target_logits = target_outputs.logits[:, -1, :] / temperature
        current_target_id = Categorical(logits=target_logits).sample().unsqueeze(1)

        # 使用特定层提取特征
        target_hs_all = extract_eagle3_hidden_states(target_outputs, system_module.aux_layer_ids)

        # ==========================================
        # 2. Draft Prefill (完全对齐 Eagle 初始化)
        # ==========================================
        target_input_ids_for_draft = torch.cat([input_ids[:, 1:], current_target_id], dim=1)
        draft_seq_len = target_input_ids_for_draft.shape[1]

        draft_mask = get_causal_mask(q_len=draft_seq_len, kv_len=draft_seq_len, device=device)
        draft_pos_ids = torch.arange(draft_seq_len, device=device).unsqueeze(0)

        # Draft 吃下偏移的 Token 和 Target 提取的隐状态序列
        draft_out_hs = system_module.draft_model.backbone(
            input_embeds=system_module.draft_model.embed_input_ids(target_input_ids_for_draft),
            hidden_states=system_module.draft_model.project_hidden_states(target_hs_all),
            past_key_values=draft_kv,
            position_ids=draft_pos_ids,
            attention_mask=draft_mask,
            cache_hidden=None,
            use_cache=True
        )
        current_draft_hs = draft_out_hs[:, -1:, :]

        history = []
        generated_ids = [current_target_id.item()]
        llm_steps = 1

        is_thinking = True
        think_steps = 0
        total_compressed_tokens = 0
        for _ in range(args.max_new_tokens):
            if current_target_id.item() == tokenizer.eos_token_id: break
            llm_steps += 1
            step_record = {'is_thinking': is_thinking}

            if is_thinking:
                think_steps += 1
                d_hs = current_draft_hs
                spec_tokens = []
                conf_actions = []

                n_matches = 0

                # --- A. Draft 推测 (逻辑不变) ---
                for k in range(args.ttt_length):
                    d_logits = system_module.draft_model.compute_logits(d_hs)[:, -1, :] / temperature
                    d_action = Categorical(logits=d_logits).sample()
                    spec_tokens.append(d_action.unsqueeze(1))

                    conf_logit = system_module.draft_model.confidence_head(d_hs[:, -1, :])/ temperature
                    keep_action = Bernoulli(logits=conf_logit).sample()
                    conf_actions.append(keep_action.item())

                    if keep_action.item() == 1.0:
                        n_matches += 1
                        d_embed = system_module.draft_model.embed_input_ids(d_action.unsqueeze(1))
                        step_mask = get_causal_mask(q_len=1, kv_len=draft_seq_len + k + 1, device=device)
                        position_ids = torch.tensor([[draft_seq_len + k]], device=device)
                        d_out_hs = system_module.draft_model.backbone(
                            input_embeds=d_embed, hidden_states=d_hs, past_key_values=draft_kv,
                            position_ids=position_ids, attention_mask=step_mask,cache_hidden=None, use_cache=True
                        )
                        d_hs = d_out_hs
                    else:
                        break

                step_record['draft_actions'] = torch.cat(spec_tokens, dim=1) if spec_tokens else torch.empty((1, 0),
                                                                                                             device=device)
                step_record['conf_actions'] = conf_actions
                step_record['n_matches'] = n_matches

                # 回退 KV Cache
                draft_kv = crop_kv_cache(draft_kv, draft_seq_len)

                # --- B. Compress 融合特征 ---
                if n_matches > 0:
                    total_compressed_tokens += n_matches

                    compress_ids = torch.cat([current_target_id, step_record['draft_actions'][:, :n_matches]], dim=1)
                    # if think_steps <= 3:
                    #     base_text = tokenizer.decode(current_target_id[0], skip_special_tokens=False)
                    #     draft_text = tokenizer.decode(step_record['draft_actions'][0, :n_matches],
                    #                                   skip_special_tokens=False)

                        # 使用 repr() 打印可以清晰地看到换行符 \n 和空格
                        # print(
                        #     f"    [Think Step {think_steps} | Match: {n_matches}] Base: {repr(base_text)} | Draft Guessed: {repr(draft_text)}")
                    block_embeds = system_module.target_model.get_input_embeddings()(compress_ids)
                    input_embed = system_module.compress_model(block_embeds,
                                                               torch.ones((1, compress_ids.shape[1]), device=device))
                else:
                    input_embed = system_module.target_model.get_input_embeddings()(current_target_id)

                # --- C. Target 验证并抽样 ---
                target_out = system_module.target_model(
                    inputs_embeds=input_embed, past_key_values=target_kv, output_hidden_states=True
                )

                target_logits = target_out.logits[:, -1, :]
                if think_steps >= 512:
                    target_logits = torch.full_like(target_logits, -1e4)
                    target_logits[:, THINK_END_ID] = 1e4
                else:
                    target_logits = target_logits / temperature

                next_target_id = Categorical(logits=target_logits).sample().unsqueeze(1)
                step_record['target_action'] = next_target_id

                # --- D. [修复] Draft 吸收 Target 的特定层特征 ---
                new_target_hs_all = extract_eagle3_hidden_states(target_out, system_module.aux_layer_ids)
                refine_hs = system_module.draft_model.project_hidden_states(new_target_hs_all[:, -1:, :])

                refine_mask = get_causal_mask(q_len=1, kv_len=draft_seq_len + 1, device=device)
                refine_pos = torch.tensor([[draft_seq_len]], device=device)

                refine_out_hs = system_module.draft_model.backbone(
                    input_embeds=input_embed, hidden_states=refine_hs, past_key_values=draft_kv,
                    position_ids=refine_pos, attention_mask=refine_mask,cache_hidden=None, use_cache=True
                )
                draft_seq_len += 1
                current_draft_hs = refine_out_hs[:, -1:, :]

                if next_target_id.item() == THINK_END_ID:
                    is_thinking = False

            else:
                input_embed = system_module.target_model.get_input_embeddings()(current_target_id)
                target_out = system_module.target_model(
                    inputs_embeds=input_embed, past_key_values=target_kv, output_hidden_states=True
                )
                target_logits = target_out.logits[:, -1, :] / temperature
                next_target_id = Categorical(logits=target_logits).sample().unsqueeze(1)

                step_record.update(
                    {'draft_actions': torch.empty((1, 0), device=device), 'conf_actions': [], 'n_matches': 0,
                     'target_action': next_target_id})

            current_target_id = next_target_id
            generated_ids.append(current_target_id.item())
            history.append(step_record)

        full_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
        print(full_text)
        if "</think>" in full_text:
            ans_str = full_text.split("</think>")[-1].replace("<|eot_id|>", "")
        else:
            ans_str = full_text
        # 注意这里我把 prefill_target_action 记入了轨迹，供 Phase 3 算梯度
        trajectories.append(
            {"history": history, "ans_str": ans_str, "steps": llm_steps, "prefill_target_action": generated_ids[0],
             "compressed_tokens": total_compressed_tokens})

    system_module.train()
    return trajectories


@torch.no_grad()
def generate_trajectories_batched(system_module, tokenizer, input_ids, args, temperature=0.8,gate_temperature=0.5):
    system_module.eval()
    device = input_ids.device
    B = input_ids.shape[0]

    THINK_END_ID = tokenizer.convert_tokens_to_ids("</think>")
    if THINK_END_ID is None:
        THINK_END_ID = tokenizer.encode("</think>", add_special_tokens=False)[0]

    # 严格固定 Compressor 的压缩长度，防范潜在对齐 Bug
    MAX_COMPRESS_LEN = getattr(args, 'max_compress_len', 5)

    target_kv = DynamicCache()
    draft_kv = DynamicCache()

    # ==========================================
    # --- Prefill 阶段 ---
    # ==========================================
    target_outputs = system_module.target_model(
        input_ids=input_ids, use_cache=True, past_key_values=target_kv, output_hidden_states=True
    )
    target_logits = target_outputs.logits[:, -1, :] / temperature
    current_target_id = Categorical(logits=target_logits).sample().unsqueeze(1)

    target_hs_all = extract_eagle3_hidden_states(target_outputs, system_module.aux_layer_ids)
    target_input_ids_for_draft = torch.cat([input_ids[:, 1:], current_target_id], dim=1)
    draft_seq_len = target_input_ids_for_draft.shape[1]

    draft_mask = get_causal_mask(q_len=draft_seq_len, kv_len=draft_seq_len, device=device)
    draft_pos_ids = torch.arange(draft_seq_len, device=device).unsqueeze(0).expand(B, -1)

    draft_out_hs = system_module.draft_model.backbone(
        input_embeds=system_module.draft_model.embed_input_ids(target_input_ids_for_draft),
        hidden_states=system_module.draft_model.project_hidden_states(target_hs_all),
        past_key_values=draft_kv, position_ids=draft_pos_ids, attention_mask=draft_mask,
        cache_hidden=None, use_cache=True
    )
    current_draft_hs = draft_out_hs[:, -1:, :]

    history = [[] for _ in range(B)]
    generated_ids = current_target_id.clone()

    is_thinking = torch.ones(B, dtype=torch.bool, device=device)
    is_finished = torch.zeros(B, dtype=torch.bool, device=device)

    think_steps = torch.zeros(B, dtype=torch.long, device=device)
    total_compressed_tokens = torch.zeros(B, dtype=torch.long, device=device)

    # ==========================================
    # --- 自回归与投机解码阶段 ---
    # ==========================================
    for _ in range(args.max_new_tokens):
        if is_finished.all():
            break

        base_action = current_target_id.clone()
        think_steps += is_thinking.long()

        n_matches = torch.zeros(B, dtype=torch.long, device=device)
        spec_tokens = []
        raw_spec_tokens = []  # 记录未经映射的原始 Draft Token
        conf_actions_list = [[] for _ in range(B)]

        active_mask = is_thinking & (~is_finished)

        # --- 1. 批量 K 步推测 ---
        if active_mask.any():
            temp_draft_kv = clone_dynamic_cache(draft_kv)
            d_hs = current_draft_hs

            for k in range(args.ttt_length):
                if not active_mask.any(): break

                d_logits = system_module.draft_model.compute_logits(d_hs)[:, -1, :] / (temperature/2)

                # 采样原始 ID 并映射到 Target 词表 (处理 Eagle 词表偏移)
                raw_d_action = Categorical(logits=d_logits).sample()
                d_action = system_module.draft_model.d2t[raw_d_action] + raw_d_action

                spec_tokens.append(d_action.unsqueeze(1))
                raw_spec_tokens.append(raw_d_action.unsqueeze(1))

                raw_conf_logit = system_module.draft_model.confidence_head(d_hs[:, -1, :])/gate_temperature

                current_prob = torch.sigmoid(raw_conf_logit).squeeze(-1)

                # 单步独立概率采样，移除累乘
                safe_probs = torch.clamp(current_prob, min=1e-5, max=1.0 - 1e-5)
                keep_action = Bernoulli(probs=safe_probs).sample().squeeze(-1)

                invalid_mask = d_action > 32000
                is_think_end = (d_action == THINK_END_ID)

                was_active = active_mask.clone()
                active_mask = active_mask & (keep_action == 1.0) & (~invalid_mask) & (~is_think_end)
                n_matches += active_mask.long()

                for b in range(B):
                    if was_active[b]:
                        conf_actions_list[b].append(keep_action[b].item())

                d_embed = system_module.draft_model.embed_input_ids(d_action.unsqueeze(1))
                step_mask = get_causal_mask(q_len=1, kv_len=draft_seq_len + k + 1, device=device)
                position_ids = torch.tensor([[draft_seq_len + k]], device=device).expand(B, -1)

                d_out_hs = system_module.draft_model.backbone(
                    input_embeds=d_embed, hidden_states=d_hs, past_key_values=temp_draft_kv,
                    position_ids=position_ids, attention_mask=step_mask, cache_hidden=None, use_cache=True
                )
                d_hs = d_out_hs

        draft_actions_tensor = torch.cat(spec_tokens, dim=1) if spec_tokens else torch.empty((B, 0), dtype=torch.long,
                                                                                             device=device)
        raw_draft_actions_tensor = torch.cat(raw_spec_tokens, dim=1) if raw_spec_tokens else torch.empty((B, 0),
                                                                                                         dtype=torch.long,
                                                                                                         device=device)
        total_compressed_tokens += n_matches

        # --- 2. Compressor 批量组装与路由 ---
        input_embed = system_module.target_model.get_input_embeddings()(current_target_id)
        max_match = n_matches.max().item()

        if max_match > 0:
            compress_ids = torch.zeros((B, MAX_COMPRESS_LEN), dtype=torch.long, device=device)
            compress_mask = torch.zeros((B, MAX_COMPRESS_LEN), dtype=torch.float, device=device)

            has_compression = False
            for b in range(B):
                m = n_matches[b].item()
                if m > 0:
                    has_compression = True
                    compress_ids[b, 0] = current_target_id[b, 0]
                    compress_mask[b, 0] = 1.0
                    fill_len = min(m, MAX_COMPRESS_LEN - 1)
                    compress_ids[b, 1:fill_len + 1] = draft_actions_tensor[b, :fill_len]
                    compress_mask[b, 1:fill_len + 1] = 1.0

            if has_compression:
                block_embeds = system_module.target_model.get_input_embeddings()(compress_ids)
                compressed_out = system_module.compress_model(block_embeds, compress_mask)
                for b in range(B):
                    if n_matches[b] > 0:
                        input_embed[b:b + 1] = compressed_out[b:b + 1]

        # --- 3. Target 前向传播 ---
        target_out = system_module.target_model(
            inputs_embeds=input_embed, past_key_values=target_kv, output_hidden_states=True
        )
        target_logits = target_out.logits[:, -1, :] / temperature

        force_end_mask = think_steps >= getattr(args, 'max_think_steps', 256)
        if force_end_mask.any():
            target_logits[force_end_mask] = -1e4
            target_logits[force_end_mask, THINK_END_ID] = 1e4

        next_target_id = Categorical(logits=target_logits).sample().unsqueeze(1)

        # --- 4. Target 和 Draft Refine 步进对齐 ---
        new_target_hs_all = extract_eagle3_hidden_states(target_out, system_module.aux_layer_ids)
        refine_hs = system_module.draft_model.project_hidden_states(new_target_hs_all[:, -1:, :])
        draft_embeds = system_module.draft_model.embed_input_ids(next_target_id)

        refine_mask = get_causal_mask(q_len=1, kv_len=draft_seq_len + 1, device=device)
        refine_pos = torch.tensor([[draft_seq_len]], device=device).expand(B, -1)

        refine_out_hs = system_module.draft_model.backbone(
            input_embeds=draft_embeds, hidden_states=refine_hs, past_key_values=draft_kv,
            position_ids=refine_pos, attention_mask=refine_mask, cache_hidden=None, use_cache=True
        )

        draft_seq_len += 1
        current_draft_hs = refine_out_hs[:, -1:, :]

        # --- 5. 更新状态与记录 ---
        current_target_id = next_target_id
        generated_ids = torch.cat([generated_ids, current_target_id], dim=1)

        for b in range(B):
            if is_finished[b]: continue

            step_record = {
                'base_action': base_action[b:b + 1].clone(),
                'target_action': current_target_id[b:b + 1].clone(),
                'is_thinking': is_thinking[b].item()
            }

            if is_thinking[b]:
                step_record.update({
                    'draft_actions': draft_actions_tensor[b:b + 1].clone(),
                    'raw_draft_actions': raw_draft_actions_tensor[b:b + 1].clone(),  # 必须保存原始 ID 供 RL 计算
                    'conf_actions': conf_actions_list[b],
                    'n_matches': n_matches[b].item(),
                })
            else:
                step_record.update({'n_matches': 0})

            history[b].append(step_record)

            if current_target_id[b].item() == tokenizer.eos_token_id:
                is_finished[b] = True
            elif current_target_id[b].item() == THINK_END_ID:
                is_thinking[b] = False

    # ==========================================
    # --- 整理并返回 Trajectories ---
    # ==========================================
    trajectories = []
    for b in range(B):
        valid_len = (generated_ids[b] == tokenizer.eos_token_id).nonzero()
        end_idx = valid_len[0].item() if len(valid_len) > 0 else generated_ids.shape[1]

        full_text = tokenizer.decode(generated_ids[b, :end_idx], skip_special_tokens=False)
        # print(full_text)
        if "</think>" in full_text:
            ans_str = full_text.split("</think>")[-1].replace("<|eot_id|>", "")
        else:
            ans_str = full_text

        trajectories.append({
            "history": history[b][:end_idx - 1],
            "ans_str": ans_str,
            "steps": end_idx - 1,
            "prefill_target_action": generated_ids[b, 0].item(),
            "compressed_tokens": total_compressed_tokens[b].item()
        })

    system_module.train()
    return trajectories
