import os
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import defaultdict

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score


class NaiveRewardManager:
    """The reward manager."""

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source") -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key

    def __call__(self, data: DataProto, return_dict=False):
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if "rm_scores" in data.batch.keys():
            if return_dict:
                return {"reward_tensor": data.batch["rm_scores"]}
            else:
                return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch["prompts"]

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)

            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]

            data_source = data_item.non_tensor_batch[self.reward_fn_key]

            extra_info = data_item.non_tensor_batch.get("extra_info", None)

            score = self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )

            if isinstance(score, dict):
                reward = score["score"]
                # Store the information including original reward
                for key, value in score.items():
                    reward_extra_info[key].append(value)
            else:
                reward = score

            # ==== gated latent reasoning: 比例型 latent 奖励(只在正确样本上加) ====
            # 按个数给分会奖励"把回答写长";按 think 区间内 latent 的占比给分是长度中性的。
            # k 记录在 rollout_topk_original_indices[:, -1]: 0=非 think 步, 1=显式, 2/3=latent。
            _bonus_max = float(os.environ.get("LATENT_BONUS_MAX", "0"))
            _acc = float(reward)
            _n_think, _n_lat, _n_k2, _n_k3, _ratio = -1, -1, -1, -1, -1.0
            if "rollout_topk_original_indices" in data_item.batch.keys():
                _kk = data_item.batch["rollout_topk_original_indices"][-response_ids.shape[-1]:, -1][:valid_response_length]
                _w3 = float(os.environ.get("LATENT_W3", "2.0"))
                _n_think = int((_kk >= 1).sum())
                _n_k2 = int((_kk == 2).sum())
                _n_k3 = int((_kk == 3).sum())
                _n_lat = _n_k2 + _n_k3
                # 省下的 token 数加权:k=2 记 1,k=3 记 _w3;分母 _w3*n_think 表示"每步都 k=3"的上限
                _ratio = ((_n_k2 * 1.0 + _n_k3 * _w3) / (_w3 * _n_think)) if _n_think > 0 else 0.0
                if _bonus_max > 0 and reward >= 1.0:
                    reward = reward + _bonus_max * _ratio
            # ==== LAGRANGE=1: reward = acc − λ·explicit_frac(所有样本,朴素口径);λ 由 trainer 每步挂到 self.lagrange_lambda ====
            if os.environ.get("LAGRANGE", "0") == "1":
                _lf_i = ((_n_lat / _n_think) if _n_think > 0 else (1.0 if _n_think == 0 else -1.0))
                _lam = getattr(self, "lagrange_lambda", None)
                if _lam is not None and _n_think > 0:
                    reward = reward - _lam * (1.0 - _lf_i)
                reward_extra_info["lat_frac"].append(float(_lf_i))
            # ==== POST_LAGRANGE=1: 限制 </think> 之后的 token 占比, 防止 think 段坍塌 ====
            # Phase 1 切断了 gate 的梯度, 但策略还有第二条逃逸路径: 把 think 段压扁、
            # 把真正的推理挪到 </think> 之后 —— 那段是纯显式、不过 gate, 等于绕开压缩
            # 机制退化成 CoT, 而只看正确率的 reward 完全察觉不到。
            # _kk==0 即 think 之外的步(对 latent 模型主要就是 </think> 之后那段)。
            # 约束方向与 latent share 相反: 要 E[post] <= rho_post, 违反是偏大。
            _post_i = -1.0
            if os.environ.get("POST_LAGRANGE", "0") == "1" and _n_think >= 0:
                _vl = int(valid_response_length)
                _post_i = ((_vl - _n_think) / _vl) if _vl > 0 else 0.0
                _lam_p = getattr(self, "post_lagrange_lambda", None)
                if _lam_p is not None:
                    reward = reward - _lam_p * _post_i
            reward_extra_info["post_frac"].append(float(_post_i))
            reward_extra_info["acc"].append(_acc)
            reward_extra_info["lat_ratio"].append(_ratio)
            reward_extra_info["n_think"].append(float(_n_think))
            reward_extra_info["n_latent"].append(float(_n_lat))
            reward_extra_info["n_k3"].append(float(_n_k3 if _n_think >= 0 else -1))
            reward_tensor[i, valid_response_length - 1] = reward

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[ground_truth]", ground_truth)
                if isinstance(score, dict):
                    for key, value in score.items():
                        print(f"[{key}]", value)
                else:
                    print("[score]", score)

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        else:
            return reward_tensor
