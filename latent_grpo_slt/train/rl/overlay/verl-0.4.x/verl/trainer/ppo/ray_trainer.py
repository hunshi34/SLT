# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import os
import uuid
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Dict, Optional, Type

import numpy as np
import ray
import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.checkpoint.checkpoint_manager import BaseCheckpointManager, find_latest_ckpt_path
from verl.utils.metric import (
    reduce_metrics,
)
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.rollout.async_server import AsyncLLMServerManager

WorkerType = Type[Worker]


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """

    GAE = "gae"
    GRPO = "grpo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REINFORCE_PLUS_PLUS_BASELINE = "reinforce_plus_plus_baseline"
    REMAX = "remax"
    RLOO = "rloo"
    OPO = "opo"
    GRPO_PASSK = "grpo_passk"


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0) for node, node_info in node_available_resources.items()}

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])
        if total_available_gpus < total_required_gpus:
            raise ValueError(f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}")

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}" + "cannot be satisfied in this ray cluster")


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl", multi_turn=False):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    if multi_turn:
        loss_mask = data.batch["loss_mask"]
        response_mask = loss_mask[:, -response_length:]
    else:
        attention_mask = data.batch["attention_mask"]
        response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty)  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(
    data: DataProto,
    adv_estimator,
    gamma=1.0,
    lam=1.0,
    num_repeat=1,
    multi_turn=False,
    norm_adv_by_std_in_grpo=True,
    exclude_overlong_samples_from_advantage=False,
    **kwargs,
):
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator: The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        multi_turn (bool, optional): Whether the data is from a multi-turn conversation. Defaults to False.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in GRPO. Defaults to True.
        exclude_overlong_samples_from_advantage (bool, optional): Whether to exclude max-length responses from GRPO advantage statistics. Defaults to False.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    # The mask zeros out the prompt portion when computing loss and advantages.
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if kwargs.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                kwargs.get("pf_ppo_reweight_method", "pow"),
                kwargs.get("pf_ppo_weight_pow", 2.0),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # TODO: test on more adv estimator type
        grpo_calculation_mask = data.batch["response_mask"]
        if multi_turn:
            # If multi-turn, replace the mask with the relevant part of loss_mask
            response_length = grpo_calculation_mask.size(1)  # Get length from the initial response mask
            grpo_calculation_mask = data.batch["loss_mask"][:, -response_length:]  # This mask is the one intended for GRPO
        if exclude_overlong_samples_from_advantage:
            advantages, returns, id2stds = core_algos.compute_latent_grpo_outcome_advantage_firstmask_best_exclude_advantage(
                token_level_rewards=data.batch["token_level_rewards"],
                response_mask=grpo_calculation_mask,
                index=data.non_tensor_batch["uid"],
                old_log_probs=data.batch["old_log_probs"],   # Optional first-step max log-prob selection
                max_response_length=grpo_calculation_mask.size(1),
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            )
        else:
            advantages, returns, id2stds = core_algos.compute_latent_grpo_outcome_advantage_firstmask_best_include_advantage(
                token_level_rewards=data.batch["token_level_rewards"],
                response_mask=grpo_calculation_mask,
                index=data.non_tensor_batch["uid"],
                old_log_probs=data.batch["old_log_probs"],   # Optional first-step max log-prob selection
                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO_PASSK:
        advantages, returns = core_algos.compute_grpo_passk_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            response_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.OPO:
        advantages, returns = core_algos.compute_opo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        raise NotImplementedError
    return data, id2stds


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    """Context manager for timing code execution.

    This utility function measures the execution time of code within its context
    and accumulates the timing information in the provided dictionary.

    Args:
        name (str): The name/identifier for this timing measurement.
        timing_raw (Dict[str, float]): Dictionary to store timing information.

    Yields:
        None: This is a context manager that yields control back to the code block.
    """
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name="cuda",
    ):
        """Initialize distributed PPO trainer with Ray backend."""

        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        # Hybrid Engine lets the same worker handle both rollout and training.
        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager 
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name
        self.validation_generations_logger = ValidationGenerationsLogger()

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = config.actor_rollout_ref.model.get("lora_rank", 0) > 0

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.GRPO_PASSK,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.OPO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

    def _validate_config(self):
        """
        Validate batch-size and parallelism constraints before training starts.
        """
        config = self.config
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes
        if config.actor_rollout_ref.actor.strategy == "megatron":
            model_parallel_size = config.actor_rollout_ref.actor.megatron.tensor_model_parallel_size * config.actor_rollout_ref.actor.megatron.pipeline_model_parallel_size
            assert n_gpus % (model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size) == 0, f"n_gpus ({n_gpus}) must be divisible by model_parallel_size ({model_parallel_size}) times context_parallel_size ({config.actor_rollout_ref.actor.megatron.context_parallel_size})"
            megatron_dp = n_gpus // (model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size)
            minimal_bsz = megatron_dp * config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu
        else:
            minimal_bsz = n_gpus

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % minimal_bsz == 0, f"real_train_batch_size ({real_train_batch_size}) must be divisible by minimal possible batch size ({minimal_bsz})"

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. Please remove '{name}.{param}' because only '*_{param_per_gpu}'" + "is supported (the former is deprecated).")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
                # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic")

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model")

        # Actor
        # check if train_batch_size is larger than ppo_mini_batch_size
        # if NOT dynamic_bsz, we must ensure:
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
            assert real_train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")

        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == "fsdp" and (config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1 or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1):
            assert config.actor_rollout_ref.model.use_remove_padding, "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."

        if self.use_critic and config.critic.strategy == "fsdp":
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding, "When using sequence parallelism for critic, you must enable `use_remove_padding`."

        if config.data.get("val_batch_size", None) is not None:
            print("WARNING: val_batch_size is deprecated." + " Validation datasets are sent to inference engines as a whole batch," + " which will schedule the memory themselves.")

        # check eval config
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, "validation gen temperature should be greater than 0 when enabling do_sample"

        # check multi_turn with tool config
        if config.actor_rollout_ref.rollout.multi_turn.enable:
            assert config.actor_rollout_ref.rollout.multi_turn.tool_config_path is not None, "tool_config_path must be set when enabling multi_turn with tool, due to no role-playing support"
            assert config.algorithm.adv_estimator in [AdvantageEstimator.GRPO], "only GRPO is tested for multi-turn with tool"

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(self.config.data.train_files, self.config.data, self.tokenizer, self.processor)
        if val_dataset is None:
            val_dataset = create_rl_dataset(self.config.data.val_files, self.config.data, self.tokenizer, self.processor)
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: {len(self.val_dataloader)}")

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _dump_generations(self, inputs, outputs, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        with open(filename, "w") as f:
            for i in range(n):
                entry = {k: v[i] for k, v in base_data.items()}
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        print(f"Dumped generations to {filename}")

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)
            # repeat test batch 
            test_batch = test_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True)
            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            if "multi_modal_data" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("multi_modal_data")
            if "raw_prompt" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("raw_prompt")
            if "tools_kwargs" in test_batch.non_tensor_batch:
                non_tensor_batch_keys_to_pop.append("tools_kwargs")
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )

            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }
            # pad to be divisible by dp_size
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            if not self.async_rollout_mode:
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            else:
                self.async_rollout_manager.wake_up()
                test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)
                self.async_rollout_manager.sleep()

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)
            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_inputs, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (var_name == core_var) and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"]) and (f"@{n_max}" in metric_name):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref")
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, device_name=self.device_name, **wg_kwargs)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            self.async_rollout_mode = True
            self.async_rollout_manager = AsyncLLMServerManager(
                config=self.config.actor_rollout_ref,
                worker_group=self.actor_rollout_wg,
            )

    def _save_checkpoint(self):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir, f"global_step_{self.global_steps}")

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print("Warning: remove_previous_ckpt_in_save is deprecated," + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead")
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        max_critic_ckpt_to_keep = self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1

        self.actor_rollout_wg.save_checkpoint(actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, "critic")
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "critic")
            self.critic_wg.save_checkpoint(critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep)

        # save dataloader
        BaseCheckpointManager.local_mkdir(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)
        if os.environ.get("LAGRANGE", "0") == "1" and getattr(self, "_lagrange_lambda", None) is not None:  # LAGRANGE=1: 保存 λ
            with open(os.path.join(local_global_step_folder, "lagrange_state.json"), "w") as _f:
                json.dump({"lambda": self._lagrange_lambda, "post_lambda": getattr(self, "_post_lagrange_lambda", None), "global_step": self.global_steps, "rho": float(os.environ.get("LAGRANGE_RHO", "0.73")), "eta": float(os.environ.get("LAGRANGE_ETA", "0.01"))}, _f)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, "critic")
        # load actor
        self.actor_rollout_wg.load_checkpoint(actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")
        _lgp = os.path.join(global_step_folder, "lagrange_state.json")
        if os.environ.get("LAGRANGE", "0") == "1":  # LAGRANGE=1: 恢复 λ(ckpt 里没有就从 LAGRANGE_LAMBDA0 起)
            if os.path.exists(_lgp):
                with open(_lgp) as _f:
                    _lgj = json.load(_f)
                    self._lagrange_lambda = float(_lgj["lambda"])
                    if _lgj.get("post_lambda") is not None:
                        self._post_lagrange_lambda = float(_lgj["post_lambda"])
                print(f"LAGRANGE: lambda restored {self._lagrange_lambda:.6f} from {_lgp}")
            else:
                print(f"LAGRANGE: no lagrange_state.json in {global_step_folder}; lambda starts from LAGRANGE_LAMBDA0")

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst, k_partitions=world_size, equal_size=True)
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix)
        metrics.update(global_balance_stats)

    def _stream_collect_batch(self, dl_iter, state, metrics):
        """STREAM_ROLLOUT(2026-09-10):按定义实现的流式动态采样——一直发请求,凑够就停,没跑完的放回。

        - 题池按顺序每次取 STREAM_CHUNK_PROMPTS 道题(默认 4 题 x n=8 = 32 条 rollout),发给当前在飞 rollout 最少的卡;
          两卡共用这一个队列,不是每卡各跑一半。每卡在飞上限 STREAM_INFLIGHT_PER_GPU 条(默认 1024,即 sglang 引擎 max_running_requests,把卡喂满;目标 rollout 2 秒内),有空位就继续发。
        - 每块生成完即判分,按 uid 分组,用与原 filter_groups 完全相同的规则判定(组内 metric 的 std>0 才算有效)。
        - 有效组按发送顺序计入(不按完成先后,避免短回答的组优先入选),顺序前缀里凑够 train_batch_size 组就停。
        - 停下后:凑够之后的组、之后的块(已回来或仍在生成)都没被选中,不判分,题一律放回题池最前面,生成的样本全部丢弃;
          只有凑够之前按发送顺序判过的组里,判负(组内全对/全错被过滤)的才丢弃、题不回池。(v5,2026-09-10 确认)
          下一步从题池重新生成,不向下一步结转任何已生成样本。
        - v2:STREAM_BG_LOOP=1 时 worker 端事件循环后台常驻(默认 0);每步记录耗时拆分 dyn/stream_t_* 并打印 STREAM_TIMING。
        返回凑满的 DataProto(train_batch_size 组 x n 条);本 epoch 数据用完、凑不满时返回 None。
        """
        import time

        n = self.config.actor_rollout_ref.rollout.n
        need = self.config.data.train_batch_size
        chunk_prompts = int(os.environ.get("STREAM_CHUNK_PROMPTS", "4"))
        cap = int(os.environ.get("STREAM_INFLIGHT_PER_GPU", "1024"))
        # poll_s 是 worker 端 futures.wait 的超时, 不是生成节流: sglang 在后台持续生成, 调大只延迟
        # "发现完成" 的时刻。0.05 时第一步产生 calls=9344 次 ray RPC(stepcall 563s 里约 77s 是
        # 纯 RPC/序列化开销); 在飞上限 cap=1024 远大于一块的 32 条, 队列始终有活, 故调到 0.2 不会让卡空转。
        poll_s = float(os.environ.get("STREAM_POLL_S", "0.2"))
        bg = os.environ.get("STREAM_BG_LOOP", "0") == "1"
        ws = self.actor_rollout_wg.world_size
        max_gen = self.config.algorithm.filter_groups.max_num_gen_batches
        max_prompts = max_gen * need if max_gen > 0 else None
        metric_name = self.config.algorithm.filter_groups.metric
        keep_ac = os.environ.get("KEEP_ALL_CORRECT", "0") == "1"
        assert cap >= chunk_prompts * n, f"STREAM_INFLIGHT_PER_GPU={cap} 小于一块的 rollout 数 {chunk_prompts * n}"
        T = defaultdict(float)  # 耗时拆分(秒)

        chunks = {}  # chunk_id -> {"full": 原始题(回池用), "side": 去掉生成输入后的题, "out": 生成结果或 None}

        def draw(k):
            while (self._sp_prompt_buffer is None or len(self._sp_prompt_buffer) < k) and not state["exhausted"]:
                try:
                    more = DataProto.from_single_dict(next(dl_iter))
                    self._sp_prompt_buffer = more if self._sp_prompt_buffer is None else DataProto.concat([self._sp_prompt_buffer, more])
                except StopIteration:
                    state["exhausted"] = True
            have = 0 if self._sp_prompt_buffer is None else len(self._sp_prompt_buffer)
            if have == 0:
                return None
            k = min(k, have)
            got = self._sp_prompt_buffer[list(range(0, k))]
            self._sp_prompt_buffer = self._sp_prompt_buffer[list(range(k, have))] if k < have else None
            return got

        def judge(cids):
            """把若干已回来的块按给定顺序拼起来判分;返回 (拼好的 DataProto, [(chunk_id, 行号, 是否有效, 组序号)])。"""
            tj = time.time()
            parts, src = [], []
            for cid in cids:
                ch = chunks[cid]
                side = ch["side"]
                side.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(side.batch))], dtype=object)
                side = side.repeat(repeat_times=n, interleave=True)
                side = side.union(ch["out"])
                parts.append(side)
                src.extend((cid, r) for r in range(len(ch["full"])))
            rb = DataProto.concat(parts) if len(parts) > 1 else parts[0]
            rb.batch["response_mask"] = compute_response_mask(rb)
            rb.meta_info["top_p"] = self.config.actor_rollout_ref.rollout.top_p
            tr = time.time()
            if self.config.reward_model.launch_reward_fn_async:
                reward_tensor, extra = ray.get(compute_reward_async.remote(rb, self.config, self.tokenizer))
            else:
                reward_tensor, extra = compute_reward(rb, self.reward_fn)
            T["reward"] += time.time() - tr
            rb.batch["token_level_scores"] = reward_tensor
            if metric_name in ("seq_final_reward", "seq_reward"):
                rb.non_tensor_batch[metric_name] = rb.batch["token_level_scores"].sum(dim=-1).numpy()
            mvals = (extra or {}).get(metric_name)
            if mvals is None or len(mvals) != len(rb.non_tensor_batch["uid"]):
                mvals = rb.non_tensor_batch[metric_name]
            uids = rb.non_tensor_batch["uid"]
            verdicts = []
            for g, (cid, r) in enumerate(src):
                assert len(set(uids[g * n:(g + 1) * n])) == 1, "STREAM_ROLLOUT: 组内 uid 不一致"
                vals = [mvals[j] for j in range(g * n, (g + 1) * n)]
                ok = np.std(vals) > 0 or len(vals) == 1 or (keep_ac and (sum(vals) / len(vals)) > 0)
                verdicts.append((cid, r, bool(ok), g))
            T["judge"] += time.time() - tj
            return rb, verdicts

        inflight = [0] * ws
        next_cid, consume_cid = 0, 0
        accepted, back_rows = [], []
        drawn = sent = judged = valid = 0
        n_calls = 0
        aborted = [0] * ws
        t0 = time.time()
        self.actor_rollout_wg.stream_begin(bg)
        T["begin"] = time.time() - t0
        try:
            while True:
                # (1) 按发送顺序消费已回来的连续块
                ready = []
                c = consume_cid
                while c in chunks and chunks[c]["out"] is not None:
                    ready.append(c)
                    c += 1
                if ready:
                    rb, verdicts = judge(ready)
                    for cid, r, ok, g in verdicts:
                        if len(accepted) >= need:
                            back_rows.append((cid, r))  # v5:凑够之后的组没被选中,不论判分结果,题一律回池、样本丢弃
                            continue
                        judged += 1
                        if ok:
                            valid += 1
                            accepted.append(rb[list(range(g * n, (g + 1) * n))])
                    consume_cid = c
                    if len(accepted) >= need:
                        break
                # (2) 有空位就继续发块
                td = time.time()
                submits = [[] for _ in range(ws)]
                while True:
                    r = int(np.argmin(inflight))
                    if inflight[r] + chunk_prompts * n > cap:
                        break
                    if max_prompts is not None and drawn >= max_prompts:
                        break
                    full = draw(chunk_prompts)
                    if full is None:
                        break
                    full.meta_info = dict(full.meta_info)
                    side = full[list(range(len(full)))]
                    side.meta_info = dict(side.meta_info)
                    nt_keys = ["raw_prompt_ids"] + [k for k in ("multi_modal_data", "raw_prompt", "tools_kwargs") if k in side.non_tensor_batch]
                    gen = side.pop(batch_keys=["input_ids", "attention_mask", "position_ids"], non_tensor_batch_keys=nt_keys)
                    chunks[next_cid] = {"full": full, "side": side, "out": None}
                    submits[r].append((next_cid, gen))
                    inflight[r] += len(full) * n
                    drawn += len(full)
                    sent += len(full) * n
                    next_cid += 1
                T["draw"] += time.time() - td
                if not any(submits) and sum(inflight) == 0:
                    if max_prompts is not None and drawn >= max_prompts:
                        raise ValueError(f"STREAM_ROLLOUT: 已发 {drawn} 题只凑到 {len(accepted)}/{need} 组,超过 max_num_gen_batches x train_batch_size")
                    print(f"STREAM_ROLLOUT: 本 epoch 数据用完,只凑到 {len(accepted)}/{need} 组,结束本 epoch")
                    return None
                # (3) 两卡同时:投新块 + 取回已完成的块
                ts = time.time()
                results = self.actor_rollout_wg.stream_step(submits, [poll_s] * ws)
                T["stepcall"] += time.time() - ts
                n_calls += 1
                for r, res in enumerate(results):
                    T["w_submit"] += res["t_submit"]
                    T["w_wait"] += res["t_wait"]
                    T["w_build"] += res["t_build"]
                    for cid, out in res["done"]:
                        chunks[cid]["out"] = out
                        inflight[r] -= len(out)
        finally:
            te = time.time()
            aborted = self.actor_rollout_wg.stream_end()
            T["end"] = time.time() - te

        # (4) 停下后:之后的块(已回来或仍在生成)都没被选中:不判分,题一律回池,生成的样本全部丢弃(v5)
        tp = time.time()
        later = list(range(consume_cid, next_cid))
        for cid in later:
            back_rows.extend((cid, r) for r in range(len(chunks[cid]["full"])))
        back_rows.sort()
        if back_rows:
            by_cid = defaultdict(list)
            for cid, r in back_rows:
                by_cid[cid].append(r)
            parts = [chunks[cid]["full"][by_cid[cid]] for cid in sorted(by_cid)]
            if self._sp_prompt_buffer is not None:
                parts.append(self._sp_prompt_buffer)
            self._sp_prompt_buffer = DataProto.concat(parts)
        T["putback"] = time.time() - tp

        batch = DataProto.concat(accepted)
        assert len(batch) == need * n, f"STREAM_ROLLOUT: batch 行数 {len(batch)} != {need} x {n}"
        dt = time.time() - t0
        n_abort = int(sum(aborted)) if isinstance(aborted, (list, tuple)) else int(aborted)
        metrics.update(
            {
                "dyn/stream_prompts_sent": drawn,
                "dyn/stream_rollouts_sent": sent,
                "dyn/stream_groups_judged": judged,
                "dyn/stream_yield": valid / max(judged, 1),
                "dyn/stream_prompts_returned": len(back_rows),
                "dyn/stream_chunks_aborted": n_abort,
                "dyn/stream_seconds": dt,
                "dyn/stream_bg_loop": int(bg),
                "dyn/stream_n_stepcalls": n_calls,
            }
        )
        metrics.update({f"dyn/stream_t_{k}": v for k, v in T.items()})
        print(f"STREAM_ROLLOUT: batch ready {need} groups | sent {drawn} prompts / {sent} rollouts | judged {judged} groups, valid {valid} | returned {len(back_rows)} prompts | aborted {n_abort} chunks | {dt:.1f}s")
        print("STREAM_TIMING: " + " ".join(f"{k}={v:.2f}" for k, v in sorted(T.items())) + f" | calls={n_calls} bg={int(bg)} total={dt:.2f}")
        return batch

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        acc_batch = None
        num_prompt_in_batch = 0
        num_gen_batches = 0
        # STREAMING_POOL: adaptive round size + carry-over of surplus valid groups
        self._sp_prompt_buffer = None
        self._sp_yield_est = 0.5
        self._sp_min_round = 16

        for epoch in range(self.config.trainer.total_epochs):
            # Clear accumulated samples from previous epoch
            acc_batch = None
            num_prompt_in_batch = 0
            num_gen_batches = 0
            self._sp_prompt_buffer = None
        
            _sp_dl_iter = iter(self.train_dataloader)
            _sp_exhausted = False
            # STREAM_ROLLOUT(2026-09-10):filter_groups 开启时默认走流式动态采样(STREAM_ROLLOUT=0 退回旧的按轮次逻辑)
            _stream_on = self.config.algorithm.filter_groups.enable and os.environ.get("STREAM_ROLLOUT", "1") == "1"
            _stream_state = {"exhausted": False}
            while True:
                metrics = {}
                timing_raw = {}
                if not self.config.algorithm.filter_groups.enable:
                    try:
                        batch_dict = next(_sp_dl_iter)
                    except StopIteration:
                        break
                    batch: DataProto = DataProto.from_single_dict(batch_dict)
                elif _stream_on:
                    batch = None  # STREAM_ROLLOUT:本步的有效组在下面 step 计时器里流式收齐
                else:
                    # STREAMING_POOL: draw prompts from the buffer first; pull dataloader batches only when it is short
                    _sp_missing = max(self.config.data.train_batch_size - num_prompt_in_batch, 1)
                    _sp_need = int(np.ceil(_sp_missing / max(self._sp_yield_est, 0.1)))
                    _sp_ws = max(int(getattr(self.actor_rollout_wg, 'world_size', 1)), 1)  # gen batch is chunked across DP workers
                    _sp_need = max(self._sp_min_round, _sp_need)
                    _sp_need = int(np.ceil(_sp_need / _sp_ws) * _sp_ws)
                    _sp_need = min(_sp_need, int(os.environ.get('SP_MAX_ROUND', '64')))
                    while (self._sp_prompt_buffer is None or len(self._sp_prompt_buffer) < _sp_need) and not _sp_exhausted:
                        try:
                            _sp_more = DataProto.from_single_dict(next(_sp_dl_iter))
                            self._sp_prompt_buffer = _sp_more if self._sp_prompt_buffer is None else DataProto.concat([self._sp_prompt_buffer, _sp_more])
                        except StopIteration:
                            _sp_exhausted = True
                    _sp_have = 0 if self._sp_prompt_buffer is None else len(self._sp_prompt_buffer)
                    _sp_avail = (_sp_have // _sp_ws) * _sp_ws
                    if _sp_avail == 0:  # epoch exhausted (a remainder smaller than the DP size is dropped)
                        break
                    _sp_need = min(_sp_need, _sp_avail)
                    batch = self._sp_prompt_buffer[list(range(0, _sp_need))]
                    self._sp_prompt_buffer = self._sp_prompt_buffer[list(range(_sp_need, _sp_have))] if _sp_need < _sp_have else None
                    print(f"STREAMING_POOL: round draws {len(batch)} prompts (missing {_sp_missing}, yield_est {self._sp_yield_est:.2f}, buffer {0 if self._sp_prompt_buffer is None else len(self._sp_prompt_buffer)})")

                if not _stream_on:
                    # pop those keys for generation
                    batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                    non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
                    if "multi_modal_data" in batch.non_tensor_batch:
                        non_tensor_batch_keys_to_pop.append("multi_modal_data")
                    if "raw_prompt" in batch.non_tensor_batch:
                        non_tensor_batch_keys_to_pop.append("raw_prompt")
                    if "tools_kwargs" in batch.non_tensor_batch:
                        non_tensor_batch_keys_to_pop.append("tools_kwargs")
                    # Extract prompts from the training batch for generation.
                    gen_batch = batch.pop(
                        batch_keys=batch_keys_to_pop,
                        non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                    )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    if _stream_on:
                        if os.environ.get("LAGRANGE", "0") == "1":  # LAGRANGE=1: 本步奖励用当前 λ
                            if getattr(self, "_lagrange_lambda", None) is None:
                                self._lagrange_lambda = float(os.environ.get("LAGRANGE_LAMBDA0", "0"))
                            self.reward_fn.lagrange_lambda = self._lagrange_lambda
                        if os.environ.get("POST_LAGRANGE", "0") == "1":  # 本步奖励用当前 λ_post
                            if getattr(self, "_post_lagrange_lambda", None) is None:
                                self._post_lagrange_lambda = float(os.environ.get("POST_LAMBDA0", "0"))
                            self.reward_fn.post_lagrange_lambda = self._post_lagrange_lambda
                        with _timer("gen", timing_raw):
                            batch = self._stream_collect_batch(_sp_dl_iter, _stream_state, metrics)
                        if batch is None:  # 本 epoch 数据用完、凑不满一步
                            break
                        reward_extra_infos_dict = {}
                        # 与原逻辑 Batch Ready 之后一致:累积后按 DP 重新均衡
                        if self.config.trainer.balance_batch:
                            self._balance_batch(batch, metrics=metrics)
                        if os.environ.get("LAGRANGE", "0") == "1":  # LAGRANGE=1: 按本步训练 batch 的朴素 latent 占比更新 λ(下一步生效)
                            _R = batch.batch["responses"].size(1)
                            _kk = batch.batch["rollout_topk_original_indices"][:, -_R:, -1].long()
                            _m = (batch.batch["response_mask"] if "response_mask" in batch.batch.keys() else batch.batch["attention_mask"][:, -_R:]).bool()
                            _nt = (((_kk >= 1) & (_kk <= 3)) & _m).sum(-1).float()
                            _nl = (((_kk == 2) | (_kk == 3)) & _m).sum(-1).float()
                            _has = _nt > 0
                            _fr = (_nl[_has] / _nt[_has]) if bool(_has.any()) else torch.ones(1)
                            _lf = float(_fr.mean().item())
                            _rho = float(os.environ.get("LAGRANGE_RHO", "0.73")); _eta = float(os.environ.get("LAGRANGE_ETA", "0.01"))
                            _lam = float(self._lagrange_lambda)
                            _lam_next = max(0.0, _lam + _eta * (_rho - _lf))
                            metrics["lagrange/lambda"] = _lam
                            metrics["lagrange/lambda_next"] = _lam_next
                            metrics["lagrange/lat_frac_batch"] = _lf
                            metrics["lagrange/penalty_mean"] = _lam * float((1.0 - _fr).mean().item())
                            print(f"LAGRANGE: step {self.global_steps} lambda {_lam:.6f} -> {_lam_next:.6f} | batch lat_frac {_lf:.4f} rho {_rho} eta {_eta}")
                            self._lagrange_lambda = _lam_next
                        if os.environ.get("POST_LAGRANGE", "0") == "1":
                            # think 之外的步占比(_kk==0), 约束 E[post] <= POST_RHO
                            _R2 = batch.batch["responses"].size(1)
                            _kk2 = batch.batch["rollout_topk_original_indices"][:, -_R2:, -1].long()
                            _m2 = (batch.batch["response_mask"] if "response_mask" in batch.batch.keys() else batch.batch["attention_mask"][:, -_R2:]).bool()
                            _vl2 = _m2.sum(-1).float()
                            _nt2 = (((_kk2 >= 1) & (_kk2 <= 3)) & _m2).sum(-1).float()
                            _ok2 = _vl2 > 0
                            _pf = ((_vl2[_ok2] - _nt2[_ok2]) / _vl2[_ok2]) if bool(_ok2.any()) else torch.zeros(1)
                            _pfm = float(_pf.mean().item())
                            _rho_p = float(os.environ.get("POST_RHO", "0.15")); _eta_p = float(os.environ.get("POST_ETA", "0.01"))
                            if getattr(self, "_post_lagrange_lambda", None) is None:
                                self._post_lagrange_lambda = float(os.environ.get("POST_LAMBDA0", "0"))
                            _lp = float(self._post_lagrange_lambda)
                            _lp_next = max(0.0, _lp + _eta_p * (_pfm - _rho_p))
                            metrics["post_lagrange/lambda"] = _lp
                            metrics["post_lagrange/lambda_next"] = _lp_next
                            metrics["post_lagrange/post_frac_batch"] = _pfm
                            # think 段长度分布: LATENT_MAX_STEPS 到顶会强补 </think>,
                            # 这里直接看有没有样本越过那条线, 以及 think 段本身有多长。
                            # k 码那一列是从 sampling_info.latent_modes 算出来的, 而那个张量
                            # decode 期间从不更新, 所以 _nt2 会把答案段也算成 think —— 不能用它判封顶。
                            # 真实 think 长度以 </think> 在 response 里第一次出现的位置为准。
                            _cap = int(os.environ.get("LATENT_MAX_STEPS", "2048"))
                            _eid = int(os.environ.get("LATENT_END_ID", "522"))
                            _hit = (batch.batch["responses"] == _eid) & _m2
                            _has = _hit.any(-1)
                            _pos = _hit.float().argmax(-1).float()
                            _tl = torch.where(_has, _pos, _vl2)[_ok2]
                            _nothink = float((~_has[_ok2]).float().mean().item()) if _ok2.any() else 0.0
                            _tl_mean = float(_tl.mean().item()) if _tl.numel() else 0.0
                            _tl_max = float(_tl.max().item()) if _tl.numel() else 0.0
                            _tl_over = float((_tl > _cap).float().mean().item()) if _tl.numel() else 0.0
                            metrics["think_len/no_end_ratio"] = _nothink
                            metrics["think_len/mean"] = _tl_mean
                            metrics["think_len/max"] = _tl_max
                            metrics["think_len/over_cap_ratio"] = _tl_over
                            print(f"POST_LAGRANGE: step {self.global_steps} lambda {_lp:.6f} -> {_lp_next:.6f} | batch post_frac {_pfm:.4f} rho {_rho_p} eta {_eta_p} | think_len(按</think>位置) mean {_tl_mean:.0f} max {_tl_max:.0f} 越过{_cap}比例 {_tl_over:.3f} 无</think>比例 {_nothink:.3f}")
                            self._post_lagrange_lambda = _lp_next
                    else:
                        # generate a batch
                        with _timer("gen", timing_raw):
                            if not self.async_rollout_mode:
                                gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                            else:
                                self.async_rollout_manager.wake_up()
                                gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)
                                self.async_rollout_manager.sleep()

                        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                            with _timer("gen_max", timing_raw):
                                gen_baseline_batch = deepcopy(gen_batch)
                                gen_baseline_batch.meta_info["do_sample"] = False
                                gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                                batch = batch.union(gen_baseline_output)
                                reward_baseline_tensor = self.reward_fn(batch)
                                reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                                batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                                batch.batch["reward_baselines"] = reward_baseline_tensor

                                del gen_baseline_batch, gen_baseline_output

                        batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object)
                    
                        # repeat to align with repeated responses in rollout
                        batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    
                        batch = batch.union(gen_batch_output)

                        batch.batch["response_mask"] = compute_response_mask(batch)
                        # Balance the number of valid tokens across DP ranks.
                        # NOTE: This usually changes the order of data in the `batch`,
                        # which won't affect the advantage calculation (since it's based on uid),
                        # but might affect the loss calculation (due to the change of mini-batching).
                        # TODO: Decouple the DP balancing and mini-batching.
                        if self.config.trainer.balance_batch and not self.config.algorithm.filter_groups.enable:
                            self._balance_batch(batch, metrics=metrics)
                        # compute global_valid tokens
                    
                        batch.meta_info['top_p'] = self.config.actor_rollout_ref.rollout.top_p
                        with _timer("reward", timing_raw):
                            # compute reward model score
                            if self.use_rm:
                                reward_tensor = self.rm_wg.compute_rm_score(batch)
                                batch = batch.union(reward_tensor)

                            # if self.config.reward_model.launch_reward_fn_async:
                            #     future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                            #     if self.config.algorithm.filter_groups.enable:
                            #         batch = ray.get(future_reward)
                            # else:
                            #     reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)
                            #     if self.config.algorithm.filter_groups.enable:
                            #         batch.batch["token_level_scores"] = reward_tensor
                            if self.config.reward_model.launch_reward_fn_async:
                                future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                                # Resolve the reward future immediately because later accumulation cannot hold unresolved futures.
                                reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                                batch.batch["token_level_scores"] = reward_tensor
                            else:
                                reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)
                                batch.batch["token_level_scores"] = reward_tensor

                            # ==================================================================
                            # Filter Groups Logic (Dynamic Sampling)
                            # ==================================================================

                            if self.config.algorithm.filter_groups.enable:
                                metric_name = self.config.algorithm.filter_groups.metric
                            
                                # Prepare metric for filtering
                                if metric_name == "seq_final_reward":
                                    # Calculate sum of rewards (assuming Last Token Reward usually, but Sum works for sequence)
                                    batch.non_tensor_batch["seq_final_reward"] = batch.batch["token_level_scores"].sum(dim=-1).numpy()
                                elif metric_name == "seq_reward":
                                    batch.non_tensor_batch["seq_reward"] = batch.batch["token_level_scores"].sum(dim=-1).numpy()

                                # Group by UID and Calculate Std
                                prompt_uid2metric_vals = defaultdict(list)
                                # metric 可以来自 reward_extra_info(例如 acc = 未加 latent 奖励的原始 0/1),
                                # 直接用它的列表,不写进 non_tensor_batch —— 流式累积时那样会让长度对不上。
                                _mvals = (reward_extra_infos_dict or {}).get(metric_name)
                                if _mvals is None or len(_mvals) != len(batch.non_tensor_batch["uid"]):
                                    _mvals = batch.non_tensor_batch[metric_name]
                                for uid, metric_val in zip(batch.non_tensor_batch["uid"], _mvals):
                                    prompt_uid2metric_vals[uid].append(metric_val)

                                prompt_uid2metric_std = {}
                                for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                                    prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                                # Filter: Keep if Std > 0 OR Only 1 Sample
                                # 只丢"全错"的 group:全对的留下,让 latent 压缩奖励在那里成为唯一的 advantage 方向
                                prompt_uid2metric_mean = {u: (sum(v) / len(v)) for u, v in prompt_uid2metric_vals.items()}
                                _keep_ac = os.environ.get("KEEP_ALL_CORRECT", "0") == "1"
                                kept_prompt_uids = [uid for uid, std in prompt_uid2metric_std.items()
                                                    if std > 0 or len(prompt_uid2metric_vals[uid]) == 1
                                                    or (_keep_ac and prompt_uid2metric_mean[uid] > 0)]
                                num_prompt_in_batch += len(kept_prompt_uids)
                                # STREAMING_POOL: running estimate of the valid-group yield per generated prompt
                                _sp_n_round = max(len(prompt_uid2metric_vals), 1)
                                self._sp_yield_est = 0.7 * self._sp_yield_est + 0.3 * (len(kept_prompt_uids) / _sp_n_round)

                                # Filter Batch Indices
                                kept_traj_idxs = []
                                for idx, traj_from_prompt_uid in enumerate(batch.non_tensor_batch["uid"]):
                                    if traj_from_prompt_uid in kept_prompt_uids:
                                        kept_traj_idxs.append(idx)

                                new_batch = batch[kept_traj_idxs]
                            
                                # Accumulate (a round that kept no group adds nothing)
                                if len(new_batch) > 0:
                                    acc_batch = new_batch if acc_batch is None else DataProto.concat([acc_batch, new_batch])

                                prompt_bsz = self.config.data.train_batch_size
                                if num_prompt_in_batch < prompt_bsz:
                                    print(f"Dynamic Sampling: {num_prompt_in_batch=} < {prompt_bsz=}. Requesting more data...")
                                    max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                                    if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                        num_gen_batches += 1
                                        print(f"{num_gen_batches=}. Keep generating...")
                                        progress_bar.update(1)
                                        continue # Skip to next dataloader batch
                                    else:
                                        raise ValueError(f"{num_gen_batches=} >= {max_num_gen_batches=}. Filtered too many samples.")
                                else:
                                    # Batch is full. Slice by complete groups to avoid splitting a uid/group.
                                    # Get unique uids in their order of first appearance
                                    seen_uids = []
                                    uid_set = set()
                                    for uid in acc_batch.non_tensor_batch["uid"]:
                                        if uid not in uid_set:
                                            seen_uids.append(uid)
                                            uid_set.add(uid)
                                
                                    # Keep only the first `train_batch_size` complete groups
                                    prompt_bsz = self.config.data.train_batch_size
                                    kept_uids = set(seen_uids[:prompt_bsz])
                                
                                    # Filter to keep only samples from kept groups
                                    kept_indices = [
                                        idx for idx, uid in enumerate(acc_batch.non_tensor_batch["uid"])
                                        if uid in kept_uids
                                    ]
                                    batch = acc_batch[kept_indices]
                                    print(f"Dynamic Sampling: Batch Ready. {len(batch)=} (from {len(kept_uids)} complete groups)")
                                    # ========================================================================
                                    # [ASSERT] Verify Group Truncation Correctness
                                    # ========================================================================
                                    final_uids = batch.non_tensor_batch["uid"]
                                    unique_final_uids = set(final_uids)
                                    expected_n = self.config.actor_rollout_ref.rollout.n
                                
                                    # Verify group integrity
                                    from collections import Counter
                                    uid_counts = Counter(final_uids)
                                    incomplete_groups = {uid: cnt for uid, cnt in uid_counts.items() if cnt != expected_n}
                                
                                    assert len(incomplete_groups) == 0, (
                                        f"[Group Truncation Error] Found {len(incomplete_groups)} incomplete groups!\n"
                                        f"  Expected samples per group: {expected_n}\n"
                                        f"  Incomplete groups (uid: count): {list(incomplete_groups.items())[:5]}\n"
                                        f"  Total samples: {len(final_uids)}, Unique UIDs: {len(unique_final_uids)}"
                                    )
                                
                                    assert len(unique_final_uids) == self.config.data.train_batch_size, (
                                        f"[Group Truncation Error] UID count mismatch!\n"
                                        f"  Expected (train_batch_size): {self.config.data.train_batch_size}\n"
                                        f"  Actual unique UIDs: {len(unique_final_uids)}\n"
                                        f"  Total samples: {len(final_uids)}"
                                    )
                                
                                    # ========================================================================
                                    # STREAMING_POOL: surplus valid groups stay in the pool for the next step
                                    _sp_surplus_uids = set(seen_uids[prompt_bsz:])
                                    if len(_sp_surplus_uids) > 0:
                                        _sp_idx = [idx for idx, uid in enumerate(acc_batch.non_tensor_batch["uid"]) if uid in _sp_surplus_uids]
                                        acc_batch = acc_batch[_sp_idx]
                                        num_prompt_in_batch = len(_sp_surplus_uids)
                                    else:
                                        acc_batch = None
                                        num_prompt_in_batch = 0
                                    print(f"STREAMING_POOL: batch ready with {prompt_bsz} groups; pool carries {num_prompt_in_batch} surplus groups to the next step")
                                    metrics["dyn/pool_groups"] = num_prompt_in_batch
                                    metrics["dyn/gen_rounds"] = num_gen_batches + 1
                                    metrics["dyn/yield_est"] = self._sp_yield_est
                             
                                    num_gen_batches = 0
                                    # CRITICAL: Re-balance the batch after accumulation!
                                    # The accumulation process shuffles/selects data which destroys the original DP balancing.
                                    # Without this, some GPUs might get too many long sequences, causing OOM.
                                    if self.config.trainer.balance_batch:
                                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                 
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        if "rollout_log_probs" in batch.batch.keys():
                            # TODO: we may want to add diff of probs too.
                            rollout_old_log_probs = batch.batch["rollout_log_probs"]
                            actor_old_log_probs = batch.batch["old_log_probs"]
                            attention_mask = batch.batch["attention_mask"]
                            responses = batch.batch["responses"]
                            response_length = responses.size(1)
                            response_mask = attention_mask[:, -response_length:]

                            rollout_probs = torch.exp(rollout_old_log_probs)
                            actor_probs = torch.exp(actor_old_log_probs) 

                            rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                            rollout_probs_diff = torch.masked_select(rollout_probs_diff, response_mask.bool())
                            rollout_probs_diff_max = torch.max(rollout_probs_diff)
                            rollout_probs_diff_mean = torch.mean(rollout_probs_diff)
                            rollout_probs_diff_std = torch.std(rollout_probs_diff)
                            metrics.update(
                                {
                                    "training/rollout_probs_diff_max": rollout_probs_diff_max.detach().item(),
                                    "training/rollout_probs_diff_mean": rollout_probs_diff_mean.detach().item(),
                                    "training/rollout_probs_diff_std": rollout_probs_diff_std.detach().item(),
                                }
                            )


                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]


                        if reward_extra_infos_dict:
                            # 只并入长度和 batch 行数一致的 key:流式动态采样会累积 batch,
                            # 而 reward_extra_info 只覆盖当轮,长度不符会在 update_actor 切分时炸掉。
                            _bs_ = batch.batch.batch_size[0]
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()
                                                           if len(v) == _bs_})

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # compute advantages, executed on the driver process

                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)  # GRPO adv normalization factor
                        exclude_overlong_samples_from_advantage = self.config.algorithm.get("exclude_overlong_samples_from_advantage", False)

                        batch, id2stds = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            exclude_overlong_samples_from_advantage=exclude_overlong_samples_from_advantage,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                            use_pf_ppo=self.config.algorithm.use_pf_ppo,
                            pf_ppo_reweight_method=self.config.algorithm.pf_ppo.reweight_method,
                            pf_ppo_weight_pow=self.config.algorithm.pf_ppo.weight_pow,
                        )
                        scores_std = [item for _,item in id2stds.items()]
                        metrics.update({"rollout/rewards_std": sum(scores_std)/len(scores_std)})
    

                    # update critic
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            batch.meta_info["exclude_overlong_samples_from_advantage"] = exclude_overlong_samples_from_advantage
                            batch.meta_info['add_noise_dirichlet'] = self.config.actor_rollout_ref.rollout.add_noise_dirichlet
                            batch.meta_info['add_noise_gumbel_softmax'] = self.config.actor_rollout_ref.rollout.add_noise_gumbel_softmax
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with _timer("dump_rollout_generations", timing_raw):
                            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
                            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
                            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            self._dump_generations(
                                inputs=inputs,
                                outputs=outputs,
                                scores=scores,
                                reward_extra_infos_dict=reward_extra_infos_dict,
                                dump_path=rollout_data_dir,
                            )

                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return
