# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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

import asyncio
import logging
import os

import torch
import torch.distributed as dist
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.model_executor.model_runner import LocalSerializedTensor
from sglang.srt.utils import MultiprocessingSerializer
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp.api import FullStateDictConfig, ShardedStateDictConfig, StateDictType
from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor

from verl import DataProto
from verl.protocol import all_gather_data_proto
from verl.utils.debug import GPUMemoryLogger, log_gpu_memory_usage
from verl.utils.fsdp_utils import fsdp_version, load_fsdp_model_to_gpu, offload_fsdp_model_to_cpu
from verl.utils.torch_functional import check_device_is_available

from .base import BaseShardingManager

# from vllm.distributed import parallel_state as sglang_ps
logger = logging.getLogger(__file__)

# ---- 纯观测计时: 把 sharding manager 的各阶段从 timing_s/gen 里拆出来 ----
# gen 的墙钟里混了: FSDP state_dict 全量 all-gather、逐张量权重回传(256 次 RPC)、
# sglang 显存 resume/release、3 次 empty_cache。不加计时无法归因。
import time as _t_


_BUCKET_BYTES = 2 << 30  # 2 GiB: full_tensor() 的峰值显存上限


def _shard_tm(tag, t0):
    _n = _t_.perf_counter()
    print("[SHARD] %-26s %7.2fs" % (tag, _n - t0), flush=True)
    return _n

logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _preprocess_tensor_for_update_weights(tensor: torch.Tensor):
    if isinstance(tensor, DTensor):
        return tensor.full_tensor()
    return tensor


class FSDPSGLangShardingManager(BaseShardingManager):
    @check_device_is_available()
    def __init__(
        self,
        module: FSDP,
        inference_engine: Engine,
        model_config,
        full_params: bool = False,
        device_mesh: DeviceMesh = None,
        offload_param: bool = False,
    ):
        self.module = module
        self.inference_engine = inference_engine
        self.model_config = model_config
        self.device_mesh = device_mesh
        self.offload_param = offload_param

        # Full params
        self.full_params = full_params
        if full_params and fsdp_version(self.module) == 1:
            FSDP.set_state_dict_type(self.module, state_dict_type=StateDictType.FULL_STATE_DICT, state_dict_config=FullStateDictConfig())
        elif fsdp_version(self.module) == 1:
            FSDP.set_state_dict_type(
                self.module,
                state_dict_type=StateDictType.SHARDED_STATE_DICT,
                state_dict_config=ShardedStateDictConfig(),
            )

        self.tp_size = self.device_mesh["infer_tp"].size()
        self.tp_rank = self.device_mesh["infer_tp"].get_local_rank()

        # Note that torch_random_states may be different on each dp rank
        self.torch_random_states = torch.cuda.get_rng_state()
        # get a random rng states
        if self.device_mesh is not None:
            gen_dp_rank = self.device_mesh["dp"].get_local_rank()
            torch.cuda.manual_seed(gen_dp_rank + 1000)  # make sure all tp ranks have the same random states
            self.gen_random_states = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(self.torch_random_states)
        else:
            self.gen_random_states = None

    @GPUMemoryLogger(role="FSDPSGLangShardingManager enter", logger=logger)
    def __enter__(self):
        _T0 = _t_.perf_counter(); _c = _T0
        torch.cuda.empty_cache()
        _c = _shard_tm("enter/empty_cache", _c)
        log_gpu_memory_usage("Before state_dict() in sharding manager memory", logger=logger)
        if self.offload_param:
            load_fsdp_model_to_gpu(self.module)
            _c = _shard_tm("enter/load_fsdp_to_gpu", _c)
        params = self.module.state_dict()
        _c = _shard_tm("enter/state_dict", _c)
        log_gpu_memory_usage("After state_dict() in sharding manager memory", logger=logger)
        device = torch.cuda.current_device()  # used when fsdp2 set cpu_offload_policy
        params = {k: v.to(device, non_blocking=True) if fsdp_version(self.module) == 2 else v for k, v in params.items()}
        _c = _shard_tm("enter/to_device(%d 个张量)" % len(params), _c)
        # Copy, not share memory
        loop = asyncio.get_event_loop()
        loop.run_until_complete(self.update_weights(params))
        _c = _shard_tm("enter/update_weights", _c)
        log_gpu_memory_usage("After sync model weights in sharding manager", logger=logger)

        del params
        if self.offload_param:
            offload_fsdp_model_to_cpu(self.module)
        torch.cuda.empty_cache()
        _c = _shard_tm("enter/del+empty_cache", _c)
        _shard_tm("enter/合计", _T0)
        log_gpu_memory_usage("After del state_dict and empty_cache in sharding manager", logger=logger)

        # important: need to manually set the random states of each tp to be identical.
        if self.device_mesh is not None:
            self.torch_random_states = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(self.gen_random_states)

    @GPUMemoryLogger(role="FSDPSGLangShardingManager exit", logger=logger)
    def __exit__(self, exc_type, exc_value, traceback):
        _T0 = _t_.perf_counter(); _c = _T0
        log_gpu_memory_usage("Before SGLang offload in sharding manager", logger=logger)
        loop = asyncio.get_event_loop()
        loop.run_until_complete(self.release_memory())
        _c = _shard_tm("exit/sglang_release", _c)
        log_gpu_memory_usage("After SGLang offload in sharding manager", logger=logger)

        self.module.train()

        # add empty cache after each compute
        torch.cuda.empty_cache()
        _c = _shard_tm("exit/empty_cache", _c)
        _shard_tm("exit/合计", _T0)

        # restore random states
        if self.device_mesh is not None:
            self.gen_random_states = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(self.torch_random_states)

    async def update_weights(self, params):
        _u0 = _t_.perf_counter()
        if self.device_mesh["infer_tp"].get_local_rank() == 0:
            await self.inference_engine.resume_memory_occupation()
        _shard_tm("  uw/sglang_resume", _u0)
        _acc = {"ser": 0.0, "gather": 0.0, "rpc": 0.0, "n": 0}

        _gt = getattr(self, "gate_trainable", None)
        if _gt is not None:  # GATE_TRAIN=1: also push the trainable gate to the sglang sampler
            params = dict(params)
            for _n, _p in _gt.named_parameters():
                params[f"gated_latent.gate.{_n}"] = _p.detach().float().contiguous()
        # 原实现(作者注: Most naive implementation)对每个张量各做一次
        # full_tensor() all-gather + gather_object + ZMQ RPC —— Qwen2.5-7B 约 256 个张量,
        # 即三重 256 次串行往返, 整段时间被计入 timing_s/gen。
        # sglang 的 update_weights_from_tensor 本就接受 named_tensors 列表, 内部整批
        # _unwrap_tensor 后走同一个 load_weights; 张量顺序不变, flush_cache 仍只在最后一次为 True,
        # 故按字节分桶批量提交与逐个提交等价。桶上限用来约束 full_tensor() 的峰值显存。
        named_tensors = [(k, v) for k, v in params.items()]
        load_format = None
        _tp_size = self.device_mesh["infer_tp"].mesh.size()[0]
        _dst = self.device_mesh["infer_tp"].mesh.tolist()[0]
        _group = self.device_mesh["infer_tp"].get_group()
        _is_rank0 = self.device_mesh["infer_tp"].get_local_rank() == 0

        _buckets, _cur, _cur_bytes = [], [], 0
        for name, tensor in named_tensors:
            nb = tensor.numel() * tensor.element_size()
            if _cur and _cur_bytes + nb > _BUCKET_BYTES:
                _buckets.append(_cur)
                _cur, _cur_bytes = [], 0
            _cur.append((name, tensor))
            _cur_bytes += nb
        if _cur:
            _buckets.append(_cur)

        _lp0 = _t_.perf_counter()
        for _bi, _bucket in enumerate(_buckets):
            _s0 = _t_.perf_counter()
            # full 显式持有引用直到 RPC 返回: 序列化的只是 CUDA IPC handle, 数据必须存活
            _full = [_preprocess_tensor_for_update_weights(t) for _, t in _bucket]
            _ser = [MultiprocessingSerializer.serialize(t) for t in _full]
            _acc["ser"] += _t_.perf_counter() - _s0
            _s0 = _t_.perf_counter()

            _gathered = [None for _ in range(_tp_size)] if _is_rank0 else None
            dist.gather_object(obj=_ser, object_gather_list=_gathered, dst=_dst, group=_group)
            _acc["gather"] += _t_.perf_counter() - _s0
            _s0 = _t_.perf_counter()

            if _is_rank0:
                await self.inference_engine.update_weights_from_tensor(
                    named_tensors=[
                        (
                            _name,
                            LocalSerializedTensor(values=[_gathered[_r][_i] for _r in range(_tp_size)]),
                        )
                        for _i, (_name, _) in enumerate(_bucket)
                    ],
                    load_format=load_format,
                    flush_cache=(_bi == len(_buckets) - 1),
                )
            _acc["rpc"] += _t_.perf_counter() - _s0
            _acc["n"] += len(_bucket)
            del _full, _ser
        print("[SHARD]   uw/%d 个张量分 %d 桶: full_tensor+序列化 %.2fs + gather_object %.2fs + RPC %.2fs = %.2fs"
              % (_acc["n"], len(_buckets), _acc["ser"], _acc["gather"], _acc["rpc"],
                 _t_.perf_counter() - _lp0), flush=True)

    async def release_memory(self):
        if self.device_mesh["infer_tp"].get_local_rank() == 0:
            await self.inference_engine.release_memory_occupation()

    @GPUMemoryLogger(role="FSDPSGLangShardingManager enter", logger=logger)
    async def wake_up(self):
        torch.cuda.empty_cache()
        log_gpu_memory_usage("Before state_dict() in sharding manager memory", logger=logger)
        if self.offload_param:
            load_fsdp_model_to_gpu(self.module)
        params = self.module.state_dict()
        log_gpu_memory_usage("After state_dict() in sharding manager memory", logger=logger)
        device = torch.cuda.current_device()  # used when fsdp2 set cpu_offload_policy
        params = {k: v.to(device, non_blocking=True) if fsdp_version(self.module) == 2 else v for k, v in params.items()}
        # Copy, not share memory
        await self.update_weights(params)
        log_gpu_memory_usage("After sync model weights in sharding manager", logger=logger)

        del params
        if self.offload_param:
            offload_fsdp_model_to_cpu(self.module)
        torch.cuda.empty_cache()
        log_gpu_memory_usage("After del state_dict and empty_cache in sharding manager", logger=logger)

        # important: need to manually set the random states of each tp to be identical.
        if self.device_mesh is not None:
            self.torch_random_states = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(self.gen_random_states)

    @GPUMemoryLogger(role="FSDPSGLangShardingManager exit", logger=logger)
    async def sleep(self):
        log_gpu_memory_usage("Before SGLang offload in sharding manager", logger=logger)
        await self.release_memory()
        log_gpu_memory_usage("After SGLang offload in sharding manager", logger=logger)

        self.module.train()

        # add empty cache after each compute
        torch.cuda.empty_cache()

        # restore random states
        if self.device_mesh is not None:
            self.gen_random_states = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(self.torch_random_states)

    def preprocess_data(self, data: DataProto) -> DataProto:
        """All gather across tp group to make each rank has identical input."""
        if self.tp_size == 1:
            return data

        # TODO: Current impl doesn't consider FSDP with torch micro-dp
        group = self.device_mesh["infer_tp"].get_group()

        all_gather_data_proto(data=data, process_group=group)
        return data

    def postprocess_data(self, data: DataProto) -> DataProto:
        """Get chunk data of this tp rank since we do all gather in preprocess."""
        if self.tp_size == 1:
            return data

        return data.chunk(chunks=self.tp_size)[self.tp_rank]
