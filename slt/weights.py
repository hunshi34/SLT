"""
Weight sync + GPU/CPU residency for the target model in the vLLM-backed GRPO loop.

There are two copies of the target:
  * HF target  — trained (forward/backward/optimizer), possibly LoRA-wrapped.
  * vLLM target — used only for rollout.
After each optimizer step the fresh HF weights must be pushed into the vLLM copy. For LoRA
we push the *merged* (base + adapter) weights so the vLLM copy needs no adapter, then unmerge
so HF training continues on the adapter (per the user's spec: "forward 后与原权重合并再更新
权重；vLLM 不挂外置 LoRA").

vLLM's AutoWeightsLoader consumes HF-format names (e.g. "model.layers.0.self_attn.q_proj.weight")
and fuses qkv / gate_up internally, so we just hand it HF-named tensors.
"""
import torch


def _named_hf_weights(hf_target, is_lora):
    """Yield (hf_name, tensor) for the *base* target. For LoRA the adapter must already be
    merged (call merge_adapter() first); we strip peft's name decorations and drop adapter
    params. Tensors are live references — consume fully BEFORE unmerging."""
    if not is_lora:
        for name, p in hf_target.state_dict().items():
            yield name, p
        return
    for name, p in hf_target.named_parameters():
        if "lora_" in name:                       # adapter params: skip (already merged in)
            continue
        hf_name = name.replace("base_model.model.", "").replace(".base_layer.", ".")
        yield hf_name, p.data


@torch.inference_mode()
def push_target_weights(engine, hf_target, is_lora: bool):
    """Sync current HF target weights into the live vLLM engine. vLLM must be awake (on GPU)."""
    if is_lora:
        hf_target.merge_adapter()
        try:
            engine.load_weights(_named_hf_weights(hf_target, is_lora=True))
        finally:
            hf_target.unmerge_adapter()           # restore adapter for continued training
    else:
        engine.load_weights(_named_hf_weights(hf_target, is_lora=False))


# --------------------------------------------------------------- GPU/CPU residency helpers
def hf_to_cpu(hf_target, optimizer=None):
    """Move the HF target (and optionally optimizer state) to CPU to free GPU for rollout."""
    hf_target.to("cpu")
    if optimizer is not None:
        _move_optimizer_state(optimizer, "cpu")
    torch.cuda.empty_cache()


def hf_to_gpu(hf_target, device, optimizer=None):
    hf_target.to(device)
    if optimizer is not None:
        _move_optimizer_state(optimizer, device)


def _move_optimizer_state(optimizer, device):
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)


class TargetResidencyManager:
    """Choreographs the alternating GPU residency described by the user:

        rollout phase:   vLLM awake (GPU) + HF target on CPU
        training phase:  vLLM asleep (CPU/dropped) + HF target on GPU

    `offload=False` keeps both resident (fine when they fit, e.g. 1B target on a 48GB GPU);
    `offload=True` does the swap (needed for large targets / tight memory).
    """

    def __init__(self, engine, hf_target, device, is_lora, optimizer=None,
                 offload=True, sleep_level=1):
        self.engine = engine
        self.hf_target = hf_target
        self.device = device
        self.is_lora = is_lora
        self.optimizer = optimizer
        self.offload = offload
        self.sleep_level = sleep_level
        self._vllm_asleep = False
        # weights are "dirty" (need pushing to vLLM) only after an optimizer.step(); True at
        # start so the first rollout syncs the initial / resumed weights. Within a grad-accum
        # window the weights don't change, so we must NOT re-push every micro-step.
        self._dirty = True

    def mark_updated(self):
        """Call right after optimizer.step() — weights changed, vLLM needs a resync."""
        self._dirty = True

    def enter_rollout(self):
        """Wake vLLM (if it was slept for the previous backward) and push fresh weights iff
        they changed. The HF target/optimizer stay put on GPU — only vLLM moves, so the
        DDP-wrapped module is never relocated (DDP-safe)."""
        if self.offload and self._vllm_asleep:
            self.engine.wake_up()
            self._vllm_asleep = False
            if self.sleep_level == 2:
                self._dirty = True   # level=2 dropped the weights on sleep -> must re-push after wake
        if self._dirty:
            push_target_weights(self.engine, self.hf_target, self.is_lora)
            self._dirty = False

    def enter_training(self):
        """Sleep vLLM to free its GPU memory (weights->CPU + drop KV) so the (deep, long-
        trajectory) backward has the whole card — like the no-vLLM baseline."""
        if self.offload:
            self.engine.sleep(level=self.sleep_level)
            self._vllm_asleep = True
