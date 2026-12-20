"""
VLLMTargetEngine — drives a vLLM 0.19 V1 instance as a CONTROLLED, per-decode-step
forward engine for the target model used in the GRPO compressed-speculation rollout.

Proven by spike_vllm_step.py (logits & aux hidden states match HF at cos ~0.9999):
  * per-step `inputs_embeds` injection (we override whatever token vLLM samples),
  * per-request last-token logits readout,
  * chosen intermediate-layer (eagle3 aux) hidden-states capture,
  * paged-KV persistence across our external Python loop.

The draft model / confidence head / compressor stay in PyTorch (this engine only owns
the big target model). All `group_size` trajectories share ONE identical prompt and run
in lockstep; a trajectory leaves the batch (abort) when the rollout marks it finished.

Aux-layer convention (verified): vLLM `set_aux_hidden_state_layers((L,))` == HF
`hidden_states[L]`; specforge `extract_eagle3_hidden_states` uses `hidden_states[id+1]`.
=> we pass `[id+1 for id in aux_layer_ids]` to vLLM, and the returned aux equals what
specforge feeds the draft (concatenated over layers along the hidden dim).
"""
import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")   # in-proc runner => patchable
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")         # silence vLLM's INFO spam

import logging
import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


def _strip_suffix(rid: str) -> str:
    # vLLM appends a "-<hex>" suffix to request ids.
    return rid.rsplit("-", 1)[0]


class VLLMTargetEngine:
    def __init__(
        self,
        model_path: str,
        aux_layer_ids,                 # specforge ids (we add +1 internally for vLLM)
        dtype: str = "bfloat16",
        gpu_memory_utilization: float = 0.45,
        max_model_len: int = 4096,
        max_num_seqs: int = 16,
        enable_sleep_mode: bool = True,
        seed: int = 0,
        tokenizer_path: str = None,    # where tokenizer lives (resume ckpts lack tokenizer files)
        max_num_batched_tokens: int = None,
    ):
        self.aux_layer_ids = list(aux_layer_ids)
        self.n_aux = len(self.aux_layer_ids)
        self._torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
        # We require ALL prompts of a rollout batch to prefill in ONE scheduler step (else an
        # early-prefilled request would auto-decode with the wrong embed and corrupt its KV).
        # So the per-step token budget must cover sum(prompt_len) over the whole batch.
        if max_num_batched_tokens is None:
            max_num_batched_tokens = max(8192, max_num_seqs * 512)
        self._max_num_batched_tokens = max_num_batched_tokens

        self.llm = LLM(
            model=model_path,
            tokenizer=tokenizer_path or model_path,
            dtype=dtype,
            enable_prompt_embeds=True,        # lets us inject inputs_embeds per step
            enable_chunked_prefill=False,     # each prompt prefills in one forward
            enforce_eager=True,               # avoid cudagraph shape pitfalls w/ injection
            async_scheduling=False,           # forward must happen inside step() before we read
            enable_prefix_caching=False,      # KV reuse keys on token ids, but our content
                                              # is in injected embeds -> would corrupt KV
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            enable_sleep_mode=enable_sleep_mode,
            seed=seed,
        )
        # this one fires on EVERY prefill (every step) — silence the per-step spam
        logging.getLogger("vllm.v1.engine.input_processor").setLevel(logging.ERROR)

        self.engine = self.llm.llm_engine
        self.runner = self.engine.collective_rpc(lambda self: self.model_runner)[0]
        self.vmodel = self.runner.model
        hf = self.engine.model_config.hf_config
        self.n_layers = hf.num_hidden_layers
        self.hidden = hf.hidden_size
        self.device = self.runner.device

        # eagle3 aux layers (specforge id -> vLLM hidden_states[id+1])
        self._vllm_aux_layers = tuple(i + 1 for i in self.aux_layer_ids)
        self.llm.apply_model(lambda m: m.set_aux_hidden_state_layers(self._vllm_aux_layers))

        # capture side-channels (populated inside the patched forward each step)
        self._cap = {"logits": None, "aux": None, "is_decode": None}
        # injection side-channels (set by us before each decode step)
        self._inject_embeds = None     # [B, hidden] in MY seq order, or None
        self._inject_active = None     # [B] bool in MY seq order
        self._rid2idx = {}             # "seq{i}" -> my index
        self._B = 0

        self._install_patches()

    # ------------------------------------------------------------------ patches
    def _install_patches(self):
        runner = self.runner
        cap = self._cap
        orig_mf = runner._model_forward

        def patched_model_forward(*args, **kwargs):
            ie = kwargs.get("inputs_embeds", None)
            num_reqs = len(runner.input_batch.req_ids)
            num_sched = runner.num_scheduled_tokens.np[:num_reqs]
            is_decode = num_reqs > 0 and bool((num_sched == 1).all())
            cap["is_decode"] = is_decode
            if is_decode and ie is not None and self._inject_embeds is not None:
                qsl = runner.query_start_loc.gpu[: num_reqs + 1]
                for k, rid in enumerate(runner.input_batch.req_ids):
                    my = self._rid2idx[_strip_suffix(rid)]
                    if self._inject_active is None or bool(self._inject_active[my]):
                        row = int(qsl[k + 1].item()) - 1
                        ie[row].copy_(self._inject_embeds[my].to(ie.dtype))
            out = orig_mf(*args, **kwargs)
            if isinstance(out, tuple):
                hs, aux = out
                cap["aux"] = [a.detach() for a in aux]   # list[n_aux] of [num_flat, hidden]
                return hs
            cap["aux"] = None
            return out

        runner._model_forward = patched_model_forward

        orig_cl = self.vmodel.compute_logits

        def patched_compute_logits(hs, *a, **k):
            logits = orig_cl(hs, *a, **k)
            cap["logits"] = logits.detach()              # [num_reqs, vocab] in req_ids order
            return logits

        self.vmodel.compute_logits = patched_compute_logits

    # ------------------------------------------------------------ order helpers
    def _vllm_seq_order(self):
        """List mapping vLLM row k -> my seq index, for the current running batch."""
        return [self._rid2idx[_strip_suffix(r)] for r in self.runner.input_batch.req_ids]

    def _last_flat_indices(self, num_reqs):
        qsl = self.runner.query_start_loc.gpu[: num_reqs + 1]
        return [int(qsl[k + 1].item()) - 1 for k in range(num_reqs)]

    def _gather_logits(self, B):
        """Return logits [B, vocab] in MY seq order; rows for inactive seqs are 0."""
        order = self._vllm_seq_order()
        lg_src = self._cap["logits"]
        out = torch.zeros(B, lg_src.shape[-1], device=lg_src.device, dtype=lg_src.dtype)
        for k, my in enumerate(order):
            out[my] = lg_src[k]
        return out

    def _gather_aux_lasttoken(self, B):
        """Return aux [B, n_aux*hidden] (cat over layers) in MY seq order; last token each."""
        order = self._vllm_seq_order()
        num_reqs = len(order)
        last = self._last_flat_indices(num_reqs)
        out = torch.zeros(B, self.n_aux * self.hidden, device=self.device, dtype=self._torch_dtype)
        for k, my in enumerate(order):
            parts = [a[last[k]] for a in self._cap["aux"]]      # n_aux x [hidden]
            out[my] = torch.cat(parts, dim=-1)
        return out

    # ------------------------------------------------------------------- public
    def prefill(self, prompt_token_ids, max_tokens: int):
        """Add B requests (token ids) and run the single prefill forward.

        Returns:
            logits  : [B, vocab]               (last prompt token, MY seq order)
            aux_full : [B, prompt_len, n_aux*hidden] (all prompt positions, MY order)
        Assumes all B prompts share the SAME length (group rollout). General lengths
        are supported but aux_full is returned padded to the max length with zeros.
        """
        self._drain()                                  # guaranteed-clean slate
        self._B = B = len(prompt_token_ids)
        self._rid2idx = {f"seq{i}": i for i in range(B)}
        sp = SamplingParams(max_tokens=max_tokens, ignore_eos=True, detokenize=False,
                            temperature=1.0, stop=[], stop_token_ids=[])
        for i, ids in enumerate(prompt_token_ids):
            self.engine.add_request(f"seq{i}", TokensPrompt(prompt_token_ids=list(ids)), sp)

        self._inject_embeds = None
        self.engine.step()                      # prefill (chunked prefill disabled)
        assert self._cap["is_decode"] is False, "expected prefill on first step"

        order = self._vllm_seq_order()
        if len(order) != B:
            tot = sum(len(p) for p in prompt_token_ids)
            raise RuntimeError(
                f"vLLM prefilled only {len(order)}/{B} requests in one step "
                f"(B={B} concurrent seqs, ~{tot} prompt tokens, "
                f"max_num_batched_tokens={self._max_num_batched_tokens}). "
                f"B={B} doesn't fit in one prefill step — limited by KV-cache capacity and/or the "
                f"token budget. Fix: lower ROLLOUT_PROMPTS (smaller B) and/or raise "
                f"VLLM_GPU_MEM_UTIL (bigger KV). Partial prefill is unsafe (early requests would "
                f"auto-decode with wrong embeds).")
        num_reqs = len(order)
        qsl = self.runner.query_start_loc.gpu[: num_reqs + 1]
        spans = [(int(qsl[k].item()), int(qsl[k + 1].item())) for k in range(num_reqs)]
        prompt_lens = [e - s for (s, e) in spans]
        Lmax = max(prompt_lens)

        logits = self._gather_logits(B)
        aux_full = torch.zeros(B, Lmax, self.n_aux * self.hidden,
                               device=self.device, dtype=self._torch_dtype)
        for k, my in enumerate(order):
            s, e = spans[k]
            # cat aux layers along hidden dim for this request's prompt span
            parts = [a[s:e] for a in self._cap["aux"]]          # n_aux x [Pk, hidden]
            aux_full[my, : e - s] = torch.cat(parts, dim=-1)
        return logits, aux_full

    @torch.inference_mode()
    def decode_step(self, embeds, active_mask=None):
        """Inject one custom embed per active seq, advance one token, read outputs.

        Args:
            embeds      : [B, hidden] bf16 (MY seq order). Inactive rows ignored.
            active_mask : [B] bool or None (None => all currently-running active).
        Returns:
            logits : [B, vocab]            (MY seq order; inactive rows 0)
            aux    : [B, n_aux*hidden]     (last token; MY seq order; inactive rows 0)
        """
        self._inject_embeds = embeds
        self._inject_active = active_mask
        self.engine.step()
        assert self._cap["is_decode"] is True, "expected decode step"
        B = self._B
        logits = self._gather_logits(B)
        aux = self._gather_aux_lasttoken(B)
        self._inject_embeds = None
        self._inject_active = None
        return logits, aux

    def finish_seqs(self, seq_indices):
        """Abort the given seqs so they leave the batch next step."""
        # match current full request ids by stripped prefix
        want = {f"seq{i}" for i in seq_indices}
        rids = [r for r in self.runner.input_batch.req_ids if _strip_suffix(r) in want]
        if rids:
            self.engine.abort_request(rids)

    def finish_all(self):
        self._drain()

    def _drain(self, max_pumps: int = 256):
        """Abort every in-flight request and PUMP the engine (abort is async — blocks free
        only on a subsequent step) until it reports no unfinished requests. Guarantees the
        next prefill starts from a truly empty engine (else leftover decodes get mistaken
        for the prefill step)."""
        for _ in range(max_pumps):
            if not self.engine.has_unfinished_requests():
                return
            cur = list(self.runner.input_batch.req_ids)
            if cur:
                self.engine.abort_request(cur)
                if not self.engine.has_unfinished_requests():
                    return
            self._inject_embeds = None      # ensure the patch injects nothing while draining
            self._inject_active = None
            self.engine.step()

    def has_active(self) -> bool:
        return self.engine.has_unfinished_requests()

    # ----------------------------------------------------------- weight / memory
    def load_weights(self, named_tensors):
        """Hot-reload target weights from an iterable of (name, tensor). HF-named tensors
        are accepted by vLLM's AutoWeightsLoader. Call after a training optimizer step."""
        weights = list(named_tensors)
        self.llm.apply_model(lambda m: m.load_weights(iter(weights)))
        # NOTE: prefix caching is disabled, so there is nothing to reset; calling
        # reset_prefix_cache() here actually leaves the block pool in a bad state
        # ("blocks not freed yet") and breaks the next prefill. Do NOT call it.

    def sleep(self, level: int = 1):
        """Offload target to CPU (level=1 keeps weights on CPU + drops KV)."""
        self.llm.sleep(level=level)

    def wake_up(self, tags=None):
        self.llm.wake_up(tags=tags)
