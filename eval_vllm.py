"""SLT evaluation with a vLLM target engine.

The target LLM runs inside an in-process vLLM engine (one per GPU); the feature decoder (draft; its design
follows EAGLE-3), the confidence gate and the thought compressor run in PyTorch next to it. Each step the draft
proposes up to `ttt_length` tokens, the gate keeps the confident prefix, and an accepted block
(>= 2 tokens) is fed to the target as ONE compressor latent instead of explicit tokens.

Decoding is greedy (target and draft at temperature 0) with a deterministic gate
(keep iff gate logit > --gate-threshold; the paper uses 0.0).

Reported per benchmark: accuracy (math_verify on the text after </think>) and the average
reasoning length = number of target forward steps in the thinking phase (prefill included,
the step that consumes </think> and the answer excluded) -- the "#L" column of the paper.

Launch (one process per GPU):
  torchrun --nproc_per_node=2 eval_vllm.py --ckpt CKPT_DIR --tokenizer BASE_DIR --max-n 7
CKPT_DIR holds target_model/ (full weights or a LoRA adapter), draft_model/ and compress_model.pt.
"""
import os

# ---- one GPU per rank, pinned before torch / vllm touch CUDA ----
_LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
if "CUDA_VISIBLE_DEVICES" in os.environ:
    _devs = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(_devs) > 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = _devs[_LOCAL_RANK]
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")   # in-process runner (patched by engine.py)
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCH_DYNAMO_DISABLE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import sys
import time
from types import SimpleNamespace

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "slt"))
sys.path.insert(0, _ROOT)
import _sglang_shim  # noqa: F401,E402  (must precede the specforge import)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn as nn  # noqa: E402
from math_verify import parse, verify  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from specforge import AutoEagle3DraftModel  # noqa: E402
from model import ThoughtCompressor, load_compress_model_weights  # noqa: E402
from engine import VLLMTargetEngine  # noqa: E402
from rollout_vllm import generate_trajectories_vllm  # noqa: E402
from weights import push_target_weights  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="checkpoint dir with target_model/, draft_model/, compress_model.pt")
    ap.add_argument("--target", help="target model dir (overrides CKPT/target_model)")
    ap.add_argument("--draft", help="draft + gate dir (overrides CKPT/draft_model)")
    ap.add_argument("--compressor", help="compressor weights .pt/.safetensors (overrides CKPT/compress_model.pt)")
    ap.add_argument("--tokenizer", help="dir with tokenizer + chat template (default: the target dir; "
                                        "for a LoRA target: the adapter's base model)")
    ap.add_argument("--bench", default="gsm8k,gsm-hard,svamp,multiarith")
    ap.add_argument("--data-dir", default=os.path.join(_ROOT, "data"))
    ap.add_argument("--gate-threshold", type=float, default=0.0)
    ap.add_argument("--max-n", type=int, default=5, help="max block length the compressor was trained with")
    ap.add_argument("--ttt-length", type=int, default=4, help="draft tokens proposed per step")
    ap.add_argument("--n-heads", type=int, default=32, help="compressor attention heads")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64, help="prompts decoded concurrently per GPU")
    ap.add_argument("--gpu-mem", type=float, default=0.5, help="vLLM gpu_memory_utilization")
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="write results (json) here")
    return ap.parse_args()


def load_gate(draft, path, device):
    draft.confidence_head = nn.Linear(draft.config.hidden_size, 1).to(torch.bfloat16).to(device)
    sd = load_file(os.path.join(path, "confidence_head_new.safetensors"), device=str(device))
    w = sd.get("weight", sd.get("confidence_head.weight"))   # RL checkpoints / Stage-2 checkpoints
    b = sd.get("bias", sd.get("confidence_head.bias"))
    draft.confidence_head.load_state_dict({"weight": w, "bias": b})


def main():
    a = parse_args()
    target = a.target or os.path.join(a.ckpt, "target_model")
    draft_path = a.draft or os.path.join(a.ckpt, "draft_model")
    comp_path = a.compressor or os.path.join(a.ckpt, "compress_model.pt")
    is_lora = os.path.exists(os.path.join(target, "adapter_config.json"))
    base = json.load(open(os.path.join(target, "adapter_config.json")))["base_model_name_or_path"] if is_lora else target
    tok_path = a.tokenizer or base

    dist_on = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if dist_on:
        dist.init_process_group(backend="nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if dist_on else (0, 1)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    torch.manual_seed(a.seed + rank)
    main_proc = rank == 0

    tokenizer = AutoTokenizer.from_pretrained(tok_path)
    cfg = AutoConfig.from_pretrained(base)
    nl = cfg.num_hidden_layers
    aux_layer_ids = [1, nl // 2 - 1, nl - 4]            # same hidden-state layers as EAGLE-3 / SpecForge

    draft = AutoEagle3DraftModel.from_pretrained(draft_path, torch_dtype=torch.bfloat16,
                                                 attention_backend="stand").to(device).eval()
    draft.load_embedding(base)
    load_gate(draft, draft_path, device)
    comp = ThoughtCompressor(hidden_size=cfg.hidden_size, n_heads=a.n_heads, max_n=a.max_n).to(torch.bfloat16).to(device).eval()
    load_compress_model_weights(comp, comp_path)

    engine = VLLMTargetEngine(base, aux_layer_ids, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem,
                              max_model_len=a.max_model_len, max_num_seqs=max(16, a.batch),
                              enable_sleep_mode=False, seed=a.seed + rank, tokenizer_path=tok_path)
    if is_lora:   # merge the adapter on the HF side and push the merged weights into vLLM
        from peft import PeftModel
        hf = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16).to(device)
        hf = PeftModel.from_pretrained(hf, target).merge_and_unload()
        push_target_weights(engine, hf, is_lora=False)
        del hf
        torch.cuda.empty_cache()

    # deterministic gate + think budget, read by rollout_vllm.py
    os.environ["GATE_DETERMINISTIC"] = "1"
    os.environ["GATE_LOGIT_THRESHOLD"] = str(a.gate_threshold)
    os.environ["MAX_THINK_STEPS"] = str(a.max_new_tokens)
    os.environ["MAX_MODEL_LEN"] = str(a.max_model_len)
    ns = SimpleNamespace(group_size=1, max_new_tokens=a.max_new_tokens, ttt_length=a.ttt_length, max_n=a.max_n)
    think_ids = tokenizer.encode("<think>\n", add_special_tokens=False)

    results = []
    for bench in a.bench.split(","):
        rows = [json.loads(l) for l in open(os.path.join(a.data_dir, bench, "question.jsonl"))]
        mine = list(range(len(rows)))[rank::world]
        prompts, refs = [], []
        for i in mine:
            ids = tokenizer.apply_chat_template([{"role": "user", "content": rows[i]["turns"][0]}],
                                                add_generation_prompt=True, tokenize=True)
            prompts.append(list(ids) + think_ids)
            refs.append(str(rows[i]["reference"][0]))
        t0 = time.time()
        trajs = []
        with torch.no_grad():
            for k in range(0, len(prompts), a.batch):
                trajs += generate_trajectories_vllm(engine, draft, comp, tokenizer, prompts[k:k + a.batch], ns,
                                                    temperature=0.0, gate_temperature=1.0, draft_temperature=0.0)
        correct = think = 0.0
        for ref, tr in zip(refs, trajs):
            try:
                correct += float(verify(parse(ref), parse(tr["ans_str"])))
            except Exception:
                pass
            think += tr["think_steps"]
        t = torch.tensor([correct, float(len(trajs)), think], dtype=torch.float64, device=device)
        if dist_on:
            dist.all_reduce(t)
        c, n, th = t.tolist()
        rec = dict(bench=bench, acc=100 * c / n, length=th / n, n=int(n), gate_threshold=a.gate_threshold,
                   sec=round(time.time() - t0, 1))
        results.append(rec)
        if main_proc:
            print(json.dumps(rec), flush=True)
    if main_proc:
        accs, lens = [r["acc"] for r in results], [r["length"] for r in results]
        print(json.dumps(dict(bench="avg", acc=sum(accs) / len(accs), length=sum(lens) / len(lens))), flush=True)
        if a.out:
            json.dump(results, open(a.out, "w"), indent=1)
    if dist_on:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
