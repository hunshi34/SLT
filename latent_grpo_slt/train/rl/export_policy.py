"""Export a single-GPU verl FSDP actor checkpoint (model_world_size_1_rank_0.pt) to a Hugging Face directory.
(For checkpoints written with several GPUs use Latent-GRPO/transformer_fsdp_to_safentensor.py.)
usage: python export_policy.py --ckpt <OUT>/global_step_N/actor --hf_path <SFT policy dir> --out <export dir>
"""
import argparse, os, shutil
import torch
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--hf_path", required=True, help="policy directory the RL run started from (config + tokenizer)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
sd = torch.load(os.path.join(a.ckpt, "model_world_size_1_rank_0.pt"), map_location="cpu", weights_only=False)
sd = {k: (v.to_local() if hasattr(v, "to_local") else v) for k, v in sd.items()}
model = AutoModelForCausalLM.from_pretrained(a.hf_path, torch_dtype=torch.bfloat16)
missing, unexpected = model.load_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()}, strict=False)
print("missing", missing, "unexpected", unexpected)
assert not unexpected and all("lm_head" in m for m in missing), "checkpoint does not match the policy architecture"
model.save_pretrained(a.out, safe_serialization=True)
for f in os.listdir(a.hf_path):
    if f.startswith("tokenizer") or f in ("special_tokens_map.json", "generation_config.json"):
        shutil.copy(os.path.join(a.hf_path, f), a.out)
print("saved", a.out)
