import os
from dataclasses import dataclass, field
from typing import Optional

from transformers import TrainingArguments


@dataclass
class ModelArguments:
    """
    Arguments pertaining to which model/config/tokenizer we are going to fine-tune from.
    """

    encoder_name_or_path: str = field(
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models for encoder"}
    )
    decoder_name_or_path: str = field(
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models for decoder"}
    )
    bfloat16: bool = field(
        default=True
    )
    use_flash_attention_2: bool = field(
        default=False
    )
    topk_interpolation: int = field(
        default=5, metadata={"help": "The k value for topk interpolation"}
    )


@dataclass
class DataArguments:
    train_data_path: str = field(
        default=None, metadata={"help": "Path to train data"}
    )
    compression_rate: int = field(
        default=1, metadata={"help": "Compression ratio, which indicates how many explicit tokens are compressed into latent tokens"}
    )
    k1_mode: str = field(default=None, metadata={"help": "compress token after EVERY segment (k=1 too). explicit: decoder main track keeps k=1 as plaintext (k=1 latents skipped); latent: all-latent main track"})
    expert_ks: str = field(default="2,3", metadata={"help": "routed-head expert keys, e.g. 1,2,3"})
    merge_k1: bool = field(default=False, metadata={"help": "cont variant: decoder main track latents-only; k=1 text merged into next segment (encoder keeps plaintext)"})
    cont_layout: bool = field(default=False, metadata={"help": "continuation layout: main_j decodes seg_{j+1} with k-1 fillers; last main predicts </think>"})
    recon_layout: bool = field(default=False, metadata={"help": "finalized reconstruction layout: [latent][own segment], designed pairs"})
    k_weights: str = field(default=None, metadata={"help": "dice weights for k choices, e.g. 0.5,1,1"})
    mixed_layout: bool = field(default=False, metadata={"help": "k=1 segments stay explicit in the main track (dynamic-routing layout)"})
    routed_head: bool = field(default=False, metadata={"help": "per-latent MoE-LoRA on the vocab projection, routed by segment size"})
    routed_head_path: str = field(default=None, metadata={"help": "path to routed_head.pt from the previous stage1 step (decoder/union)"})
    random_compression_rates: str = field(
        default=None,
        metadata={"help": "Comma-separated segment lengths to sample from, e.g. '1,2,3'. When set, each "
                          "latent token compresses a RANDOM number of explicit tokens drawn uniformly from "
                          "this list, overriding the fixed `compression_rate`."}
    )

    def __post_init__(self):
        self.expert_ks_parsed = tuple(int(x) for x in str(getattr(self, "expert_ks", "2,3")).split(","))
        self.k_weights_parsed = None
        if getattr(self, 'k_weights', None):
            self.k_weights_parsed = tuple(float(x) for x in self.k_weights.split(','))
        if self.random_compression_rates:
            self.random_compression_rates_parsed = tuple(
                int(x) for x in str(self.random_compression_rates).split(",") if x.strip()
            )
            assert len(self.random_compression_rates_parsed) > 0 and all(
                k >= 1 for k in self.random_compression_rates_parsed
            ), f"invalid --random_compression_rates: {self.random_compression_rates}"
        else:
            self.random_compression_rates_parsed = None

@dataclass
class Stage1TrainingArguments(TrainingArguments):
    lora_tune: bool = field(
        default=True, metadata={"help": "Whether to use lora"}
    )
    lora_path: str = field(
        default=None, metadata={"help": "Lora path"}
    )
    lora_rank: int = field(
        default=32, metadata={"help": "Lora rank, only valid when `lora_tune=True`"}
    )
    lora_dropout: float = field(
        default=0.1, metadata={"help": "Lora dropout, only valid when `lora_tune=True`"}
    )
    