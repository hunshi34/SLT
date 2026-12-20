import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from transformers import HfArgumentParser, set_seed

from src.modeling.modeling_stage2_mix import LatentSFTStage2SoftEmbeddingMix
from src.stage2.arguments import ModelArguments, DataArguments, Stage2TrainingArguments as TrainingArguments
from src.stage2.data_mix import Stage2MixDataset, DataCollatorMix
from src.stage2.trainer import Stage2Trainer

logger = logging.getLogger(__name__)


@dataclass
class MixModelArguments(ModelArguments):
    routed_head_path: str = field(default=None, metadata={"help": "stage1 routed_head.pt to init the student's k experts"})
    expert_ks: str = field(default="2,3")
    routed_head_trainable: bool = field(default=True)
    gate_w: float = field(default=0.0, metadata={"help": "weight of the k-gate CE trained in stage2 (0 = no gate)"})
    gate_hidden: int = field(default=512)
    gate_ks: str = field(default=None, metadata={"help": "gate classes, e.g. 1,2 (default 1 + expert_ks)"})
    gate_detach: bool = field(default=False, metadata={"help": "gate CE trains only the gate head (hidden detached)"})


@dataclass
class MixDataArguments(DataArguments):
    n_sets: int = field(default=10, metadata={"help": "number of dice sets under <train_latent_soft_label_path>/packed"})
    set_ids: str = field(default=None, metadata={"help": "comma list of set ids to use (overrides n_sets)"})
    holdout_start: int = field(default=0, metadata={"help": "first row kept out of training"})
    holdout_n: int = field(default=0, metadata={"help": "number of held-out rows (0 = train on every row)"})


def _TF_TOK_KW(tok):
    """transformers 5.x 把 Trainer(tokenizer=...) 改名为 processing_class=。"""
    import transformers as _tf
    if int(_tf.__version__.split(".")[0]) >= 5:
        return {"processing_class": tok}
    return {"tokenizer": tok}


def main():
    parser = HfArgumentParser((MixModelArguments, MixDataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    if (os.path.exists(training_args.output_dir) and os.listdir(training_args.output_dir)
            and training_args.do_train and not training_args.overwrite_output_dir):
        raise ValueError(f"Output directory ({training_args.output_dir}) already exists and is not empty.")

    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
                        datefmt="%m/%d/%Y %H:%M:%S",
                        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN)
    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("Model parameters %s", model_args)
    logger.info("Data parameters %s", data_args)
    set_seed(training_args.seed)

    model = LatentSFTStage2SoftEmbeddingMix(
        latent_model_path=model_args.latent_model_path,
        ce_w=model_args.ce_w, kl_w=model_args.kl_w,
        bfloat16=model_args.bfloat16, use_flash_attention_2=model_args.use_flash_attention_2,
        lora_tune=training_args.lora_tune, lora_path=training_args.lora_path,
        lora_rank=training_args.lora_rank, lora_dropout=training_args.lora_dropout,
        save_path=training_args.output_dir, training=training_args.training,
        topk_interpolation=model_args.topk_interpolation,
        routed_head_path=model_args.routed_head_path,
        expert_ks=tuple(int(x) for x in model_args.expert_ks.split(",")),
        routed_head_trainable=model_args.routed_head_trainable,
        gate_w=model_args.gate_w, gate_hidden=model_args.gate_hidden,
        gate_ks=tuple(int(x) for x in model_args.gate_ks.split(",")) if model_args.gate_ks else None,
        gate_detach=model_args.gate_detach,
    )

    set_ids = [int(x) for x in data_args.set_ids.split(",")] if data_args.set_ids else None
    train_dataset = Stage2MixDataset(
        path=data_args.train_data_path,
        soft_label_root=data_args.train_latent_soft_label_path,
        n_sets=data_args.n_sets, model=model,
        add_gumbel_noise=data_args.add_gumbel_noise,
        gumbel_temperature=data_args.gumbel_temperature,
        noise_scale=data_args.noise_scale,
        set_ids=set_ids,
        holdout_start=data_args.holdout_start, holdout_n=data_args.holdout_n,
    )

    trainer = Stage2Trainer(model=model, args=training_args, train_dataset=train_dataset,
                            data_collator=DataCollatorMix(model.tokenizer.pad_token_id),
                            **_TF_TOK_KW(model.tokenizer))
    Path(training_args.output_dir).mkdir(parents=True, exist_ok=True)

    if os.environ.get("RESUME_FROM"):
        import torch as _torch
        _orig = _torch.load
        def _trusted(*a, **k):
            k["weights_only"] = False
            return _orig(*a, **k)
        _torch.load = _trusted
    trainer.train(resume_from_checkpoint=os.environ.get("RESUME_FROM") or None)
    trainer.save_model()


if __name__ == "__main__":
    main()
