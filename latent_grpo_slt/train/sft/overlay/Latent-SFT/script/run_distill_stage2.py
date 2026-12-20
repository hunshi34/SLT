import logging
import os
import sys
from pathlib import Path

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from transformers import (
    HfArgumentParser,
    set_seed,
)

from src.modeling.modeling_stage2 import (
    LatentSFTStage2SoftEmbedding
)

from src.stage2.arguments import (
    ModelArguments, 
    DataArguments, 
    Stage2TrainingArguments as TrainingArguments
)

from src.stage2.data import (
    Stage2Dataset, 
    DataCollatorForDynamicPadding,
)

from src.stage2.trainer import (
    Stage2Trainer
)

logger = logging.getLogger(__name__)


def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    
    model_args: ModelArguments
    data_args: DataArguments
    training_args: TrainingArguments

    if (
            os.path.exists(training_args.output_dir)
            and os.listdir(training_args.output_dir)
            and training_args.do_train
            and not getattr(training_args, "overwrite_output_dir", False)   # transformers 5.15 已删除该参数
            and not os.environ.get("RESUME_FROM")                          # 续跑时输出目录本来就非空
    ):
        raise ValueError(
            f"Output directory ({training_args.output_dir}) already exists and is not empty. Use --overwrite_output_dir to overcome."
        )

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )
    logger.warning(
        "Process rank: %s, device: %s, n_gpu: %s, distributed training: %s, 16-bits training: %s",
        training_args.local_rank,
        training_args.device,
        training_args.n_gpu,
        bool(training_args.local_rank != -1),
        training_args.fp16,
    )
    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("Model parameters %s", model_args)
    logger.info("Data parameters %s", data_args)

    set_seed(training_args.seed)

    model = LatentSFTStage2SoftEmbedding(
        latent_model_path=model_args.latent_model_path,
        ce_w=model_args.ce_w,
        kl_w=model_args.kl_w,
        bfloat16=model_args.bfloat16,
        use_flash_attention_2=model_args.use_flash_attention_2,
        lora_tune=training_args.lora_tune,
        lora_path=training_args.lora_path,
        lora_rank=training_args.lora_rank,
        lora_dropout=training_args.lora_dropout,
        save_path=training_args.output_dir,
        training=training_args.training,
        topk_interpolation=model_args.topk_interpolation,
    )

    train_dataset = Stage2Dataset(
        path=data_args.train_data_path,
        train_latent_soft_label_path=data_args.train_latent_soft_label_path,
        args=data_args,
        model=model,
        # Gumbel noise options
        add_gumbel_noise=data_args.add_gumbel_noise,
        gumbel_temperature=data_args.gumbel_temperature,
        noise_scale=data_args.noise_scale,
    )

    trainer = Stage2Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForDynamicPadding(model.tokenizer.pad_token_id),
        processing_class=model.tokenizer,   # transformers 5.x: tokenizer= 已改名
    )

    Path(training_args.output_dir).mkdir(parents=True, exist_ok=True)

    # Training
    # RESUME_FROM: path to a checkpoint dir (with global_stepNNNN) for exact
    # optimizer/scheduler/rng continuation; unset -> fresh run, byte-identical to before.
    if os.environ.get("RESUME_FROM"):
        # transformers 4.51.1 hardcodes weights_only=True when reloading rng_state.pth,
        # but those files contain numpy objects; our own checkpoints are trusted.
        import torch as _torch
        _orig_torch_load = _torch.load
        def _trusted_load(*a, **k):
            k["weights_only"] = False
            return _orig_torch_load(*a, **k)
        _torch.load = _trusted_load
    trainer.train(resume_from_checkpoint=os.environ.get("RESUME_FROM") or None)
    trainer.save_model()


if __name__ == "__main__":
    main()