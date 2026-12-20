"""Stage-1 Decoder distillation entry point.

This script trains the Stage-1 *decoder* of the latent-SFT top-k soft-embedding
pipeline. It expects a previously trained Stage-1 *encoder* checkpoint (produced
by ``run_distill_stage1_encoder.py``) whose path is supplied via
``--encoder_name_or_path``. The base decoder backbone is loaded from
``--decoder_name_or_path``.

The module is intended to be launched through
``script/run_distill_stage1_decoder.sh`` with ``torchrun``; all
CLI arguments are parsed via :class:`transformers.HfArgumentParser` from the
dataclasses defined in ``src.stage1.arguments``.
"""

import logging
import torch


def _TF_TOK_KW(tok):
    """transformers 5.x 把 Trainer(tokenizer=...) 改名为 processing_class=。"""
    import transformers as _tf
    if int(_tf.__version__.split(".")[0]) >= 5:
        return {"processing_class": tok}
    return {"tokenizer": tok}

# 容器 /dev/shm 仅 64MB,默认 file_descriptor 策略会把 DataLoader 的 batch 放进共享内存并溢出;
# file_system 策略改用普通文件描述符,不占 /dev/shm。纯数据搬运方式,不影响数值。
import torch.multiprocessing as _tmp
_tmp_orig_set = _tmp.set_sharing_strategy


def _force_file_system(_strategy=None):
    # 容器 /dev/shm 仅 64MB,file_descriptor 策略会溢出(Bus error / No space left)。
    # 锁死为 file_system,防止 DeepSpeed/Trainer 之后又改回去。
    return _tmp_orig_set("file_system")


_tmp.set_sharing_strategy = _force_file_system

import torch.utils.data as _tud


def _lsft_worker_init(worker_id):
    # 每个 worker 进程独立设置,否则 reduce_storage 仍会走 /dev/shm
    import torch.multiprocessing as _m
    _m.set_sharing_strategy("file_system")


_lsft_orig_dl_init = _tud.DataLoader.__init__


def _lsft_dl_init(self, *args, **kwargs):
    if kwargs.get("num_workers", 0) and not kwargs.get("worker_init_fn"):
        kwargs["worker_init_fn"] = _lsft_worker_init
    return _lsft_orig_dl_init(self, *args, **kwargs)


_tud.DataLoader.__init__ = _lsft_dl_init
_force_file_system()
print("[sharing] strategy locked to", _tmp.get_sharing_strategy(), flush=True)
import os
import sys
from pathlib import Path

# Make ``src`` importable when the script is executed directly.
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_CURRENT_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from transformers import HfArgumentParser, set_seed  # noqa: E402

from src.stage1.arguments import (  # noqa: E402
    DataArguments,
    ModelArguments,
    Stage1TrainingArguments as TrainingArguments,
)
from src.stage1.data import (  # noqa: E402
    DataCollatorForDynamicPadding,
    Stage1Dataset,
)
from src.stage1.trainer import Stage1DecoderTrainer  # noqa: E402
from src.modeling.modeling_stage1 import LatentSFTStage1Decoder  # noqa: E402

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
        and not training_args.overwrite_output_dir
    ):
        raise ValueError(
            f"Output directory ({training_args.output_dir}) already exists and is not"
            + " empty. Use --overwrite_output_dir to overcome."
        )

    # Setup logging (info on rank-0 only, warnings elsewhere).
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )
    logger.warning(
        "Process rank: %s, device: %s, n_gpu: %s, distributed training: %s,"
        + " 16-bits training: %s",
        training_args.local_rank,
        training_args.device,
        training_args.n_gpu,
        bool(training_args.local_rank != -1),
        training_args.fp16,
    )
    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("Model parameters %s", model_args)
    logger.info("Data parameters %s", data_args)

    # Seed every library that supports it.
    logger.info("Setting global random seed to %d", training_args.seed)
    set_seed(training_args.seed)

    model = LatentSFTStage1Decoder(
        encoder_name_or_path=model_args.encoder_name_or_path,
        decoder_name_or_path=model_args.decoder_name_or_path,
        bfloat16=model_args.bfloat16,
        use_flash_attention_2=model_args.use_flash_attention_2,
        lora_tune=training_args.lora_tune,
        lora_path=training_args.lora_path,
        lora_rank=training_args.lora_rank,
        lora_dropout=training_args.lora_dropout,
        save_path=training_args.output_dir,
        topk_interpolation=model_args.topk_interpolation,
        routed_head_path=getattr(data_args, "routed_head_path", None),
        expert_ks=getattr(data_args, "expert_ks_parsed", (2, 3)),
    )

    train_dataset = Stage1Dataset(
        path=data_args.train_data_path,
        args=data_args,
        model=model,
    )

    trainer = Stage1DecoderTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DataCollatorForDynamicPadding(
            model.tokenizer.pad_token_id,
            model.compress_token_id,
            model.latent_token_ids[-1],
        ),
        **_TF_TOK_KW(model.tokenizer),
    )

    Path(training_args.output_dir).mkdir(parents=True, exist_ok=True)

    # transformers 的 train() 不会自动读 args.resume_from_checkpoint,必须显式传,
    # 否则 --resume_from_checkpoint 被静默忽略、从 step 0 重跑。
    _rc = getattr(trainer.args, "resume_from_checkpoint", None)
    print("[resume] resume_from_checkpoint=%s" % _rc, flush=True)
    trainer.train(resume_from_checkpoint=_rc)
    trainer.save_model()

    if trainer.is_world_process_zero():
        model.tokenizer.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()