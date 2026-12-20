import logging
import os
from typing import Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM
from transformers.trainer import Trainer

logger = logging.getLogger(__name__)


class Stage2Trainer(Trainer):
    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info("Saving model checkpoint to %s", output_dir)

        if not hasattr(self.model, 'save'):
            raise NotImplementedError(
                f'MODEL {self.model.__class__.__name__} '
                f'does not support save interface')

        if self.model.lora_tune:
            if self.is_world_process_zero():
                self.model.save(os.path.join(output_dir, 'lora_adapter'))

                # 训练期间不再 merge 出 hf:rank0 要在 CPU 上再开一份 7B base + PeftModel
                # 才能 merge,峰值约 +30GB,叠加 4 个 rank 各自持有的 5 套 soft label 后
                # 会撞爆 cgroup 内存上限(120G),整个 cgroup 连 guard 一起被 OOM killer 带走
                # (09-16 ckpt-6400 就是这么死的,只留下半个 lora_adapter)。
                # hf 只在评测前用 merge_s2_ckpt.sh 按需合并,训练只存 lora_adapter。
                self.model.tokenizer.save_pretrained(os.path.join(output_dir, 'lora_adapter'))
        else:
            self.model.save_pretrained(os.path.join(output_dir, 'hf'))

    def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
        """
        How the loss is computed by Trainer. By default, all models return the loss in the first element.

        Subclass and override for custom behavior.
        """

        outputs = model(**inputs)
        loss = outputs.loss

        return (loss, outputs) if return_outputs else loss

