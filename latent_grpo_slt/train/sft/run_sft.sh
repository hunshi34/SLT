#!/bin/bash
# Latent-GRPO-SLT SFT: from Llama-3.2-1B-Instruct to the gated student (policy hf + routed_head.pt + gate_head.pt)
# that the RL stage (../rl/run_rl.sh) starts from.  One step per call:
#   STEP=enc | dec | union      Latent-SFT stage 1 with mixed segment lengths k in {1,2,3} (dice 1:2:2), routed head
#   STEP=labels                 teacher soft labels for 10 dice sets (union teacher), then packing
#   STEP=stage2                 student training (soft labels, held-out rows excluded), exports the merged student
#   STEP=gate                   student-side oracle on the held-out rows + post-hoc gate head, assembles the policy dir
# usage: LS=<Latent-SFT checkout> BASE=<Llama-3.2-1B-Instruct dir> DATA=<GSM8k-Aug-train.jsonl> WORK=<output dir> \
#        STEP=<step> [NPROC=<gpus>] [PY=python] bash run_sft.sh
# Run directory names must contain "llama" (the code picks the Llama prompt template from the path).
# Checkpoint choice (CK_ENC/CK_DEC/CK_UNION/CK_S2): the defaults are the checkpoints used for the reported model
# (global batch 512 -> 753 steps per epoch on the 385,531-row GSM8k-Aug train set).
set -e
: ${LS:?}; : ${BASE:?}; : ${DATA:?}; : ${WORK:?}; : ${STEP:?}
PY=${PY:-python}; NPROC=${NPROC:-$($PY -c 'import torch; print(torch.cuda.device_count())')}
export WANDB_MODE=disabled WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
export PYTHONPATH=$LS:$PYTHONPATH
PORT=${MASTER_PORT:-25001}
GB=512                                  # global batch size (per-device 8 x grad accumulation x GPUs)
GA=$((GB / 8 / NPROC))
HOLD_START=${HOLD_START:-365531}; HOLD_N=${HOLD_N:-20000}      # last 20,000 rows are held out of stage 2 (used for the gate)
CK_ENC=${CK_ENC:-1506}; CK_DEC=${CK_DEC:-4518}; CK_UNION=${CK_UNION:-3765}
CK_S2=${CK_S2:-29988}                                           # student checkpoint (epoch 42 of the 60-epoch cosine run)
EXTRA=${EXTRA:-}                                                # extra TrainingArguments, e.g. "--max_steps 20 --save_strategy steps --save_steps 10"
mkdir -p $WORK; cd $LS
# --- shared stage-1 arguments (final mixed layout, k1 explicit on the main track, routed expert heads for k=2,3)
MIX="--random_compression_rates 1,2,3 --k_weights 1,2,2 --cont_layout True --k1_mode explicit --expert_ks 2,3 --routed_head True --topk_interpolation 10"
S1="--bfloat16 True --use_flash_attention_2 False --lora_tune True --lora_rank 64 --lora_dropout 0.1 --deepspeed $LS/config_zero1.json \
  --no_remove_unused_columns --learning_rate 1e-4 --warmup_ratio 0.05 --weight_decay 0.01 --lr_scheduler_type cosine --bf16 \
  --per_device_train_batch_size 8 --gradient_accumulation_steps $GA --dataloader_drop_last False --dataloader_num_workers 4 \
  --logging_steps 1 --save_strategy epoch --save_total_limit 10 --gradient_checkpointing False --report_to none --overwrite_output_dir"
RUN="$PY -m torch.distributed.run --standalone --nproc_per_node=$NPROC --master_port=$PORT"
E=$WORK/llama_s1_encoder; D=$WORK/llama_s1_decoder; U=$WORK/llama_s1_union
SL=$WORK/llama_soft_label; S2=$WORK/llama_stage2_mix
case $STEP in
enc)
  $RUN script/run_distill_stage1_encoder.py --encoder_name_or_path $BASE --decoder_name_or_path $BASE --train_data_path $DATA $MIX $S1 \
    --num_train_epochs ${EPOCHS:-5} --run_name enc --output_dir $E $EXTRA ;;
dec)
  $RUN script/run_distill_stage1_decoder.py --encoder_name_or_path $E/checkpoint-$CK_ENC/hf --decoder_name_or_path $BASE \
    --routed_head_path $E/checkpoint-$CK_ENC/lora_adapter/routed_head.pt --train_data_path $DATA $MIX $S1 \
    --num_train_epochs ${EPOCHS:-8} --run_name dec --output_dir $D $EXTRA ;;
union)
  $RUN script/run_distill_stage1_union.py --encoder_name_or_path $E/checkpoint-$CK_ENC/hf --decoder_name_or_path $D/checkpoint-$CK_DEC/hf \
    --routed_head_path $D/checkpoint-$CK_DEC/lora_adapter/routed_head.pt --train_data_path $DATA $MIX $S1 \
    --num_train_epochs ${EPOCHS:-8} --run_name union --output_dir $U $EXTRA ;;
labels)
  # teacher = union checkpoint; dice set s is seeded by (s, problem); rows are written as batch_<start>_<end>.pt
  N=$(wc -l < $DATA)
  for s in ${SETS:-0 1 2 3 4 5 6 7 8 9}; do
    CUDA_VISIBLE_DEVICES=${GPU:-0} $PY generate_soft_label_mix.py --encoder_model_path $E/checkpoint-$CK_ENC/hf --decoder_model_path $D/checkpoint-$CK_DEC/hf \
      --lora_path $U/checkpoint-$CK_UNION/lora_adapter --save_path $SL/set_$(printf %02d $s) --data_path $DATA --set_id $s \
      --k_choices 1,2,3 --k_weights 1,2,2 --k1_mode explicit ${LABEL_ARGS:-}
  done
  $PY pack_soft_label_sets.py --root $SL --data_path $DATA --tokenizer_path $BASE --sets ${SETS_CSV:-0,1,2,3,4,5,6,7,8,9} ;;
stage2)
  # student base = decoder with the union decoder LoRA merged; experts start from the union routed head
  if [ ! -d $S2/student_base ]; then
    $PY merge_lora.py --base_model_path $D/checkpoint-$CK_DEC/hf --lora_path $U/checkpoint-$CK_UNION/lora_adapter/decoder_weight \
      --output_path $S2 --output_subdir student_base --device_map cuda:0
  fi
  $RUN script/run_distill_stage2_mix.py --latent_model_path $S2/student_base --routed_head_path $U/checkpoint-$CK_UNION/lora_adapter/routed_head.pt \
    --expert_ks 2,3 --train_data_path $DATA --train_latent_soft_label_path $SL --n_sets ${NSETS:-10} --holdout_start $HOLD_START --holdout_n $HOLD_N \
    --ce_w 1.0 --kl_w 1.0 --gate_w 0.0 --bfloat16 True --use_flash_attention_2 False --add_gumbel_noise True --gumbel_temperature 1.0 --noise_scale 1.0 \
    --lora_tune True --lora_rank 64 --lora_dropout 0.1 --training True --deepspeed $LS/config_zero1.json --no_remove_unused_columns \
    --learning_rate 3e-4 --warmup_ratio 0.05 --weight_decay 0.01 --lr_scheduler_type cosine --bf16 --per_device_train_batch_size 8 \
    --gradient_accumulation_steps $GA --dataloader_drop_last False --logging_steps 1 --save_strategy ${SAVE_STRATEGY:-epoch} --save_total_limit 70 \
    --gradient_checkpointing False --report_to none --overwrite_output_dir --num_train_epochs ${EPOCHS:-60} --run_name stage2 --output_dir $S2/run \
    $EXTRA ;;   # resume: RESUME_FROM=<checkpoint dir> is read by run_distill_stage2_mix.py
gate)
  C=$S2/run/checkpoint-$CK_S2; G=$WORK/llama_gate_model
  mkdir -p $G
  $PY merge_lora.py --base_model_path $S2/student_base --lora_path $C/lora_adapter --output_path $G --output_subdir hf --device_map cuda:0
  CUDA_VISIBLE_DEVICES=${GPU:-0} $PY oracle_student_local.py --student_hf $G/hf --routed_head $C/lora_adapter/routed_head.pt --data_path $DATA \
    --soft_label_root $SL --set_id 0 --save_path $WORK/llama_oracle --start $HOLD_START --limit $HOLD_N --expert_ks 2,3 --lora_rank 64 --topk 10
  $PY train_gate_posthoc.py --loc_dir $WORK/llama_oracle --out_dir $G --target_mean_k 2.2
  cp $C/lora_adapter/routed_head.pt $G/routed_head.pt
  # the policy's chat template opens the thought: generation prompt = assistant header + "<think>"
  $PY - $G/hf <<'PY'
import json, sys
p = sys.argv[1] + "/tokenizer_config.json"; t = json.load(open(p)); c = t["chat_template"]
a = "<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}"
assert a in c and '"<think>"' not in c.split(a)[-1]
t["chat_template"] = c.replace(a, a + "{{- \"<think>\" }}", 1); json.dump(t, open(p, "w"), ensure_ascii=False, indent=2)
print("chat template patched")
PY
  echo "policy: $G/hf   heads: $G/{routed_head.pt,gate_head.pt}" ;;
*) echo "unknown STEP"; exit 1 ;;
esac
