#!/bin/bash
# Latent-GRPO-SLT RL (GRPO on GSM8k-Aug, gate-controlled latent/explicit steps). Mirrors the Latent-GRPO
# launcher Latent-GRPO-gsm8k-llama3.sh; only infrastructure knobs changed (1 GPU, triton attention backend, streaming
# dynamic sampling) plus the gate/Lagrange options of the overlay.
#
# usage:
#   LG=<workdir>/Latent-GRPO MODEL=<student hf dir> HEADS=<dir with routed_head.pt, gate_head.pt> DATA=<dir with parquet> \
#   OUT=<output dir> STAGE=nograd|lagrange|accfull [RESUME=<.../global_step_N>] [GPUS=0] [TOTAL_STEPS=N] bash run_rl.sh
#
# The three stages are run one after the other, each resuming from the previous one:
#   nograd   2500 steps from the SFT student; the gate samples k but is not in the policy gradient (GATE_LOGPROB=0).
#   lagrange to 10000 steps, resume from nograd global_step_2500; gate trainable (GATE_TRAIN=1, GATE_LOGPROB=1),
#            reward = acc - lambda * explicit_fraction with lambda adapted towards the target ratio rho (LAGRANGE=1).
#   accfull  resume from lagrange global_step_6960; same as lagrange but reward = acc only (LAGRANGE=0).
# Checkpoints are written every 40 steps; the policy can be exported with the verl FSDP->HF converter
# (transformer_fsdp_to_safentensor.py of Latent-GRPO) and evaluated with eval.sh (heads: OUT/<stage>/global_step_N/actor/gate_head.pt).
set -x
export WANDB_MODE=disabled WANDB_DISABLED=true TOKENIZERS_PARALLELISM=true
export SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK=True PYTHONUNBUFFERED=1 HYDRA_FULL_ERROR=1 SGLANG_IS_FLASHINFER_AVAILABLE=false
: ${LG:?path of the Latent-GRPO checkout}; : ${MODEL:?}; : ${HEADS:?}; : ${DATA:?}; : ${OUT:?}; : ${STAGE:?nograd|lagrange|accfull}
GPUS=${GPUS:-0}; NGPU=$(echo $GPUS | tr "," "\n" | wc -l)
MAXRESP=${MAXRESP:-128}; MB=${MB:-128}
RAY_TMP=${RAY_TMP:-/tmp/ray_$USER}
case $STAGE in
  nograd)   export GATE_LOGPROB=0 LATENT_BONUS_MAX=0; TOTAL=${TOTAL_STEPS:-2500}; LOSS_ARG="" ;;
  lagrange) export GATE_TRAIN=1 GATE_LOGPROB=1 LATENT_BONUS_MAX=0 LAGRANGE=1 LAGRANGE_RHO=${LAGRANGE_RHO:-0.73} LAGRANGE_ETA=${LAGRANGE_ETA:-0.01} LAGRANGE_LAMBDA0=${LAGRANGE_LAMBDA0:-0}
            TOTAL=${TOTAL_STEPS:-10000}; LOSS_ARG="actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean" ;;
  accfull)  export GATE_TRAIN=1 GATE_LOGPROB=1 LATENT_BONUS_MAX=0 LAGRANGE=0
            TOTAL=${TOTAL_STEPS:-10000}; LOSS_ARG="actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean" ;;
  *) echo "STAGE must be nograd|lagrange|accfull"; exit 1 ;;
esac
export RESHARD_FROM_WS=${RESHARD_FROM_WS:-0}
RESUME_ARG=""; [ -n "${RESUME:-}" ] && RESUME_ARG="trainer.resume_mode=resume_path trainer.resume_from_path=$RESUME"
mkdir -p $OUT $RAY_TMP
cd $LG
ray stop --force >/dev/null 2>&1
ray start --head --num-cpus=${RAY_CPUS:-32} --num-gpus=$NGPU --temp-dir=$RAY_TMP --disable-usage-stats
CUDA_VISIBLE_DEVICES=${GPUS} python3 -m verl.trainer.main_ppo \
algorithm.adv_estimator=grpo \
data.train_files=${DATA}/GSM8k-Aug-oss-dup-all.parquet \
data.val_files=${DATA}/GSM8k-Aug-test.parquet \
data.train_batch_size=64 \
data.val_batch_size=128 \
data.max_prompt_length=192 \
data.max_response_length=${MAXRESP} \
data.filter_overlong_prompts=True \
actor_rollout_ref.model.path=${MODEL} \
actor_rollout_ref.actor.optim.lr=1e-6 \
actor_rollout_ref.model.use_remove_padding=True \
actor_rollout_ref.actor.ppo_mini_batch_size=16 \
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MB} \
actor_rollout_ref.actor.use_kl_loss=False \
actor_rollout_ref.actor.ppo_max_token_len_per_gpu=2048 \
actor_rollout_ref.actor.use_dynamic_bsz=False \
actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=2048 \
actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False \
actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=2048 \
actor_rollout_ref.actor.kl_loss_coef=0.001 \
actor_rollout_ref.actor.neg_adv_weight=1.0 \
actor_rollout_ref.actor.kl_loss_type=low_var_kl \
actor_rollout_ref.actor.entropy_coeff=0 \
${LOSS_ARG} \
actor_rollout_ref.actor.freeze_embedding=True \
actor_rollout_ref.model.enable_gradient_checkpointing=False \
actor_rollout_ref.actor.fsdp_config.param_offload=False \
actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${MB} \
actor_rollout_ref.rollout.max_model_len=1024 \
actor_rollout_ref.rollout.max_num_batched_tokens=2048 \
actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
actor_rollout_ref.rollout.name=sglang \
actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=triton \
+actor_rollout_ref.rollout.sampling_backend=pytorch \
actor_rollout_ref.rollout.dtype=bfloat16 \
actor_rollout_ref.rollout.top_p=0.95 \
actor_rollout_ref.rollout.top_k=30 \
actor_rollout_ref.rollout.max_topk=10 \
actor_rollout_ref.rollout.temperature=0.6 \
actor_rollout_ref.rollout.gumbel_softmax_temperature=1.0 \
actor_rollout_ref.rollout.enable_latent=True \
actor_rollout_ref.rollout.latent_end_token_id=524 \
actor_rollout_ref.rollout.add_noise_gumbel_softmax=True \
actor_rollout_ref.rollout.use_one_sided_gumbel_noise=True \
actor_rollout_ref.rollout.noise_scale=1.0 \
actor_rollout_ref.rollout.val_kwargs.do_sample=True \
actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
actor_rollout_ref.rollout.val_kwargs.top_k=30 \
actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
actor_rollout_ref.rollout.n=8 \
actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${MB} \
actor_rollout_ref.ref.strategy=fsdp2 \
algorithm.use_kl_in_reward=False \
algorithm.exclude_overlong_samples_from_advantage=False \
algorithm.filter_groups.enable=True algorithm.filter_groups.metric=acc \
algorithm.filter_groups.max_num_gen_batches=50 \
trainer.critic_warmup=0 \
trainer.logger=['console'] \
trainer.project_name='latent-grpo-slt' \
trainer.experiment_name="latent-grpo-gate-${STAGE}" \
trainer.val_before_train=${VAL_BEFORE:-True} \
trainer.n_gpus_per_node=$NGPU \
trainer.nnodes=1 \
trainer.save_freq=${SAVE_FREQ:-40} \
trainer.test_freq=${TEST_FREQ:-10} \
trainer.default_hdfs_dir=null \
trainer.balance_batch=True \
trainer.default_local_dir=${OUT} \
ray_init.num_cpus=${RAY_CPUS:-32} \
+actor_rollout_ref.model.routed_head_path=${HEADS}/routed_head.pt \
+actor_rollout_ref.model.gate_head_path=${HEADS}/gate_head.pt \
+actor_rollout_ref.rollout.routed_head_path=${HEADS}/routed_head.pt \
+actor_rollout_ref.rollout.gate_head_path=${HEADS}/gate_head.pt \
+actor_rollout_ref.rollout.gate_temperature=${GATE_TEMP:-1.0} \
trainer.total_training_steps=${TOTAL} \
trainer.total_epochs=${EPOCHS:-10} ${RESUME_ARG} "$@"
