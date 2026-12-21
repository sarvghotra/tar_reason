#!/bin/bash
# A few critic-SFT training steps on one policy GPU + one judge GPU, crit-sft_t2 settings.
#   CODE=base   -> the Lynx code as copied (.lynx_base/llava)    CODE=new -> this checkout
#   EXTRA="--fast_sampler --fast_detok --overlap_scoring --depth0_cache DIR"
#   POLICY_GPU / JUDGE_GPU, STEPS (default 3), PPG (prompts per GPU, default 6), TAG (log name)
set -e
cd "$(dirname "$0")/.."   # the repo root
source speedup/env_${CLUSTER:-mila}.sh   # CLUSTER=lynx on Lynx
CODE=${CODE:-new}
if [ "$CODE" = base ]; then export PYTHONPATH=$PWD/.lynx_base:$PYTHONPATH; ENTRY=.lynx_base/llava/train/rl/train_grpo.py
else ENTRY=llava/train/rl/train_grpo.py; fi
TAG=${TAG:-$CODE}
mkdir -p speedup/logs speedup/out_$TAG
rm -rf speedup/out_$TAG/checkpoint-*
PORT=$((8700 + RANDOM % 200))
start_judge ${JUDGE_GPU:-1} $PORT speedup/logs/judge_train_$TAG.log
trap "kill $JUDGE_PID 2>/dev/null" EXIT
export WANDB_MODE=disabled
CUDA_VISIBLE_DEVICES=${POLICY_GPU:-0} python $ENTRY \
    --model_name_or_path $MODEL --attn_implementation sdpa --lora_r 64 --lora_alpha 128 \
    --data_path ${DATA_OVERRIDE:-$DATA} --prompts_per_gpu ${PPG:-6} --branch 1,1,1 --eval_branch 1,1,1,1 \
    --chain_siblings 0 --chain_round_weights 1,1 --images_per_critique 1 --image_adv_scale 0.0 \
    --context_mode mdp --scale 0 --gen_seq_len 729 --img_temperature 1.0 --img_top_k 1200 --img_top_p 0.95 \
    --reflect_tokens 128 --reflect_temperature 1.0 --reflect_top_k 0 --reflect_top_p 0.95 \
    --gen_batch_size ${GEN_BATCH:-96} --alpha 1.0 --answer_suffix geneval2 --reward_batch_size 16 \
    --reward_kind pixel --reward_images_per_request 16 --reward_decode_batch ${DECODE_BATCH:-32} --reward_scorings 2 \
    --reward_server_url http://127.0.0.1:$PORT \
    --draft_reward own --stop_penalty 0.0 --stop_threshold 1.0 --min_refines 0 --refine_resample_tries 3 \
    --critique_source policy --hybrid_oracle_frac 0.5 --oracle_fail_threshold 0.75 --break_weight 1.0 \
    --critique_break_weight 1.0 --stop_reward sibling --critique_anchor_weight 1.0 \
    --group parent --adv_norm std --adv_std_floor 0.04 --clip_eps 0.2 --kl_coef 0.05 --kl_coef_img 0.2 \
    --critic_sft --sft_coef 1.0 --sft_test_refines 8 --sft_hurt_margin 0.03 --sft_anchor_refines 2 --base_images \
    --kl_ratio_max 20 --reflect_token_weight 1.0 --num_ppo_epochs 1 --train_micro_batch 2 \
    --learning_rate 1e-4 --warmup_ratio 0.05 --lr_scheduler_type constant --max_grad_norm 1.0 \
    --max_steps ${STEPS:-3} --output_dir speedup/out_$TAG --eval_steps 0 --no-eval_on_start --save_steps 0 \
    --logging_steps 1 --report_to none --run_name smoke --seed 4211 --dataset_seed ${DATASET_SEED:-12345} \
    --log_images 0 --ar_path $AR_MODEL --encoder_path $ENCODER --siglip2_path $SIGLIP2 --decoder_path $DECODER \
    --cfg_scale 4.0 $EXTRA
