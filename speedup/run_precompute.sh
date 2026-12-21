#!/bin/bash
# precompute_depth0.py on one policy GPU + one judge GPU (Mila test). OUT, DATA_OVERRIDE, MAXP, EXTRA.
set -e
cd "$(dirname "$0")/.."   # the repo root
source speedup/env_${CLUSTER:-mila}.sh   # CLUSTER=lynx on Lynx
mkdir -p speedup/logs
PORT=$((8700 + RANDOM % 200))
start_judge ${JUDGE_GPU:-1} $PORT speedup/logs/judge_pre.log
trap "kill $JUDGE_PID 2>/dev/null" EXIT
CUDA_VISIBLE_DEVICES=${POLICY_GPU:-0} python llava/train/rl/precompute_depth0.py \
    --model_name_or_path $MODEL --attn_implementation sdpa --lora_r 64 --lora_alpha 128 \
    --data_path ${DATA_OVERRIDE:-$DATA} --output_dir speedup/out_pre --context_mode mdp \
    --gen_batch_size 96 --answer_suffix geneval2 --reward_kind pixel --reward_images_per_request 16 \
    --reward_decode_batch 32 --reward_scorings 2 --reward_server_url http://127.0.0.1:$PORT \
    --oracle_fail_threshold 0.75 --sft_test_refines 8 --critic_sft --base_images \
    --ar_path $AR_MODEL --encoder_path $ENCODER --siglip2_path $SIGLIP2 --decoder_path $DECODER --cfg_scale 4.0 \
    --cache_out ${OUT:-speedup/depth0_tiny} --shard 0 --num_shards 1 --prompts_per_batch 9 \
    ${MAXP:+--max_prompts $MAXP} $EXTRA
