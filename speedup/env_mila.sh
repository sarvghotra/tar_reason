# Mila paths for the speedup tests (source from the repo root: ~/scratch/git/tmp).
S=/network/scratch/s/sarvjeet-singh.ghotra
export PATH=$S/installs/miniforge3/envs/tar/bin:$PATH   # no base activate script on Mila
export PYTHONPATH=$PWD:$PYTHONPATH
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=$S/models/tar/sft/sstg2_t2_cnt_merged1150
JUDGE_MODEL=$S/models/pre_train/Qwen3-VL-8B-Instruct
JUDGE_PY=$S/installs/miniforge3/envs/geneval2/bin/python
AR_MODEL=$S/models/pre_train/tar/ar_dtok_lp_512px.pth
DECODER=$S/models/pre_train/tar/vq_ds16_t2i.pt
ENCODER=$S/models/pre_train/tar/ta_tok.pth
SIGLIP2=$S/models/pre_train/siglip2-so400m-patch14-384
DATA=speedup/data_mila.yaml
VAL=speedup/val_mila.yaml

COMMON_ARGS="--model_name_or_path $MODEL --attn_implementation sdpa --lora_r 64 --lora_alpha 128
  --data_path $DATA --eval_data_path $VAL --ar_path $AR_MODEL --encoder_path $ENCODER
  --siglip2_path $SIGLIP2 --decoder_path $DECODER --cfg_scale 4.0 --answer_suffix geneval2
  --reward_kind pixel --reward_images_per_request 16 --reward_decode_batch 64 --gen_batch_size 160 --output_dir speedup/out"

# start_judge <gpu> <port> <log>: judge in the background, waits until it is ready.
start_judge() {
    local gpu=$1 port=$2 log=$3 ready=$3.ready
    rm -f $ready
    CUDA_VISIBLE_DEVICES=$gpu $JUDGE_PY llava/train/rl/pixel_reward_server.py --model $JUDGE_MODEL \
        --host 127.0.0.1 --port $port --batch_size 128 --answer_suffix geneval2 --answer_id_mode geneval2 \
        --attn_implementation sdpa --ready_file $ready > $log 2>&1 &
    JUDGE_PID=$!
    for i in $(seq 1 120); do
        [ -f $ready ] && { echo "judge on GPU $gpu ready after $((i * 5))s"; return 0; }
        kill -0 $JUDGE_PID 2>/dev/null || { echo "judge died"; tail -30 $log; return 1; }
        sleep 5
    done
    echo "judge not ready"; tail -30 $log; return 1
}
