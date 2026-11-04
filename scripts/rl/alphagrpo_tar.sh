#!/bin/bash
#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=a100l:4
#SBATCH --cpus-per-task=48
#SBATCH --mem=512G
#SBATCH --job-name=alphagrpo_tar
#SBATCH --partition short-unkillable
#SBATCH -o /network/scratch/s/sarvjeet-singh.ghotra/git/tar_reason/output_dir/alphagrpo_tar/%j_%t.out
#SBATCH -e /network/scratch/s/sarvjeet-singh.ghotra/git/tar_reason/output_dir/alphagrpo_tar/%j_%t.err

# AlphaGRPO self-reflective refinement (SRR) on Tar (llava/train/rl/train_alphagrpo.py):
# the `alphagrpo_reflect` recipe of github.com/huangrh99/AlphaGRPO with BAGEL's
# Flow-GRPO image steps replaced by token-level GRPO on Tar's image tokens.
#
#   stage 1  NUM_DRAFTS drafts per prompt, scored, the worst one kept
#   stage 2  GROUP_SIZE x (sampled reflection + sampled refined image) from it
#   reward   DVReward of the refined image: Qwen3-VL-30B-A3B-Instruct answers the
#            prompt's semantic + quality yes/no questions (alphagrpo20k), score =
#            sqrt(mean P_sem(yes) * mean P_qual(yes)); a refinement that does not
#            beat the draft gets the draft's score (FPR clamp)
#   loss     GSPO on the text, clipped GRPO on the image tokens, advantage =
#            (r - group mean) / (std over the whole step); no KL
#
# PROMPT_FORMAT picks the sequence layout and, by default, the init checkpoint:
#   alphagrpo  base Tar-7B; the draft comes back as an input image with
#              AlphaGRPO's reflection prompt, the model writes <think>...</think>
#              then a new image (the faithful port: RL-only, like AlphaGRPO on BAGEL)
#   sft        your SFT checkpoint in its own draft -> Self-reflect -> refine
#              continuation (same RL recipe, different init and format)
# Evaluate either with the iterative MDP scripts, passing the same format:
#   sbatch --export=ALL,PROMPT_FORMAT=alphagrpo,REFLECT_TOKENS=512,MODEL_PATH=<Tar-7B>,\
#          LORA_PATH=output_dir/<RUN_NAME>/checkpoint-N,MODEL_NAME=... \
#          scripts/eval/iter_geneval2_adhoc_e2e_MDP.sh
#
# GPU layout: on every node the last GPU serves the judge with `vllm serve`
# (the trainer POSTs OpenAI chat requests to 127.0.0.1, so each node needs its
# own judge), the other N_GPUS-1 train. Qwen3-VL-30B-A3B is ~61 GB in bf16:
# one A100/H100-80G per node.
#
# Batch: AlphaGRPO trains 32 prompts x 14 refinements per optimizer step on 56
# GPUs, with 7 drafts per prompt. Here every rank owns PROMPTS_PER_GPU prompts
# end to end, so the step is (nodes x (N_GPUS-1)) x PROMPTS_PER_GPU prompts:
# 4 nodes x 3 ranks x 3 = 36. Defaults follow AlphaGRPO (alphagrpo_reflect):
# 7 drafts + 14 refinements per prompt, 21 images. Their step is 32 prompts; 3
# training ranks per node cannot divide 32, so 36 is the closest. For exactly 32:
# N_GPUS=3 PROMPTS_PER_GPU=4 on 4 nodes (2 training ranks + judge per node,
# the 4th GPU idles).
#
# The job resumes from the latest output_dir/${RUN_NAME}/checkpoint-N: resubmit
# (or chain with --dependency=afterany) until MAX_STEPS. Keep WANDB_RUN_ID fixed.

source ~/.bashrc

REPO=${REPO:-/network/scratch/s/sarvjeet-singh.ghotra/git/tar_reason}
RUN_NAME=${RUN_NAME:-alphagrpo_tar}
LOCAL_DIR=${LOCAL_DIR:-output_dir/${RUN_NAME}}

# ===================== Config params ========================
PROMPT_FORMAT=${PROMPT_FORMAT:-alphagrpo}          # alphagrpo | sft
TAR7B=/home/mila/s/sarvjeet-singh.ghotra/scratch/models/pre_train/tar/Tar-7B
SFT_CKPT=${REPO}/output_dir/fir/slf_ref_edit_t21/checkpoint-17000
if [ "${PROMPT_FORMAT}" = "alphagrpo" ]; then
    MODEL_PATH=${MODEL_PATH:-${TAR7B}}
    REFLECT_TOKENS=${REFLECT_TOKENS:-512}            # BAGEL allows 1024 think tokens
else
    MODEL_PATH=${MODEL_PATH:-${SFT_CKPT}}
    REFLECT_TOKENS=${REFLECT_TOKENS:-128}            # SFT critiques: p95 75 tokens
fi

DATA_PATH=${DATA_PATH:-/home/mila/s/sarvjeet-singh.ghotra/scratch/data/T2I_datasets/alphagrpo20k/train.jsonl}
VAL_DATA_PATH=${VAL_DATA_PATH:-/home/mila/s/sarvjeet-singh.ghotra/scratch/data/T2I_datasets/alphagrpo20k/test.jsonl}
EVAL_MAX_PROMPTS=${EVAL_MAX_PROMPTS:-128}          # of test.jsonl's 1024; ~35 questions each

# Judge (DVReward). Not on disk yet: huggingface-cli download Qwen/Qwen3-VL-30B-A3B-Instruct
JUDGE_MODEL=${JUDGE_MODEL:-/home/mila/s/sarvjeet-singh.ghotra/scratch/models/pre_train/Qwen3-VL-30B-A3B-Instruct}
JUDGE_NAME=${JUDGE_NAME:-Qwen3-VL-30B-A3B-Instruct}
VLLM_PY=${VLLM_PY:-/home/mila/s/sarvjeet-singh.ghotra/scratch/installs/miniforge3/envs/vllm/bin/python}
JUDGE_MAX_NUM_SEQS=${JUDGE_MAX_NUM_SEQS:-256}
REWARD_MAX_WORKERS=${REWARD_MAX_WORKERS:-64}       # concurrent judge requests per rank
REWARD_DECODE_BATCH=${REWARD_DECODE_BATCH:-24}     # images per de-tokenizer call
JUDGE_LOAD_TIMEOUT=${JUDGE_LOAD_TIMEOUT:-2400}

N_GPUS=${N_GPUS:-4}                                # per node; the last one judges
N_NODES=${SLURM_NNODES:-1}

PROMPTS_PER_GPU=${PROMPTS_PER_GPU:-3}
NUM_DRAFTS=${NUM_DRAFTS:-7}                   # AlphaGRPO: 7
DRAFT_SELECT=${DRAFT_SELECT:-min}                  # min | sample
GROUP_SIZE=${GROUP_SIZE:-14}                  # AlphaGRPO: 14
GEN_BATCH_SIZE=${GEN_BATCH_SIZE:-32}
TRAIN_MICRO_BATCH=${TRAIN_MICRO_BATCH:-2}

LR=${LR:-5e-5}
LORA_R=${LORA_R:-32}
LORA_ALPHA=${LORA_ALPHA:-64}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
TEXT_LOSS_WEIGHT=${TEXT_LOSS_WEIGHT:-0.2}          # text:image = 1:5 as in AlphaGRPO
IMAGE_LOSS_WEIGHT=${IMAGE_LOSS_WEIGHT:-1.0}
TEXT_KL_COEF=${TEXT_KL_COEF:-0.0}
IMAGE_KL_COEF=${IMAGE_KL_COEF:-0.0}
REFLECT_TEMPERATURE=${REFLECT_TEMPERATURE:-1.0}
REFLECT_TOP_P=${REFLECT_TOP_P:-0.8}

MAX_STEPS=${MAX_STEPS:-400}
EVAL_STEPS=${EVAL_STEPS:-50}
SAVE_STEPS=${SAVE_STEPS:-50}
LOG_IMAGES=${LOG_IMAGES:-8}
SEED=${SEED:-4213}
# ===================== Config params END =====================

N_TRAIN_GPUS=$((N_GPUS - 1))
JUDGE_GPU=$((N_GPUS - 1))
TRAIN_GPUS=$(seq -s, 0 $((N_TRAIN_GPUS - 1)))
JUDGE_PORT=$((8000 + ${SLURM_JOB_ID:-0} % 1000))
MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST:-localhost}" 2>/dev/null | head -n1)
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=$((29500 + ${SLURM_JOB_ID:-0} % 500))

echo "RUN_NAME=${RUN_NAME} format=${PROMPT_FORMAT} model=${MODEL_PATH}"
echo "nodes=${N_NODES} train ranks/node=${N_TRAIN_GPUS} prompts/step=$((N_NODES * N_TRAIN_GPUS * PROMPTS_PER_GPU))" \
     "drafts=${NUM_DRAFTS} group=${GROUP_SIZE} judge=${JUDGE_NAME}"
[ -d "${JUDGE_MODEL}" ] || { echo "ERROR: judge weights not found at ${JUDGE_MODEL}" >&2; exit 1; }
[ -f "${DATA_PATH}" ] || { echo "ERROR: ${DATA_PATH} missing" >&2; exit 1; }

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_NAME=${RUN_NAME}
export WANDB_RUN_ID=${WANDB_RUN_ID:-${RUN_NAME}}
export WANDB_PROJECT=${WANDB_PROJECT:-tar_reasoning}
export WANDB_ENTITY=${WANDB_ENTITY:-diffusion_aaron}
export WANDB_MODE=${WANDB_MODE:-online}

AR_MODEL=/home/mila/s/sarvjeet-singh.ghotra/scratch/models/pre_train/tar/ar_dtok_lp_512px.pth
DECODER=/home/mila/s/sarvjeet-singh.ghotra/scratch/models/pre_train/tar/vq_ds16_t2i.pt
TA_TOK=/home/mila/s/sarvjeet-singh.ghotra/scratch/models/pre_train/tar/ta_tok.pth

cd "${REPO}"
mkdir -p "${LOCAL_DIR}"

export REPO RUN_NAME LOCAL_DIR PROMPT_FORMAT MODEL_PATH REFLECT_TOKENS DATA_PATH VAL_DATA_PATH
export EVAL_MAX_PROMPTS JUDGE_MODEL JUDGE_NAME VLLM_PY JUDGE_MAX_NUM_SEQS REWARD_MAX_WORKERS
export REWARD_DECODE_BATCH JUDGE_LOAD_TIMEOUT N_GPUS N_NODES N_TRAIN_GPUS JUDGE_GPU TRAIN_GPUS
export JUDGE_PORT MASTER_ADDR MASTER_PORT PROMPTS_PER_GPU NUM_DRAFTS DRAFT_SELECT GROUP_SIZE
export GEN_BATCH_SIZE TRAIN_MICRO_BATCH LR LORA_R LORA_ALPHA WEIGHT_DECAY TEXT_LOSS_WEIGHT
export IMAGE_LOSS_WEIGHT TEXT_KL_COEF IMAGE_KL_COEF REFLECT_TEMPERATURE REFLECT_TOP_P
export MAX_STEPS EVAL_STEPS SAVE_STEPS LOG_IMAGES SEED AR_MODEL DECODER TA_TOK
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU

srun --ntasks-per-node=1 --mem=0 --export=ALL bash -c '
source ~/.bashrc
mamba activate tar
set -eo pipefail
cd "${REPO}"
export PYTHONPATH=${PYTHONPATH:-}:${REPO}
NODE=${SLURM_NODEID:-0}
TAG=${SLURM_JOB_ID:-local}_n${NODE}
[ -f /tmp/ta_tok.pth ] || cp "${TA_TOK}" /tmp/ta_tok.pth

# ---------------- Judge: vllm serve on the last GPU of this node ----------------
# Every vLLM worker gcc-compiles Triton launchers against the env Python headers
# on $SCRATCH; a transient failed read kills the worker and hangs the server.
# Compile against a node-local copy (Triton takes its compiler from $CC), and
# restart the server if a worker dies during startup anyway.
PY_INC=$(${VLLM_PY} -c "import sysconfig; print(sysconfig.get_paths()[\"include\"])")
LOCAL_PY_INC=/tmp/py_include_${TAG}
for TRY in 1 2 3; do
    rm -rf ${LOCAL_PY_INC}
    cp -r ${PY_INC} ${LOCAL_PY_INC} \
        && [ "$(find ${LOCAL_PY_INC} -type f | wc -l)" -eq "$(find ${PY_INC} -type f | wc -l)" ] && break
    sleep 10
done
[ -f ${LOCAL_PY_INC}/Python.h ] || { echo "[node ${NODE}] could not copy ${PY_INC}"; exit 1; }
JUDGE_CC=/tmp/triton_cc_${TAG}.sh
cat > ${JUDGE_CC} <<EOF
#!/bin/bash
ARGS=()
for A in "\$@"; do
    [ "\$A" = "-I${PY_INC}" ] && A="-I${LOCAL_PY_INC}"
    ARGS+=("\$A")
done
exec /usr/bin/gcc "\${ARGS[@]}"
EOF
chmod +x ${JUDGE_CC}

JUDGE_PID=""
start_judge() {
    JUDGE_LOG=${LOCAL_DIR}/judge_${TAG}_try$1.log
    # The env bin dir on PATH: flashinfer JIT-builds with the env ninja.
    # VLLM_USE_FLASHINFER_SAMPLER=0: its sampler JIT-compiles at warm-up and needs
    # nvcc (crashed the engine on cn-g011); temperature-0 judging never uses it.
    CUDA_VISIBLE_DEVICES=${JUDGE_GPU} CC=${JUDGE_CC} VLLM_USE_FLASHINFER_SAMPLER=0 \
        TRITON_CACHE_DIR=/tmp/triton_cache_${TAG} PATH=$(dirname ${VLLM_PY}):${PATH} \
        setsid ${VLLM_PY} -m vllm.entrypoints.cli.main serve ${JUDGE_MODEL} \
        --served-model-name ${JUDGE_NAME} \
        --host 127.0.0.1 --port ${JUDGE_PORT} \
        --dtype bfloat16 \
        --max-model-len 4096 \
        --max-num-seqs ${JUDGE_MAX_NUM_SEQS} \
        --gpu-memory-utilization 0.90 \
        --limit-mm-per-prompt "{\"image\": 1, \"video\": 0}" \
        --no-mm-device-do-normalize \
        --seed 0 > ${JUDGE_LOG} 2>&1 &
    JUDGE_PID=$!
    echo "[node ${NODE}] judge try $1 on GPU ${JUDGE_GPU} :${JUDGE_PORT}, log ${JUDGE_LOG}"
}
cleanup() {
    [ -n "${JUDGE_PID}" ] && kill -- "-${JUDGE_PID}" 2>/dev/null || true
    sleep 5
    [ -n "${JUDGE_PID}" ] && kill -9 -- "-${JUDGE_PID}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
TRY=1
start_judge ${TRY}
STARTED=${SECONDS}
until curl -sf http://127.0.0.1:${JUDGE_PORT}/health >/dev/null 2>&1; do
    if ! kill -0 ${JUDGE_PID} 2>/dev/null || grep -q "WorkerProc hit an exception" ${JUDGE_LOG}; then
        echo "[node ${NODE}] judge failed during startup (try ${TRY}):"
        grep -v shm_broadcast ${JUDGE_LOG} | tail -20
        kill -9 -- "-${JUDGE_PID}" 2>/dev/null || true
        (( TRY >= 3 )) && exit 1
        sleep 30
        TRY=$((TRY + 1))
        start_judge ${TRY}
    fi
    if (( SECONDS - STARTED > JUDGE_LOAD_TIMEOUT )); then
        echo "[node ${NODE}] judge not healthy after $((SECONDS - STARTED)) s"; tail -30 ${JUDGE_LOG}; exit 1
    fi
    sleep 10
done
echo "[node ${NODE}] judge healthy after $((SECONDS - STARTED)) s"

# ---------------- Training ranks ----------------
CUDA_VISIBLE_DEVICES=${TRAIN_GPUS} torchrun \
    --nproc_per_node=${N_TRAIN_GPUS} --nnodes=${N_NODES} --node_rank=${NODE} \
    --master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT} \
    llava/train/rl/train_alphagrpo.py \
    --model_name_or_path ${MODEL_PATH} \
    --prompt_format ${PROMPT_FORMAT} \
    --attn_implementation flash_attention_2 \
    --lora_r ${LORA_R} --lora_alpha ${LORA_ALPHA} \
    --data_path ${DATA_PATH} \
    --eval_data_path ${VAL_DATA_PATH} \
    --eval_max_prompts ${EVAL_MAX_PROMPTS} \
    --prompts_per_gpu ${PROMPTS_PER_GPU} \
    --num_drafts ${NUM_DRAFTS} --draft_select ${DRAFT_SELECT} \
    --group_size ${GROUP_SIZE} \
    --scale 0 --gen_seq_len 729 \
    --img_temperature 1.0 --img_top_k 1200 --img_top_p 0.95 \
    --reflect_tokens ${REFLECT_TOKENS} \
    --reflect_temperature ${REFLECT_TEMPERATURE} --reflect_top_p ${REFLECT_TOP_P} \
    --eval_reflect_temperature 0.3 --eval_reflect_top_p 1.0 \
    --gen_batch_size ${GEN_BATCH_SIZE} \
    --reward_server_url http://127.0.0.1:${JUDGE_PORT} \
    --reward_model_name ${JUDGE_NAME} \
    --reward_max_workers ${REWARD_MAX_WORKERS} \
    --reward_decode_batch ${REWARD_DECODE_BATCH} \
    --text_loss_weight ${TEXT_LOSS_WEIGHT} --image_loss_weight ${IMAGE_LOSS_WEIGHT} \
    --text_kl_coef ${TEXT_KL_COEF} --image_kl_coef ${IMAGE_KL_COEF} \
    --train_micro_batch ${TRAIN_MICRO_BATCH} \
    --learning_rate ${LR} --weight_decay ${WEIGHT_DECAY} \
    --lr_scheduler_type constant --warmup_ratio 0.0 --max_grad_norm 1.0 \
    --max_steps ${MAX_STEPS} \
    --output_dir ${LOCAL_DIR} \
    --eval_steps ${EVAL_STEPS} --save_steps ${SAVE_STEPS} --save_total_limit 5 \
    --logging_steps 1 --report_to wandb --run_name ${RUN_NAME} --seed ${SEED} \
    --log_images ${LOG_IMAGES} \
    --ar_path ${AR_MODEL} --encoder_path /tmp/ta_tok.pth --decoder_path ${DECODER} \
    --cfg_scale 4.0
'
