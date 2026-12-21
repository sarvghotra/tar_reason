#!/bin/bash
# Baseline timing of the rollout pieces: judge on GPU 1, bench on GPU 0. Usage: bash speedup/run_bench.sh [bench opts]
set -e
cd "$(dirname "$0")/.."   # the repo root
source speedup/env_${CLUSTER:-mila}.sh   # CLUSTER=lynx on Lynx
mkdir -p speedup/logs
PORT=$((8700 + RANDOM % 200))
start_judge 1 $PORT speedup/logs/judge_bench.log
trap "kill $JUDGE_PID 2>/dev/null" EXIT
CUDA_VISIBLE_DEVICES=0 python speedup/bench_rollout.py $COMMON_ARGS --reward_server_url http://127.0.0.1:$PORT -- "$@"
