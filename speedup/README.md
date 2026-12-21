# Rollout speedup tests (crit-sft_t2)

Scripts used to develop and check `--fast_sampler`, `--fast_detok`, `--overlap_scoring` and
`--depth0_cache` (llava/train/rl/fast_sampler.py, fast_detok.py, precompute_depth0.py). Run from
the repo root on a node with >= 2 GPUs (policy GPU + judge GPU); `CLUSTER=lynx` picks env_lynx.sh.

- `run_test_fast.sh [--parts warp,policy,detok,judge] [--batches 12,80]`: correctness of the graph
  samplers against HF generate / the stock de-tokenizer (filter probabilities, greedy-token gaps
  under a teacher-forced HF forward, greedy critiques, sampled log-probs, judge scores) and timings.
- `run_train_smoke.sh`: a few crit-sft_t2 training steps. `CODE=base` runs `.lynx_base/` (the code
  before these changes), `EXTRA="--fast_sampler --fast_detok --overlap_scoring [--depth0_cache DIR]"`.
- `run_precompute.sh`: precompute_depth0.py on one GPU (`OUT`, `DATA_OVERRIDE`, `MAXP`, `EXTRA`).
- `status.py LOG...`: the step timings and errors of those logs.

## Results on Mila (A100-80GB, torch 2.1.2, 2026-12-19)

One policy GPU + one judge GPU, crit-sft_t2 settings, 6 prompts per GPU, same data seed.

| run | rollout s/step (steps 1, 2, 3) |
|---|---|
| code before the change (`CODE=base`) | 240.6, 279.9, 363.3 |
| new code, every new flag off | 240.6, 278.9 (unchanged path) |
| `--fast_sampler --fast_detok --overlap_scoring` | 174.0, 205.3, 203.6 |
| + `--depth0_cache` (18-prompt test cache) | 93.6, 80.1, 75.4 |

Sampler checks (`run_test_fast.sh`):
- top-k/top-p filters: probabilities equal to HF's warpers (max diff 2e-7, same support).
- greedy critiques: 12/12 identical to HF generate (SDPA decode attention).
- greedy image tokens under a teacher-forced HF forward: mean logit gap 0.0009 (HF's own
  generate: 0.022); sampled mean log-prob consistent with HF's within its standard error.
- batch 80: draft images 18.3 s, refine images 26.6 s, critiques 13.8 s (HF: 20.8 s).
- de-tokenizer: 11.3 s per 12 images vs 16.9 s stock (bf16 matmul decode attention, like HF's
  eager attention). Greedy tokens follow the stock loop only until the first rounding flip
  (CFG 4.0 then takes them apart), so it is checked by judge scores instead.

`--overlap_scoring` hung (main thread syncing in a graph replay while the scoring thread
replayed de-tokenizer graphs) and gained nothing measurable (93.6 s vs 93.6 s per step):
leave it off.
- judge scores (96 policy images, 2 scorings each): mean AM 0.8396 with the graph de-tokenizer vs
  0.8338 stock; re-scoring the same images moves AM by 0.027 per image, so no measurable change.
- `--depth0_cache`: `precompute_depth0.py` on 18 prompts, then 4 training steps reading it
  (`train/images_cached` 30-46 per step, second epoch included).
