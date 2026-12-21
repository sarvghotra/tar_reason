"""GRPO fine-tuning of Tar on iterative image generation
(draft -> self-reflect -> refine), with a latent-space GenEval2-style reward.

Per optimizer step, each rank:
  1. samples a rollout tree for ``--prompts_per_gpu`` prompts
     (``--branch G0,G1,...``: G0 drafts per prompt, G_k children per node),
  2. scores every image by answering the prompt's VQA questions on it, either
     in latent space with a frozen Tar LM (``--reward_kind latent``, no pixel
     decode) or on the de-tokenized PNG with a served VLM judge
     (``--reward_kind pixel``, see llava/train/rl/pixel_reward_server.py),
     score(node)    = a*AM + (1-a)*GM of the node's image
     reward(draft)  = score(draft)                          (--draft_reward own)
                    = mean score over the draft's leaves    (--draft_reward children)
                    = mean score of its round-1 children    (--draft_reward children_r1)
     reward(round k)= score(child) - score(parent)          (refined)
                    = -stop_penalty * max(0, stop_threshold - score(parent))
                                                            ("looks good")
  3. normalises rewards within groups (drafts of a prompt / children of a node),
  4. takes a clipped policy-gradient step on the LoRA adapters with a KL penalty
     to the frozen base (adapters disabled).

``--critique_source oracle`` trains the refiner alone: the reflection is not
sampled but teacher-forced from the draft's failed VQA questions
(llava/train/rl/oracle_critique.py), so all children of a draft share one
correct critique and their image tokens are compared under a fixed context.

Only the LoRA parameters train, so plain torch DDP-style gradient all-reduce
is used instead of DeepSpeed. Resumable: ``checkpoint-N/`` holds the adapter,
optimizer, scheduler and data position.

Launch: see output_dir/rl_ft/bash.sh.
"""

import argparse
import json
import math
import os
import shutil
import sys
import threading
import time
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
from transformers import (AutoTokenizer, Qwen2ForCausalLM, get_constant_schedule_with_warmup,
                          get_cosine_schedule_with_warmup)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llava.train.rl.dataset import GenEval2PromptDataset
from llava.train.rl.grpo import KIND_IMG, KIND_NONE, KIND_SUP, GRPOConfig, grpo_loss, masked_token_logprobs, normalize_groups
from llava.train.rl.oracle_critique import SKILL_ORDER, oracle_critique
from llava.train.rl.pixel_reward import PixelVQAReward
from llava.train.rl.reward import ANSWER_SUFFIXES, RewardConfig, TarLatentVQAReward, geometric_mean
from llava.train.rl.rollout import Critique, LOOKS_GOOD_RE, Node, RolloutBatch, RolloutConfig, TreeRollout
from llava.train.rl.sup_classes import SUP_CLASSES, sup_class_metrics, target_classes

# Per-skill stats buckets; questions with any other skill tag land in "other".
# The extra tags come from the GenEval2-style prompt-mix sets (GenEval2 itself
# only uses SKILL_ORDER).
STAT_SKILLS = tuple(SKILL_ORDER) + ("negation", "comparison", "differentiation",
                                    "text", "style", "other")
CRITIQUE_SOURCES = ("oracle", "policy")   # frozen-critique sources split in the stats


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    # Model
    p.add_argument("--model_name_or_path", required=True)
    p.add_argument("--attn_implementation", default="flash_attention_2")
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--lora_alpha", type=int, default=128)
    p.add_argument("--lora_dropout", type=float, default=0.0,
                   help="Keep 0 so the training forward matches the sampling distribution.")
    p.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    # Data
    p.add_argument("--data_path", required=True, help="YAML listing train .jsonl files")
    p.add_argument("--eval_data_path", default=None, help="YAML listing val .jsonl files")
    p.add_argument("--max_atoms", type=int, default=None)
    p.add_argument("--prompts_per_gpu", type=int, default=2)
    # Rollout
    p.add_argument("--branch", default="4,2", help="Fan-out per round: drafts,children,...")
    p.add_argument("--scale", type=int, default=0, choices=[0, 1, 2])
    p.add_argument("--gen_seq_len", type=int, default=729)
    p.add_argument("--img_temperature", type=float, default=1.0)
    p.add_argument("--img_top_k", type=int, default=1200)
    p.add_argument("--img_top_p", type=float, default=0.95)
    p.add_argument("--reflect_tokens", type=int, default=128)
    p.add_argument("--reflect_temperature", type=float, default=1.0)
    p.add_argument("--reflect_top_k", type=int, default=0)
    p.add_argument("--reflect_top_p", type=float, default=0.95)
    p.add_argument("--gen_batch_size", type=int, default=16)
    p.add_argument("--fast_sampler", action=argparse.BooleanOptionalAction, default=False,
                   help="Sample images and critiques with CUDA-graph decoding (fast_sampler.py) instead "
                        "of HF generate: same distributions, no per-token host work.")
    p.add_argument("--fast_detok", action=argparse.BooleanOptionalAction, default=False,
                   help="--reward_kind pixel: CUDA-graph decoding in the AR de-tokenizer (fast_detok.py).")
    p.add_argument("--merged_rollout", action=argparse.BooleanOptionalAction, default=True,
                   help="Sample with the LoRA merged into the base weights (restored exactly "
                        "from a snapshot afterwards): ~1.7x faster generate than peft's "
                        "unmerged per-layer adapter matmuls, at the cost of one bf16 copy of "
                        "the adapted weights per GPU. Pixel reward only.")
    # Reward
    p.add_argument("--alpha", type=float, default=1.0, help="reward = a*AM + (1-a)*GM")
    p.add_argument("--answer_suffix", default="llava", choices=sorted(ANSWER_SUFFIXES))
    p.add_argument("--reward_batch_size", type=int, default=16)
    p.add_argument("--reward_model_name_or_path", default=None,
                   help="Checkpoint scoring the VQA reward. Default: reuse the policy's "
                        "frozen base weights (LoRA disabled), which costs no extra GPU memory.")
    p.add_argument("--reward_kind", default="latent", choices=["latent", "pixel"],
                   help="latent: score the emitted image tokens with a Tar LM. "
                        "pixel: de-tokenize to a PNG and score it with the VLM judge "
                        "served by llava/train/rl/pixel_reward_server.py.")
    p.add_argument("--reward_server_url", default=None,
                   help="Base URL of the pixel reward server (--reward_kind pixel).")
    p.add_argument("--reward_images_per_request", type=int, default=8,
                   help="Decoded images per POST to the reward server.")
    p.add_argument("--reward_decode_batch", type=int, default=8,
                   help="Images de-tokenized per de-tokenizer forward pass.")
    p.add_argument("--reward_scorings", type=int, default=1,
                   help="Training rollouts, --reward_kind pixel: score every image this many times "
                        "(each scoring is an independent de-tokenizer decode + judge pass) and "
                        "average the per-question probabilities. The AR de-tokenizer samples, so "
                        "one scoring of a refinement carries a noise sd of ~0.06 against a real "
                        "sibling sd of ~0.07; 2 scorings halve the noise variance. The averaged "
                        "probabilities also decide the oracle critique and where a chain ends. "
                        "Validation always scores once, so it stays comparable across runs.")
    p.add_argument("--draft_reward", default="own", choices=["own", "children", "children_r1"],
                   help="own: a draft is rewarded with its own score. children: with the "
                        "mean final score of its leaves, so it is credited for the outcome "
                        "of the whole trajectory (refinement tokens keep the parent baseline). "
                        "children_r1: with the mean score of its round-1 children, i.e. the "
                        "outcome after one refinement for every draft (= children for one-round "
                        "trees; for chain mode, where drafts of a prompt reach different depths).")
    p.add_argument("--stop_penalty", type=float, default=0.0,
                   help="A 'looks good' child is rewarded -stop_penalty * max(0, "
                        "stop_threshold - parent_score) instead of 0, so stopping on an "
                        "imperfect image costs something. 0 disables.")
    p.add_argument("--stop_threshold", type=float, default=1.0,
                   help="Parent score at or above which 'looks good' is free (see --stop_penalty).")
    p.add_argument("--stop_reward", default="penalty", choices=["penalty", "sibling"],
                   help="penalty: a 'looks good' child is rewarded by --stop_penalty (0 by "
                        "default). sibling: that MINUS the mean reward of the parent's "
                        "refining children (per level, so the critique-level copy uses "
                        "--critique_break_weight), i.e. stopping wins exactly when "
                        "refining this parent has negative expected value; just the "
                        "penalty term when every sibling also stopped. Cures the t2 "
                        "collapse where a free 0 beat break-weighted refines on most "
                        "failing drafts.")
    p.add_argument("--train_drafts", action=argparse.BooleanOptionalAction, default=True,
                   help="--no-train_drafts drops the round-0 image tokens from the loss. "
                        "With branch[0]=1 a draft's advantage is 0 anyway, but its tokens "
                        "would still get the KL-to-reference term, pulling the drafts back "
                        "toward the base model.")
    p.add_argument("--train_images", action=argparse.BooleanOptionalAction, default=True,
                   help="--no-train_images drops every image token from the loss: only the "
                        "sampled critique tokens are trained (critic-only). The refiner "
                        "still moves through the shared LoRA, but gets no gradient of "
                        "its own. Leaves with nothing to train (critique followers) are "
                        "skipped in the backward pass.")
    p.add_argument("--image_adv_scale", type=float, default=1.0,
                   help="Multiplies the image tokens' advantages (drafts and refines). 0 keeps "
                        "them in the loss with the KL term only: an anchor to the reference "
                        "for critic-only training. --no-train_images instead drops them, "
                        "which leaves the shared LoRA free to drift them (t10).")
    p.add_argument("--chain_siblings", type=int, default=0,
                   help="Chain mode for training rollouts: every draft grows one chain of single "
                        "refinements up to a random round k* in 1..len(branch)-1 and gets this many "
                        "siblings at k* (a clean group: same history and critique). 0 = the full tree "
                        "--branch describes. Only branch[0] (drafts per prompt) and len(branch) matter "
                        "in chain mode. train/chain_{target,groups,flat_groups}_k log the groups per round. "
                        "With --critique_source policy it is the number of sampled critiques at k* (each "
                        "with --images_per_critique images); the single steps before k* sample one "
                        "critique and one image, untrained by advantage.")
    p.add_argument("--adv_rounds", default=None,
                   help="Comma-separated rounds (0 = draft) whose tokens get a policy gradient. The "
                        "other rounds stay in the loss with advantage 0, i.e. the KL term alone "
                        "anchors them to the reference (unlike --no-train_drafts, which drops the "
                        "draft tokens and leaves them free to drift). Default: every round.")
    p.add_argument("--frozen_kl_coef", type=float, default=None,
                   help="KL coefficient on the tokens of the rounds outside --adv_rounds (default: "
                        "--kl_coef). Larger than --kl_coef = a stronger anchor on the frozen rounds "
                        "without braking the trained ones. train/kl_r<k> logs the KL per round.")
    p.add_argument("--chain_round_weights", default=None,
                   help="Chain mode: comma-separated relative weights of rounds 1..len(branch)-1 as the "
                        "branch round k* (default: uniform). '1,3' forms three times as many sibling "
                        "groups at depth 2 as at depth 1.")
    p.add_argument("--context_mode", default="full", choices=["full", "mdp"],
                   help="What a refinement conditions on: 'full' = the whole chain so far; 'mdp' = the "
                        "prompt + the latest image only (every round looks like round 1). Applies to "
                        "training rollouts (one short training row per node) and to validation.")
    p.add_argument("--images_per_critique", type=int, default=1,
                   help="M: with --critique_source policy, every sampled critique (branch[k] "
                        "= K per parent) gets M images. The critique's tokens are trained "
                        "once, with the mean reward of its M images normalised across the "
                        "parent's K critiques; each image is normalised against the other "
                        "images of the same critique (rollout.py module docstring). 1 = each "
                        "child samples its own critique and image (t4).")
    p.add_argument("--min_refines", type=int, default=0,
                   help="The first N children of every parent must refine: a 'looks good' "
                        "reflection is re-sampled (up to --refine_resample_tries times). "
                        "Training only; validation always uses the policy as is.")
    p.add_argument("--refine_resample_tries", type=int, default=3)
    p.add_argument("--critique_source", default="policy", choices=["policy", "oracle", "hybrid"],
                   help="policy: sample the reflection from the policy and train it. oracle: "
                        "teacher-force the oracle critique of the parent's failed VQA "
                        "questions (llava/train/rl/oracle_critique.py), untrained, so every "
                        "child of a parent shares one correct, complete critique and only the "
                        "refiner's image tokens get gradient. hybrid: per parent, with prob "
                        "--hybrid_oracle_frac the oracle critique, otherwise ONE reflection "
                        "sampled from the (frozen) policy and shared by all children, also "
                        "untrained; a policy reflection that says 'looks good' is re-sampled "
                        "--refine_resample_tries times, then the oracle is used. In both, "
                        "parents that fail nothing get no children. Validation always uses "
                        "the policy's own critic.")
    p.add_argument("--hybrid_oracle_frac", type=float, default=0.5,
                   help="--critique_source hybrid: fraction of parents given the oracle critique.")
    p.add_argument("--anchor_critiques", action=argparse.BooleanOptionalAction, default=False,
                   help="--critique_source oracle | hybrid: put the spliced critique tokens in "
                        "the loss with advantage 0, so only the KL-to-reference term touches "
                        "them (KIND_CRIT). Pins the untrained critic's log-probs of real "
                        "critiques to the SFT init instead of letting the shared LoRA drift "
                        "them (t4: greedy 'looks good' 0.12 -> 0.60 after step 280). "
                        "train/kl_crit logs the anchor's own KL.")
    p.add_argument("--critique_anchor_weight", type=float, default=1.0,
                   help="Token weight of the anchored critique tokens (--anchor_critiques), "
                        "relative to 1.0 per image token.")
    p.add_argument("--oracle_fail_threshold", type=float, default=0.5,
                   help="A question fails when the judge's answer probability is below this "
                        "(oracle critique, and the fix/break rates in the stats).")
    p.add_argument("--break_weight", type=float, default=1.0,
                   help="Refine reward = alpha * mean over questions of w_q * (p_child - p_parent) "
                        "+ (1 - alpha) * (GM_child - GM_parent), with w_q = this for the "
                        "questions the parent passed and 1 otherwise (the GM term has no "
                        "per-question split, so it is unweighted). 1.0 is exactly "
                        "score(child) - score(parent); >1 makes breaking a passed atom cost "
                        "more than fixing a failed one earns.")
    p.add_argument("--critique_break_weight", type=float, default=None,
                   help="--break_weight for the CRITIQUE-level reward (the mean over a "
                        "critique's M images that drives its reflection tokens, "
                        "node.reward_txt). Default: same as --break_weight. 1.0 makes the "
                        "critic optimise the plain delta that am_final measures while the "
                        "image tokens keep --break_weight.")
    p.add_argument("--eval_sampled", action=argparse.BooleanOptionalAction, default=False,
                   help="Also validate with the policy critic SAMPLED at --reflect_temperature "
                        "(val_sampled/*), next to the greedy val/*: what the training signal "
                        "sees vs what the benchmark deploys. The two diverging (greedy "
                        "looks_good far above sampled) is the early sign of a stop collapse.")
    p.add_argument("--eval_oracle", action=argparse.BooleanOptionalAction, default=False,
                   help="Also validate with oracle critiques (val_oracle/*): the refiner's "
                        "fix/break rates under a correct critique, independent of the critic.")
    p.add_argument("--eval_oracle_once", action=argparse.BooleanOptionalAction, default=False,
                   help="Run the --eval_oracle pass at step 0 only. With --base_images every image is "
                        "sampled with the adapter off, so val_oracle/* cannot change after step 0.")
    # GRPO
    p.add_argument("--group", default="parent", choices=["parent", "prompt"],
                   help="Normalise refinement rewards among siblings (parent) or all "
                        "same-round nodes of the prompt.")
    p.add_argument("--adv_norm", default="std", choices=["std", "mean"])
    p.add_argument("--adv_std_floor", type=float, default=0.0,
                   help="With --adv_norm std, divide by max(group std, this). Groups whose "
                        "reward spread is below the floor (e.g. re-decode noise, sd ~0.04) "
                        "keep proportionally small advantages instead of unit scale.")
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--kl_coef", type=float, default=0.01)
    p.add_argument("--kl_coef_img", type=float, default=None,
                   help="KL coefficient on the IMAGE tokens (drafts and refinements); the other "
                        "trained tokens (sampled critiques, anchored critiques) keep --kl_coef. "
                        "Default: --kl_coef. Larger = a stronger anchor of the image pathway to "
                        "the reference, e.g. for critic-only training (--image_adv_scale 0), "
                        "without braking the critique tokens. It multiplies with "
                        "--frozen_kl_coef's scaling of frozen rounds. Needs --kl_coef > 0. "
                        "train/kl_img and train/kl_txt log the two KLs.")
    p.add_argument("--critic_sft", action=argparse.BooleanOptionalAction, default=False,
                   help="Supervised critic training instead of the GRPO tree (sft_critic_rollout): every "
                        "draft grows one depth-2 chain under the policy's own critique, and the draft and "
                        "the depth-1 image are each labelled with the judge's critique (the oracle critique, "
                        "or 'looks good' when the image passes everything or when refining it lowers the "
                        "score), trained with cross-entropy. Image tokens stay in the loss with advantage 0 "
                        "(KL anchor, --kl_coef_img). Needs --context_mode mdp and --reward_kind pixel. "
                        "--branch[0] = drafts per prompt; --critique_source / --chain_siblings are unused.")
    p.add_argument("--base_images", action=argparse.BooleanOptionalAction, default=False,
                   help="--critic_sft: sample every image (drafts, refinements; training and validation) "
                        "with the LoRA adapter off, so the base model draws and the adapter only writes "
                        "critiques (the 'split' deployment). The image pathway cannot drift, so no image "
                        "row is trained: the step holds the critique targets only (--kl_coef_img, "
                        "--sft_anchor_refines are unused). Turns --merged_rollout off.")
    p.add_argument("--depth0_cache", default=None,
                   help="--critic_sft --base_images: directory written by precompute_depth0.py. Prompts found "
                        "there take their draft, its scores and the scores of its test refinements from the "
                        "cache instead of sampling them (with the adapter off none of these depend on the "
                        "training); the policy's critique, the depth-1 image and its tests stay online. "
                        "Prompts missing from the cache are sampled as usual.")
    p.add_argument("--overlap_scoring", action=argparse.BooleanOptionalAction, default=False,
                   help="--critic_sft: score each batch of images (de-tokenizer on a side CUDA stream, judge "
                        "requests on threads) while the policy samples the critiques that do not need "
                        "those scores (the greedy critique of every draft and of every depth-1 image). "
                        "Experimental: with --fast_sampler --fast_detok it hung on torch 2.1 (Mila A100, "
                        "2026-12-19), and it saved under 1%% of a rollout (critiques are ~10 s of it).")
    p.add_argument("--sft_coef", type=float, default=1.0,
                   help="--critic_sft: cross-entropy coefficient on the critique target tokens.")
    p.add_argument("--sft_test_refines", type=int, default=8,
                   help="--critic_sft: refinements sampled under the oracle critique of every labelled image "
                        "that fails something, to measure whether refining it helps.")
    p.add_argument("--sft_hurt_margin", type=float, default=0.03,
                   help="--critic_sft: label 'looks good' when the mean score gain of the test refinements "
                        "is below minus this (about one standard error of an 8-image mean).")
    p.add_argument("--sft_anchor_refines", type=int, default=2,
                   help="--critic_sft: test refinements per labelled image kept in the loss as KL anchors of "
                        "the refiner (the chain's own depth-1 image and the draft always are).")
    p.add_argument("--kl_ratio_max", type=float, default=0.0,
                   help="Cap exp(ref_logp - logp) inside the k3 KL estimator at this value "
                        "(grpo.GRPOConfig.kl_ratio_max). 0 = exact k3, unbounded: t4 logged "
                        "kl 21.7 / pre-clip grad_norm 545 at step 280 (usual 0.3 / 0.07) and "
                        "the critic collapsed in the 24 steps after. train/kl_capped_frac "
                        "logs how many tokens the cap bound.")
    p.add_argument("--reflect_token_weight", type=float, default=1.0)
    p.add_argument("--num_ppo_epochs", type=int, default=1)
    p.add_argument("--train_micro_batch", type=int, default=2)
    # Optim
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--lr_scheduler_type", choices=["cosine", "constant"], default="cosine",
                   help="LR after warmup: cosine decay to 0 at max_steps, or held constant.")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=500)
    # Eval / IO
    p.add_argument("--output_dir", required=True)
    p.add_argument("--eval_steps", type=int, default=25)
    p.add_argument("--eval_on_start", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval_at_resume_step", type=int, default=-1,
                   help="Also validate once right after resuming when the resumed step equals "
                        "this (baseline for a continuation run whose val sets changed). Only "
                        "that exact step fires, so later auto-resumes of the same run don't "
                        "re-evaluate.")
    p.add_argument("--eval_max_prompts", type=int, default=None)
    p.add_argument("--eval_branch", default=None,
                   help="Fan-out per round for validation, e.g. '1,1,1,1' for a 3-round chain. "
                        "Default: a chain as deep as --branch. Rounds beyond --branch are "
                        "reported as val/am_k etc., so am can be tracked past the trained depth.")
    p.add_argument("--save_steps", type=int, default=25)
    p.add_argument("--save_total_limit", type=int, default=3)
    p.add_argument("--save_keep_every", type=int, default=0,
                   help="Never prune checkpoints whose step is a multiple of this (0 = off). With a "
                        "small --save_steps for resuming, keeps e.g. every 100th for evaluation.")
    p.add_argument("--logging_steps", type=int, default=1)
    p.add_argument("--report_to", default="none", choices=["none", "wandb"])
    p.add_argument("--run_name", default=None)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--init_adapter", default=None,
                   help="LoRA checkpoint dir to start from (adapter weights only: fresh "
                        "optimizer and scheduler, step 0). Ignored once --output_dir has a "
                        "checkpoint to resume from.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset_seed", type=int, default=None,
                   help="Seed of the training-prompt shuffle only (default: --seed). Resumed jobs "
                        "must keep the same value to continue the same prompt stream.")
    # Optional decoded-image logging (needs the visual de-tokenizer weights).
    p.add_argument("--log_images", type=int, default=0)
    p.add_argument("--ar_path", default=None)
    p.add_argument("--encoder_path", default=None)
    p.add_argument("--siglip2_path", default="google/siglip2-so400m-patch14-384",
                   help="SigLIP2 model id or local directory that defines the TA-Tok "
                        "encoder config (a local copy on nodes without Hub access).")
    p.add_argument("--decoder_path", default=None)
    p.add_argument("--cfg_scale", type=float, default=4.0)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def rank0_print(*a, **k):
    if is_main():
        print(*a, **k, flush=True)


def reduce_sum(values: Dict[str, float], device) -> Dict[str, float]:
    keys = sorted(values)
    t = torch.tensor([float(values[k]) for k in keys], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return dict(zip(keys, t.tolist()))


def reduce_mean(values: Dict[str, float], device) -> Dict[str, float]:
    out = reduce_sum(values, device)
    ws = dist.get_world_size() if dist.is_initialized() else 1
    return {k: v / ws for k, v in out.items()}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def find_all_linear_names(model, exclude=("embed_tokens", "lm_head")):
    names = set()
    for name, module in model.named_modules():
        if any(kw in name for kw in exclude):
            continue
        if isinstance(module, torch.nn.Linear):
            names.add(name.split(".")[-1])
    return sorted(names)


def load_policy(args, device, adapter_dir=None):
    from peft import LoraConfig, PeftModel, get_peft_model

    base = Qwen2ForCausalLM.from_pretrained(
        args.model_name_or_path, torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation)
    base.config.use_cache = False
    for p in base.parameters():
        p.requires_grad_(False)
    if args.gradient_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if adapter_dir is not None:
        model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=True)
    else:
        target = find_all_linear_names(base)
        rank0_print(f"LoRA r={args.lora_r} alpha={args.lora_alpha} on {target}")
        cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                         lora_dropout=args.lora_dropout, bias="none",
                         target_modules=target, task_type="CAUSAL_LM")
        model = get_peft_model(base, cfg)
    model.to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rank0_print(f"Trainable params: {n_train / 1e6:.1f}M")
    return model


class MergedLoRA:
    """Reusable context manager: LoRA merged into the base weights inside.

    On exit the base weights are restored by copy from a snapshot taken once
    at construction, not by peft's unmerge: merge + unmerge in bf16 is not
    exact, and the drift would accumulate over steps in the frozen base and
    hence in the KL reference (adapters disabled). The base is frozen, so the
    snapshot stays valid for the whole run.

    Nothing inside may run the model with adapters disabled: peft would
    unmerge (inexactly) on the fly. The pixel reward never touches the
    policy; the latent reward does, hence --merged_rollout is pixel-only.
    """

    def __init__(self, model):
        from peft.tuners.lora import LoraLayer
        self.model = model
        self.layers = [m for m in model.modules() if isinstance(m, LoraLayer)]
        self.snapshot = [m.get_base_layer().weight.detach().clone() for m in self.layers]
        n = sum(w.numel() for w in self.snapshot)
        rank0_print(f"merged rollout: snapshot of {len(self.layers)} adapted layers "
                    f"({n * 2 / 2**30:.1f} GB)")

    def __enter__(self):
        self.model.merge_adapter()
        return self

    @torch.no_grad()
    def __exit__(self, *exc):
        self.model.unmerge_adapter()     # clears peft's merged flags
        for m, w in zip(self.layers, self.snapshot):
            m.get_base_layer().weight.copy_(w)
        return False


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def latest_checkpoint(output_dir):
    if not os.path.isdir(output_dir):
        return None
    cks = []
    for name in os.listdir(output_dir):
        if name.startswith("checkpoint-") and os.path.isfile(os.path.join(output_dir, name, "state.json")):
            try:
                cks.append((int(name.split("-")[1]), name))
            except ValueError:
                pass
    if not cks:
        return None
    return os.path.join(output_dir, max(cks)[1])


def save_checkpoint(model, optimizer, scheduler, step, args, device):
    ck = os.path.join(args.output_dir, f"checkpoint-{step}")
    if is_main():
        os.makedirs(ck, exist_ok=True)
        model.save_pretrained(ck)
        torch.save(optimizer.state_dict(), os.path.join(ck, "optimizer.pt"))
        torch.save(scheduler.state_dict(), os.path.join(ck, "scheduler.pt"))
        with open(os.path.join(ck, "state.json"), "w") as f:
            json.dump({"step": step}, f)
        # Prune.
        cks = sorted(
            (int(n.split("-")[1]), n) for n in os.listdir(args.output_dir)
            if n.startswith("checkpoint-") and os.path.isfile(os.path.join(args.output_dir, n, "state.json")))
        for s, name in cks[:-args.save_total_limit] if args.save_total_limit else []:
            keep_every = getattr(args, "save_keep_every", 0)   # callers with their own parser (train_alphagrpo.py)
            if keep_every and s % keep_every == 0:
                continue
            shutil.rmtree(os.path.join(args.output_dir, name), ignore_errors=True)
        rank0_print(f"Saved {ck}")
    if dist.is_initialized():
        dist.barrier()


# ---------------------------------------------------------------------------
# Reward + advantages over a rollout tree
# ---------------------------------------------------------------------------

def descendant_leaves(n: Node) -> List[Node]:
    if not n.children:
        return [n]
    return [leaf for c in n.children for leaf in descendant_leaves(c)]


@torch.no_grad()
def score_nodes(nodes: List[Node], prompts: List[Dict], reward):
    """Score the images of ``nodes`` that have no score yet (each image once)."""
    todo = [n for n in nodes if n.per_question is None]
    if not todo:
        return
    am, gm, pq = reward.score_images(
        [n.codes for n in todo], [prompts[n.prompt_idx]["vqa_list"] for n in todo])
    for n, a, g, q in zip(todo, am, gm, pq):
        n.am, n.gm, n.per_question = a, g, list(q)


class RepeatedScoringReward:
    """A reward that scores every image ``k`` times and averages (--reward_scorings).

    Wraps a PixelVQAReward: each scoring de-tokenizes the codes again (the AR
    de-tokenizer samples, so the pixels differ) and asks the judge again. The
    per-question probabilities are averaged over the ``k`` scorings; AM and GM
    are recomputed from the averaged probabilities (AM = the mean of the k AMs).
    All k * n images go through one ``score_images`` call, so decoding and the
    judge requests stay pipelined exactly as for a single scoring.
    """

    def __init__(self, reward, k: int):
        assert k >= 1
        self.reward, self.k, self.cfg = reward, k, reward.cfg

    def score_images(self, codes, vqa_lists):
        codes, vqa_lists = list(codes), list(vqa_lists)
        n = len(codes)
        if self.k == 1 or n == 0:
            return self.reward.score_images(codes, vqa_lists)
        _, _, pq = self.reward.score_images(codes * self.k, vqa_lists * self.k)
        assert len(pq) == n * self.k, "reward returned a mismatched number of scorings"
        avg = [[sum(pq[r * n + i][j] for r in range(self.k)) / self.k for j in range(len(pq[i]))]
               for i in range(n)]
        am = [sum(q) / len(q) if q else 0.0 for q in avg]
        gm = [geometric_mean(q) if q else 0.0 for q in avg]
        return am, gm, avg

    def combine(self, am: float, gm: float) -> float:
        return self.reward.combine(am, gm)

    def __getattr__(self, name):          # health(), critique_images(), ...
        return getattr(self.reward, name)


def refine_reward(n: Node, reward, fail_threshold: float, break_weight: float) -> float:
    """score(child) - score(parent), where score = alpha * AM + (1 - alpha) * GM.

    With ``break_weight != 1`` the AM delta is taken per question with the
    parent's passed questions up-weighted so collateral damage costs more; the
    GM delta (no per-question split) stays unweighted, and ``alpha`` balances
    the two exactly as in ``reward.combine``. At ``break_weight == 1`` this is
    identically ``combine(child) - combine(parent)``.
    """
    if break_weight == 1.0 or not n.per_question or not n.parent.per_question:
        return reward.combine(n.am, n.gm) - reward.combine(n.parent.am, n.parent.gm)
    am_delta = 0.0
    for pc, pp in zip(n.per_question, n.parent.per_question):
        am_delta += (break_weight if pp >= fail_threshold else 1.0) * (pc - pp)
    am_delta /= len(n.per_question)
    gm_delta = n.gm - n.parent.gm
    alpha = reward.cfg.alpha
    return alpha * am_delta + (1.0 - alpha) * gm_delta


def make_critique_fn(reward, fail_threshold: float, source: str = "oracle",
                     oracle_frac: float = 1.0, resample_tries: int = 3):
    """``critique_fn`` for TreeRollout.run: scores the parents and returns one
    frozen ``Critique`` per parent (None when the parent fails nothing). The
    source / fallback flag travel with the Critique and land on the children
    (the parent node is not touched, so a round-k node keeps the source it was
    itself refined under when it later becomes a parent).

    source="oracle": the oracle critique of the failed questions.
    source="hybrid": with prob ``oracle_frac`` the oracle critique, otherwise a
    single reflection sampled from the policy (``sample_fn``) and shared by all
    children; "looks good" reflections are re-sampled ``resample_tries`` times,
    then the oracle critique is used (``Critique.fallback``). Note the retries
    only help when the rollout samples reflections (``reflect_sample=True``);
    with greedy decoding every retry returns the same text (the rollout warns).
    """
    assert source in ("oracle", "hybrid")

    def oracle_text(n: Node, prompts: List[Dict]) -> str:
        p = prompts[n.prompt_idx]
        return oracle_critique(p["vqa_list"], p["skills"], n.per_question, fail_threshold)

    def fn(parents: List[Node], prompts: List[Dict], sample_fn=None) -> List[Optional[Critique]]:
        score_nodes(parents, prompts, reward)
        texts: List[Optional[Critique]] = [None] * len(parents)
        todo = [i for i, n in enumerate(parents)
                if not all(q >= fail_threshold for q in n.per_question)]
        policy_idx = []
        if source == "hybrid":
            # One coin per parent; the trainer seeds torch per (step, rank).
            coins = torch.rand(len(todo)).tolist()
            policy_idx = [i for i, c in zip(todo, coins) if c >= oracle_frac]
        pending = list(policy_idx)
        for _ in range(resample_tries + 1):
            if not pending:
                break
            got = sample_fn([parents[i] for i in pending])
            for i, t in zip(pending, got):
                if t and not LOOKS_GOOD_RE.search(t):
                    texts[i] = Critique(t, source="policy")
            pending = [i for i in pending if texts[i] is None]
        for i in todo:
            if texts[i] is None:
                texts[i] = Critique(oracle_text(parents[i], prompts), source="oracle",
                                    fallback=i in policy_idx)
        return texts
    return fn


@torch.no_grad()
def score_tree(batch: RolloutBatch, reward, draft_reward: str = "own",
               stop_penalty: float = 0.0, stop_threshold: float = 1.0,
               fail_threshold: float = 0.5, break_weight: float = 1.0,
               stop_reward: str = "penalty", critique_break_weight: Optional[float] = None):
    """Fill node.am / node.gm / node.per_question / node.reward (and
    node.reward_txt, the critique-level copy under ``critique_break_weight``)
    for every node
    (each image scored once; nodes already scored mid-rollout by the oracle
    critique_fn are not re-scored).

    ``reward`` is a TarLatentVQAReward or a PixelVQAReward; both expose the same
    ``score_images`` / ``combine`` API.

    Rewards (see the module docstring): a refined child gets its score minus its
    parent's (the parent score is the within-group baseline; see refine_reward
    for ``break_weight``); a "looks good" child gets
    ``-stop_penalty * max(0, stop_threshold - parent_score)`` (``stop_reward=
    "penalty"``) or that minus the mean reward of the parent's refining
    children (``"sibling"``: just the penalty term if there are none); a
    draft gets its own score
    (``draft_reward="own"``), the mean final score of its leaves
    (``"children"``) or the mean score of its round-1 children
    (``"children_r1"``; a "looks good" child carries the draft's score, a
    draft with no child keeps its own). Intermediate rounds of deeper trees keep the
    parent-relative delta.
    """
    if critique_break_weight is None:
        critique_break_weight = break_weight
    if stop_reward not in ("penalty", "sibling"):
        raise ValueError(f"Unknown stop_reward {stop_reward}")
    score_nodes([n for level in batch.nodes_by_round for n in level
                 if n.round == 0 or not n.looks_good], batch.prompts, reward)
    for level in batch.nodes_by_round:
        for n in level:
            if n.round == 0:
                n.reward = n.reward_txt = reward.combine(n.am, n.gm)
            elif n.looks_good:
                n.am, n.gm, n.per_question = n.parent.am, n.parent.gm, n.parent.per_question
                parent_score = reward.combine(n.parent.am, n.parent.gm)
                n.reward = n.reward_txt = -stop_penalty * max(0.0, stop_threshold - parent_score)
            else:
                n.reward = refine_reward(n, reward, fail_threshold, break_weight)
                n.reward_txt = (n.reward if critique_break_weight == break_weight else
                                refine_reward(n, reward, fail_threshold, critique_break_weight))
        if stop_reward == "sibling" and level and level[0].round > 0:
            # Second pass: a stop is worth the negative of what refining this
            # parent earned on average (image level and critique level each
            # from their own reward), so it is only advantaged when the
            # refines lost. All-stop parents keep 0 (zero-variance group).
            refines: Dict[int, List[Node]] = {}
            for n in level:
                if not n.looks_good:
                    refines.setdefault(id(n.parent), []).append(n)
            for n in level:
                sib = refines.get(id(n.parent)) if n.looks_good else None
                if sib:   # added to the --stop_penalty term already in place
                    n.reward -= sum(m.reward for m in sib) / len(sib)
                    n.reward_txt -= sum(m.reward_txt for m in sib) / len(sib)
    if draft_reward == "children":
        # Leaves' am/gm are final at this point (inherited for "looks good").
        for root in batch.roots:
            leaves = descendant_leaves(root)
            root.reward = sum(reward.combine(l.am, l.gm) for l in leaves) / len(leaves)
    elif draft_reward == "children_r1":
        for root in batch.roots:
            if root.children:
                root.reward = sum(reward.combine(c.am, c.gm) for c in root.children) / len(root.children)
    elif draft_reward != "own":
        raise ValueError(f"Unknown draft_reward {draft_reward}")


def assign_advantages(batch: RolloutBatch, args, gcfg: GRPOConfig) -> Dict[str, int]:
    """Fill ``node.adv`` (image tokens) and ``node.adv_txt`` (reflection tokens).

    Drafts are normalised per prompt; refined nodes per parent (``--group``).
    With ``--images_per_critique M > 1`` the two levels separate: an image is
    normalised among the M images of its own critique, and a critique's
    reflection gets the mean ``reward_txt`` of its images normalised among the
    parent's critiques (a "looks good" critique is its own single-image
    critique, reward = the stop reward). Returns the group counts of both
    levels for logging: total, zero-variance, floor-bound (0 < std <
    ``adv_std_floor``) and the summed group std, for the image level split
    into drafts (round 0) and refines (later rounds), plus the critique level.
    """
    c: Dict[str, float] = {}
    for tag in ("draft", "refine", "crit"):
        for k in ("groups", "zero_var", "floor", "std_sum"):
            c[f"{k}_{tag}"] = 0.0
    M = args.images_per_critique
    for level in batch.nodes_by_round:
        if not level:
            continue
        two_level = level[0].round > 0 and M > 1
        if level[0].round == 0 or args.group == "prompt":
            keys = [n.prompt_idx for n in level]
        elif two_level:
            keys = [(id(n.parent), n.critique_idx) for n in level]
        else:
            keys = [id(n.parent) for n in level]
        adv, st = normalize_groups([n.reward for n in level], keys, gcfg)
        for n, a in zip(level, adv):
            n.adv = n.adv_txt = a
        tag = "draft" if level[0].round == 0 else "refine"
        if tag == "refine" and args.chain_siblings > 0:
            # Chain mode: a single-child chain step is not a sibling group; it has
            # advantage 0 by construction and would read as a zero-variance group.
            alone = sum(1 for n in level if len(n.parent.children) == 1)
            st["groups"] -= alone
            st["zero_var"] -= alone
        for k, v in st.items():
            c[f"{k}_{tag}"] += v
        if not two_level:
            continue
        by_crit: Dict[tuple, List[Node]] = {}
        for n in level:
            by_crit.setdefault((id(n.parent), n.critique_idx), []).append(n)
        crit_keys = list(by_crit)
        crit_reward = [sum(n.reward_txt for n in by_crit[k]) / len(by_crit[k]) for k in crit_keys]
        parent_keys = [by_crit[k][0].prompt_idx if args.group == "prompt" else k[0] for k in crit_keys]
        adv_c, st = normalize_groups(crit_reward, parent_keys, gcfg)
        for k, a in zip(crit_keys, adv_c):
            for n in by_crit[k]:
                n.adv_txt = a
        for k, v in st.items():
            c[f"{k}_crit"] += v
    if args.adv_rounds is not None:
        # Rounds outside --adv_rounds keep their tokens in the loss with advantage
        # 0: no policy gradient, only the KL-to-reference term holds them in place.
        for level in batch.nodes_by_round:
            for n in level:
                if n.round not in args.adv_rounds:
                    n.adv = n.adv_txt = 0.0
                    if args.frozen_kl_coef is not None and args.kl_coef > 0:
                        n.kl_scale = args.frozen_kl_coef / args.kl_coef
    return c


def chain_stats(batch: RolloutBatch, num_rounds: int) -> Dict[str, float]:
    """Chain mode: per branch round k, how many drafts drew k* = k (target), how
    many sibling groups were formed there and how many of those had zero reward
    spread (no gradient). Sums; same key set on every rank."""
    s: Dict[str, float] = {}
    for k in range(1, num_rounds + 1):
        s[f"train/chain_target_{k}"] = float(sum(r.branch_round == k for r in batch.roots))
        groups = ([n for n in batch.nodes_by_round[k - 1] if len(n.children) > 1]
                  if k - 1 < len(batch.nodes_by_round) else [])
        s[f"train/chain_groups_{k}"] = float(len(groups))
        s[f"train/chain_flat_groups_{k}"] = float(sum(
            1 for n in groups if max(c.reward for c in n.children) - min(c.reward for c in n.children) < 1e-8))
    return s


def tree_stats(batch: RolloutBatch, prefix: str, num_rounds: int,
               fail_threshold: float = 0.5) -> Dict[str, float]:
    """Sums (not means) so they can be all-reduced; '*_n' carries counts.

    Emits the same key set on every rank (all rounds, even empty ones) so the
    all-reduce cannot desynchronise.

    fix / brk (refined children only): over the questions the parent failed /
    passed at ``fail_threshold``, how many the child passes / fails. A refine
    that executes its critique has a high fix rate and a low break rate. Both
    are also split by question skill (``fix_count_1``) and, for frozen
    critiques, by source (``fix_oracle_1`` / ``fix_policy_1``).
    pass_<skill> (every round, and _final): fraction of that skill's questions
    the image passes.
    """
    s: Dict[str, float] = {}

    def skill_of(n: Node, qi: int) -> str:
        sk = batch.prompts[n.prompt_idx]["skills"][qi]
        return sk if sk in STAT_SKILLS else "other"

    def rate(key: str, num: int, den: int):
        s[f"{prefix}{key}_num"] = s.get(f"{prefix}{key}_num", 0.0) + num
        s[f"{prefix}{key}_den"] = s.get(f"{prefix}{key}_den", 0.0) + den

    def pass_rates(tag: str, nodes: List[Node]):
        for sk in STAT_SKILLS:
            rate(f"pass_{sk}_{tag}", 0, 0)        # fixed key set on every rank
        for n in nodes:
            if n.per_question is None:
                continue
            for qi, p in enumerate(n.per_question):
                rate(f"pass_{skill_of(n, qi)}_{tag}", p >= fail_threshold, 1)

    for r in range(num_rounds + 1):
        level = batch.nodes_by_round[r] if r < len(batch.nodes_by_round) else []
        s[f"{prefix}am_{r}"] = sum(n.am for n in level)
        s[f"{prefix}gm_{r}"] = sum(n.gm for n in level)
        s[f"{prefix}reward_{r}"] = sum(n.reward for n in level)
        s[f"{prefix}reward_txt_{r}"] = sum(n.reward_txt for n in level)
        s[f"{prefix}n_{r}"] = len(level)
        pass_rates(str(r), level)
        if r > 0:
            s[f"{prefix}looks_good_{r}"] = sum(n.looks_good for n in level)
            # Stop decision by whether the parent already passes everything:
            # looks_good_pass should go up, looks_good_fail down.
            rate(f"looks_good_pass_{r}", 0, 0)
            rate(f"looks_good_fail_{r}", 0, 0)
            for n in level:
                if n.parent.per_question is not None:
                    ok = all(q >= fail_threshold for q in n.parent.per_question)
                    rate(f"looks_good_{'pass' if ok else 'fail'}_{r}", n.looks_good, 1)
            s[f"{prefix}forced_refine_{r}"] = sum(n.forced_refine for n in level)
            s[f"{prefix}reflect_len_{r}"] = sum(n.reflection_len for n in level)
            deltas = [n.am - n.parent.am for n in level]
            s[f"{prefix}delta_am_{r}"] = sum(deltas)
            s[f"{prefix}improved_{r}"] = sum(d > 0.05 for d in deltas)
            s[f"{prefix}degraded_{r}"] = sum(d < -0.05 for d in deltas)
            # Mean AM delta of the refines whose parent already passed every
            # question (the cost of flagging a correct draft) and of those
            # whose parent failed something (the gain on drafts that needed it).
            rate(f"delta_am_flagged_pass_{r}", 0, 0)
            rate(f"delta_am_flagged_fail_{r}", 0, 0)
            for n, d in zip(level, deltas):
                if n.looks_good or n.parent.per_question is None:
                    continue
                ok = all(q >= fail_threshold for q in n.parent.per_question)
                rate(f"delta_am_flagged_{'pass' if ok else 'fail'}_{r}", d, 1)
            for src in CRITIQUE_SOURCES:
                s[f"{prefix}critique_{src}_{r}"] = sum(n.critique_source == src for n in level)
            s[f"{prefix}critique_fallback_{r}"] = sum(n.critique_fallback for n in level)
            keys = ([f"{kind}_{r}" for kind in ("fix", "brk")]
                    + [f"{kind}_{sk}_{r}" for kind in ("fix", "brk") for sk in STAT_SKILLS]
                    + [f"{kind}_{src}_{r}" for kind in ("fix", "brk") for src in CRITIQUE_SOURCES])
            for k in keys:
                rate(k, 0, 0)
            for n in level:
                if n.looks_good or n.per_question is None or n.parent.per_question is None:
                    continue
                src = n.critique_source if n.critique_source in CRITIQUE_SOURCES else None
                for qi, (pc, pp) in enumerate(zip(n.per_question, n.parent.per_question)):
                    if pp < fail_threshold:
                        kind, hit = "fix", pc >= fail_threshold
                    else:
                        kind, hit = "brk", pc < fail_threshold
                    rate(f"{kind}_{r}", hit, 1)
                    rate(f"{kind}_{skill_of(n, qi)}_{r}", hit, 1)
                    if src:
                        rate(f"{kind}_{src}_{r}", hit, 1)
            # Critique-level variance split (K critiques x M images per parent):
            # mean squares of child AM within a critique and between the
            # critiques of a parent, over critiques with >= 2 images. The
            # between term still contains within/M, so crit_icc is an upper
            # bound on the share of a critique's advantage that is signal.
            rate(f"crit_within_var_{r}", 0, 0)
            rate(f"crit_between_var_{r}", 0, 0)
            by_parent: Dict[int, Dict[int, List[float]]] = {}
            for n in level:
                if not n.looks_good and n.per_question is not None:
                    by_parent.setdefault(id(n.parent), {}).setdefault(n.critique_idx, []).append(n.am)
            for crits in by_parent.values():
                groups = [v for v in crits.values() if len(v) >= 2]
                means = [sum(v) / len(v) for v in groups]
                for v, m in zip(groups, means):
                    rate(f"crit_within_var_{r}", sum((x - m) ** 2 for x in v), len(v) - 1)
                if len(means) >= 2:
                    pm = sum(means) / len(means)
                    rate(f"crit_between_var_{r}", sum((m - pm) ** 2 for m in means), len(means) - 1)
    # Final-image score per leaf (what the benchmark measures) and its change
    # over the leaf's own draft: the first -> last image gain of a rollout,
    # averaged over every rollout. A leaf that stopped or was never critiqued
    # (oracle: nothing failed) contributes 0, so delta_am reads the same under
    # the policy critic and under oracle critiques, unlike delta_am_1 which
    # averages the refined children only.
    def draft_of(n: Node) -> Node:
        while n.parent is not None:
            n = n.parent
        return n

    s[f"{prefix}am_final"] = sum(n.am for n in batch.leaves)
    s[f"{prefix}gm_final"] = sum(n.gm for n in batch.leaves)
    s[f"{prefix}delta_am"] = sum(n.am - draft_of(n).am for n in batch.leaves)
    s[f"{prefix}delta_gm"] = sum(n.gm - draft_of(n).gm for n in batch.leaves)
    s[f"{prefix}n_final"] = len(batch.leaves)
    pass_rates("final", batch.leaves)
    # Fair depth curve: every draft counts once at every depth d, with its image
    # after d rounds, or its last image if the chain ended earlier ("looks good",
    # or nothing left to fix under the oracle). A draft with several leaves (a
    # sibling group in training) contributes the mean over them, so a refined
    # draft does not outweigh one that already passed. am_k above averages only
    # the nodes present at round k, i.e. the chains still running, which is not
    # comparable across rounds.
    leaves_of: Dict[int, int] = {}
    chains = [leaf.ancestors() for leaf in batch.leaves]
    for chain in chains:
        leaves_of[id(chain[0])] = leaves_of.get(id(chain[0]), 0) + 1
    s[f"{prefix}n_drafts"] = float(len(leaves_of))
    for d in range(num_rounds + 1):
        tot, allpass = 0.0, 0.0
        for chain in chains:
            n = chain[min(d, len(chain) - 1)]
            w = 1.0 / leaves_of[id(chain[0])]
            tot += w * n.am
            allpass += w * float(n.per_question is not None
                                 and all(p >= fail_threshold for p in n.per_question))
        s[f"{prefix}am_upto_{d}"] = tot
        s[f"{prefix}allpass_upto_{d}"] = allpass
    return s


def finalize_stats(s: Dict[str, float], prefix: str) -> Dict[str, float]:
    out = {}
    rounds = sorted({int(k.rsplit("_", 1)[1]) for k in s
                     if k.startswith(f"{prefix}n_") and k.rsplit("_", 1)[1].isdigit()})
    for r in rounds:
        n = max(s[f"{prefix}n_{r}"], 1.0)
        out[f"{prefix}am_{r}"] = s[f"{prefix}am_{r}"] / n
        out[f"{prefix}gm_{r}"] = s[f"{prefix}gm_{r}"] / n
        out[f"{prefix}reward_{r}"] = s[f"{prefix}reward_{r}"] / n
        out[f"{prefix}reward_txt_{r}"] = s[f"{prefix}reward_txt_{r}"] / n
        if r > 0:
            out[f"{prefix}looks_good_{r}"] = s[f"{prefix}looks_good_{r}"] / n
            out[f"{prefix}forced_refine_{r}"] = s[f"{prefix}forced_refine_{r}"] / n
            out[f"{prefix}reflect_len_{r}"] = s[f"{prefix}reflect_len_{r}"] / n
            out[f"{prefix}delta_am_{r}"] = s[f"{prefix}delta_am_{r}"] / n
            out[f"{prefix}improved_{r}"] = s[f"{prefix}improved_{r}"] / n
            out[f"{prefix}degraded_{r}"] = s[f"{prefix}degraded_{r}"] / n
            for src in CRITIQUE_SOURCES:
                out[f"{prefix}critique_{src}_{r}"] = s[f"{prefix}critique_{src}_{r}"] / n
            out[f"{prefix}critique_fallback_{r}"] = s[f"{prefix}critique_fallback_{r}"] / n
    n_final = max(s[f"{prefix}n_final"], 1.0)
    for key in ("am_final", "gm_final", "delta_am", "delta_gm"):
        out[f"{prefix}{key}"] = s[f"{prefix}{key}"] / n_final
    n_drafts = max(s[f"{prefix}n_drafts"], 1.0)
    for k in s:
        if k.startswith((f"{prefix}am_upto_", f"{prefix}allpass_upto_")):
            out[k] = s[k] / n_drafts
    # Ratio stats (fix_*, brk_*, pass_*): "<key>_num" / "<key>_den". A bucket
    # with no questions is logged as 0, so the wandb key set stays fixed.
    for k in s:
        if k.startswith(prefix) and k.endswith("_num"):
            key = k[len(prefix):-4]
            out[f"{prefix}{key}"] = s[k] / max(s[f"{prefix}{key}_den"], 1.0)
    for r in rounds:
        b, w = out.get(f"{prefix}crit_between_var_{r}"), out.get(f"{prefix}crit_within_var_{r}")
        if b is not None and w is not None:
            out[f"{prefix}crit_icc_{r}"] = b / (b + w) if b + w > 0 else 0.0
    return out


# ---------------------------------------------------------------------------
# Training step
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Supervised critic (--critic_sft): the judge's critique as the target
# ---------------------------------------------------------------------------

SFT_STAT_KEYS = ("n_0", "n_1", "am_0", "am_1", "delta_am_1", "pass_0", "pass_1", "hurt_0", "hurt_1",
                 "critique_0", "critique_1", "fail_0", "fail_1", "oracle_gain_0", "oracle_gain_1",
                 "critic_stop_0", "critic_stop_1", "stop_on_stop_0", "stop_on_stop_1",
                 "stop_on_critique_0", "stop_on_critique_1", "chain_resampled", "chain_fallback",
                 "target_tokens", "images", "images_cached", "t_img", "t_critic", "t_score_wait")


@torch.no_grad()
def sft_critic_rollout(model, rollout: TreeRollout, prompts: List[Dict], reward, args, epoch: int = 0):
    """One step of supervised critic training (--critic_sft). Per draft, always a depth-2 chain:

        draft -> [the policy's own critique] -> depth-1 image

    and both images are labelled with the judge's critique, the cross-entropy target of the critic
    (``KIND_SUP`` tokens after ``<prefix><image><im_end>\nSelf-reflect:``, the layout the critic
    sees at every depth in "mdp" context):

      * passes every question (>= --oracle_fail_threshold)            -> NO_ISSUE_CRITIQUE ("looks good")
      * fails something, and refining it under the oracle critique lowers the score: mean gain of
        --sft_test_refines refinements below -(--sft_hurt_margin)     -> NO_ISSUE_CRITIQUE
      * otherwise                                                     -> the oracle critique

    The chain's own step uses the policy's critique so that depth-1 images are the ones the
    deployed loop produces: greedy first; if it says "looks good" on a draft that fails something it
    is re-sampled (up to --refine_resample_tries), then the oracle critique is used. A draft that
    passes everything ends its chain.

    Returns (training nodes, stat sums). Training nodes: the label rows (critique targets), and as KL
    anchors of the image pathway (advantage 0) every draft, every depth-1 image and the first
    --sft_anchor_refines test refinements of each labelled image.

    ``epoch`` (of this rank's prompt stream) picks the cached draft of a prompt (--depth0_cache).
    """
    was_training = model.training
    model.eval()
    try:
        with rollout.sampling_context:
            return _sft_critic_rollout(model, rollout, prompts, reward, args, epoch)
    finally:
        if was_training:
            model.train()


def _fails(n: Node, thr: float) -> bool:
    return not all(q >= thr for q in n.per_question)


def _oracle_text(n: Node, prompts, thr: float) -> str:
    p = prompts[n.prompt_idx]
    return oracle_critique(p["vqa_list"], p["skills"], n.per_question, thr)


def _refine(model, ro: TreeRollout, parents, texts, source):
    """One refined image per (parent, critique text); the critique is spliced untrained."""
    kids = []
    for n, t in zip(parents, texts):
        base_seq, _ = ro._state(n)
        seq = base_seq + ro.reflect_splice + ro._encode(" " + t) + ro.image_splice
        kids.append(Node(prompt_idx=n.prompt_idx, round=n.round + 1, parent=n, first_born=False,
                         seq=seq, kinds=[KIND_NONE] * len(seq), seg_start=len(seq),
                         teacher_forced=True, reflection=t, critique_source=source))
    if kids:
        for c, img in zip(kids, ro._sample_images(model, [c.seq for c in kids])):
            c.seq.extend(img)
            c.kinds.extend([KIND_IMG] * len(img))
            c.codes = [t - ro.img_start for t in img]
    return kids


def _make_roots(ro: TreeRollout, prompts, drafts: int) -> List[Node]:
    roots = []
    for p_idx, p in enumerate(prompts):
        prefix = ro.make_prefix(p["prompt"])
        for g in range(drafts):
            roots.append(Node(prompt_idx=p_idx, round=0, parent=None, first_born=(g == 0),
                              seq=list(prefix), kinds=[KIND_NONE] * len(prefix), seg_start=len(prefix)))
    return roots


def _set_image(n: Node, ro: TreeRollout, img_tokens: List[int]):
    n.seq.extend(img_tokens)
    n.kinds.extend([KIND_IMG] * len(img_tokens))
    n.codes = [t - ro.img_start for t in img_tokens]


def _oracle_tests(model, ro: TreeRollout, nodes, prompts, thr: float, R: int):
    """R refinements of every node under its oracle critique (the "does refining help" test)."""
    return _refine(model, ro, [n for n in nodes for _ in range(R)],
                   [_oracle_text(n, prompts, thr) for n in nodes for _ in range(R)], "oracle")


class _AsyncScore:
    """score_nodes on a background thread (--overlap_scoring); ``wait()`` joins it. Inline otherwise."""

    _pool = None

    def __init__(self, nodes, prompts, reward, overlap: bool):
        self.fut = None
        if overlap and nodes:
            from concurrent.futures import ThreadPoolExecutor
            if _AsyncScore._pool is None:
                _AsyncScore._pool = ThreadPoolExecutor(max_workers=1)
            self.fut = _AsyncScore._pool.submit(score_nodes, nodes, prompts, reward)
        else:
            score_nodes(nodes, prompts, reward)

    def wait(self):
        if self.fut is not None:
            self.fut.result()


class Depth0Cache:
    """Drafts, their scores and their test refinements' scores, from precompute_depth0.py.

    Records are keyed by ``prompt_key`` (prompt text + questions). A prompt with K cached drafts
    uses draft ``(epoch + j) % K`` in epoch ``epoch`` (j: a per-prompt offset), so a resumed job
    makes the same choice. The cache must have been built with this run's judge settings:
    --oracle_fail_threshold (it picks the oracle critique the tests refine under),
    --reward_scorings, and at least --sft_test_refines tests per failing draft.
    """

    def __init__(self, path: str, args):
        import glob
        import gzip
        with open(os.path.join(path, "meta.json")) as f:
            self.meta = json.load(f)
        m = self.meta
        assert abs(m["oracle_fail_threshold"] - args.oracle_fail_threshold) < 1e-9, \
            f"depth0 cache built with oracle_fail_threshold {m['oracle_fail_threshold']}"
        assert m["reward_scorings"] == args.reward_scorings, \
            f"depth0 cache built with reward_scorings {m['reward_scorings']}"
        assert m["sft_test_refines"] >= args.sft_test_refines, \
            f"depth0 cache has {m['sft_test_refines']} tests per draft, the run needs {args.sft_test_refines}"
        self.R = args.sft_test_refines
        self.records: Dict[str, List[dict]] = {}
        for fn in sorted(glob.glob(os.path.join(path, "shard_*.jsonl.gz"))):
            with gzip.open(fn, "rt") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:   # a shard cut short by a time limit
                        break
                    self.records.setdefault(r["key"], []).append(r)
        for recs in self.records.values():
            recs.sort(key=lambda r: r["draft"])
        rank0_print(f"depth0 cache {path}: {sum(len(v) for v in self.records.values())} drafts "
                    f"of {len(self.records)} prompts")

    def get(self, p: Dict, epoch: int) -> Optional[dict]:
        recs = self.records.get(prompt_key(p))
        if not recs:
            return None
        j = int(prompt_key(p)[:8], 16)
        return recs[(epoch + j) % len(recs)]


def prompt_key(p: Dict) -> str:
    import hashlib
    blob = json.dumps([p["prompt"], [list(qa) for qa in p["vqa_list"]]], ensure_ascii=False)
    return hashlib.sha1(blob.encode()).hexdigest()[:20]


class _CachedTest:
    """A test refinement known only by its score (from a Depth0Cache)."""

    def __init__(self, am: float):
        self.am = am


def _sft_critic_rollout(model, ro: TreeRollout, prompts, reward, args, epoch: int = 0):
    from llava.train.rl.oracle_critique import NO_ISSUE_CRITIQUE
    from llava.train.rl.grpo import KIND_SUP
    thr, R = args.oracle_fail_threshold, args.sft_test_refines
    overlap = getattr(args, "overlap_scoring", False)
    cache: Optional[Depth0Cache] = getattr(args, "depth0_cache_obj", None)
    stats = {k: 0.0 for k in SFT_STAT_KEYS}

    # Seconds per phase on this rank (time/roll_*): image sampling, critique sampling, and the wait for
    # scores that nothing overlapped. Generation ends in .tolist(), so the host clock covers the GPU.
    def timed(key, fn, *a):
        t0 = time.time()
        out = fn(*a)
        stats[key] += time.time() - t0
        return out
    sample_images = lambda rows: timed("t_img", ro._sample_images, model, rows)   # noqa: E731

    def fails(n):
        return _fails(n, thr)

    def oracle_text(n):
        return _oracle_text(n, prompts, thr)

    def critic_texts(nodes, sample):
        if not nodes:
            return []
        saved = ro.cfg.reflect_sample
        ro.cfg.reflect_sample = sample
        try:
            rows = [ro._state(n)[0] + ro.reflect_splice for n in nodes]
            return [ro.tok.decode(r, skip_special_tokens=True).strip()
                    for r in timed("t_critic", ro._sample_reflections, model, rows)]
        finally:
            ro.cfg.reflect_sample = saved

    def says_stop(text):
        return LOOKS_GOOD_RE.search(text) is not None

    im_end_id = ro.tok.convert_tokens_to_ids("<|im_end|>")
    assert im_end_id is not None and im_end_id != ro.tok.unk_token_id, "tokenizer has no <|im_end|>"

    def label_node(n, text):
        """The target ends where the critic should stop, as in its SFT data: a critique is followed by
        "\\n<im_start>" (the start of the next image; <im_start> is a stop token of the deployed loop),
        a "looks good" closes the turn with <|im_end|>. The critique and its "\\n" are encoded
        together, as the SFT text was."""
        base_seq, _ = ro._state(n)
        head = base_seq + ro.reflect_splice
        if text == NO_ISSUE_CRITIQUE:
            ids = ro._encode(" " + text) + [im_end_id]
        else:
            ids = ro._encode(" " + text + "\n") + [ro.im_start_tok]
        p = prompts[n.prompt_idx]
        return Node(prompt_idx=n.prompt_idx, round=n.round + 1, parent=n, first_born=False,
                    seq=head + ids, kinds=[KIND_NONE] * len(head) + [KIND_SUP] * len(ids),
                    seg_start=len(head), teacher_forced=True, reflection=text, critique_source="label",
                    sup_cls=target_classes(ro.tok, text, ids, p["vqa_list"], p["skills"], n.per_question, thr))

    def label_level(nodes, tests_of, greedy, d):
        """Label every image of one depth; returns the label rows and the anchor refinements."""
        out, anchors = [], []
        for n, g in zip(nodes, greedy):
            tests = tests_of.get(id(n), [])
            kind = "pass"
            if fails(n):
                gain = sum(t.am for t in tests) / len(tests) - n.am
                stats[f"fail_{d}"] += 1
                stats[f"oracle_gain_{d}"] += gain
                kind = "hurt" if gain < -args.sft_hurt_margin else "critique"
            text = oracle_text(n) if kind == "critique" else NO_ISSUE_CRITIQUE
            lab = label_node(n, text)
            out.append(lab)
            anchors.extend(tests[:args.sft_anchor_refines])
            stop = says_stop(g)
            stats[f"n_{d}"] += 1
            stats[f"{kind}_{d}"] += 1
            stats[f"critic_stop_{d}"] += stop
            stats[f"stop_on_{'critique' if kind == 'critique' else 'stop'}_{d}"] += stop
            stats["target_tokens"] += len(lab.seq) - lab.seg_start
        return out, anchors

    tests_of: Dict[int, List] = {}

    # Depth 0: drafts, scored, and the greedy critic's verdict on each. Cached drafts come with their
    # scores and their test refinements' scores (--depth0_cache).
    roots = _make_roots(ro, prompts, ro.cfg.branch[0])
    cached = set()
    if cache is not None:
        assert args.base_images, "--depth0_cache needs --base_images"
        for n in roots:
            rec = cache.get(prompts[n.prompt_idx], epoch)
            if rec is None or not n.first_born:   # one cached draft per prompt
                continue
            _set_image(n, ro, [ro.img_start + c for c in rec["codes"]])
            n.per_question = list(rec["per_question"])
            n.am = sum(n.per_question) / len(n.per_question)
            n.gm = geometric_mean(n.per_question)
            if fails(n):
                tests_of[id(n)] = [_CachedTest(a) for a in rec["tests_am"][:R]]
            cached.add(id(n))
    fresh = [n for n in roots if id(n) not in cached]
    for n, img in zip(fresh, sample_images([n.seq for n in fresh]) if fresh else []):
        _set_image(n, ro, img)
    job = timed("t_score_wait", _AsyncScore, fresh, prompts, reward, overlap)
    greedy0 = critic_texts(roots, sample=False)   # needs no score
    timed("t_score_wait", job.wait)

    # The chain's own step, for the drafts that fail something: the policy's critique (greedy,
    # re-sampled away from "looks good", then the oracle critique).
    live = [(n, g) for n, g in zip(roots, greedy0) if fails(n)]
    chain_text = {id(n): (g if g and not says_stop(g) else None) for n, g in live}
    pending = [n for n, _ in live if chain_text[id(n)] is None]
    resampled = {id(n) for n in pending}
    for _ in range(args.refine_resample_tries):
        if not pending:
            break
        for n, t in zip(pending, critic_texts(pending, sample=True)):
            if t and not says_stop(t):
                chain_text[id(n)] = t
        pending = [n for n in pending if chain_text[id(n)] is None]
    fallback = {id(n) for n in pending}
    stats["chain_resampled"] += len(resampled) - len(fallback)
    stats["chain_fallback"] += len(fallback)
    failing0 = [n for n, _ in live]
    t0 = time.time()
    depth1 = _refine(model, ro, failing0, [chain_text[id(n)] or oracle_text(n) for n in failing0], "policy")
    for c in depth1:
        if id(c.parent) in fallback:
            c.critique_source, c.critique_fallback = "oracle", True
    # Test refinements of the failing (uncached) drafts under the oracle critique.
    tests0 = _oracle_tests(model, ro, [n for n in failing0 if id(n) not in cached], prompts, thr, R)
    stats["t_img"] += time.time() - t0
    job = timed("t_score_wait", _AsyncScore, depth1 + tests0, prompts, reward, overlap)
    greedy1 = critic_texts(depth1, sample=False)   # needs no score
    timed("t_score_wait", job.wait)
    for t in tests0:
        tests_of.setdefault(id(t.parent), []).append(t)
    labels0, anchors0 = label_level(roots, tests_of, greedy0, 0)

    # Depth 1: the same for the chain's depth-1 images.
    failing1 = [n for n in depth1 if fails(n)]
    tests1 = timed("t_img", _oracle_tests, model, ro, failing1, prompts, thr, R)
    timed("t_score_wait", score_nodes, tests1, prompts, reward)
    for t in tests1:
        tests_of.setdefault(id(t.parent), []).append(t)
    labels1, anchors1 = label_level(depth1, tests_of, greedy1, 1)

    n_cached_tests = sum(len(tests_of.get(i, [])) for i in cached)
    stats["am_0"] += sum(n.am for n in roots)
    stats["am_1"] += sum(n.am for n in depth1)
    stats["delta_am_1"] += sum(n.am - n.parent.am for n in depth1)
    stats["images"] += len(fresh) + len(depth1) + len(tests0) + len(tests1)
    stats["images_cached"] += len(cached) + n_cached_tests
    if args.base_images:
        # The base model drew every image: nothing to anchor, only the critique targets train.
        return labels0 + labels1, stats
    return roots + depth1 + anchors0 + anchors1 + labels0 + labels1, stats


def sft_critic_metrics(s: Dict[str, float]) -> Dict[str, float]:
    """Stat sums (all ranks) -> train/ metrics. d = 0: drafts, d = 1: depth-1 images."""
    m = {"train/target_tokens": s["target_tokens"], "train/images": s["images"],
         "train/images_cached": s["images_cached"]}
    for d in (0, 1):
        n = max(s[f"n_{d}"], 1.0)
        stop_lab = s[f"pass_{d}"] + s[f"hurt_{d}"]
        m[f"train/sft_states_{d}"] = s[f"n_{d}"]
        m[f"train/am_{d}"] = s[f"am_{d}"] / n
        m[f"train/label_pass_{d}"] = s[f"pass_{d}"] / n                 # label "looks good": passes everything
        m[f"train/label_hurt_{d}"] = s[f"hurt_{d}"] / n                 # label "looks good": refining lowers the score
        m[f"train/label_critique_{d}"] = s[f"critique_{d}"] / n         # label = the oracle critique
        m[f"train/oracle_gain_{d}"] = s[f"oracle_gain_{d}"] / max(s[f"fail_{d}"], 1.0)   # mean gain of the test refinements
        m[f"train/critic_stop_{d}"] = s[f"critic_stop_{d}"] / n         # greedy critic says "looks good"
        m[f"train/critic_stop_when_label_stop_{d}"] = s[f"stop_on_stop_{d}"] / max(stop_lab, 1.0)        # want 1
        m[f"train/critic_stop_when_label_critique_{d}"] = s[f"stop_on_critique_{d}"] / max(s[f"critique_{d}"], 1.0)   # want 0
    m["train/delta_am_1"] = s["delta_am_1"] / max(s["n_1"], 1.0)
    ws = dist.get_world_size() if dist.is_initialized() else 1
    for k in ("t_img", "t_critic", "t_score_wait"):   # mean over ranks
        m[f"time/roll_{k[2:]}"] = s[k] / ws        # gain of the chain's own step (policy critique)
    m["train/chain_resampled"] = s["chain_resampled"] / max(s["fail_0"], 1.0)
    m["train/chain_fallback"] = s["chain_fallback"] / max(s["fail_0"], 1.0)
    return m


def token_kl_scale(kl_scale: torch.Tensor, kinds: torch.Tensor, args) -> torch.Tensor:
    """Per-token multiplier of ``kl_coef``: the rows' own scale (frozen rounds),
    times ``kl_coef_img / kl_coef`` on the image tokens (--kl_coef_img)."""
    if getattr(args, "kl_coef_img", None) is None:
        return kl_scale
    return torch.where(kinds == KIND_IMG, kl_scale * (args.kl_coef_img / args.kl_coef), kl_scale)


def train_on_tree(model, rollout: TreeRollout, batch: Optional[RolloutBatch], args, gcfg: GRPOConfig,
                  optimizer, scheduler, device, nodes: Optional[List[Node]] = None) -> Dict[str, float]:
    """``nodes``: the training nodes themselves (--critic_sft), instead of those of ``batch``."""
    img_start, img_end = rollout.img_start, rollout.img_end
    leaves = sorted(nodes if nodes is not None else rollout.training_nodes(batch), key=lambda n: len(n.seq))
    if not args.train_images:
        # Only critique tokens train, and a critique's followers carry it as
        # KIND_NONE: their rows would run a full forward for an empty loss.
        leaves = [n for n in leaves if n.critique_leader]
    micro = [leaves[i:i + args.train_micro_batch] for i in range(0, len(leaves), args.train_micro_batch)]
    rows = [rollout.build_training_rows(m, args.reflect_token_weight, args.train_drafts,
                                        args.train_images, args.image_adv_scale,
                                        args.critique_anchor_weight) for m in micro]
    # Supervised critique targets (KIND_SUP, --critic_sft) are averaged over their own weight, so the
    # cross-entropy per target token does not shrink with the number of image tokens in the step;
    # every other trained token (policy gradient + KL) is averaged over the rest of the weight.
    w_total = float(sum(r["weight"].sum() for r in rows))
    w_sup = float(sum((r["weight"] * (r["pos_kind"] == KIND_SUP)).sum() for r in rows))
    denom = max(w_total - w_sup, 1.0)
    sup_denom = max(w_sup, 1.0)
    metric_denom = max(w_total, 1.0)
    n_tokens = int(sum(r["train_mask"].sum() for r in rows))
    # --critic_sft: class of every supervised target token (sup_classes.py), -1 elsewhere; row i of a
    # micro-batch is its i-th node. Logging only (ce_<class>).
    cls_maps = []
    for m, r in zip(micro, rows):
        cm = torch.full(r["input_ids"].shape, -1, dtype=torch.long)
        for i, n in enumerate(m):
            if n.sup_cls:
                cm[i, n.seg_start:n.seg_start + len(n.sup_cls)] = torch.tensor(n.sup_cls, dtype=torch.long)
        cls_maps.append(cm)
    cls_sum, cls_n, sup_n = [0.0] * len(SUP_CLASSES), [0] * len(SUP_CLASSES), 0

    # Reference log-probs (adapters off) are fixed for the whole step.
    model.eval()
    ref_logps = []
    with torch.no_grad(), model.disable_adapter():
        for r in rows:
            ref_logps.append(masked_token_logprobs(
                model, r["input_ids"].to(device), r["attention_mask"].to(device),
                r["train_mask"].to(device), r["pos_kind"].to(device), img_start, img_end))

    model.train()
    old_logps = [None] * len(rows)
    agg: Dict[str, float] = {}
    for epoch in range(args.num_ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        agg = {}
        for i, r in enumerate(rows):
            ids = r["input_ids"].to(device)
            am = r["attention_mask"].to(device)
            tm = r["train_mask"].to(device)
            pk = r["pos_kind"].to(device)
            logp = masked_token_logprobs(model, ids, am, tm, pk, img_start, img_end)
            if old_logps[i] is None:
                old_logps[i] = logp.detach()
            sel = tm[:, 1:]
            adv = r["adv"].to(device)[:, 1:][sel]
            weight = r["weight"].to(device)[:, 1:][sel]
            kinds = pk[:, 1:][sel]
            if epoch == 0 and nodes is not None:
                # Cross-entropy per class before this step's update.
                cs = cls_maps[i].to(device)[:, 1:][sel]
                nll = -old_logps[i].float()
                sup_n += int((kinds == KIND_SUP).sum())
                for c in range(len(SUP_CLASSES)):
                    mk = cs == c
                    k = int(mk.sum())
                    if k:
                        cls_sum[c] += float(nll[mk].sum())
                        cls_n[c] += k
            loss, metrics = grpo_loss(logp, old_logps[i], ref_logps[i], adv, weight, kinds, denom, gcfg,
                                      kl_scale=token_kl_scale(r["kl_scale"].to(device)[:, 1:][sel], kinds, args),
                                      rounds=r["round"].to(device)[:, 1:][sel],
                                      num_rounds=rollout.cfg.num_rounds, sup_denom=sup_denom)
            loss.backward()
            w = float(weight.sum())
            for k, v in metrics.items():
                agg[k] = agg.get(k, 0.0) + v * w
            agg["loss"] = agg.get("loss", 0.0) + float(loss)
        # Average LoRA grads across ranks.
        params = [p for p in model.parameters() if p.requires_grad]
        if dist.is_initialized():
            ws = dist.get_world_size()
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(ws)
        gnorm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
        optimizer.step()
        scheduler.step()
        agg["grad_norm"] = float(gnorm)
    optimizer.zero_grad(set_to_none=True)
    for k in list(agg):
        if k not in ("loss", "grad_norm"):
            agg[k] /= metric_denom
    # Mean KL of each round's image tokens (kl_r0 = drafts): how far that round
    # has moved from the reference. 0 when the step has no token of the round.
    for r in range(rollout.cfg.num_rounds + 1):
        part, w = agg.pop(f"kl_r{r}_part", 0.0), agg.pop(f"w_r{r}_part", 0.0)
        agg[f"kl_r{r}"] = part / w if w > 0 else 0.0
    # Supervised critique targets (--critic_sft): mean cross-entropy / KL per target token.
    w_sup = agg.pop("w_sup_part", 0.0)
    ce, kl_sup = agg.pop("ce_sup_part", 0.0), agg.pop("kl_sup_part", 0.0)
    agg["ce_sup"] = ce / w_sup if w_sup > 0 else 0.0
    agg["kl_sup"] = kl_sup / w_sup if w_sup > 0 else 0.0
    if nodes is not None:
        # Sums, not means: the ranks' sums are averaged and sup_class_metrics takes the ratios.
        for c, name in enumerate(SUP_CLASSES):
            agg[f"supcls_sum_{name}"] = cls_sum[c]
            agg[f"supcls_n_{name}"] = float(cls_n[c])
        agg["supcls_n_all"] = float(sup_n)
    agg["train_tokens"] = n_tokens
    return agg


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_validation(model, rollout: TreeRollout, reward, val_rows, args, device, step, decoder=None,
                   critique_fn=None, prefix: str = "val/", sample_critic: bool = False):
    """Greedy-critic validation of the loop as deployed; with ``critique_fn``
    (oracle critiques) it measures the refiner alone, under ``prefix``; with
    ``sample_critic`` the policy critic is sampled as in training (one
    sample per draft) instead of decoded greedily."""
    if not val_rows:
        return {}
    torch.manual_seed(args.seed * 7919 + 17)
    branch = args.eval_branch_list or [1] * len(rollout.cfg.branch)
    num_rounds = len(branch) - 1
    saved = (rollout.cfg.reflect_sample, rollout.cfg.min_refines, rollout.cfg.images_per_critique)
    rollout.cfg.reflect_sample = sample_critic   # greedy reflection by default, like the eval script
    rollout.cfg.min_refines = 0          # the policy decides when to stop, as in eval
    rollout.cfg.images_per_critique = 1  # one image per critique: a chain, as in eval
    sums: Dict[str, float] = {}
    samples = []
    bs = max(args.gen_batch_size, 1)
    for start in range(0, len(val_rows), bs):
        batch = rollout.run(model, val_rows[start:start + bs], branch=branch, critique_fn=critique_fn)
        score_tree(batch, reward, args.draft_reward, args.stop_penalty, args.stop_threshold,
                   args.oracle_fail_threshold, args.break_weight,
                   stop_reward=args.stop_reward, critique_break_weight=args.critique_break_weight)
        for k, v in tree_stats(batch, prefix, num_rounds, args.oracle_fail_threshold).items():
            sums[k] = sums.get(k, 0.0) + v
        if decoder is not None and is_main() and len(samples) < args.log_images:
            for leaf in batch.leaves[:args.log_images - len(samples)]:
                samples.append((leaf, batch.prompts[leaf.prompt_idx]["prompt"]))
    rollout.cfg.reflect_sample, rollout.cfg.min_refines, rollout.cfg.images_per_critique = saved
    sums = reduce_sum(sums, device)
    out = finalize_stats(sums, prefix)
    if decoder is not None and is_main() and samples:
        out[f"{prefix}images"] = decoder.wandb_images([l for l, _ in samples],
                                                      prompts=[p for _, p in samples])
    return out


class ImageDecoder:
    """Decodes image codes to pixels, for the pixel reward and/or wandb logging."""

    def __init__(self, args, device):
        from tok.mm_autoencoder import MMAutoEncoder
        self.tok = MMAutoEncoder(
            ar_path=args.ar_path, encoder_path=args.encoder_path, decoder_path=args.decoder_path,
            encoder_args={"input_type": "rec", "teacher": args.siglip2_path}, decoder_args={},
        ).eval().to(dtype=torch.bfloat16, device=device)
        self.tok.ar_model.cls_token_num = args.gen_seq_len
        self.tok.encoder.pool_scale = args.scale + 1
        self.device = device
        self.cfg_scale = args.cfg_scale
        self.decode_batch = max(1, args.reward_decode_batch)
        if getattr(args, "fast_detok", False):
            from llava.train.rl.fast_detok import attach_fast_detok
            attach_fast_detok(self.tok)
        # --overlap_scoring decodes on a background thread while the policy samples: a stream of
        # its own lets the two run on the GPU at the same time.
        self.stream = torch.cuda.Stream(device=device) if getattr(args, "overlap_scoring", False) else None

    @torch.inference_mode()
    def decode_pils(self, codes_list):
        """list of equal-length code lists -> list of PIL images."""
        from PIL import Image
        import contextlib
        out = []
        on_thread = self.stream is not None and threading.current_thread() is not threading.main_thread()
        with (torch.cuda.stream(self.stream) if on_thread else contextlib.nullcontext()):
            for start in range(0, len(codes_list), self.decode_batch):
                chunk = codes_list[start:start + self.decode_batch]
                codes = torch.tensor([list(c) for c in chunk], dtype=torch.long, device=self.device)
                imgs = self.tok.decode_from_encoder_indices(codes, {"cfg_scale": self.cfg_scale})
                out.extend(Image.fromarray(im.numpy()) for im in imgs)   # .cpu() in post_process syncs
        return out

    @torch.inference_mode()
    def wandb_images(self, leaves: List[Node], prompts: Optional[List[str]] = None):
        import wandb
        from PIL import Image
        out = []
        for idx, leaf in enumerate(leaves):
            chain = leaf.ancestors()
            pils = self.decode_pils([n.codes for n in chain])
            w, h = pils[0].size
            canvas = Image.new("RGB", (w * len(pils), h))
            for i, im in enumerate(pils):
                canvas.paste(im, (i * w, 0))
            caption = " | ".join(
                ([f"prompt: {prompts[idx]}"] if prompts else []) +
                [f"AM0={chain[0].am:.2f}"] +
                [f"r{n.round}: {n.reflection} -> AM={n.am:.2f}" for n in chain[1:]])
            out.append(wandb.Image(canvas, caption=caption))
        return out


# ---------------------------------------------------------------------------
# Reward construction
# ---------------------------------------------------------------------------

def build_latent_reward(args, model, base, tokenizer, image_start_id,
                        num_image_tokens, device) -> TarLatentVQAReward:
    """Reward that answers the VQA questions on the image *tokens* with a Tar LM."""
    if args.reward_model_name_or_path:
        # Separate frozen reward model: one extra bf16 copy of the weights per GPU.
        reward_tokenizer = AutoTokenizer.from_pretrained(args.reward_model_name_or_path)
        if reward_tokenizer.pad_token is None:
            reward_tokenizer.pad_token = reward_tokenizer.eos_token
        reward_model = Qwen2ForCausalLM.from_pretrained(
            args.reward_model_name_or_path, torch_dtype=torch.bfloat16,
            attn_implementation=args.attn_implementation).to(device).eval()
        reward_model.config.use_cache = False
        for rp in reward_model.parameters():
            rp.requires_grad_(False)
        reward_image_start_id = reward_tokenizer.convert_tokens_to_ids("<I0>")
        assert reward_image_start_id is not None and \
            reward_image_start_id != reward_tokenizer.unk_token_id, \
            "reward model tokenizer has no <I0> image vocab"
        n_reward_image_tokens = sum(1 for t in reward_tokenizer.get_vocab()
                                    if t.startswith("<I") and t[2:-1].isdigit())
        assert n_reward_image_tokens == num_image_tokens, (
            f"image vocab mismatch: policy {num_image_tokens} vs "
            f"reward {n_reward_image_tokens}")
        rank0_print(f"reward model: {args.reward_model_name_or_path} "
                    f"(image start={reward_image_start_id})")
        reward_lm_head = reward_model.lm_head

        def forward_hidden(input_ids, attention_mask):
            return reward_model.model(input_ids=input_ids, attention_mask=attention_mask,
                                      use_cache=False, return_dict=True).last_hidden_state
    else:
        reward_tokenizer = tokenizer
        reward_image_start_id = image_start_id
        reward_lm_head = base.lm_head

        def forward_hidden(input_ids, attention_mask):
            with model.disable_adapter():
                return base.model(input_ids=input_ids, attention_mask=attention_mask,
                                  use_cache=False, return_dict=True).last_hidden_state

    return TarLatentVQAReward(
        reward_tokenizer, forward_hidden, reward_lm_head, device,
        RewardConfig(batch_size=args.reward_batch_size, answer_suffix=args.answer_suffix,
                     scale=args.scale, alpha=args.alpha),
        reward_image_start_id)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import faulthandler
    import signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)   # `kill -USR1 <pid>`: every thread's stack
    args = parse_args()
    branch = [int(x) for x in args.branch.split(",") if x.strip()]
    assert len(branch) >= 1 and all(b >= 1 for b in branch), "--branch must be positive ints"
    if branch[0] < 2:
        rank0_print("WARNING: branch[0] < 2 gives zero advantage for every draft.")
    args.eval_branch_list = None
    if args.eval_branch:
        eb = [int(x) for x in args.eval_branch.split(",") if x.strip()]
        assert len(eb) >= 1 and all(b >= 1 for b in eb), "--eval_branch must be positive ints"
        args.eval_branch_list = eb
    rank0_print(f"branch: train={branch} eval={args.eval_branch_list or [1] * len(branch)}")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1:
        dist.init_process_group("nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    image_start_id = tokenizer.convert_tokens_to_ids("<I0>")
    num_image_tokens = sum(1 for t in tokenizer.get_vocab() if t.startswith("<I") and t[2:-1].isdigit())
    rank0_print(f"image vocab: start={image_start_id} n={num_image_tokens}")

    resume_dir = latest_checkpoint(args.output_dir) if args.resume else None
    model = load_policy(args, device, adapter_dir=resume_dir or args.init_adapter)
    if resume_dir is None and args.init_adapter:
        rank0_print(f"Initialised adapter from {args.init_adapter} (fresh optimizer, step 0)")

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay,
                                  betas=(0.9, 0.999), eps=1e-8)
    total_updates = args.max_steps * args.num_ppo_epochs
    warmup_updates = int(args.warmup_ratio * total_updates)
    if args.lr_scheduler_type == "constant":
        scheduler = get_constant_schedule_with_warmup(optimizer, warmup_updates)
    else:
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_updates, total_updates)
    start_step = 0
    if resume_dir is not None:
        optimizer.load_state_dict(torch.load(os.path.join(resume_dir, "optimizer.pt"), map_location=device))
        scheduler.load_state_dict(torch.load(os.path.join(resume_dir, "scheduler.pt")))
        with open(os.path.join(resume_dir, "state.json")) as f:
            start_step = int(json.load(f)["step"])
        rank0_print(f"Resumed from {resume_dir} at step {start_step}")

    rcfg = RolloutConfig(
        branch=branch, scale=args.scale, gen_seq_len=args.gen_seq_len,
        img_temperature=args.img_temperature, img_top_k=args.img_top_k, img_top_p=args.img_top_p,
        reflect_tokens=args.reflect_tokens, reflect_sample=True,
        reflect_temperature=args.reflect_temperature, reflect_top_k=args.reflect_top_k,
        reflect_top_p=args.reflect_top_p, gen_batch_size=args.gen_batch_size,
        min_refines=args.min_refines, refine_resample_tries=args.refine_resample_tries,
        images_per_critique=args.images_per_critique,
        anchor_critiques=args.anchor_critiques,
        context_mode=args.context_mode, chain_siblings=args.chain_siblings,
        base_images=args.base_images,
        chain_round_weights=([float(x) for x in args.chain_round_weights.split(",")]
                             if args.chain_round_weights else None))
    args.adv_rounds = ({int(x) for x in args.adv_rounds.split(",")} if args.adv_rounds else None)
    assert args.adv_rounds is None or args.adv_rounds <= set(range(len(branch))), \
        f"--adv_rounds {sorted(args.adv_rounds)} must be rounds of --branch (0..{len(branch) - 1})"
    assert args.chain_siblings == 0 or len(branch) >= 2, "--chain_siblings needs len(--branch) >= 2"
    # Chain mode with frozen critiques (oracle | hybrid): --chain_siblings images share one critique at
    # the branch round. With --critique_source policy: --chain_siblings sampled critiques at the branch
    # round, each with --images_per_critique images (critic training at every depth).
    assert args.chain_siblings == 0 or args.critique_source == "policy" or args.images_per_critique == 1, \
        "--chain_siblings with frozen critiques needs --images_per_critique 1"
    assert args.images_per_critique >= 1
    assert args.kl_coef_img is None or (args.kl_coef > 0 and args.kl_coef_img >= 0), \
        "--kl_coef_img needs --kl_coef > 0 (it is applied as a multiple of --kl_coef)"
    assert not args.anchor_critiques or args.critique_source != "policy", \
        "--anchor_critiques needs frozen critiques (--critique_source oracle | hybrid)"
    assert args.images_per_critique == 1 or args.critique_source == "policy", \
        "--images_per_critique > 1 needs sampled critiques (--critique_source policy)"
    assert not args.base_images or args.critic_sft, \
        "--base_images needs --critic_sft (the GRPO modes train the image tokens the adapter sampled)"
    rollout = TreeRollout(tokenizer, rcfg, image_start_id, num_image_tokens, device)
    if args.fast_sampler:
        from llava.train.rl.fast_sampler import attach_fast_sampler
        attach_fast_sampler(rollout, model)
        rank0_print("fast_sampler: CUDA-graph decoding for images and critiques")
    args.depth0_cache_obj = None
    if args.depth0_cache:
        assert args.critic_sft and args.base_images, "--depth0_cache needs --critic_sft --base_images"
        args.depth0_cache_obj = Depth0Cache(args.depth0_cache, args)
    if args.base_images and args.merged_rollout:
        rank0_print("--merged_rollout disabled: --base_images samples images with the adapter off, "
                    "which peft would unmerge on the fly.")
        args.merged_rollout = False
    if args.merged_rollout:
        if args.reward_kind != "pixel":
            rank0_print("--merged_rollout disabled: the latent reward runs the policy with "
                        "adapters off inside the rollout, which peft would unmerge on the fly.")
        else:
            rollout.sampling_context = MergedLoRA(model)
    if len(branch) > 1 and args.min_refines > branch[1]:
        rank0_print(f"WARNING: --min_refines {args.min_refines} > branch[1] {branch[1]}; "
                    f"every child is forced to refine.")
    rank0_print(f"reward: draft_reward={args.draft_reward} stop_penalty={args.stop_penalty} "
                f"stop_threshold={args.stop_threshold} min_refines={args.min_refines} "
                f"critique_source={args.critique_source} "
                f"images_per_critique={args.images_per_critique} "
                f"hybrid_oracle_frac={args.hybrid_oracle_frac} break_weight={args.break_weight} "
                f"critique_break_weight={args.critique_break_weight} stop_reward={args.stop_reward} "
                f"fail_threshold={args.oracle_fail_threshold} "
                f"anchor_critiques={args.anchor_critiques} "
                f"critique_anchor_weight={args.critique_anchor_weight} "
                f"kl_ratio_max={args.kl_ratio_max} "
                f"kl_coef={args.kl_coef} kl_coef_img={args.kl_coef if args.kl_coef_img is None else args.kl_coef_img} "
                f"context_mode={args.context_mode} chain_siblings={args.chain_siblings} "
                f"chain_round_weights={args.chain_round_weights} "
                f"adv_rounds={sorted(args.adv_rounds) if args.adv_rounds else 'all'} "
                f"frozen_kl_coef={args.frozen_kl_coef}")

    base = model.get_base_model()

    # The visual de-tokenizer: on every rank for the pixel reward (it scores
    # decoded PNGs), on rank 0 for decoded-image logging. One instance serves both.
    decoder = None
    if args.reward_kind == "pixel" or (args.log_images > 0 and is_main()):
        assert args.ar_path and args.encoder_path and args.decoder_path, \
            "--reward_kind pixel / --log_images need the de-tokenizer paths"
        decoder = ImageDecoder(args, device)

    if args.reward_kind == "pixel":
        assert args.reward_server_url, "--reward_kind pixel needs --reward_server_url"
        assert not args.reward_model_name_or_path, (
            "--reward_kind pixel scores with the served judge; "
            "--reward_model_name_or_path only applies to the latent reward")
        reward = PixelVQAReward(
            decoder.decode_pils, args.reward_server_url,
            RewardConfig(batch_size=args.reward_batch_size, answer_suffix=args.answer_suffix,
                         scale=args.scale, alpha=args.alpha),
            images_per_request=args.reward_images_per_request,
            decode_chunk=args.reward_decode_batch)
        info = reward.health()      # fail fast (per rank) if the judge is not up
        rank0_print(f"pixel reward judge: {info.get('model')} at {args.reward_server_url} "
                    f"(answer_suffix={info.get('answer_suffix')})")
    else:
        reward = build_latent_reward(args, model, base, tokenizer, image_start_id,
                                     num_image_tokens, device)
    # Training rollouts may score every image several times (--reward_scorings);
    # validation keeps ``reward`` (one scoring). The latent reward is deterministic.
    assert args.reward_scorings >= 1, "--reward_scorings must be >= 1"
    train_reward = reward
    if args.reward_scorings > 1:
        if args.reward_kind == "pixel":
            train_reward = RepeatedScoringReward(reward, args.reward_scorings)
        else:
            rank0_print("--reward_scorings ignored: the latent reward is deterministic.")
    rank0_print(f"reward scorings per image: training {getattr(train_reward, 'k', 1)}, validation 1")
    gcfg = GRPOConfig(clip_eps=args.clip_eps, kl_coef=args.kl_coef, adv_norm=args.adv_norm,
                      adv_std_floor=args.adv_std_floor,
                      reflect_token_weight=args.reflect_token_weight,
                      kl_ratio_max=args.kl_ratio_max, sup_coef=args.sft_coef)
    if args.critic_sft:
        assert args.context_mode == "mdp" and args.reward_kind == "pixel", \
            "--critic_sft needs --context_mode mdp and --reward_kind pixel"
        assert args.sft_test_refines >= 1 and args.sft_anchor_refines >= 0
        rank0_print(f"critic_sft: base_images={args.base_images} "
                    + ("(adapter off for every sampled image; image rows not trained)" if args.base_images
                       else "(images sampled with the adapter; KL anchor on image rows)"))
        rank0_print(f"critic_sft: sft_coef={args.sft_coef} test_refines={args.sft_test_refines} "
                    f"hurt_margin={args.sft_hurt_margin} anchor_refines={args.sft_anchor_refines} "
                    f"drafts/prompt={branch[0]} fail_threshold={args.oracle_fail_threshold}")

    dataset_seed = args.seed if args.dataset_seed is None else args.dataset_seed
    train_ds = GenEval2PromptDataset(args.data_path, seed=dataset_seed, rank=rank,
                                     world_size=world_size, max_atoms=args.max_atoms)
    # One entry per val set in the YAML, each logged under its own prefix
    # (val_<logname>/). A single set, or the set with logname "val", keeps the
    # plain val/ prefix so it stays comparable with earlier single-set runs.
    val_sets: Dict[str, List[Dict]] = {}
    if args.eval_data_path:
        val_ds = GenEval2PromptDataset(args.eval_data_path, seed=args.seed, rank=rank, world_size=world_size)
        val_sets = val_ds.rank_groups()
        if args.eval_max_prompts:   # per set
            val_sets = {k: v[:max(1, args.eval_max_prompts // world_size)] for k, v in val_sets.items()}
    rank0_print(f"train prompts: {len(train_ds)} (per rank/epoch {train_ds.per_epoch()}), "
                f"val prompts per rank: {({k: len(v) for k, v in val_sets.items()})}")

    use_wandb = args.report_to == "wandb" and is_main()
    if use_wandb:
        import wandb
        wandb.init(project=os.environ.get("WANDB_PROJECT", "tar_reasoning"),
                   entity=os.environ.get("WANDB_ENTITY"),
                   name=args.run_name or os.environ.get("WANDB_NAME"),
                   config=vars(args), resume="allow",
                   id=os.environ.get("WANDB_RUN_ID"))

    def log(metrics: Dict, step: int):
        if is_main():
            printable = {k: (round(v, 4) if isinstance(v, float) else v)
                         for k, v in metrics.items() if not k.endswith("images")}
            print(f"step={step} {json.dumps(printable)}", flush=True)
            if use_wandb:
                import wandb
                wandb.log(metrics, step=step)

    # Frozen critiques for training (--critique_source oracle | hybrid); the
    # extra validation pass (--eval_oracle) always uses the pure oracle.
    oracle_fn = None
    if args.critique_source != "policy" or args.eval_oracle:
        oracle_fn = make_critique_fn(reward, args.oracle_fail_threshold, "oracle")
    train_critique_fn = None
    if args.critique_source == "oracle":
        # Same critiques as oracle_fn, but the parents are scored with the training reward.
        train_critique_fn = (oracle_fn if train_reward is reward else
                             make_critique_fn(train_reward, args.oracle_fail_threshold, "oracle"))
    elif args.critique_source == "hybrid":
        train_critique_fn = make_critique_fn(train_reward, args.oracle_fail_threshold, "hybrid",
                                             args.hybrid_oracle_frac, args.refine_resample_tries)

    def validate(step):
        # Always the loop as deployed (policy critic, greedy); optionally the
        # same loop with the critic sampled, and the refiner alone under
        # oracle critiques.
        out = {}
        for name, rows in val_sets.items():
            tag = "" if len(val_sets) == 1 or name == "val" else f"_{name}"
            out.update(run_validation(model, rollout, reward, rows, args, device, step, decoder,
                                      prefix=f"val{tag}/"))
            if args.eval_sampled:
                out.update(run_validation(model, rollout, reward, rows, args, device, step, None,
                                          prefix=f"val_sampled{tag}/", sample_critic=True))
            if args.eval_oracle and (step == 0 or not args.eval_oracle_once):
                out.update(run_validation(model, rollout, reward, rows, args, device, step, None,
                                          critique_fn=oracle_fn, prefix=f"val_oracle{tag}/"))
        return out

    if args.eval_on_start and start_step == 0 and val_sets:
        log(validate(0), 0)
    elif val_sets and start_step > 0 and start_step == args.eval_at_resume_step:
        log(validate(start_step), start_step)

    prompt_iter = train_ds.iterate(args.prompts_per_gpu, skip_batches=start_step)
    for step in range(start_step + 1, args.max_steps + 1):
        prompts = next(prompt_iter)
        torch.manual_seed(args.seed * 1_000_003 + step * 7919 + rank)
        t0 = time.time()
        if args.critic_sft:
            # Supervised critic: its own rollout (scoring included), then the usual optimizer step.
            epoch = (step - 1) * args.prompts_per_gpu // max(train_ds.per_epoch(), 1)
            sft_nodes, sft_sums = sft_critic_rollout(model, rollout, prompts, train_reward, args, epoch)
            t1 = time.time()
            train_metrics = train_on_tree(model, rollout, None, args, gcfg, optimizer, scheduler, device,
                                          nodes=sft_nodes)
            t3 = time.time()
            if step % args.logging_steps == 0:
                metrics = sft_critic_metrics(reduce_sum(sft_sums, device))
                metrics.update({f"train/{k}": v
                                for k, v in sup_class_metrics(reduce_mean(train_metrics, device)).items()})
                metrics.update({"time/rollout": t1 - t0, "time/train": t3 - t1,
                                "train/lr": scheduler.get_last_lr()[0], "train/epoch_frac":
                                step * args.prompts_per_gpu / max(train_ds.per_epoch(), 1)})
                log(metrics, step)
            if args.save_steps and step % args.save_steps == 0:
                save_checkpoint(model, optimizer, scheduler, step, args, device)
            if args.eval_steps and val_sets and step % args.eval_steps == 0:
                log(validate(step), step)
            continue
        # With oracle critiques the drafts are scored inside the rollout, so
        # time/rollout then includes that part of the reward cost.
        batch = rollout.run(model, prompts, critique_fn=train_critique_fn)
        t1 = time.time()
        model.eval()
        score_tree(batch, train_reward, args.draft_reward, args.stop_penalty, args.stop_threshold,
                   args.oracle_fail_threshold, args.break_weight,
                   stop_reward=args.stop_reward, critique_break_weight=args.critique_break_weight)
        adv_counts = assign_advantages(batch, args, gcfg)
        t2 = time.time()
        train_metrics = train_on_tree(model, rollout, batch, args, gcfg, optimizer, scheduler, device)
        t3 = time.time()

        if step % args.logging_steps == 0:
            sums = tree_stats(batch, "train/", rollout.cfg.num_rounds, args.oracle_fail_threshold)
            for k, v in adv_counts.items():
                sums[f"train/adv_{k}"] = v
            sums = reduce_sum(sums, device)
            metrics = finalize_stats(sums, "train/")
            # Image-level groups over drafts + refines (the old single number),
            # then per level: a floor-bound group is one whose std is under
            # --adv_std_floor, i.e. its advantages come out below unit scale.
            g_img = sums["train/adv_groups_draft"] + sums["train/adv_groups_refine"]
            metrics["train/frac_zero_adv_groups"] = (
                (sums["train/adv_zero_var_draft"] + sums["train/adv_zero_var_refine"]) / max(g_img, 1.0))
            for tag in ("draft", "refine") + (("crit",) if args.images_per_critique > 1 else ()):
                g = sums[f"train/adv_groups_{tag}"]
                nz = g - sums[f"train/adv_zero_var_{tag}"]
                metrics[f"train/frac_zero_adv_groups_{tag}"] = sums[f"train/adv_zero_var_{tag}"] / max(g, 1.0)
                metrics[f"train/frac_floor_adv_groups_{tag}"] = sums[f"train/adv_floor_{tag}"] / max(g, 1.0)
                metrics[f"train/adv_group_std_{tag}"] = sums[f"train/adv_std_sum_{tag}"] / max(nz, 1.0)
            if args.chain_siblings > 0:
                for kk, v in reduce_sum(chain_stats(batch, rollout.cfg.num_rounds), device).items():
                    metrics[kk] = v
            if args.images_per_critique > 1:
                metrics["train/frac_zero_adv_critique_groups"] = metrics["train/frac_zero_adv_groups_crit"]
            metrics.update({f"train/{k}": v for k, v in reduce_mean(train_metrics, device).items()})
            metrics.update({"time/rollout": t1 - t0, "time/reward": t2 - t1, "time/train": t3 - t2,
                            "train/lr": scheduler.get_last_lr()[0], "train/epoch_frac":
                            step * args.prompts_per_gpu / max(train_ds.per_epoch(), 1)})
            log(metrics, step)

        if args.save_steps and step % args.save_steps == 0:
            save_checkpoint(model, optimizer, scheduler, step, args, device)
        if args.eval_steps and val_sets and step % args.eval_steps == 0:
            log(validate(step), step)

    if args.max_steps % max(args.save_steps, 1) != 0:
        save_checkpoint(model, optimizer, scheduler, args.max_steps, args, device)
    rank0_print("Done.")
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
