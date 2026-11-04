"""AlphaGRPO self-reflective refinement (SRR) training, ported to Tar.

Reproduces the ``alphagrpo_reflect`` recipe of AlphaGRPO
(github.com/huangrh99/AlphaGRPO: alpha_grpo/tasks/reflect.py, common.py,
algorithms/grpo.py, config/bagel.py) on Tar's autoregressive image tokens.
Per optimizer step, each rank:

  1. Stage 1: samples ``--num_drafts`` drafts per prompt (AlphaGRPO: one
     deterministic ODE draft per GPU slot, 7 per prompt in their 56-GPU
     layout; Tar has no ODE, so drafts use the eval-time image sampler),
     scores them with DVReward and keeps the *worst* one per prompt
     (``--draft_select min``; ``sample`` = their ``sample_stage1_reward``).
  2. Stage 2: ``--group_size`` refinements of that draft (AlphaGRPO: 14), each
     a sampled reflection ("think") text followed by a sampled image, in the
     ``--prompt_format`` layout (llava/train/rl/alphagrpo_prompts.py).
  3. Rewards each refinement with DVReward of its image (dvreward.py), then
     the Failed-to-Prompt Reward clamp: a refinement that does not beat the
     draft gets the draft's score (``clamp_no_improve_reward``). If no
     refinement on any rank beats its draft, the step is skipped.
  4. Advantage = (r - mean of the prompt's group) / (std of every reward in
     the step, across ranks + 1e-4) (PerPromptStatTracker with
     ``global_std=True``); image advantages are clipped to +-5.
  5. Loss (only the refinement trains; the draft is context):
       text : GSPO -- one importance ratio per sequence, exp(mean token
              log-ratio), clipped to [1 - 0.2, 1 + 0.28], averaged over
              sequences (``text_importance_sampling_level='sequence'``);
       image: token-level clipped PPO over the 729 image tokens (stands in
              for Flow-GRPO over BAGEL's SDE steps);
       total = text_loss_weight * text + image_loss_weight * image. AlphaGRPO
       backpropagates the text loss once and the image loss once per trained
       SDE timestep (5) with equal weight, i.e. text:image = 1:5, which the
       defaults 0.2 : 1.0 keep.
     No KL to the reference (their text_beta = image_beta = 0); both are
     available (``--text_kl_coef`` / ``--image_kl_coef``, k3 estimator).
  6. LoRA (r 32, alpha 64), AdamW lr 5e-5, wd 1e-4, constant schedule, grad
     clip 1.0: their _base_config.

Deliberate deviations from the reference implementation:
  * Their GRPO text loss multiplies a (B,) ratio by (B, 1) advantages, which
    broadcasts to a (B, B) outer product, so within a micro-batch every
    sequence's gradient is scaled by the *mean* advantage of the batch. Here
    each sequence gets its own advantage, which is what GSPO specifies.
  * Old log-probs are recomputed by the training forward (on-policy, one PPO
    epoch, so the ratio is exactly 1 and clipping only matters for
    ``--num_ppo_epochs > 1``). Their image clip range of 1e-5 is specific to
    SDE log-probs and does not carry over; ``--image_clip_eps`` defaults to 0.2.
  * The think-format reward (``<think>...</think>``) is computed and logged.
    As in ``alphagrpo_reflect`` it only enters the loss with
    ``--isolate_text_reward`` (their ``isolate_image_text_reward``), which
    trains the text on reward + 0.5 * format / 2 instead.
  * With ``--prompt_format sft`` a reflection that says "looks good" emits no
    image (that is what the format means); the row keeps the draft as its
    image, so it scores the draft's reward, and its text still trains.

Launch: scripts/rl/alphagrpo_tar.sh (judge = vLLM-served Qwen3-VL-30B-A3B).
"""

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import yaml
from transformers import (AutoTokenizer, LogitsProcessorList, get_constant_schedule_with_warmup,
                          get_cosine_schedule_with_warmup)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from llava.train.rl.alphagrpo_prompts import (PROMPT_FORMATS, alphagrpo_reflect_ids,  # noqa: E402
                                              draft_prefix_ids, image_splice, sft_reflect_ids,
                                              think_format_ok)
from llava.train.rl.dataset import GenEval2PromptDataset  # noqa: E402
from llava.train.rl.dvreward import DVReward, DVRewardConfig, question_texts  # noqa: E402
from llava.train.rl.grpo import KIND_IMG, KIND_NONE, KIND_TXT, masked_token_logprobs  # noqa: E402
from llava.train.rl.rollout import (LOOKS_GOOD_RE, SCALE_SEQ_LEN, ImageVocabOnly,  # noqa: E402
                                    NoImageVocab)
from llava.train.rl.train_grpo import (ImageDecoder, MergedLoRA, is_main, latest_checkpoint,  # noqa: E402
                                       load_policy, rank0_print, reduce_mean, reduce_sum,
                                       save_checkpoint)


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    B = argparse.BooleanOptionalAction
    # Model (names shared with train_grpo.load_policy / ImageDecoder).
    p.add_argument("--model_name_or_path", required=True)
    p.add_argument("--attn_implementation", default="flash_attention_2")
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--lora_dropout", type=float, default=0.0)
    p.add_argument("--gradient_checkpointing", action=B, default=True)
    p.add_argument("--init_adapter", default=None,
                   help="Start from this LoRA adapter (fresh optimizer, step 0).")
    p.add_argument("--prompt_format", default="alphagrpo", choices=PROMPT_FORMATS,
                   help="alphagrpo: draft re-enters as an input image + AlphaGRPO's reflection "
                        "prompt (for base Tar-7B). sft: this repo's draft / Self-reflect / "
                        "refine continuation (for an SFT checkpoint).")
    # Data: alphagrpo20k-style jsonl (prompt, semantic_questions, quality_questions).
    p.add_argument("--data_path", required=True, help=".jsonl or YAML listing .jsonl files")
    p.add_argument("--eval_data_path", default=None)
    p.add_argument("--eval_max_prompts", type=int, default=128, help="Per val set; 0 = all.")
    p.add_argument("--prompts_per_gpu", type=int, default=2)
    # Rollout.
    p.add_argument("--num_drafts", type=int, default=7,
                   help="Stage-1 drafts per prompt; the worst is refined.")
    p.add_argument("--draft_select", default="min", choices=["min", "sample"],
                   help="min: argmin reward. sample: draw with softmax(1 - reward).")
    p.add_argument("--group_size", type=int, default=14, help="Refinements per prompt (G).")
    p.add_argument("--scale", type=int, default=0, choices=[0, 1, 2])
    p.add_argument("--gen_seq_len", type=int, default=729)
    p.add_argument("--img_temperature", type=float, default=1.0)
    p.add_argument("--img_top_k", type=int, default=1200)
    p.add_argument("--img_top_p", type=float, default=0.95)
    p.add_argument("--reflect_tokens", type=int, default=512,
                   help="Max think/reflection tokens (BAGEL allows 1024).")
    p.add_argument("--reflect_temperature", type=float, default=1.0)
    p.add_argument("--reflect_top_p", type=float, default=0.8)
    p.add_argument("--reflect_top_k", type=int, default=0)
    p.add_argument("--eval_reflect_temperature", type=float, default=0.3,
                   help="AlphaGRPO eval_think_text_temperature; 0 = greedy.")
    p.add_argument("--eval_reflect_top_p", type=float, default=1.0)
    p.add_argument("--gen_batch_size", type=int, default=16)
    p.add_argument("--merged_rollout", action=B, default=True,
                   help="Sample with LoRA merged into the weights (faster).")
    # Reward.
    p.add_argument("--reward_server_url", required=True,
                   help="OpenAI-compatible judge server, e.g. http://127.0.0.1:8000")
    p.add_argument("--reward_model_name", required=True, help="The judge's served model name.")
    p.add_argument("--reward_score_method", default="geometric",
                   choices=["geometric", "mean", "sum_mean"])
    p.add_argument("--reward_use_logprobs", action=B, default=True,
                   help="P(yes)/(P(yes)+P(no)); --no-reward_use_logprobs = dvreward_binary.")
    p.add_argument("--reward_max_workers", type=int, default=64)
    p.add_argument("--reward_decode_batch", type=int, default=16,
                   help="Images per de-tokenizer call.")
    p.add_argument("--clamp_no_improve", action=B, default=True,
                   help="FPR: a refinement that does not beat its draft gets the draft's reward.")
    p.add_argument("--skip_no_improve", action=B, default=True,
                   help="Skip the update when no refinement on any rank beats its draft.")
    p.add_argument("--isolate_text_reward", action=B, default=False,
                   help="Train the text on reward + think_format_weight * format / 2.")
    p.add_argument("--think_format_weight", type=float, default=0.5)
    # Advantages / loss.
    p.add_argument("--global_std", action=B, default=True,
                   help="Normalise by the std of every reward in the step (AlphaGRPO), "
                        "not the group's own std.")
    p.add_argument("--adv_eps", type=float, default=1e-4)
    p.add_argument("--adv_clip_max", type=float, default=5.0)
    p.add_argument("--text_is_level", default="sequence", choices=["sequence", "token"])
    p.add_argument("--text_clip_low", type=float, default=0.2)
    p.add_argument("--text_clip_high", type=float, default=0.28)
    p.add_argument("--image_clip_eps", type=float, default=0.2)
    p.add_argument("--text_loss_weight", type=float, default=0.2)
    p.add_argument("--image_loss_weight", type=float, default=1.0)
    p.add_argument("--text_kl_coef", type=float, default=0.0)
    p.add_argument("--image_kl_coef", type=float, default=0.0)
    p.add_argument("--num_ppo_epochs", type=int, default=1)
    p.add_argument("--train_micro_batch", type=int, default=2)
    # Optimizer.
    p.add_argument("--learning_rate", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.0)
    p.add_argument("--lr_scheduler_type", choices=["constant", "cosine"], default="constant")
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=400)
    # Bookkeeping (names shared with train_grpo.save_checkpoint).
    p.add_argument("--output_dir", required=True)
    p.add_argument("--eval_steps", type=int, default=50)
    p.add_argument("--eval_on_start", action=B, default=True)
    p.add_argument("--save_steps", type=int, default=50)
    p.add_argument("--save_total_limit", type=int, default=5)
    p.add_argument("--logging_steps", type=int, default=1)
    p.add_argument("--report_to", default="none", choices=["none", "wandb"])
    p.add_argument("--run_name", default=None)
    p.add_argument("--resume", action=B, default=True)
    p.add_argument("--seed", type=int, default=42)
    # De-tokenizer (needed: the reward scores pixels).
    p.add_argument("--log_images", type=int, default=8)
    p.add_argument("--ar_path", required=True)
    p.add_argument("--encoder_path", required=True)
    p.add_argument("--decoder_path", required=True)
    p.add_argument("--siglip2_path", default="google/siglip2-so400m-patch14-384")
    p.add_argument("--cfg_scale", type=float, default=4.0)
    args = p.parse_args()
    if SCALE_SEQ_LEN[args.scale] != args.gen_seq_len:
        p.error(f"--scale {args.scale} implies {SCALE_SEQ_LEN[args.scale]} image tokens")
    if args.group_size < 2:
        p.error("--group_size must be >= 2 (a group of one has no advantage)")
    if args.num_drafts < 1:
        p.error("--num_drafts must be >= 1")
    return args


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class DVRewardPromptDataset(GenEval2PromptDataset):
    """alphagrpo20k prompts: ``{prompt, semantic_questions, quality_questions}``.

    Takes a .jsonl directly or a YAML listing them (``datasets[*].json_path``,
    optional ``logname``); sharding / shuffling / resume are inherited.
    """

    @staticmethod
    def _load_rows(path: str) -> List[Dict]:
        path = os.path.expanduser(path)
        if path.endswith(".jsonl"):
            files = [(path, os.path.splitext(os.path.basename(path))[0])]
        else:
            with open(path) as f:
                cfg = yaml.safe_load(f)
            files = []
            for ds in cfg.get("datasets", []):
                jp = ds.get("json_path")
                jp = jp if isinstance(jp, list) else [jp]
                name = ds.get("logname") or os.path.splitext(os.path.basename(jp[0]))[0]
                files.extend((os.path.expanduser(x), str(name)) for x in jp if x)
        rows, per_set = [], {}
        for fpath, name in files:
            with open(fpath) as f:
                for line_number, line in enumerate(f, start=1):
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    if "semantic_questions" not in obj or "quality_questions" not in obj:
                        raise ValueError(f"{fpath}:{line_number}: needs semantic_questions and "
                                         "quality_questions (alphagrpo20k format)")

                    def keep(qs):
                        return question_texts([q for q in qs or []
                                               if not (isinstance(q, dict) and q.get("is_valid") is False)])
                    sem, qual = keep(obj["semantic_questions"]), keep(obj["quality_questions"])
                    if not sem and not qual:
                        continue
                    rows.append({"prompt": str(obj["prompt"]).strip(), "semantic": sem,
                                 "quality": qual, "atom_count": len(sem),
                                 "task": obj.get("task", ""), "set": name,
                                 "idx": per_set.setdefault(name, 0)})
                    per_set[name] += 1
        if not rows:
            raise ValueError(f"no prompts in {path}")
        return rows


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------

@dataclass(eq=False)
class Refinement:
    prompt_idx: int
    seq: List[int]                       # reflect prefix + think + splice + image
    kinds: List[int]
    think: str = ""
    think_len: int = 0
    looks_good: bool = False             # sft format: no image emitted
    codes: Optional[List[int]] = None    # refined image (the draft's if looks_good)
    score: Dict[str, float] = field(default_factory=dict)
    reward: float = 0.0                  # after the FPR clamp
    text_reward: float = 0.0
    adv: float = 0.0
    adv_txt: float = 0.0


class Sampler:
    """Draft / reflection / image sampling for both prompt formats."""

    def __init__(self, tokenizer, args, image_start_id: int, num_image_tokens: int, device):
        self.tok = tokenizer
        self.args = args
        self.fmt = args.prompt_format
        self.device = device
        self.img_start = image_start_id
        self.img_end = image_start_id + num_image_tokens
        self.pad_id = tokenizer.pad_token_id
        self.sampling_context = None
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        eot = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        im_start = tokenizer.convert_tokens_to_ids("<im_start>")
        self.text_stop_ids = sorted({tokenizer.eos_token_id, im_end, eot, im_start,
                                     self.pad_id} - {None})
        self.image_proc = LogitsProcessorList([ImageVocabOnly(self.img_start, self.img_end)])
        self.text_proc = LogitsProcessorList([NoImageVocab(self.img_start, self.img_end)])
        self.splice = tokenizer(image_splice(args.scale), add_special_tokens=False).input_ids
        for t in ("<im_start>", "<im_end>", f"<S{args.scale}>", "<I0>"):
            tid = tokenizer.convert_tokens_to_ids(t)
            if tokenizer(t, add_special_tokens=False).input_ids != [tid]:
                raise RuntimeError(f"special token {t!r} does not round-trip")

    def _left_pad(self, rows):
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, width - len(r):] = torch.tensor(r, dtype=torch.long)
            mask[i, width - len(r):] = 1
        return ids.to(self.device), mask.to(self.device)

    @torch.no_grad()
    def images(self, model, rows: List[List[int]]) -> List[List[int]]:
        """``gen_seq_len`` image tokens per row (LM-vocab ids)."""
        a, out = self.args, []
        for s in range(0, len(rows), a.gen_batch_size):
            ids, mask = self._left_pad(rows[s:s + a.gen_batch_size])
            gen = model.generate(
                input_ids=ids, attention_mask=mask,
                min_new_tokens=a.gen_seq_len, max_new_tokens=a.gen_seq_len,
                do_sample=True, temperature=a.img_temperature, top_k=a.img_top_k,
                top_p=a.img_top_p, repetition_penalty=1.0, logits_processor=self.image_proc,
                pad_token_id=self.pad_id, use_cache=True)[:, ids.shape[1]:]
            if gen.shape[1] != a.gen_seq_len or int(gen.min()) < self.img_start \
                    or int(gen.max()) >= self.img_end:
                raise RuntimeError("image phase produced a malformed image")
            out.extend(gen.tolist())
        return out

    @torch.no_grad()
    def texts(self, model, rows: List[List[int]], temperature: float, top_p: float,
              top_k: int) -> List[List[int]]:
        """Reflection tokens per row, cut at (and without) the first stop token."""
        a, out = self.args, []
        kw = dict(do_sample=False) if temperature <= 0 else dict(
            do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
        for s in range(0, len(rows), a.gen_batch_size):
            ids, mask = self._left_pad(rows[s:s + a.gen_batch_size])
            gen = model.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=a.reflect_tokens,
                repetition_penalty=1.0, logits_processor=self.text_proc,
                pad_token_id=self.pad_id, eos_token_id=self.text_stop_ids, use_cache=True,
                **kw)[:, ids.shape[1]:].tolist()
            for row in gen:
                cut = next((i for i, t in enumerate(row) if t in self.text_stop_ids), len(row))
                out.append(row[:cut])
        return out

    def draft_prefix(self, prompt: str) -> List[int]:
        return draft_prefix_ids(self.tok, prompt, self.fmt, self.args.scale)

    def reflect_prefix(self, prompt: str, draft_prefix: List[int], draft_img: List[int]) -> List[int]:
        if self.fmt == "alphagrpo":
            return alphagrpo_reflect_ids(self.tok, prompt, draft_img, self.args.scale)
        return sft_reflect_ids(draft_prefix, draft_img, self.tok)

    def refine(self, model, prompts: List[str], prefixes: List[List[int]], drafts: List[List[int]],
               copies: int, temperature: float, top_p: float, top_k: int) -> List[Refinement]:
        """``copies`` (reflection, image) refinements of each prompt's draft."""
        refs, rows = [], []
        for i, (p, pre, d) in enumerate(zip(prompts, prefixes, drafts)):
            base = self.reflect_prefix(p, pre, d)
            for _ in range(copies):
                refs.append(Refinement(prompt_idx=i, seq=list(base), kinds=[KIND_NONE] * len(base)))
                rows.append(base)
        for r, think in zip(refs, self.texts(model, rows, temperature, top_p, top_k)):
            r.seq += think
            r.kinds += [KIND_TXT] * len(think)
            r.think_len = len(think)
            r.think = self.tok.decode(think, skip_special_tokens=True).strip()
            r.looks_good = self.fmt == "sft" and LOOKS_GOOD_RE.search(r.think) is not None
        todo = [r for r in refs if not r.looks_good]
        for r in todo:
            r.seq += self.splice
            r.kinds += [KIND_NONE] * len(self.splice)
        for r, img in zip(todo, self.images(model, [r.seq for r in todo]) if todo else []):
            r.seq += img
            r.kinds += [KIND_IMG] * len(img)
            r.codes = [t - self.img_start for t in img]
        for r in refs:
            if r.looks_good:
                r.codes = [t - self.img_start for t in drafts[r.prompt_idx]]
        return refs


# ---------------------------------------------------------------------------
# Advantages
# ---------------------------------------------------------------------------

def all_gather_floats(values: List[float], device) -> torch.Tensor:
    t = torch.tensor(values, dtype=torch.float64, device=device)
    if not dist.is_initialized():
        return t
    out = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(out, t)       # every rank holds prompts_per_gpu * group_size rewards
    return torch.cat(out)


def group_advantages(rewards: List[float], groups: List[int], args, device):
    """AlphaGRPO's PerPromptStatTracker('grpo'): (r - group mean) / std, std over
    the whole step across ranks with ``--global_std``, else the group's own.
    Returns (advantages, number of zero-variance groups)."""
    r = torch.tensor(rewards, dtype=torch.float64)
    g = torch.tensor(groups)
    global_std = float(all_gather_floats(rewards, device).std(unbiased=False)) if args.global_std else None
    adv = torch.zeros_like(r)
    zero_var = 0
    for key in g.unique():
        m = g == key
        vals = r[m]
        if float(vals.std(unbiased=False)) < 1e-12:
            zero_var += 1
        std = global_std if global_std is not None else float(vals.std(unbiased=False))
        adv[m] = (vals - vals.mean()) / (std + args.adv_eps)
    return adv.tolist(), zero_var


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def k3(ref_logp, logp):
    d = ref_logp - logp
    return d.exp() - d - 1.0


def build_rows(refs: List[Refinement], pad_id: int):
    width = max(len(r.seq) for r in refs)
    B = len(refs)
    ids = torch.full((B, width), pad_id, dtype=torch.long)
    am = torch.zeros((B, width), dtype=torch.long)
    kinds = torch.zeros((B, width), dtype=torch.long)
    for i, r in enumerate(refs):
        L = len(r.seq)
        ids[i, :L] = torch.tensor(r.seq)
        am[i, :L] = 1
        kinds[i, :L] = torch.tensor(r.kinds)
    train = (kinds == KIND_IMG) | (kinds == KIND_TXT)
    return dict(input_ids=ids, attention_mask=am, train_mask=train, pos_kind=kinds,
                adv_img=torch.tensor([r.adv for r in refs], dtype=torch.float32),
                adv_txt=torch.tensor([r.adv_txt for r in refs], dtype=torch.float32))


def microbatch_loss(logp, old, ref, rows, sel, args, n_img_tokens: float, n_txt_units: float):
    """Loss of one micro-batch, normalised by step-level counts so the
    micro-batch losses sum to the step's mean. ``logp`` etc. are flat over
    the trained positions in (row, position) order."""
    kinds = rows["pos_kind"][:, 1:][sel]
    row_of = torch.arange(sel.shape[0], device=sel.device)[:, None].expand_as(sel)[sel]
    img, txt = kinds == KIND_IMG, kinds == KIND_TXT
    m: Dict[str, float] = {}
    loss = logp.sum() * 0.0

    if img.any():
        lr = (logp - old)[img]
        ratio = lr.exp()
        a = rows["adv_img"][row_of[img]].clamp(-args.adv_clip_max, args.adv_clip_max)
        pg = -torch.min(ratio * a, ratio.clamp(1 - args.image_clip_eps, 1 + args.image_clip_eps) * a)
        img_loss = pg.sum() / n_img_tokens
        if args.image_kl_coef > 0:
            kl = k3(ref[img], logp[img])
            img_loss = img_loss + args.image_kl_coef * kl.sum() / n_img_tokens
            m["kl_img"] = float(kl.detach().sum())
        loss = loss + args.image_loss_weight * img_loss
        m["pg_img"] = float(pg.detach().sum())
        m["clip_img"] = float(((ratio.detach() - 1).abs() > args.image_clip_eps).sum())
        m["n_img"] = float(img.sum())

    if txt.any():
        lr = (logp - old)[txt]
        rid = row_of[txt]
        adv = rows["adv_txt"]
        if args.text_is_level == "sequence":
            nrow = sel.shape[0]
            cnt = torch.zeros(nrow, device=lr.device).index_add_(0, rid, torch.ones_like(lr))
            tot = torch.zeros(nrow, device=lr.device).index_add_(0, rid, lr)
            has = cnt > 0
            ratio = (tot[has] / cnt[has]).exp()          # GSPO: exp(mean token log-ratio)
            a = adv[has]
            units = float(has.sum())
        else:
            ratio = lr.exp()
            a = adv[rid]
            units = float(txt.sum())
        pg = -torch.min(ratio * a, ratio.clamp(1 - args.text_clip_low, 1 + args.text_clip_high) * a)
        txt_loss = pg.sum() / n_txt_units
        if args.text_kl_coef > 0:
            kl_tok = k3(ref[txt], logp[txt])
            if args.text_is_level == "sequence":
                kl_seq = torch.zeros(sel.shape[0], device=lr.device).index_add_(0, rid, kl_tok)[has] / cnt[has]
                kl = ratio.detach() * kl_seq
            else:
                kl = ratio.detach() * kl_tok
            txt_loss = txt_loss + args.text_kl_coef * kl.sum() / n_txt_units
            m["kl_txt"] = float(kl.detach().sum())
        loss = loss + args.text_loss_weight * txt_loss
        m["pg_txt"] = float(pg.detach().sum())
        m["clip_txt"] = float(((ratio.detach() < 1 - args.text_clip_low)
                               | (ratio.detach() > 1 + args.text_clip_high)).sum())
        m["n_txt"] = units
    return loss, m


def train_step(model, refs: List[Refinement], args, optimizer, scheduler, sampler, device) -> Dict[str, float]:
    img_start, img_end = sampler.img_start, sampler.img_end
    refs = sorted(refs, key=lambda r: len(r.seq))
    micro = [refs[i:i + args.train_micro_batch] for i in range(0, len(refs), args.train_micro_batch)]
    rows = [build_rows(m, sampler.pad_id) for m in micro]
    n_img = max(float(sum(int((r["pos_kind"] == KIND_IMG).sum()) for r in rows)), 1.0)
    if args.text_is_level == "sequence":
        n_txt = float(sum(int(((r["pos_kind"] == KIND_TXT).sum(1) > 0).sum()) for r in rows))
    else:
        n_txt = float(sum(int((r["pos_kind"] == KIND_TXT).sum()) for r in rows))
    n_txt = max(n_txt, 1.0)

    rows = [{k: v.to(device) for k, v in r.items()} for r in rows]

    def fwd(r):
        return masked_token_logprobs(model, r["input_ids"], r["attention_mask"], r["train_mask"],
                                     r["pos_kind"], img_start, img_end)

    refs_lp = [None] * len(rows)
    if args.text_kl_coef > 0 or args.image_kl_coef > 0:
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            refs_lp = [fwd(r) for r in rows]

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    old = [None] * len(rows)
    agg: Dict[str, float] = {}
    for _ in range(args.num_ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        agg = {}
        for i, r in enumerate(rows):
            logp = fwd(r)
            if old[i] is None:
                old[i] = logp.detach()
            loss, m = microbatch_loss(logp, old[i], refs_lp[i], r, r["train_mask"][:, 1:], args,
                                      n_img, n_txt)
            loss.backward()
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v
            agg["loss"] = agg.get("loss", 0.0) + float(loss)
        if dist.is_initialized():
            ws = dist.get_world_size()
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(ws)
        agg["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm))
        optimizer.step()
        scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    # Same keys on every rank: the caller all-reduces this dict, and a rank
    # with no text (or image) tokens would otherwise send a shorter tensor and
    # hang the collective.
    out = {"loss": agg.get("loss", 0.0), "grad_norm": agg.get("grad_norm", 0.0),
           "frac_rows_with_text": float(sum(r.think_len > 0 for r in refs)) / max(len(refs), 1)}
    ni, nt = max(agg.get("n_img", 0.0), 1.0), max(agg.get("n_txt", 0.0), 1.0)
    for k in ("pg_img", "clip_img", "kl_img"):
        out[k] = agg.get(k, 0.0) / ni
    for k in ("pg_txt", "clip_txt", "kl_txt"):
        out[k] = agg.get(k, 0.0) / nt
    return out


# ---------------------------------------------------------------------------
# One rollout + reward pass
# ---------------------------------------------------------------------------

def metas_of(rows: List[Dict]) -> List[Dict]:
    return [{"semantic": r["semantic"], "quality": r["quality"]} for r in rows]


def sample_and_score(model, sampler: Sampler, reward: DVReward, prompts: List[Dict], args,
                     num_drafts: int, copies: int, temperature: float, top_p: float, top_k: int,
                     select: str, keep_images: bool = False):
    """Stage 1 (drafts, pick one per prompt) + stage 2 (refinements), scored.

    Returns dict(drafts_scores, init_scores, init_codes, refs, timings[, images]).
    """
    t0 = time.time()
    texts = [p["prompt"] for p in prompts]
    prefixes = [sampler.draft_prefix(t) for t in texts]
    with sampler.sampling_context:
        draft_imgs = sampler.images(model, [pre for pre in prefixes for _ in range(num_drafts)])
    t1 = time.time()
    draft_codes = [[t - sampler.img_start for t in d] for d in draft_imgs]
    draft_metas = [m for m in metas_of(prompts) for _ in range(num_drafts)]
    draft_scores, draft_pils = reward.score_codes(draft_codes, draft_metas, keep_images=keep_images)
    t2 = time.time()

    chosen, init_scores = [], []
    for i in range(len(prompts)):
        group = [draft_scores[i * num_drafts + j]["overall"] for j in range(num_drafts)]
        if select == "sample" and num_drafts > 1:
            w = torch.softmax(torch.tensor([1.0 - s for s in group]), dim=0)
            j = int(torch.multinomial(w, 1))
        else:
            j = min(range(num_drafts), key=lambda k: group[k])
        chosen.append(i * num_drafts + j)
        init_scores.append(draft_scores[i * num_drafts + j])
    sel_imgs = [draft_imgs[c] for c in chosen]

    with sampler.sampling_context:
        refs = sampler.refine(model, texts, prefixes, sel_imgs, copies, temperature, top_p, top_k)
    t3 = time.time()
    ref_scores, ref_pils = reward.score_codes([r.codes for r in refs],
                                              [metas_of([prompts[r.prompt_idx]])[0] for r in refs],
                                              keep_images=keep_images)
    for r, s in zip(refs, ref_scores):
        r.score = s
    t4 = time.time()
    out = dict(draft_scores=draft_scores, init_scores=init_scores,
               init_codes=[draft_codes[c] for c in chosen], refs=refs,
               timings={"time/draft_sample": t1 - t0, "time/draft_reward": t2 - t1,
                        "time/refine_sample": t3 - t2, "time/refine_reward": t4 - t3})
    if keep_images:
        out["init_images"] = [draft_pils[c] for c in chosen]
        out["ref_images"] = ref_pils
    return out


def rollout_stats(out, prefix: str, fmt: str) -> Dict[str, float]:
    """Sums (reduced across ranks, then divided by their counts in finalize)."""
    refs, init = out["refs"], out["init_scores"]
    s = {"n_prompts": len(init), "n_refs": len(refs), "n_drafts": len(out["draft_scores"]),
         "draft_sum": sum(d["overall"] for d in out["draft_scores"]),
         "init_sum": sum(d["overall"] for d in init)}
    for k in ("overall", "semantic", "quality"):
        s[f"refined_{k}_sum"] = sum(r.score[k] for r in refs)
    s["improved"] = sum(r.score["overall"] > init[r.prompt_idx]["overall"] for r in refs)
    s["delta_sum"] = sum(r.score["overall"] - init[r.prompt_idx]["overall"] for r in refs)
    s["think_len_sum"] = sum(r.think_len for r in refs)
    s["think_ok"] = sum(think_format_ok(r.think) for r in refs)
    s["empty_think"] = sum(r.think_len == 0 for r in refs)
    if fmt == "sft":
        s["looks_good"] = sum(r.looks_good for r in refs)
    return {prefix + k: float(v) for k, v in s.items()}


def finalize(sums: Dict[str, float], prefix: str, fmt: str) -> Dict[str, float]:
    g = lambda k: sums.get(prefix + k, 0.0)  # noqa: E731
    nr, npmt = max(g("n_refs"), 1.0), max(g("n_prompts"), 1.0)
    out = {f"{prefix}reward_draft_mean": g("draft_sum") / max(g("n_drafts"), 1.0),
           f"{prefix}reward_init": g("init_sum") / npmt,
           f"{prefix}reward_refined": g("refined_overall_sum") / nr,
           f"{prefix}refined_semantic": g("refined_semantic_sum") / nr,
           f"{prefix}refined_quality": g("refined_quality_sum") / nr,
           f"{prefix}delta": g("delta_sum") / nr,
           f"{prefix}frac_improved": g("improved") / nr,
           f"{prefix}think_len": g("think_len_sum") / nr,
           f"{prefix}think_format": g("think_ok") / nr,
           f"{prefix}frac_empty_think": g("empty_think") / nr}
    if fmt == "sft":
        out[f"{prefix}frac_looks_good"] = g("looks_good") / nr
    if prefix + "reward_used_sum" in sums:          # after the FPR clamp
        out[f"{prefix}reward_clamped"] = g("reward_used_sum") / nr
    if prefix + "zero_var_groups" in sums:
        out[f"{prefix}frac_zero_var_groups"] = g("zero_var_groups") / npmt
    for k in ("reward_failures", "reward_requests"):  # totals over ranks
        if prefix + k in sums:
            out[prefix + k] = g(k)
    return out


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_validation(model, sampler, reward, rows, args, device, prefix="val/"):
    """AlphaGRPO's reflect eval: one draft per prompt, one refinement with the
    eval think sampler (T=0.3, top_p=1), both scored with DVReward."""
    torch.manual_seed(args.seed * 7919 + 17)
    sums: Dict[str, float] = {}
    shown = []
    bs = max(1, args.gen_batch_size)
    for s in range(0, len(rows), bs):
        chunk = rows[s:s + bs]
        keep = is_main() and len(shown) < args.log_images
        out = sample_and_score(model, sampler, reward, chunk, args, 1, 1,
                               args.eval_reflect_temperature, args.eval_reflect_top_p, 0,
                               "min", keep_images=keep)
        for k, v in rollout_stats(out, prefix, args.prompt_format).items():
            sums[k] = sums.get(k, 0.0) + v
        if keep:
            for i, r in enumerate(out["refs"][:args.log_images - len(shown)]):
                shown.append((chunk[r.prompt_idx]["prompt"], out["init_images"][r.prompt_idx],
                              out["ref_images"][i], out["init_scores"][r.prompt_idx]["overall"],
                              r.score["overall"], r.think))
    res = finalize(reduce_sum(sums, device), prefix, args.prompt_format)
    if shown and args.report_to == "wandb":
        import wandb
        from PIL import Image
        imgs = []
        for prompt, a, b, sa, sb, think in shown:
            canvas = Image.new("RGB", (a.width + b.width, max(a.height, b.height)))
            canvas.paste(a, (0, 0))
            canvas.paste(b, (a.width, 0))
            imgs.append(wandb.Image(canvas, caption=f"{prompt} | init {sa:.3f} -> {sb:.3f} | "
                                                    f"{think[:600]}"))
        res[f"{prefix}images"] = imgs
    return res


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1:
        dist.init_process_group("nccl")
        device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
    else:
        device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    random.seed(args.seed + rank)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    image_start_id = tokenizer.convert_tokens_to_ids("<I0>")
    num_image_tokens = sum(1 for t in tokenizer.get_vocab() if t.startswith("<I") and t[2:-1].isdigit())
    rank0_print(f"format={args.prompt_format} image vocab start={image_start_id} n={num_image_tokens}")

    resume_dir = latest_checkpoint(args.output_dir) if args.resume else None
    model = load_policy(args, device, adapter_dir=resume_dir or args.init_adapter)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay,
                                  betas=(0.9, 0.999), eps=1e-8)
    total = args.max_steps * args.num_ppo_epochs
    warm = int(args.warmup_ratio * total)
    scheduler = (get_constant_schedule_with_warmup(optimizer, warm) if args.lr_scheduler_type == "constant"
                 else get_cosine_schedule_with_warmup(optimizer, warm, total))
    start_step = 0
    if resume_dir is not None:
        optimizer.load_state_dict(torch.load(os.path.join(resume_dir, "optimizer.pt"), map_location=device))
        scheduler.load_state_dict(torch.load(os.path.join(resume_dir, "scheduler.pt")))
        with open(os.path.join(resume_dir, "state.json")) as f:
            start_step = int(json.load(f)["step"])
        rank0_print(f"Resumed from {resume_dir} at step {start_step}")
    if is_main():
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "alphagrpo_args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)

    sampler = Sampler(tokenizer, args, image_start_id, num_image_tokens, device)
    sampler.sampling_context = MergedLoRA(model) if args.merged_rollout else _Null()

    decoder = ImageDecoder(args, device)
    reward = DVReward(decoder.decode_pils, DVRewardConfig(
        server_url=args.reward_server_url, model_name=args.reward_model_name,
        use_logprobs=args.reward_use_logprobs, score_method=args.reward_score_method,
        max_workers=args.reward_max_workers, decode_chunk=args.reward_decode_batch))
    rank0_print(f"judge: {args.reward_model_name} at {args.reward_server_url} "
                f"(serves {reward.health()})")

    train_ds = DVRewardPromptDataset(args.data_path, seed=args.seed, rank=rank, world_size=world_size)
    val_sets: Dict[str, List[Dict]] = {}
    if args.eval_data_path:
        val_sets = DVRewardPromptDataset(args.eval_data_path, seed=args.seed, rank=rank,
                                         world_size=world_size).rank_groups()
        if args.eval_max_prompts:
            val_sets = {k: v[:max(1, args.eval_max_prompts // world_size)] for k, v in val_sets.items()}
    rank0_print(f"train prompts {len(train_ds)} (per rank/epoch {train_ds.per_epoch()}); "
                f"val per rank {({k: len(v) for k, v in val_sets.items()})}; "
                f"per step: {world_size * args.prompts_per_gpu} prompts x "
                f"({args.num_drafts} drafts + {args.group_size} refinements)")

    use_wandb = args.report_to == "wandb" and is_main()
    if use_wandb:
        import wandb
        wandb.init(project=os.environ.get("WANDB_PROJECT", "tar_reasoning"),
                   entity=os.environ.get("WANDB_ENTITY"),
                   name=args.run_name or os.environ.get("WANDB_NAME"), config=vars(args),
                   resume="allow", id=os.environ.get("WANDB_RUN_ID"))

    def log(metrics: Dict, step: int):
        if is_main():
            print(f"step={step} " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                for k, v in metrics.items()
                                                if not k.endswith("images")}), flush=True)
            if use_wandb:
                import wandb
                wandb.log(metrics, step=step)

    def validate(step):
        res = {}
        for name, rows in val_sets.items():
            tag = "" if len(val_sets) == 1 else f"_{name}"
            res.update(run_validation(model, sampler, reward, rows, args, device, prefix=f"val{tag}/"))
        # Keep validation's judge requests out of the next train log.
        res.update({f"val/{k}": v for k, v in reduce_sum(reward.pop_counters(), device).items()})
        return res

    if args.eval_on_start and start_step == 0 and val_sets:
        log(validate(0), 0)

    it = train_ds.iterate(args.prompts_per_gpu, skip_batches=start_step)
    for step in range(start_step + 1, args.max_steps + 1):
        prompts = next(it)
        torch.manual_seed(args.seed * 1_000_003 + step * 7919 + rank)
        model.eval()
        out = sample_and_score(model, sampler, reward, prompts, args, args.num_drafts,
                               args.group_size, args.reflect_temperature, args.reflect_top_p,
                               args.reflect_top_k, args.draft_select)
        refs, init = out["refs"], out["init_scores"]

        # FPR clamp + skip check (AlphaGRPO reflect.py::reward_postprocess).
        improved_local = 0
        for r in refs:
            raw, base = r.score["overall"], init[r.prompt_idx]["overall"]
            improved_local += raw > base
            r.reward = base if (args.clamp_no_improve and raw <= base) else raw
            r.text_reward = r.reward + (args.think_format_weight * float(think_format_ok(r.think)) / 2
                                        if args.isolate_text_reward else 0.0)
        improved = reduce_sum({"x": improved_local}, device)["x"]
        groups = [r.prompt_idx for r in refs]
        advs, zero_var = group_advantages([r.reward for r in refs], groups, args, device)
        for r, a in zip(refs, advs):
            r.adv = a
        if args.isolate_text_reward:
            advs_t, _ = group_advantages([r.text_reward for r in refs], groups, args, device)
        else:
            advs_t = advs
        for r, a in zip(refs, advs_t):
            r.adv_txt = a
        any_adv = reduce_sum({"x": float(sum(abs(a) for a in advs) + sum(abs(a) for a in advs_t))},
                             device)["x"]
        skip = (args.skip_no_improve and improved == 0) or any_adv == 0.0

        t0 = time.time()
        train_metrics = {}
        if not skip:
            train_metrics = train_step(model, refs, args, optimizer, scheduler, sampler, device)
        t_train = time.time() - t0

        if step % args.logging_steps == 0:
            sums = rollout_stats(out, "train/", args.prompt_format)
            sums["train/reward_used_sum"] = sum(r.reward for r in refs)
            sums["train/zero_var_groups"] = float(zero_var)
            sums.update({f"train/{k}": v for k, v in reward.pop_counters().items()})
            sums = reduce_sum(sums, device)
            metrics = finalize(sums, "train/", args.prompt_format)
            metrics["train/skipped"] = float(skip)
            if train_metrics:
                metrics.update({f"train/{k}": v for k, v in reduce_mean(train_metrics, device).items()})
            timings = reduce_mean(out["timings"], device)
            metrics.update(timings)
            metrics.update({"time/train": t_train, "train/lr": scheduler.get_last_lr()[0],
                            "train/epoch_frac": step * args.prompts_per_gpu / max(train_ds.per_epoch(), 1)})
            log(metrics, step)
        elif skip:
            rank0_print(f"step {step}: skipped (no refinement beat its draft)")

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


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    main()
