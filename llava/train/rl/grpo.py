"""GRPO pieces: vocab-restricted log-probs, tree advantages, clipped loss.

Position kinds (shared with rollout.py): a sampled token was drawn either from
the image vocabulary (``KIND_IMG``: the contiguous ``<I0>..<I65535>`` range) or
from everything but the image vocabulary (``KIND_TXT``). The log-probs used for
training are normalised over the same restricted support the sampler used, so
the policy gradient is taken w.r.t. the distribution that was actually sampled.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

KIND_NONE = 0   # prompt / forced splice tokens: never trained
KIND_IMG = 1    # image token sampled from the image vocab
KIND_TXT = 2    # reflection token sampled from the non-image vocab
KIND_CRIT = 3   # frozen critique text (oracle / policy, spliced): trained with
                # advantage 0, i.e. only the KL-to-reference term touches it.
                # An anchor for the untrained critic, which otherwise drifts
                # through the shared LoRA (t4: 'looks good' 0.12 -> 0.60).
KIND_SUP = 4    # supervised critique target (--critic_sft): the judge's critique
                # of this image, trained with cross-entropy (-sup_coef * logp);
                # no policy-gradient and no KL term on these tokens.

# Rows of hidden states pushed through lm_head at once; with the 217K vocab
# this bounds the fp32 logits buffer to ~0.9 GB.
LOGPROB_CHUNK = 1024


@dataclass
class GRPOConfig:
    clip_eps: float = 0.2
    kl_coef: float = 0.01
    adv_norm: str = "std"       # "std": (r - mean) / (std + eps); "mean": r - mean
    adv_eps: float = 1e-4
    # "std" divides by max(std, adv_std_floor): a group whose rewards differ by
    # less than the floor (e.g. de-tokenizer noise) is not blown up to unit scale.
    adv_std_floor: float = 0.0
    reflect_token_weight: float = 1.0
    # k3 estimator exp(d) - d - 1, d = ref_logp - logp: exp(d) is unbounded when
    # the policy sampled a token the reference likes far more (t4 step 280:
    # kl 21.7, grad_norm 545 from a usual 0.07). > 0 caps exp(d) at this value
    # (the -d term keeps the loss growing, the gradient coefficient exp(d) - 1
    # is capped at kl_ratio_max - 1, same direction). 0 = exact k3.
    kl_ratio_max: float = 0.0
    # Cross-entropy coefficient on KIND_SUP tokens (supervised critique targets).
    sup_coef: float = 1.0


# ---------------------------------------------------------------------------
# Log-probs
# ---------------------------------------------------------------------------

def _restricted_logprob(logits: torch.Tensor, targets: torch.Tensor,
                        kinds: torch.Tensor, img_start: int, img_end: int) -> torch.Tensor:
    """log p(target) under the per-row restricted support. logits: (N, V) fp32."""
    target_logit = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    lse_img = torch.logsumexp(logits[:, img_start:img_end], dim=-1)
    lse_before = torch.logsumexp(logits[:, :img_start], dim=-1)
    if img_end < logits.shape[-1]:
        lse_after = torch.logsumexp(logits[:, img_end:], dim=-1)
        lse_txt = torch.logaddexp(lse_before, lse_after)
    else:
        lse_txt = lse_before
    lse = torch.where(kinds == KIND_IMG, lse_img, lse_txt)
    return target_logit - lse


def _chunk_logprob(lm_head, hidden, targets, kinds, img_start, img_end):
    return _restricted_logprob(lm_head(hidden).float(), targets, kinds, img_start, img_end)


def masked_token_logprobs(model, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                          train_mask: torch.Tensor, pos_kind: torch.Tensor,
                          img_start: int, img_end: int) -> torch.Tensor:
    """Per-token log-probs of ``input_ids[t]`` for the positions where
    ``train_mask[t]`` is set, flattened in (row, position) order.

    ``model`` is the (peft-wrapped) Qwen2ForCausalLM; the decoder stack is run
    once and ``lm_head`` is applied only to the selected positions, in chunks
    under activation checkpointing, so no ``[B, T, V]`` logits tensor exists.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    position_ids = attention_mask.long().cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)
    hidden = base.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
        return_dict=True,
    ).last_hidden_state

    # Position t-1 predicts token t.
    sel = train_mask[:, 1:]
    h = hidden[:, :-1][sel]
    targets = input_ids[:, 1:][sel]
    kinds = pos_kind[:, 1:][sel]
    if h.shape[0] == 0:
        return hidden.sum() * 0.0

    use_ckpt = torch.is_grad_enabled() and h.requires_grad
    pieces = []
    for hc, tc, kc in zip(h.split(LOGPROB_CHUNK), targets.split(LOGPROB_CHUNK),
                          kinds.split(LOGPROB_CHUNK)):
        if use_ckpt:
            pieces.append(torch.utils.checkpoint.checkpoint(
                _chunk_logprob, base.lm_head, hc, tc, kc, img_start, img_end,
                use_reentrant=False))
        else:
            pieces.append(_chunk_logprob(base.lm_head, hc, tc, kc, img_start, img_end))
    return torch.cat(pieces)


# ---------------------------------------------------------------------------
# Advantages
# ---------------------------------------------------------------------------

def normalize_groups(rewards: List[float], groups: List[int], cfg: GRPOConfig
                     ) -> Tuple[List[float], Dict[str, float]]:
    """Group-relative advantages. ``groups[i]`` is the group key of reward i.

    Returns (advantages, stats) with stats = dict(groups, zero_var, floor,
    std_sum): the number of groups, how many had identical rewards (or size 1,
    advantage 0), how many had 0 < std < ``adv_std_floor`` (their advantages
    are shrunk below unit scale by the floor), and the sum of the non-zero
    group stds (``std_sum / (groups - zero_var)`` is the mean group std).
    """
    by_group: Dict[int, List[int]] = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    adv = [0.0] * len(rewards)
    st = dict(groups=float(len(by_group)), zero_var=0.0, floor=0.0, std_sum=0.0)
    for members in by_group.values():
        vals = torch.tensor([rewards[i] for i in members], dtype=torch.float64)
        if len(members) < 2:
            st["zero_var"] += 1
            continue
        centered = vals - vals.mean()
        std = vals.std(unbiased=False)
        if float(std) < 1e-8:
            st["zero_var"] += 1
            continue
        st["std_sum"] += float(std)
        if float(std) < cfg.adv_std_floor:
            st["floor"] += 1
        if cfg.adv_norm == "std":
            centered = centered / (max(float(std), cfg.adv_std_floor) + cfg.adv_eps)
        elif cfg.adv_norm != "mean":
            raise ValueError(f"Unknown adv_norm {cfg.adv_norm}")
        for i, a in zip(members, centered.tolist()):
            adv[i] = a
    return adv, st


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def grpo_loss(logp: torch.Tensor, old_logp: torch.Tensor, ref_logp: torch.Tensor,
              adv: torch.Tensor, weight: torch.Tensor, kinds: torch.Tensor,
              denom: float, cfg: GRPOConfig,
              kl_scale: Optional[torch.Tensor] = None, rounds: Optional[torch.Tensor] = None,
              num_rounds: int = -1, sup_denom: Optional[float] = None):
    """Token-level clipped surrogate + KL(policy || ref) estimator.

    All inputs are flat (N,) over the trainable tokens of one micro-batch.
    ``denom`` is the total token weight of the whole optimizer step so the
    micro-batch losses sum to a proper weighted mean. With ``sup_denom`` (the
    step's total KIND_SUP weight) the KIND_SUP cross-entropy is divided by it
    instead, and ``denom`` should then be the weight of the other tokens only.
    ``kl_scale`` (N,) multiplies ``kl_coef`` per token (a stronger anchor on
    frozen rounds). With ``rounds`` (N,: the round of the node owning each
    token) and ``num_rounds`` the metrics carry, per round r, ``kl_r<r>_part``
    and ``w_r<r>_part``: the image tokens' weighted KL sum and weight over the
    micro-batch weight; their ratio after aggregation is that round's mean KL.
    """
    log_ratio = logp - old_logp
    ratio = log_ratio.exp()
    pg1 = ratio * adv
    pg2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv
    pg = -torch.min(pg1, pg2)

    d = ref_logp - logp
    if cfg.kl_ratio_max > 0:
        # Straight-through clamp: the value of exp(d) is capped, its gradient
        # keeps the sign of the exact term (a plain clamp would zero it where
        # it is capped and leave only the -d term, which points the wrong way).
        d_exp = d + (d.clamp(max=math.log(cfg.kl_ratio_max)) - d).detach()
    else:
        d_exp = d
    kl = d_exp.exp() - d - 1.0

    kl_term = cfg.kl_coef * kl if kl_scale is None else cfg.kl_coef * kl_scale * kl
    sup = kinds == KIND_SUP
    if sup_denom is None:
        tok = weight * torch.where(sup, -cfg.sup_coef * logp, pg + kl_term)
        loss = tok.sum() / denom
    else:
        # KIND_SUP cross-entropy over its own step weight; the rest over ``denom``.
        rl_tok = weight * torch.where(sup, torch.zeros_like(logp), pg + kl_term)
        sup_tok = weight * torch.where(sup, -cfg.sup_coef * logp, torch.zeros_like(logp))
        loss = rl_tok.sum() / denom + sup_tok.sum() / sup_denom

    with torch.no_grad():
        w = weight
        wsum = w.sum().clamp(min=1.0)
        img = kinds == KIND_IMG
        txt = kinds == KIND_TXT
        crit = kinds == KIND_CRIT
        metrics = {
            "pg_loss": float((w * pg).sum() / wsum),
            "kl": float((w * kl).sum() / wsum),
            "clip_frac": float((w * ((ratio - 1.0).abs() > cfg.clip_eps)).sum() / wsum),
            "approx_kl_old": float((w * (-log_ratio)).sum() / wsum),
            "pg_img": float((pg[img]).mean()) if img.any() else 0.0,
            "pg_txt": float((pg[txt]).mean()) if txt.any() else 0.0,
            "kl_txt": float((kl[txt]).mean()) if txt.any() else 0.0,
            "kl_img": float((kl[img]).mean()) if img.any() else 0.0,
            "kl_crit": float((kl[crit]).mean()) if crit.any() else 0.0,
            # Share of trained tokens whose KL gradient the cap bounded.
            "kl_capped_frac": float((w * (d_exp < d)).sum() / wsum),
            # Supervised critique targets: summed parts, turned into the mean
            # cross-entropy / KL per target token after aggregation (ce_sup, kl_sup).
            "ce_sup_part": float((w * (-logp) * sup).sum() / wsum),
            "kl_sup_part": float((w * kl * sup).sum() / wsum),
            "w_sup_part": float((w * sup).sum() / wsum),
        }
        if rounds is not None:
            for r in range(num_rounds + 1):
                m = img & (rounds == r)
                metrics[f"kl_r{r}_part"] = float((w * kl * m).sum() / wsum)
                metrics[f"w_r{r}_part"] = float((w * m).sum() / wsum)
    return loss, metrics
