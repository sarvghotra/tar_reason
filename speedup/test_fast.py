"""Correctness and speed of the CUDA-graph samplers (fast_sampler, fast_detok) against the stock
paths, on one GPU. Run from the repo root:

    python speedup/test_fast.py <train_grpo.py args> -- --parts warp,policy,detok,judge --batches 12,80
"""
import argparse
import json
import sys
import time

import torch


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.time()
    out = fn()
    torch.cuda.synchronize()
    return out, time.time() - t0


def agree_prefix(a, b):
    """Length of the common prefix of two token lists."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def test_warpers(img_cfg, text_cfg):
    """Our top-k / top-p filter vs HF's warpers on random logits: same kept set and probabilities."""
    from transformers import TopKLogitsWarper, TopPLogitsWarper
    from llava.train.rl.fast_sampler import FastSampler
    torch.manual_seed(0)
    res = {}
    for name, (k, p, V) in {"img": (img_cfg["top_k"], img_cfg["top_p"], 65536),
                            "text": (text_cfg["top_k"], text_cfg["top_p"], 30000)}.items():
        x = torch.randn(64, V, device="cuda") * 3
        hf = x.clone()
        if k:
            hf = TopKLogitsWarper(k)(None, hf)
        hf = TopPLogitsWarper(p)(None, hf)
        p_hf = hf.softmax(-1)
        idx, pr = FastSampler._top_k_top_p_probs(x, k, p)
        ours = torch.zeros_like(p_hf).scatter_(1, idx, pr)
        res[name + "_exact"] = {"max_abs_prob_diff": float((ours - p_hf).abs().max()),
                                "support_mismatch": int(((ours > 0) != (p_hf > 0)).sum())}
        # Ours, via the empirical distribution of many draws on 4 rows.
        draws = torch.stack([FastSampler._top_k_top_p_draw(x[:4], k, p) for _ in range(4000)], 1)
        emp = torch.zeros(4, V, device="cuda").scatter_add_(1, draws, torch.ones_like(draws, dtype=torch.float))
        emp /= emp.sum(-1, keepdim=True)
        outside = float(emp[p_hf[:4] == 0].sum())
        tv = float(0.5 * (emp - p_hf[:4]).abs().sum(-1).mean())
        res[name] = {"mass_outside_hf_support": outside, "tv_to_hf_4000_draws": round(tv, 4),
                     "hf_support": int((p_hf[:4] > 0).sum(-1).float().mean())}
    return res


def main():
    argv = sys.argv[1:]
    own = []
    if "--" in argv:
        i = argv.index("--")
        argv, own = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser()
    p.add_argument("--parts", default="warp,policy,detok,judge")
    p.add_argument("--batches", default="12,80")
    p.add_argument("--n_judge", type=int, default=48)
    o = p.parse_args(own)
    sys.argv = [sys.argv[0]] + argv

    from transformers import AutoTokenizer
    from llava.train.rl import train_grpo as tg
    from llava.train.rl.dataset import GenEval2PromptDataset
    from llava.train.rl.fast_detok import attach_fast_detok
    from llava.train.rl.fast_sampler import attach_fast_sampler
    from llava.train.rl.rollout import RolloutConfig, TreeRollout

    args = tg.parse_args()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    out = {}
    rcfg_kw = dict(branch=[1, 1, 1], scale=0, gen_seq_len=729, img_temperature=1.0, img_top_k=1200,
                   img_top_p=0.95, reflect_tokens=128, reflect_sample=False, reflect_temperature=1.0,
                   reflect_top_k=0, reflect_top_p=0.95, gen_batch_size=args.gen_batch_size,
                   context_mode="mdp", base_images=True)
    if "warp" in o.parts:
        out["warpers"] = test_warpers(dict(top_k=1200, top_p=0.95), dict(top_k=0, top_p=0.95))
        print(json.dumps(out), flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    img0 = tok.convert_tokens_to_ids("<I0>")
    nimg = sum(1 for t in tok.get_vocab() if t.startswith("<I") and t[2:-1].isdigit())
    ds = GenEval2PromptDataset(args.data_path, seed=0, rank=0, world_size=1)
    batches = [int(b) for b in o.batches.split(",")]
    prompts = next(ds.iterate(max(batches + [o.n_judge])))

    model = ro = ro_fast = None
    if "policy" in o.parts or "judge" in o.parts:   # judge: images sampled by the policy
        model = tg.load_policy(args, device)
        model.eval()
        ro = TreeRollout(tok, RolloutConfig(**rcfg_kw), img0, nimg, device)
        ro_fast = TreeRollout(tok, RolloutConfig(**rcfg_kw), img0, nimg, device)
        fs = attach_fast_sampler(ro_fast, model)
    if "policy" in o.parts:
        B = 12
        rows = [ro.make_prefix(p["prompt"]) for p in prompts[:B]]
        # (1) Greedy image tokens, adapter off: HF generate(do_sample=False) vs the graph.
        with model.disable_adapter():
            ids, mask = ro._left_pad(rows)
            hf = model.generate(input_ids=ids, attention_mask=mask, min_new_tokens=729, max_new_tokens=729,
                                do_sample=False, logits_processor=ro.image_proc, pad_token_id=ro.pad_id,
                                use_cache=True)[:, ids.shape[1]:].tolist()
            fast = fs.generate(ids, mask, 729, "img_greedy").tolist()
        pref = [agree_prefix(a, b) for a, b in zip(hf, fast)]
        out["img_greedy_common_prefix"] = pref
        out["img_greedy_token_agreement"] = round(sum(x == y for a, b in zip(hf, fast) for x, y in zip(a, b)) / (B * 729), 4)
        # (1b) Is the graph's greedy token HF's argmax? Teacher-force HF on the graph's greedy image and
        # measure the logit gap between HF's best image token and the graph's choice at each position.
        def hf_gaps(img_rows):
            gaps = []
            for c0 in range(0, len(img_rows), 2):
                seqs = [r + im for r, im in zip(rows[c0:c0 + 2], img_rows[c0:c0 + 2])]
                ids2, m2 = ro._left_pad(seqs)
                with torch.no_grad(), model.disable_adapter():
                    lg = model(input_ids=ids2, attention_mask=m2).logits[:, -730:-1, img0:img0 + nimg].float()
                tgt = ids2[:, -729:] - img0
                gaps.append((lg.max(-1).values - lg.gather(-1, tgt[..., None]).squeeze(-1)).flatten())
            return torch.cat(gaps)
        for name, seqs in (("fast", fast), ("hf", hf)):
            gap = hf_gaps(seqs)
            out[f"img_greedy_{name}_gap_under_hf"] = {"max": round(float(gap.max()), 3), "mean": round(float(gap.mean()), 4),
                                                      "frac_gt_0.1": round(float((gap > 0.1).float().mean()), 4)}
        # (2) Greedy critiques (adapter on), mdp reflection rows on those images.
        refl_rows = [r + im + ro.reflect_splice for r, im in zip(rows, hf)]
        a = ro._sample_reflections(model, refl_rows)
        b = ro_fast._sample_reflections(model, refl_rows)
        out["critique_greedy_identical"] = sum(x == y for x, y in zip(a, b))
        out["critique_greedy_n"] = B
        out["critique_examples"] = [tok.decode(a[0]), tok.decode(b[0])]
        # (3) Sampled images: teacher-forced mean log-prob under HF (same distribution -> same mean).
        def mean_logp(img_rows):
            tot = []
            for c0 in range(0, len(img_rows), 2):
                seqs = [r + im for r, im in zip(rows[c0:c0 + 2], img_rows[c0:c0 + 2])]
                ids2, m2 = ro._left_pad(seqs)
                with torch.no_grad(), model.disable_adapter():
                    lg = model(input_ids=ids2, attention_mask=m2).logits[:, -730:-1, img0:img0 + nimg].float()
                tgt = ids2[:, -729:] - img0
                tot.append(torch.log_softmax(lg, -1).gather(-1, tgt[..., None]).squeeze(-1).mean(-1))
                del lg
            per_img = torch.cat(tot)
            return float(per_img.mean()), float(per_img.std() / len(per_img) ** 0.5)
        rows = [ro.make_prefix(p["prompt"]) for p in prompts[:o.n_judge]]
        hf_img = ro._sample_images(model, rows)
        fast_img = ro_fast._sample_images(model, rows)
        print(json.dumps(out), flush=True)
        out["img_sampled_mean_logp_hf_and_se"] = [round(x, 4) for x in mean_logp(hf_img)]
        out["img_sampled_mean_logp_fast_and_se"] = [round(x, 4) for x in mean_logp(fast_img)]
        print(json.dumps(out), flush=True)
        # (4) Timings.
        for B in batches:
            ps = (prompts * 4)[:B]
            dr = [ro.make_prefix(p["prompt"]) for p in ps]
            _, t_fast0 = timed(lambda: ro_fast._sample_images(model, dr))   # includes graph capture
            imgs, t_fast = timed(lambda: ro_fast._sample_images(model, dr))
            refine = [d + i + ro.reflect_splice + ro._encode(" The image is missing a red apple.") + ro.image_splice
                      for d, i in zip(dr, imgs)]
            _, t_fast_ref0 = timed(lambda: ro_fast._sample_images(model, refine))
            _, t_fast_ref = timed(lambda: ro_fast._sample_images(model, refine))
            rr = [d + i + ro.reflect_splice for d, i in zip(dr, imgs)]
            _, t_refl_fast0 = timed(lambda: ro_fast._sample_reflections(model, rr))
            _, t_refl_fast = timed(lambda: ro_fast._sample_reflections(model, rr))
            _, t_refl_hf = timed(lambda: ro._sample_reflections(model, rr))
            out[f"time_b{B}"] = {"img_draft_fast": round(t_fast, 2), "img_draft_fast_first": round(t_fast0, 2),
                                 "img_refine_fast": round(t_fast_ref, 2), "img_refine_fast_first": round(t_fast_ref0, 2),
                                 "refl_fast": round(t_refl_fast, 2), "refl_fast_first": round(t_refl_fast0, 2),
                                 "refl_hf": round(t_refl_hf, 2)}
            print(json.dumps(out), flush=True)
        out["graphs"] = dict(fs.stats)
        out["max_mem_gb_policy"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)

    if "detok" in o.parts or "judge" in o.parts:
        dec = tg.ImageDecoder(args, device)
        dec_fast = tg.ImageDecoder(args, device)
        ffs = attach_fast_detok(dec_fast.tok)
        g = torch.Generator().manual_seed(1)
        if ro is not None:
            ro_rows = [ro.make_prefix(p["prompt"]) for p in prompts[:o.n_judge]]
            imgs = ro_fast._sample_images(model, ro_rows)
            codes = [[t - img0 for t in im] for im in imgs]
            if "policy" not in o.parts:   # free the policy for the decoders
                import gc
                model = ro = ro_fast = fs = imgs = None
                gc.collect()
                torch.cuda.empty_cache()
        else:
            codes = torch.randint(0, nimg, (o.n_judge, 729), generator=g).tolist()
        if "detok" in o.parts:
            # Greedy AR de-tokenizer tokens: stock generate(sample_logits=False) vs the graph.
            from tok.ar_dtok.generate import generate as stock_generate
            m = dec.tok.ar_model
            with torch.inference_mode():
                cidx = torch.tensor(codes[:8], device=device)
                enc = dec.tok.encoder.decode_from_bottleneck(cidx)
                with m.sampling():
                    s_tok = stock_generate(m, enc, m.max_seq_length, cfg_scale=args.cfg_scale, cfg_interval=-1,
                                           temperature=1.0, top_k=0, top_p=1.0, sample_logits=False).tolist()
                ffs.greedy = True
                f_tok = dec_fast.tok.ar_model.sample(dec_fast.tok.encoder.decode_from_bottleneck(cidx),
                                                     cfg_scale=args.cfg_scale).tolist()
                ffs.greedy = False
            out["detok_greedy_common_prefix"] = [agree_prefix(a, b) for a, b in zip(s_tok, f_tok)]
            out["detok_greedy_token_agreement"] = round(
                sum(x == y for a, b in zip(s_tok, f_tok) for x, y in zip(a, b)) / (8 * len(s_tok[0])), 4)
            for B in batches + [128]:
                cs = (codes * 4)[:B]
                _, t0 = timed(lambda: dec_fast.decode_pils(cs))
                _, t1 = timed(lambda: dec_fast.decode_pils(cs))
                _, t2 = timed(lambda: dec.decode_pils(cs)) if B <= 32 else (None, float("nan"))
                out[f"detok_time_b{B}"] = {"fast_first": round(t0, 2), "fast": round(t1, 2), "stock": round(t2, 2)}
                print(json.dumps(out), flush=True)
        if "judge" in o.parts:
            from llava.train.rl.pixel_reward import PixelVQAReward
            from llava.train.rl.reward import RewardConfig
            vqa = [p["vqa_list"] for p in prompts[:o.n_judge]]
            res = {}
            for name, d in (("stock", dec), ("fast", dec_fast)):
                r = PixelVQAReward(d.decode_pils, args.reward_server_url,
                                   RewardConfig(batch_size=16, answer_suffix=args.answer_suffix, scale=0, alpha=1.0),
                                   images_per_request=args.reward_images_per_request,
                                   decode_chunk=args.reward_decode_batch)
                ams = []
                for rep in range(2):
                    (am, _, _), t = timed(lambda: r.score_images(codes, vqa))
                    ams.append(am)
                    res[f"{name}_score_time_rep{rep}"] = round(t, 2)
                res[f"{name}_am_mean"] = round(sum(sum(a) for a in ams) / (2 * len(codes)), 4)
                res[f"{name}_am_rescore_absdiff"] = round(sum(abs(x - y) for x, y in zip(*ams)) / len(codes), 4)
            res["stock_vs_fast_absdiff"] = None
            out["judge"] = res
    print("FINAL", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
