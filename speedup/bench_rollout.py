"""Times the pieces of one critic-SFT rollout step on one GPU: policy image sampling, critique
sampling, de-tokenizer decode, judge scoring. Run from the repo root, one process, e.g.

    python speedup/bench_rollout.py <train_grpo.py args> -- --batches 12,80 --what img,refl,dec,judge

Everything before "--" goes to train_grpo.parse_args (model / de-tokenizer / reward paths);
the rest is this script's own options.
"""
import argparse
import json
import sys
import time

import torch


def main():
    argv = sys.argv[1:]
    own = []
    if "--" in argv:
        i = argv.index("--")
        argv, own = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser()
    p.add_argument("--batches", default="12,80")
    p.add_argument("--what", default="img,refl,dec,judge")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--sampler", default="hf", help="hf | fast (speedup/fast_sampler)")
    o = p.parse_args(own)
    sys.argv = [sys.argv[0]] + argv

    from transformers import AutoTokenizer
    from llava.train.rl import train_grpo as tg
    from llava.train.rl.dataset import GenEval2PromptDataset
    from llava.train.rl.rollout import RolloutConfig, TreeRollout

    args = tg.parse_args()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    tok = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    img0 = tok.convert_tokens_to_ids("<I0>")
    nimg = sum(1 for t in tok.get_vocab() if t.startswith("<I") and t[2:-1].isdigit())
    t = time.time()
    model = tg.load_policy(args, device)
    print(f"policy loaded in {time.time() - t:.0f}s", flush=True)
    rcfg = RolloutConfig(branch=[1, 1, 1], scale=0, gen_seq_len=729, img_temperature=1.0,
                         img_top_k=1200, img_top_p=0.95, reflect_tokens=128, reflect_sample=False,
                         reflect_temperature=1.0, reflect_top_k=0, reflect_top_p=0.95,
                         gen_batch_size=args.gen_batch_size, context_mode="mdp", base_images=True)
    ro = TreeRollout(tok, rcfg, img0, nimg, device)
    if o.sampler == "fast":
        from llava.train.rl.fast_sampler import attach_fast_sampler
        attach_fast_sampler(ro, model)
    model.eval()

    ds = GenEval2PromptDataset(args.data_path, seed=0, rank=0, world_size=1)
    prompts = next(ds.iterate(max(int(b) for b in o.batches.split(","))))

    def sync_time(fn):
        torch.cuda.synchronize()
        t0 = time.time()
        out = fn()
        torch.cuda.synchronize()
        return out, time.time() - t0

    res = {}
    decoder = reward = None
    if "dec" in o.what or "judge" in o.what:
        decoder = tg.ImageDecoder(args, device)
    if "judge" in o.what:
        from llava.train.rl.pixel_reward import PixelVQAReward
        from llava.train.rl.reward import RewardConfig
        reward = PixelVQAReward(decoder.decode_pils, args.reward_server_url,
                                RewardConfig(batch_size=16, answer_suffix=args.answer_suffix, scale=0, alpha=1.0),
                                images_per_request=args.reward_images_per_request,
                                decode_chunk=args.reward_decode_batch)
        print("judge:", reward.health(), flush=True)

    for B in [int(b) for b in o.batches.split(",")]:
        ps = (prompts * ((B + len(prompts) - 1) // len(prompts)))[:B]
        drafts_rows = [ro.make_prefix(p["prompt"]) for p in ps]
        for r in range(o.repeats):
            if "img" in o.what:
                imgs, dt = sync_time(lambda: ro._sample_images(model, drafts_rows))
                res[f"img_draft_b{B}_r{r}"] = dt
                # Refinement rows (mdp): prefix + draft + critique splice + image splice.
                refine_rows = [d + i + ro.reflect_splice + ro._encode(" The image is missing a red apple.")
                               + ro.image_splice for d, i in zip(drafts_rows, imgs)]
                _, dt = sync_time(lambda: ro._sample_images(model, refine_rows))
                res[f"img_refine_b{B}_r{r}"] = dt
            else:
                g = torch.Generator().manual_seed(0)
                imgs = torch.randint(img0, img0 + nimg, (B, 729), generator=g).tolist()
            codes = [[t - img0 for t in im] for im in imgs]
            if "refl" in o.what:
                rows = [d + i + ro.reflect_splice for d, i in zip(drafts_rows, imgs)]
                _, dt = sync_time(lambda: ro._sample_reflections(model, rows))
                res[f"refl_greedy_b{B}_r{r}"] = dt
            if "dec" in o.what:
                _, dt = sync_time(lambda: decoder.decode_pils(codes))
                res[f"decode_b{B}_r{r}"] = dt
            if "judge" in o.what:
                (am, _, pq), dt = sync_time(lambda: reward.score_images(codes, [p["vqa_list"] for p in ps]))
                res[f"score_b{B}_r{r}"] = dt
                res[f"score_b{B}_n_questions"] = sum(len(q) for q in pq)
            print(json.dumps({k: round(v, 2) for k, v in res.items()}), flush=True)
    print("FINAL", json.dumps({k: round(v, 2) for k, v in res.items()}), flush=True)


if __name__ == "__main__":
    main()
