"""Precompute the adapter-independent depth-0 half of a --critic_sft --base_images step.

With --base_images every image is drawn by the base model, so for a prompt the draft, its
scores, its oracle critique and the scores of its --sft_test_refines refinements under that
critique never depend on the critic being trained. This script samples them once, with the
same code the training step uses (train_grpo._make_roots / _oracle_tests / score_nodes), and
train_grpo.py --depth0_cache reads them back; only the policy's critique, the depth-1 image and
its tests stay online.

One process per GPU, each on its shard of the prompts (in file order), all writing into OUT:

    OUT/meta.json                 the settings the cache is valid for (train_grpo checks them)
    OUT/shard_<i>_of_<n>.jsonl.gz one record per (prompt, draft):
        {"key", "set", "idx", "draft", "codes": [729 ints], "per_question": [...],
         "tests_am": [R floats] (only for a draft that fails a question), "tests_pq": [[...]]}

Resumable: a shard skips the (key, draft) pairs it already wrote; a partly written final line is
dropped. Takes train_grpo.py's arguments (model, de-tokenizer, judge URL, --oracle_fail_threshold,
--reward_scorings, --sft_test_refines, sampling flags, --fast_sampler / --fast_detok) plus its own options:

    python llava/train/rl/precompute_depth0.py <train_grpo args> --cache_out OUT --shard 0 --num_shards 6 \
        --drafts_per_prompt 1 --prompts_per_batch 24

Under torchrun, --shard / --num_shards default to RANK / WORLD_SIZE (no process group is made).
"""

import argparse
import gzip
import json
import os
import sys
import time

import torch


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--cache_out", required=True)
    p.add_argument("--shard", type=int, default=int(os.environ.get("RANK", 0)))
    p.add_argument("--num_shards", type=int, default=int(os.environ.get("WORLD_SIZE", 1)))
    p.add_argument("--drafts_per_prompt", type=int, default=1)
    p.add_argument("--prompts_per_batch", type=int, default=24)
    p.add_argument("--max_prompts", type=int, default=None, help="per shard (tests)")
    o, rest = p.parse_known_args(sys.argv[1:])   # everything else goes to train_grpo.parse_args
    sys.argv = [sys.argv[0]] + rest

    from transformers import AutoTokenizer
    from llava.train.rl import train_grpo as tg
    from llava.train.rl.dataset import GenEval2PromptDataset
    from llava.train.rl.pixel_reward import PixelVQAReward
    from llava.train.rl.reward import RewardConfig
    from llava.train.rl.rollout import RolloutConfig, TreeRollout

    args = tg.parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed * 1_000_003 + o.shard)
    thr, R = args.oracle_fail_threshold, args.sft_test_refines

    os.makedirs(o.cache_out, exist_ok=True)
    meta = {"oracle_fail_threshold": thr, "reward_scorings": args.reward_scorings, "sft_test_refines": R,
            "drafts_per_prompt": o.drafts_per_prompt, "model_name_or_path": args.model_name_or_path,
            "data_path": args.data_path, "cfg_scale": args.cfg_scale, "img_temperature": args.img_temperature,
            "img_top_k": args.img_top_k, "img_top_p": args.img_top_p, "answer_suffix": args.answer_suffix,
            "context_mode": args.context_mode}
    meta_path = os.path.join(o.cache_out, "meta.json")
    if o.shard == 0 and not os.path.exists(meta_path):
        with open(meta_path + f".tmp{os.getpid()}", "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(meta_path + f".tmp{os.getpid()}", meta_path)
    else:
        for _ in range(60):
            if os.path.exists(meta_path):
                break
            time.sleep(5)
        with open(meta_path) as f:
            old = json.load(f)
        diff = {k: (old.get(k), v) for k, v in meta.items() if old.get(k) != v}
        assert not diff, f"{meta_path} was written with other settings: {diff}"

    tok = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    img0 = tok.convert_tokens_to_ids("<I0>")
    nimg = sum(1 for t in tok.get_vocab() if t.startswith("<I") and t[2:-1].isdigit())
    model = tg.load_policy(args, device)
    model.eval()
    rcfg = RolloutConfig(branch=[o.drafts_per_prompt, 1, 1], scale=args.scale, gen_seq_len=args.gen_seq_len,
                         img_temperature=args.img_temperature, img_top_k=args.img_top_k,
                         img_top_p=args.img_top_p, reflect_tokens=args.reflect_tokens,
                         gen_batch_size=args.gen_batch_size, context_mode=args.context_mode, base_images=True)
    ro = TreeRollout(tok, rcfg, img0, nimg, device)
    if args.fast_sampler:
        from llava.train.rl.fast_sampler import attach_fast_sampler
        attach_fast_sampler(ro, model)
    decoder = tg.ImageDecoder(args, device)
    reward = PixelVQAReward(decoder.decode_pils, args.reward_server_url,
                            RewardConfig(batch_size=args.reward_batch_size, answer_suffix=args.answer_suffix,
                                         scale=args.scale, alpha=args.alpha),
                            images_per_request=args.reward_images_per_request,
                            decode_chunk=args.reward_decode_batch)
    reward.health()
    if args.reward_scorings > 1:
        reward = tg.RepeatedScoringReward(reward, args.reward_scorings)

    rows = GenEval2PromptDataset(args.data_path, seed=0, rank=0, world_size=1).rows[o.shard::o.num_shards]
    if o.max_prompts:
        rows = rows[:o.max_prompts]
    path = os.path.join(o.cache_out, f"shard_{o.shard}_of_{o.num_shards}.jsonl.gz")
    done = set()
    if os.path.exists(path):
        good = []
        with gzip.open(path, "rt") as f:
            try:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        break
                    good.append(line if line.endswith("\n") else line + "\n")
                    done.add((r["key"], r["draft"]))
            except (EOFError, OSError):   # a gzip stream cut short by a time limit
                pass
        with gzip.open(path + ".tmp", "wt") as f:   # rewrite without a torn tail
            f.writelines(good)
        os.replace(path + ".tmp", path)
    todo = [r for r in rows if any((tg.prompt_key(r), d) not in done for d in range(o.drafts_per_prompt))]
    print(f"[shard {o.shard}/{o.num_shards}] {len(rows)} prompts, {len(rows) - len(todo)} done, "
          f"{len(todo)} to go -> {path}", flush=True)

    t_start, n_img = time.time(), 0
    for b0 in range(0, len(todo), o.prompts_per_batch):
        prompts = todo[b0:b0 + o.prompts_per_batch]
        t0 = time.time()
        roots = tg._make_roots(ro, prompts, o.drafts_per_prompt)
        for n, img in zip(roots, ro._sample_images(model, [n.seq for n in roots])):
            tg._set_image(n, ro, img)
        tg.score_nodes(roots, prompts, reward)
        failing = [n for n in roots if tg._fails(n, thr)]
        tests = tg._oracle_tests(model, ro, failing, prompts, thr, R)
        tg.score_nodes(tests, prompts, reward)
        tests_of = {}
        for t in tests:
            tests_of.setdefault(id(t.parent), []).append(t)
        with gzip.open(path, "at") as f:
            for i, n in enumerate(roots):   # _make_roots: drafts 0..K-1 of each prompt, in order
                pr = prompts[n.prompt_idx]
                key, draft = tg.prompt_key(pr), i % o.drafts_per_prompt
                if (key, draft) in done:
                    continue
                rec = {"key": key, "set": pr["set"], "idx": pr["idx"], "draft": draft,
                       "codes": n.codes, "per_question": [round(q, 6) for q in n.per_question]}
                ts = tests_of.get(id(n), [])
                if ts:
                    rec["tests_am"] = [round(t.am, 6) for t in ts]
                    rec["tests_pq"] = [[round(q, 6) for q in t.per_question] for t in ts]
                f.write(json.dumps(rec) + "\n")
        n_img += len(roots) + len(tests)
        el = time.time() - t_start
        print(f"[shard {o.shard}] {min(b0 + o.prompts_per_batch, len(todo))}/{len(todo)} prompts, "
              f"{len(roots)} drafts + {len(tests)} tests in {time.time() - t0:.0f}s "
              f"({n_img / el:.2f} images/s overall)", flush=True)
    print(f"[shard {o.shard}] finished", flush=True)


if __name__ == "__main__":
    main()
