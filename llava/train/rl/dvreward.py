"""AlphaGRPO's Decompositional Verifiable Reward (DVReward) for Tar images.

A port of ``decompositional_verifiable_reward`` in AlphaGRPO's
alpha_grpo/rewards/rewards.py, with the same judge call and arithmetic:

* every prompt carries ``semantic_questions`` and ``quality_questions``
  (yes/no questions, alphagrpo20k format);
* each question is one chat request to an OpenAI-compatible server hosting
  the judge (AlphaGRPO: Qwen3-VL-30B-A3B-Instruct behind sglang; here
  ``vllm serve``) with their system prompt, the image as a JPEG data URL, and
  ``max_tokens=10, temperature=0, top_p=0.9, logprobs=True, top_logprobs=5``;
* a question's score is P(yes) / (P(yes) + P(no)) over the first generated
  token's top-5 candidates, after lower-casing and stripping ``.,?!`` and
  whitespace; if neither appears, 1.0 if the reply is "yes" else 0.0
  (``calculate_confidence_score``);
* semantic score = mean over semantic questions, quality score = mean over
  quality questions (1.0 if a list is empty), overall = sqrt(semantic *
  quality) (``score_method='geometric'``, their default).

Differences from the original, all deliberate:
* JPEG quality 95, which is what their file-server path uploads (the inline
  base64 fallback used PIL's default 75).
* A question that still fails after ``retries`` attempts scores 0.0, as in
  the original, but is counted (``failures``) so the trainer can log it
  instead of silently training on it.

The images are Tar's de-tokenized PNGs. The AR de-tokenizer samples, so the
same codes decode to slightly different pixels each call.
"""

import base64
import io
import json
import math
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

SYSTEM_PROMPT = ("You are an expert visual auditor. Your task is to strictly evaluate an "
                 "AI-generated image against a specific question. Answer only with 'yes' or "
                 "'no'. Do not give other outputs or punctuation marks. If the subjects in the "
                 "question don't exist, answer 'no'.")


def _clean(token: str) -> str:
    return (token.lower().strip().replace(".", "").replace(",", "")
            .replace("?", "").replace("!", ""))


def confidence_score(completion: dict) -> float:
    """``calculate_confidence_score`` from AlphaGRPO, on a chat-completion dict."""
    choice = completion["choices"][0]
    generated = _clean(choice["message"]["content"] or "")
    content = (choice.get("logprobs") or {}).get("content") or []
    p_yes = p_no = 0.0
    if content:
        for item in content[0].get("top_logprobs") or []:
            tok = _clean(item["token"])
            if tok == "yes":
                p_yes += math.exp(item["logprob"])
            elif tok == "no":
                p_no += math.exp(item["logprob"])
    if p_yes + p_no > 0.0:
        return p_yes / (p_yes + p_no)
    return 1.0 if generated == "yes" else 0.0


def question_texts(questions) -> List[str]:
    return [q["question"] if isinstance(q, dict) else str(q) for q in questions]


@dataclass
class DVRewardConfig:
    server_url: str                     # e.g. http://127.0.0.1:8000 (no /v1)
    model_name: str                     # the served model name
    use_logprobs: bool = True           # False = dvreward_binary (reply == "yes")
    score_method: str = "geometric"     # geometric | mean | sum_mean
    max_workers: int = 64               # concurrent requests per rank
    jpeg_quality: int = 95
    timeout: float = 600.0
    retries: int = 10
    decode_chunk: Optional[int] = None  # images per decode call (None: all at once)


class DVReward:
    """Scores image codes against alphagrpo20k-style question lists.

    ``decode_fn(list_of_code_lists) -> list[PIL.Image]`` de-tokenizes on the
    caller's GPU (train_grpo.ImageDecoder.decode_pils). Requests for one decode
    chunk go out on a thread pool while the next chunk decodes.
    """

    def __init__(self, decode_fn: Callable, cfg: DVRewardConfig):
        self.decode_fn = decode_fn
        self.cfg = cfg
        self.url = cfg.server_url.rstrip("/")
        if self.url.endswith("/v1"):
            self.url = self.url[:-3]
        self.failures = 0
        self.requests = 0
        self._lock = threading.Lock()

    # -- server ---------------------------------------------------------------

    def health(self) -> List[str]:
        """Served model ids; raises if the server is down or lacks the model."""
        with urllib.request.urlopen(f"{self.url}/v1/models", timeout=60) as r:
            ids = [m["id"] for m in json.loads(r.read())["data"]]
        if self.cfg.model_name not in ids:
            raise RuntimeError(f"judge server {self.url} serves {ids}, "
                               f"not {self.cfg.model_name!r}")
        return ids

    def _ask(self, image_url: str, question: str) -> float:
        body = json.dumps({
            "model": self.cfg.model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": question},
                ]},
            ],
            "max_tokens": 10, "temperature": 0.0, "top_p": 0.9,
            "logprobs": True, "top_logprobs": 5,
        }).encode()
        last = None
        for attempt in range(self.cfg.retries):
            req = urllib.request.Request(f"{self.url}/v1/chat/completions", data=body,
                                         headers={"Content-Type": "application/json"},
                                         method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.cfg.timeout) as r:
                    completion = json.loads(r.read())
                if self.cfg.use_logprobs:
                    return confidence_score(completion)
                return float(_clean(completion["choices"][0]["message"]["content"] or "") == "yes")
            except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError,
                    IndexError, ValueError) as e:
                last = e
                time.sleep(min(2.0 * (attempt + 1), 20.0))
        with self._lock:
            self.failures += 1
        print(f"[dvreward] question failed after {self.cfg.retries} tries, scored 0: "
              f"{type(last).__name__}: {last}", flush=True)
        return 0.0

    # -- scoring --------------------------------------------------------------

    def _data_url(self, image) -> str:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=self.cfg.jpeg_quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def combine(self, semantic: Sequence[float], quality: Sequence[float]) -> Dict[str, float]:
        sc = sum(semantic) / len(semantic) if semantic else 1.0
        pq = sum(quality) / len(quality) if quality else 1.0
        if self.cfg.score_method == "mean":
            overall = 0.5 * sc + 0.5 * pq
        elif self.cfg.score_method == "sum_mean":
            n = len(semantic) + len(quality)
            overall = (sum(semantic) + sum(quality)) / n if n else 1.0
        elif self.cfg.score_method == "geometric":
            overall = math.sqrt(sc * pq)
        else:
            raise ValueError(f"unknown score_method {self.cfg.score_method}")
        return {"overall": overall, "semantic": sc, "quality": pq}

    def score_pils(self, images, metas: Sequence[dict], pool=None) -> List[Dict[str, float]]:
        """Score already-decoded images. ``metas[i]`` holds ``semantic`` /
        ``quality`` question-text lists."""
        own = pool is None
        pool = pool or ThreadPoolExecutor(max_workers=self.cfg.max_workers)
        try:
            futs = self._submit(images, metas, pool)
            return [self._collect(f) for f in futs]
        finally:
            if own:
                pool.shutdown(wait=True)

    def _submit(self, images, metas, pool):
        out = []
        for image, meta in zip(images, metas):
            url = self._data_url(image)
            sem = [pool.submit(self._ask, url, q) for q in meta["semantic"]]
            qual = [pool.submit(self._ask, url, q) for q in meta["quality"]]
            with self._lock:
                self.requests += len(sem) + len(qual)
            out.append((sem, qual))
        return out

    def _collect(self, futs) -> Dict[str, float]:
        sem, qual = futs
        return self.combine([f.result() for f in sem], [f.result() for f in qual])

    def score_codes(self, codes: Sequence[Sequence[int]], metas: Sequence[dict],
                    keep_images: bool = False):
        """Decode + score. Returns (scores, images or None); scores[i] is
        dict(overall, semantic, quality)."""
        assert len(codes) == len(metas)
        step = self.cfg.decode_chunk or max(len(codes), 1)
        kept = [] if keep_images else None
        pending = []
        with ThreadPoolExecutor(max_workers=self.cfg.max_workers) as pool:
            for s in range(0, len(codes), step):
                images = self.decode_fn(codes[s:s + step])
                pending.extend(self._submit(images, metas[s:s + step], pool))
                if keep_images:
                    kept.extend(images)
            scores = [self._collect(f) for f in pending]
        return scores, kept

    def pop_counters(self) -> Dict[str, float]:
        with self._lock:
            out = {"reward_failures": float(self.failures), "reward_requests": float(self.requests)}
            self.failures = self.requests = 0
        return out
