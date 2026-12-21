"""CUDA-graph decoding for the Tar policy (Qwen2 + peft LoRA): a drop-in for
``TreeRollout._sample_images_as_is`` and ``TreeRollout._sample_reflections``.

Why: HF ``generate`` re-enters Python for every token (cache bookkeeping, mask
building, logits processors, per-layer peft dispatch). An image is 729 decode
steps at batch 6-160, so the GPU mostly waits on the CPU. Here the prompt is
prefilled with one ordinary HF forward (row chunks, same masks / positions as
``generate``), its KV is copied into a static cache, and every later token is
one replay of a captured CUDA graph that embeds, runs the 28 layers, samples,
writes the KV slot and advances the position -- no host work per token.

Sampling is the same as ``generate`` with the rollout's processors:
images: logits restricted to the image vocabulary, / temperature, top-k, top-p;
text: image vocabulary masked out, greedy or temperature / top-k / top-p.
A draw from the filtered distribution uses the exponential race
(argmax p_i / E_i, E_i ~ Exp(1)), which is exactly a categorical draw and is
capturable. Outputs differ from HF only through bf16 kernel numerics and the
random stream.

Graphs are keyed by (batch bucket, cache length bucket, task, adapter state):
a graph replays the peft branch it was captured under, so adapter on / off
(``disable_adapter``) and merged weights each get their own graph. Weights are
read in place at replay, so optimizer updates of the LoRA weights are seen.
One flat KV buffer per layer backs every graph (they never run concurrently).
"""

import math
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


# torch 2.1 captures random ops only through the global CUDA generator, which is then in capture
# mode: any other random draw, or a graph replay (it advances the generator), from another thread
# fails ("CUDA generator expects graph capture to be underway"). --overlap_scoring runs the
# de-tokenizer on a thread next to the policy, so every capture, replay and eager draw of both
# samplers holds this lock.
RNG_LOCK = threading.RLock()


def _bucket(n: int, buckets: Sequence[int]) -> int:
    for b in buckets:
        if n <= b:
            return b
    raise ValueError(f"batch {n} above the largest bucket {buckets[-1]}")


def _decode_attention(q, k, v, mask, scale):
    """softmax(q k^T * scale, masked) v for a few query rows over a static cache, as HF's eager
    attention computes it: bf16 matmuls, the softmax in float32. ``mask``: bool, True = attend."""
    s = torch.matmul(q, k.transpose(-1, -2)).float() * scale
    s = s.masked_fill(~mask, float("-inf"))
    return torch.matmul(s.softmax(-1).to(v.dtype), v)


class _Static:
    """Static tensors of one captured graph."""

    def __init__(self, B: int, L: int, n_new: int, device):
        self.tok = torch.zeros(B, 1, dtype=torch.long, device=device)
        self.pos = torch.zeros(B, 1, dtype=torch.long, device=device)
        self.slot = torch.zeros(1, dtype=torch.long, device=device)
        self.step = torch.zeros(1, dtype=torch.long, device=device)
        self.valid = torch.zeros(B, L, dtype=torch.bool, device=device)
        self.out = torch.zeros(B, n_new, dtype=torch.long, device=device)
        self.done = torch.zeros(B, dtype=torch.bool, device=device)
        self.graph: Optional[torch.cuda.CUDAGraph] = None


class FastSampler:
    def __init__(self, model, img_start: int, img_end: int, stop_ids: Sequence[int],
                 max_batch: int, img_cfg: dict, text_cfg: dict,
                 batch_buckets: Sequence[int] = (8, 16, 32, 48, 64, 96, 128, 160, 192, 256),
                 len_bucket: int = 256, prefill_rows: int = 32):
        self.model = model
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.lm, self.head, cfg = base.model, base.lm_head, base.config
        self.n_layers = cfg.num_hidden_layers
        self.n_kv = cfg.num_key_value_heads
        self.n_heads = cfg.num_attention_heads
        self.hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.group = self.n_heads // self.n_kv
        assert not cfg.use_sliding_window, "sliding-window attention is not handled"
        self.dtype = self.head.weight.dtype
        self.device = self.head.weight.device
        self.img_start, self.img_end = img_start, img_end
        self.stop_ids = torch.tensor(sorted(set(stop_ids)), dtype=torch.long, device=self.device)
        self.img_cfg, self.text_cfg = img_cfg, text_cfg
        self.buckets = sorted({b for b in batch_buckets if b < max_batch} | {max_batch})
        self.len_bucket = len_bucket
        self.prefill_rows = prefill_rows
        self.graphs: Dict[tuple, _Static] = {}
        self.pool = None
        self.kbuf: List[torch.Tensor] = []
        self.vbuf: List[torch.Tensor] = []
        self.buf_elems = 0
        from peft.tuners.lora import LoraLayer
        self.lora_layers = [m for m in model.modules() if isinstance(m, LoraLayer)]
        self.stats = {"graphs": 0, "capture_s": 0.0}

    # -- bookkeeping -------------------------------------------------------------

    def _adapter_state(self) -> tuple:
        if not self.lora_layers:
            return (False, False)
        m = self.lora_layers[0]
        return (bool(m.disable_adapters), bool(m.merged))

    def _kv_views(self, B: int, L: int):
        need = B * self.n_kv * L * self.hd
        if need > self.buf_elems:
            # Grow the backing buffers: every captured graph points at the old ones.
            self.graphs.clear()
            self.pool = None   # a fresh pool: re-capturing into one whose graphs were freed trips torch 2.1
            self.kbuf = self.vbuf = []
            torch.cuda.empty_cache()
            self.kbuf = [torch.zeros(need, dtype=self.dtype, device=self.device) for _ in range(self.n_layers)]
            self.vbuf = [torch.zeros(need, dtype=self.dtype, device=self.device) for _ in range(self.n_layers)]
            self.buf_elems = need
        shape = (B, self.n_kv, L, self.hd)
        return ([k[:need].view(shape) for k in self.kbuf], [v[:need].view(shape) for v in self.vbuf])

    # -- sampling -----------------------------------------------------------------

    def _pick(self, logits: torch.Tensor, task: str) -> torch.Tensor:
        """logits (B, V) float32 -> next token ids (B,), as HF generate with the rollout's processors."""
        if task == "img_greedy":   # tests only: compares with HF generate(do_sample=False)
            return logits[:, self.img_start:self.img_end].argmax(-1) + self.img_start
        if task == "img":
            c = self.img_cfg
            x = logits[:, self.img_start:self.img_end] / max(c["temperature"], 1e-5)
            return self._top_k_top_p_draw(x, c["top_k"], c["top_p"]) + self.img_start
        x = logits.clone()
        x[:, self.img_start:self.img_end] = float("-inf")
        if task == "text_greedy":
            return x.argmax(-1)
        c = self.text_cfg
        return self._top_k_top_p_draw(x / max(c["temperature"], 1e-5), c["top_k"], c["top_p"])

    @staticmethod
    def _top_k_top_p_probs(x: torch.Tensor, top_k: int, top_p: float):
        """HF TopKLogitsWarper then TopPLogitsWarper (min_tokens_to_keep=1) on logits ``x`` (B, V).
        Returns (idx, p): candidate token ids (B, K), ascending by logit, and their renormalised
        probabilities (0 for filtered candidates)."""
        if top_k and 0 < top_k < x.shape[-1]:
            vals, idx = torch.topk(x, top_k, dim=-1)            # descending
            vals, idx = vals.flip(-1), idx.flip(-1)              # ascending, as HF's top-p sorts
        else:
            vals, idx = torch.sort(x, dim=-1)                     # ascending
        if top_p < 1.0:
            cum = vals.softmax(-1).cumsum(-1)
            remove = cum <= (1.0 - top_p)
            remove[:, -1] = False
            vals = vals.masked_fill(remove, float("-inf"))
        return idx, vals.softmax(-1)

    @staticmethod
    def _top_k_top_p_draw(x: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
        """A categorical draw from the filtered distribution (exponential race: capturable)."""
        idx, p = FastSampler._top_k_top_p_probs(x, top_k, top_p)
        e = torch.empty_like(p).exponential_(1.0)
        j = (p / e).argmax(-1, keepdim=True)
        return idx.gather(-1, j).squeeze(-1)

    # -- the decode step (captured) -------------------------------------------------

    def _decode_step(self, st: _Static, ks, vs, task: str):
        B = st.tok.shape[0]
        st.valid.index_fill_(1, st.slot, True)
        h = self.lm.embed_tokens(st.tok)
        cos, sin = self.lm.rotary_emb(h, st.pos)
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        mask = st.valid[:, None, None, :]
        for l, layer in enumerate(self.lm.layers):
            a = layer.self_attn
            r = h
            x = layer.input_layernorm(h)
            q = a.q_proj(x).view(B, 1, self.n_heads, self.hd).transpose(1, 2)
            k = a.k_proj(x).view(B, 1, self.n_kv, self.hd).transpose(1, 2)
            v = a.v_proj(x).view(B, 1, self.n_kv, self.hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            ks[l].index_copy_(2, st.slot, k)
            vs[l].index_copy_(2, st.slot, v)
            # GQA without repeating the cache: the group's query heads become the query length.
            # (SDPA, not _decode_attention: as fast here, and its fp32 score accumulation keeps
            # greedy critiques identical to HF's -- 12/12 vs 5/12 with bf16 matmul scores.)
            o = F.scaled_dot_product_attention(q.reshape(B, self.n_kv, self.group, self.hd),
                                               ks[l], vs[l], attn_mask=mask, scale=a.scaling)
            h = r + a.o_proj(o.reshape(B, 1, self.n_heads * self.hd))
            r = h
            h = r + layer.mlp(layer.post_attention_layernorm(h))
        logits = self.head(self.lm.norm(h))[:, 0].float()
        nxt = self._pick(logits, task)
        st.out.index_copy_(1, st.step, nxt[:, None])
        st.done |= torch.isin(nxt, self.stop_ids)
        st.tok.copy_(nxt[:, None])
        st.pos += 1
        st.slot += 1
        st.step += 1

    def _get_graph(self, B: int, L: int, n_new: int, task: str) -> Tuple[_Static, list, list]:
        key = (B, L, n_new, task) + self._adapter_state()
        ks, vs = self._kv_views(B, L)
        st = self.graphs.get(key)
        if st is not None:
            return st, ks, vs
        import time
        t0 = time.time()
        st = _Static(B, L, n_new, self.device)
        st.valid[:, :1] = True
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        with RNG_LOCK:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._decode_step(st, ks, vs, task)
            torch.cuda.current_stream().wait_stream(s)
            st.step.zero_()
            st.slot.zero_()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
                self._decode_step(st, ks, vs, task)
        st.graph = g
        self.graphs[key] = st
        torch.cuda.synchronize()
        self.stats["graphs"] += 1
        self.stats["capture_s"] += time.time() - t0
        return st, ks, vs

    # -- prefill -------------------------------------------------------------------

    def _prefill(self, ids: torch.Tensor, mask: torch.Tensor, ks, vs, task: str) -> torch.Tensor:
        """HF forward over the left-padded prompts (in row chunks), KV into slots [0, W). Returns
        the first sampled token per row, drawn from the last prompt position as ``generate`` does."""
        from transformers import DynamicCache
        W = ids.shape[1]
        first = []
        for r0 in range(0, ids.shape[0], self.prefill_rows):
            r1 = min(r0 + self.prefill_rows, ids.shape[0])
            m = mask[r0:r1]
            pos = m.long().cumsum(-1) - 1
            pos.masked_fill_(m == 0, 1)
            cache = DynamicCache()
            out = self.model(input_ids=ids[r0:r1], attention_mask=m, position_ids=pos,
                             past_key_values=cache, use_cache=True, return_dict=True,
                             logits_to_keep=1)
            for l in range(self.n_layers):
                kl, vl = cache.key_cache[l], cache.value_cache[l]
                ks[l][r0:r1, :, :W].copy_(kl)
                vs[l][r0:r1, :, :W].copy_(vl)
            with RNG_LOCK:
                first.append(self._pick(out.logits[:, -1].float(), task))
            del out, cache
        return torch.cat(first)

    # -- public ------------------------------------------------------------------

    @torch.no_grad()
    def generate(self, ids: torch.Tensor, mask: torch.Tensor, n_new: int, task: str,
                 stop_early: bool = False) -> torch.Tensor:
        """ids / mask: (n, W) left-padded. Returns (n, n_new) new tokens. With ``stop_early``
        (text) decoding ends once every row has produced a stop token; later columns are pad."""
        n, W = ids.shape
        B = _bucket(n, self.buckets)
        if B > n:   # pad the batch with copies of the last row
            ids = torch.cat([ids, ids[-1:].expand(B - n, -1)])
            mask = torch.cat([mask, mask[-1:].expand(B - n, -1)])
        L = int(math.ceil((W + n_new) / self.len_bucket) * self.len_bucket)
        st, ks, vs = self._get_graph(B, L, n_new, task)
        first = self._prefill(ids, mask, ks, vs, task)
        st.valid.zero_()
        st.valid[:, :W] = mask.bool()
        st.tok.copy_(first[:, None])
        st.pos.copy_(mask.long().sum(-1, keepdim=True))
        st.slot.fill_(W)
        st.step.fill_(1)
        st.out.fill_(0)
        st.out[:, 0] = first
        st.done.copy_(torch.isin(first, self.stop_ids))
        for i in range(1, n_new):
            with RNG_LOCK:
                st.graph.replay()
            if stop_early and i % 16 == 0 and bool(st.done[:n].all()):
                break
        return st.out[:n].clone()


def attach_fast_sampler(ro, model, reserve_len: int = 2048):
    """Route a TreeRollout's image and reflection sampling through a FastSampler. The KV buffers
    are sized for (gen_batch_size, reserve_len) up front so later, longer calls do not regrow them
    (which drops every captured graph)."""
    c = ro.cfg
    fs = FastSampler(model, ro.img_start, ro.img_end, ro.text_stop_ids, max_batch=c.gen_batch_size,
                     img_cfg=dict(temperature=c.img_temperature, top_k=c.img_top_k, top_p=c.img_top_p),
                     text_cfg=dict(temperature=c.reflect_temperature, top_k=c.reflect_top_k,
                                   top_p=c.reflect_top_p))

    def sample_images(model_, rows):
        out = []
        for s in range(0, len(rows), c.gen_batch_size):
            ids, mask = ro._left_pad(rows[s:s + c.gen_batch_size])
            gen = fs.generate(ids, mask, c.gen_seq_len, "img")
            if int(gen.min()) < ro.img_start or int(gen.max()) >= ro.img_end:
                raise RuntimeError("image phase sampled a non-image token")
            out.extend(gen.tolist())
        return out

    def sample_reflections(model_, rows):
        out = []
        task = "text_sample" if c.reflect_sample else "text_greedy"
        stops = set(ro.text_stop_ids)
        for s in range(0, len(rows), c.gen_batch_size):
            ids, mask = ro._left_pad(rows[s:s + c.gen_batch_size])
            for row in fs.generate(ids, mask, c.reflect_tokens, task, stop_early=True).tolist():
                cut = len(row)
                for pos, t in enumerate(row):
                    if t in stops:
                        cut = pos
                        break
                out.append(row[:cut])
        return out

    fs._kv_views(fs.buckets[-1], reserve_len)
    ro._sample_images_as_is = sample_images
    ro._sample_reflections = sample_reflections
    ro.fast_sampler = fs
    return fs
