"""CUDA-graph decoding for the AR de-tokenizer (tok/ar_dtok, LlamaGen-style with a static KV
cache): a drop-in for ``ar_model.sample`` as ``MMAutoEncoder.ar_sample`` calls it.

The stock loop (tok/ar_dtok/generate.py) launches every layer's kernels from Python for each of
the ~1024 tokens of an image, so at decode batch 8-128 the GPU waits on the host (17 s for 12
images on an A100). Here the prefill stays eager and each later token is one replay of a graph
that runs the model on the full static cache (the causal mask hides the unfilled slots, the
same attention the stock loop computes on the cache cut to its filled length), applies CFG,
draws the token and advances the position.

Sampling is the stock one for MMAutoEncoder's arguments (temperature 1, no top-k / top-p): a
categorical draw from softmax(logits), done as argmax(p / E), E ~ Exp(1) (capturable). Other
temperature / top-k / top-p values fall back to the stock loop.
"""

from typing import Dict, Sequence

import torch
import torch.nn.functional as F

from llava.train.rl.fast_sampler import RNG_LOCK


class _DetokStatic:
    def __init__(self, B: int, n_new: int, device):
        self.tok = torch.zeros(B, 1, dtype=torch.long, device=device)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)
        self.step = torch.zeros(1, dtype=torch.long, device=device)
        self.out = torch.zeros(B, n_new, dtype=torch.long, device=device)
        self.caches = None
        self.mask = None
        self.graph = None


class FastARSampler:
    def __init__(self, ar_model, buckets: Sequence[int] = (8, 16, 32, 64, 128)):
        self.m = ar_model
        self.buckets = sorted(buckets)
        self.graphs: Dict[tuple, _DetokStatic] = {}
        self.pool = None
        self.kbuf, self.vbuf, self.buf_elems = [], [], 0
        self.stock_sample = ar_model.sample
        self.greedy = False   # tests only: argmax instead of a draw

    def _bucket(self, n):
        for b in self.buckets:
            if n <= b:
                return b
        return n   # above the largest bucket: a graph of its own size

    def _draw(self, logits):
        p = F.softmax(logits.float(), dim=-1)
        if self.greedy:
            return p.argmax(-1)
        return (p / torch.empty_like(p).exponential_(1.0)).argmax(-1)

    def _caches(self, Bc, seq_len, device):
        """KV caches for batch Bc as views of one flat buffer per layer (every graph shares it: they
        never run at once), and the causal mask as an expanded view (it is the same for every row).
        setup_caches would allocate ~0.5 GB per image per bucket."""
        from tok.ar_dtok.ar_model import KVCache, find_multiple
        m = self.m
        assert seq_len == m.max_seq_length + m.cls_token_num
        L = find_multiple(seq_len, 8)
        H = m.config.n_head
        hd = m.config.dim // H
        need = Bc * H * L * hd
        dtype = m.tok_embeddings.weight.dtype
        if need > self.buf_elems:
            self.graphs.clear()
            self.pool = None
            self.kbuf = self.vbuf = []
            torch.cuda.empty_cache()
            self.kbuf = [torch.zeros(need, dtype=dtype, device=device) for _ in m.layers]
            self.vbuf = [torch.zeros(need, dtype=dtype, device=device) for _ in m.layers]
            self.buf_elems = need
        caches = []
        for kb, vb in zip(self.kbuf, self.vbuf):
            c = KVCache(1, 8, H, hd, dtype).to(device)
            c.k_cache = kb[:need].view(Bc, H, L, hd)
            c.v_cache = vb[:need].view(Bc, H, L, hd)
            caches.append(c)
        mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device=device)).unsqueeze(0).expand(Bc, L, L)
        return caches, mask

    def _install(self, st):
        for b, c in zip(self.m.layers, st.caches):
            b.attention.kv_cache = c
        self.m.causal_mask = st.mask

    def _step(self, st, cfg_scale):
        x = st.tok
        if cfg_scale > 1.0:
            x = torch.cat([x, x])
        logits, _ = self.m(x, cond_idx=None, input_pos=st.pos, kv_len=None)
        logits = logits[:, -1, :]
        if cfg_scale > 1.0:
            cond, uncond = torch.split(logits, logits.shape[0] // 2, dim=0)
            logits = uncond + (cond - uncond) * cfg_scale
        nxt = self._draw(logits)
        st.out.index_copy_(1, st.step, nxt[:, None])
        st.tok.copy_(nxt[:, None])
        st.pos += 1
        st.step += 1

    def _get(self, B, T, n_new, cfg_scale, device):
        key = (B, T, n_new, cfg_scale, self.greedy)
        st = self.graphs.get(key)
        if st is not None:
            self._install(st)
            return st
        st = _DetokStatic(B, n_new, device)
        Bc = B * 2 if cfg_scale > 1.0 else B
        st.caches, st.mask = self._caches(Bc, T + n_new, device)
        self._install(st)
        st.pos.fill_(T)
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        with RNG_LOCK:   # see fast_sampler.RNG_LOCK
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._step(st, cfg_scale)
            torch.cuda.current_stream().wait_stream(s)
            st.pos.fill_(T)
            st.step.zero_()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool, capture_error_mode="thread_local"):
                self._step(st, cfg_scale)
        st.graph = g
        self.graphs[key] = st
        return st

    @torch.inference_mode()
    def sample(self, c, cfg_scale=2.0, cfg_interval=-1, temperature=1.0, top_k=0, top_p=1.0,
               seq_length=None):
        m = self.m
        if (temperature != 1.0 or top_k or top_p < 1.0 or cfg_interval > -1
                or m.model_type not in ("indice_cond", "clip_cond") or m.frame_prediction):
            return self.stock_sample(c, cfg_scale=cfg_scale, cfg_interval=cfg_interval,
                                     temperature=temperature, top_k=top_k, top_p=top_p,
                                     seq_length=seq_length)
        n_new = m.max_seq_length if seq_length is None else seq_length
        n = c.shape[0]
        B = self._bucket(n)
        if B > n:
            c = torch.cat([c, c[-1:].expand(B - n, *c.shape[1:])])
        T = m.cls_token_num
        with m.sampling():
            st = self._get(B, T, n_new, cfg_scale, c.device)
            if cfg_scale > 1.0:   # the null condition of tok/ar_dtok/generate.py
                null = torch.ones_like(c) * m.cond_vocab_size if m.model_type == "indice_cond" else torch.zeros_like(c)
                cond = torch.cat([c, null])
            else:
                cond = c
            input_pos = torch.arange(0, T, device=c.device)
            logits, _ = m(None, cond, input_pos, kv_len=T)
            logits = logits[:, -1, :]
            if cfg_scale > 1.0:
                cl, ul = torch.split(logits, logits.shape[0] // 2, dim=0)
                logits = ul + (cl - ul) * cfg_scale
            with RNG_LOCK:
                first = self._draw(logits)
            st.tok.copy_(first[:, None])
            st.pos.fill_(T)
            st.step.fill_(1)
            st.out[:, 0] = first
            for _ in range(1, n_new):
                with RNG_LOCK:
                    st.graph.replay()
            return st.out[:n].clone()


def _attention_forward(self, x, input_pos=None, mask=None):
    """tok/ar_dtok Attention.forward with single-token decode steps done by plain matmuls. With a
    mask, SDPA runs the memory-efficient kernel, whose 64-row query tiles hold one row at decode:
    59% of the de-tokenizer's GPU time on an A100 (222 us per layer per token at batch 12). Same
    math as HF's eager attention (bf16 matmuls, fp32 softmax). Other calls are the stock ones."""
    bsz, seqlen, _ = x.shape
    if seqlen != 1 or self.kv_cache is None or mask is None or self.n_head != self.n_kv_head:
        return self._stock_forward(x, input_pos, mask)
    kv_size = self.n_kv_head * self.head_dim
    xq, xk, xv = self.wqkv(x).split([self.dim, kv_size, kv_size], dim=-1)
    xq = xq.view(bsz, 1, self.n_head, self.head_dim).transpose(1, 2)
    xk = xk.view(bsz, 1, self.n_kv_head, self.head_dim).transpose(1, 2)
    xv = xv.view(bsz, 1, self.n_kv_head, self.head_dim).transpose(1, 2)
    keys, values = self.kv_cache.update(input_pos, xk, xv)
    keys, values = keys[:, :, :mask.shape[-1]], values[:, :, :mask.shape[-1]]
    # bf16 matmuls, softmax in fp32 (HF's eager attention). Casting the cache to fp32 every token
    # costs more than the kernel it replaces (40 s vs 17 s per 12 images on an A100).
    s = torch.matmul(xq, keys.transpose(2, 3)).float() * (self.head_dim ** -0.5)
    s = s.masked_fill(~mask, float("-inf"))
    out = torch.matmul(s.softmax(-1).to(values.dtype), values)
    out = out.transpose(1, 2).contiguous().view(bsz, 1, self.dim)
    return self.resid_dropout(self.wo(out))


def attach_fast_detok(mm_autoencoder, buckets=(8, 16, 32, 64, 128)):
    """Route MMAutoEncoder.ar_sample through a FastARSampler, with matmul decode attention."""
    import types
    for layer in mm_autoencoder.ar_model.layers:
        att = layer.attention
        if not hasattr(att, "_stock_forward"):
            att._stock_forward = att.forward
            att.forward = types.MethodType(_attention_forward, att)
    fs = FastARSampler(mm_autoencoder.ar_model, buckets)
    mm_autoencoder.ar_model.sample = fs.sample
    mm_autoencoder.fast_ar = fs
    return fs
