"""Where does the AR de-tokenizer's time go? Config, per-phase timing and top CUDA kernels."""
import sys, time, torch
from llava.train.rl import train_grpo as tg
sys.argv = [sys.argv[0]] + sys.argv[1:]
args = tg.parse_args()
dev = torch.device("cuda:0"); torch.cuda.set_device(dev)
dec = tg.ImageDecoder(args, dev)
m = dec.tok.ar_model
c = m.config
print("ar config:", {k: getattr(c, k, None) for k in ("dim", "n_layer", "n_head", "n_kv_head", "vocab_size", "model_type")},
      "params(M):", sum(p.numel() for p in m.parameters()) / 1e6, "dtype:", next(m.parameters()).dtype,
      "cls_token_num:", m.cls_token_num, "max_seq_length:", m.max_seq_length, flush=True)
print("encoder params(M):", sum(p.numel() for p in dec.tok.encoder.parameters()) / 1e6,
      "decoder params(M):", sum(p.numel() for p in dec.tok.decoder.parameters()) / 1e6, flush=True)
def t(fn):
    torch.cuda.synchronize(); t0 = time.time(); r = fn(); torch.cuda.synchronize(); return r, time.time() - t0
for B in (12, 48):
    codes = torch.randint(0, 65536, (B, 729), device=dev)
    with torch.inference_mode():
        enc, te = t(lambda: dec.tok.encoder.decode_from_bottleneck(codes))
        ar, ta = t(lambda: dec.tok.ar_sample(enc, {"cfg_scale": 4.0}))
        px, td = t(lambda: dec.tok.decoder.decode_from_bottleneck(ar))
        _, tp = t(lambda: dec.tok.post_process(px))
    print(f"B={B}: encoder-side {te:.2f}s  ar {ta:.2f}s  pixel decoder {td:.2f}s  post {tp:.2f}s", flush=True)
from torch.profiler import profile, ProfilerActivity
codes = torch.randint(0, 65536, (12, 729), device=dev)
with torch.inference_mode(), profile(activities=[ProfilerActivity.CUDA]) as prof:
    enc = dec.tok.encoder.decode_from_bottleneck(codes)
    ar = dec.tok.ar_sample(enc, {"cfg_scale": 4.0})
    px = dec.tok.decoder.decode_from_bottleneck(ar)
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15), flush=True)
