"""Test real tok/s on T4 with bitsandbytes AdamW8bit and pure native PyTorch loop."""
import time
import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

def bench(name, dt, bs, seq, gc=False):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=dt, attn_implementation="sdpa").cuda()
    m.config.use_cache = False
    if gc:
        m.gradient_checkpointing_enable()
    opt = bnb.optim.AdamW8bit(m.parameters(), lr=2e-5)
    x = torch.randint(0, 10000, (bs, seq), device="cuda")
    y = x.clone(); y[:, :-40] = -100
    t0 = 0.0
    for it in range(6):
        if it == 2:
            torch.cuda.synchronize(); t0 = time.time()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dt == torch.float32)):
            out = m.model(input_ids=x, use_cache=False)
            h = out.last_hidden_state[:, :-1, :]
            sl = y[:, 1:]
            mask = sl.ne(-100)
            loss = F.cross_entropy(m.lm_head(h[mask]).float(), sl[mask])
        loss.backward()
        if (it + 1) % 2 == 0:
            opt.step(); opt.zero_grad()
    torch.cuda.synchronize()
    el = (time.time() - t0) / 4.0
    print(f"{name:28s} | {el:.3f}s/mb | {bs*seq/el:8.0f} tok/s | peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB", flush=True)
    del m, opt, x, y

for args in [
    ("bnb8_fp32_bs8_s512_nogc", torch.float32, 8, 512, False),
    ("bnb8_fp32_bs12_s512_nogc", torch.float32, 12, 512, False),
    ("bnb8_fp32_bs8_s512_gc", torch.float32, 8, 512, True),
    ("bnb8_fp16_bs16_s512_nogc", torch.float16, 16, 512, False),
]:
    try:
        bench(*args)
    except Exception as e:
        print(f"{args[0]:28s} | FAIL: {str(e)[:80]}", flush=True)
