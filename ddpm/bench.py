"""单步耗时 / 显存 benchmark，用来决定 batch 与 base 通道数。"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusion import Diffusion     # noqa: E402
from model import UNet, count_params  # noqa: E402


def bench(in_ch, base, batch=128, iters=25):
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    m = UNet(in_ch=in_ch, base=base, ch_mult=(1, 2, 2, 2), attn_res=(16, 8), num_classes=10).cuda()
    d = Diffusion(device="cuda")
    x = torch.randn(batch, in_ch, 32, 32, device="cuda")
    y = torch.randint(0, 10, (batch,), device="cuda")
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4)
    out = []
    for amp in (True, False):
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = d.loss(m, x, y)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = d.loss(m, x, y)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        ms = (time.time() - t0) * 1000 / iters
        mem = torch.cuda.max_memory_allocated() / 1024 ** 3
        print(f"in_ch={in_ch} base={base} batch={batch} amp={amp} "
              f"params={count_params(m) / 1e6:.2f}M -> {ms:.1f} ms/step, "
              f"{1000 / ms:.1f} it/s, peak {mem:.2f} GB", flush=True)
        out.append(ms)
    del m, opt, x, y
    torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    bench(1, 64, 128)
    bench(3, 128, 128)
    bench(3, 128, 64)
