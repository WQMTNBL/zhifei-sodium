"""诊断 loss 平台：把简单 loss 按 t 分桶，看是哪一段不动了。

用法：python loss_by_t.py --name cifar_v1
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import ImageDataset      # noqa: E402
from diffusion import Diffusion    # noqa: E402
from model import UNet             # noqa: E402

CKPT_DIR = os.environ.get("IMG_CKPT_DIR", r"F:/imagemodel/ckpt")
device = "cuda"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cifar_v1")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--reps", type=int, default=2)
    args = ap.parse_args()

    ck = torch.load(os.path.join(CKPT_DIR, f"{args.name}.pt"), map_location=device, weights_only=False)
    cfg = ck["cfg"]
    print(f"[ckpt] {args.name} step {ck['step']}", flush=True)
    ds = ImageDataset(ck["data"], "train")
    gen = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(ds), generator=gen)[:args.n]
    x0 = torch.stack([ds[int(i)][0] for i in idx]).to(device)
    y0 = torch.tensor([ds[int(i)][1] for i in idx], device=device)
    diff = Diffusion(T=ck.get("T", 1000), schedule=ck.get("schedule", "linear"), device=device)
    edges = torch.linspace(0, diff.T, args.bins + 1).long().tolist()

    for tag, w in (("ema", ck["ema"]), ("raw", ck["model"])):
        m = UNet(**cfg).to(device).eval()
        m.load_state_dict(w)
        vals = []
        for i in range(args.bins):
            lo, hi = edges[i], edges[i + 1] - 1
            acc = 0.0
            for r in range(args.reps):
                torch.manual_seed(1000 + i * 10 + r)
                t = torch.randint(lo, hi + 1, (args.n,), device=device)
                noise = torch.randn_like(x0)
                pred = m(diff.q_sample(x0, t, noise), t, y0)
                acc += ((pred.float() - noise.float()) ** 2).mean().item()
            vals.append(acc / args.reps)
        line = "  ".join(f"t{e[0]}-{e[1]}:{v:.4f}" for e, v in zip(zip(edges[:-1], [x - 1 for x in edges[1:]]), vals))
        print(f"[{tag}] {line}", flush=True)
        print(f"[{tag}] mean={sum(vals) / len(vals):.4f}  min={min(vals):.4f}  max={max(vals):.4f}", flush=True)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
