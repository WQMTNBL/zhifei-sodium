"""诊断：同一 checkpoint 下，采样参数对生成质量（分类器判对率）的影响。

比较：CFG 1.0 / 1.5 / 2.0 / 3.0（DDIM 50）、DDIM 20 / 100 / 200、EMA vs 非 EMA。
用法：python diag.py --name mnist_v1
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusion import Diffusion    # noqa: E402
from eval import train_classifier  # noqa: E402
from model import UNet             # noqa: E402
from viz import save_grid          # noqa: E402

CKPT_DIR = os.environ.get("IMG_CKPT_DIR", r"F:/imagemodel/ckpt")
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")


@torch.no_grad()
def acc_of(net, imgs, labels):
    pred = net(imgs).argmax(1)
    return (pred == labels).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mnist_v1")
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    net = train_classifier(2)
    path = os.path.join(CKPT_DIR, f"{args.name}.pt")
    ck = torch.load(path, map_location="cuda", weights_only=False)
    step, cfg = ck["step"], ck["cfg"]
    diff = Diffusion(T=ck.get("T", 1000), schedule=ck.get("schedule", "linear"), device="cuda")
    labels = torch.arange(10, device="cuda").repeat_interleave(args.per_class)
    print(f"=== checkpoint {args.name} step {step} ===", flush=True)

    def run(tag, weights, steps, cfg_scale, save=False):
        m = UNet(**cfg).cuda().eval()
        m.load_state_dict(weights)
        g = diff.sample(m, (len(labels), 1, 32, 32), labels=labels, steps=steps,
                        cfg_scale=cfg_scale, num_classes=10, seed=args.seed)
        a = acc_of(net, g, labels)
        print(f"[diag] {tag:12s} ddim={steps:<3d} cfg={cfg_scale:<3.1f} -> 判对率 {a * 100:5.1f}%", flush=True)
        if save:
            save_grid(g, os.path.join(OUT_DIR, f"diag_{args.name}_s{step}_{tag}_d{steps}_c{cfg_scale}.png"),
                      labels=labels.cpu(), cols=args.per_class,
                      title=f"{args.name} step {step} | {tag} ddim{steps} cfg{cfg_scale}")
        del m
        torch.cuda.empty_cache()
        return a

    for c in (1.0, 1.5, 2.0, 3.0):
        run("ema", ck["ema"], 50, c, save=(c in (1.0, 2.0)))
    for st in (20, 100, 200):
        run("ema", ck["ema"], st, 1.5)
    run("raw", ck["model"], 50, 1.5, save=True)


if __name__ == "__main__":
    main()
