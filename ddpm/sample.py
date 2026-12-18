"""独立采样：加载 F:/imagemodel/ckpt/<name>.pt 生成网格图。

用法：
  python sample.py --name mnist_v1                      # 每个数字 8 张
  python sample.py --name cifar_v1 --labels cat,dog,ship --per-class 4
  python sample.py --name cifar_v1 --ddim 100 --cfg 3.0 --seed 7
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import CIFAR_CLASSES          # noqa: E402
from diffusion import Diffusion          # noqa: E402
from model import UNet                   # noqa: E402
from viz import save_grid                # noqa: E402

CKPT_DIR = os.environ.get("IMG_CKPT_DIR", r"F:/imagemodel/ckpt")
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mnist_v1")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--labels", default="all", help="all 或逗号分隔：0,1,2 / cat,dog,ship")
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--ddim", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt_path = args.ckpt or os.path.join(CKPT_DIR, f"{args.name}.pt")
    ck = torch.load(ckpt_path, map_location="cuda", weights_only=False)
    cfg = ck["cfg"]
    in_ch = cfg["in_ch"]
    model = UNet(**cfg).cuda().eval()
    model.load_state_dict(ck["ema"])
    diff = Diffusion(T=ck.get("T", 1000), schedule=ck.get("schedule", "linear"), device="cuda")

    names = CIFAR_CLASSES if in_ch == 3 else [str(i) for i in range(10)]
    if args.labels == "all":
        idx = list(range(10))
    else:
        idx = []
        for tok in args.labels.split(","):
            tok = tok.strip()
            idx.append(names.index(tok) if tok in names else int(tok))

    labels = torch.tensor([i for i in idx for _ in range(args.per_class)], device="cuda")
    imgs = diff.sample(model, (len(labels), in_ch, 32, 32), labels=labels,
                       steps=args.ddim, cfg_scale=args.cfg,
                       num_classes=cfg["num_classes"], seed=args.seed)
    out = args.out or os.path.join(
        OUT_DIR, f"{ck['name']}_sample_ddim{args.ddim}_cfg{args.cfg}_seed{args.seed}.png")
    title = f"{ck['name']} | step {ck['step']} | ddim{args.ddim} cfg{args.cfg} seed{args.seed}"
    save_grid(imgs, out, labels=labels.cpu(), cols=args.per_class, title=title)


if __name__ == "__main__":
    main()
