"""客观评估生成的 MNIST 样本（不依赖视觉模型）。

指标：
  A 自训 CNN 分类器在真实测试集上的准确率（作为参照上限）
  B 生成样本被该分类器判为正确标签的比例 + 平均置信度（按类）
  C 最近邻：生成图到 60000 张训练图的最近邻 L2 距离，对照真实测试图
  D 前景像素占比（|x|>0.3），对照真实测试图
  E 类内多样性：同类样本两两 L2 距离，对照真实测试图

用法：python eval.py --name mnist_v1
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import ImageDataset      # noqa: E402
from diffusion import Diffusion    # noqa: E402
from model import UNet             # noqa: E402
from viz import save_grid          # noqa: E402

CKPT_DIR = os.environ.get("IMG_CKPT_DIR", r"F:/imagemodel/ckpt")
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
device = "cuda"


def imgs_to_tensor(x_np):
    t = torch.from_numpy(np.asarray(x_np)).float().div(127.5).sub(1.0)
    if t.ndim == 3:
        t = t.unsqueeze(1)
    return t.to(device)


class Cls(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.head(self.features(x))


def train_classifier(epochs=2):
    tr = ImageDataset("mnist", "train")
    te = ImageDataset("mnist", "test")
    xs = imgs_to_tensor(tr.x)
    ys = torch.from_numpy(tr.y).to(device)
    xt = imgs_to_tensor(te.x)
    yt = torch.from_numpy(te.y).to(device)
    net = Cls().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(xs), device=device)
        for i in range(0, len(xs), 256):
            idx = perm[i:i + 256]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(net(xs[idx]), ys[idx]).backward()
            opt.step()
        with torch.no_grad():
            acc = (net(xt).argmax(1) == yt).float().mean().item()
        print(f"[A] 分类器 epoch {ep + 1}: 真实测试集准确率 {acc * 100:.2f}%", flush=True)
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="mnist_v1")
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--ddim", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--clf-epochs", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    net = train_classifier(args.clf_epochs)

    ckpt_path = os.path.join(CKPT_DIR, f"{args.name}.pt")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    print(f"[ckpt] {args.name} step={ck['step']}", flush=True)
    model = UNet(**ck["cfg"]).to(device).eval()
    model.load_state_dict(ck["ema"])
    diff = Diffusion(T=ck.get("T", 1000), schedule=ck.get("schedule", "linear"), device=device)

    n = args.per_class
    labels = torch.arange(10, device=device).repeat_interleave(n)
    g = diff.sample(model, (len(labels), 1, 32, 32), labels=labels, steps=args.ddim,
                    cfg_scale=args.cfg, num_classes=10, seed=args.seed)
    g2 = g.squeeze(1)                                   # [200,32,32]

    # B 分类器判对率 / 置信度
    with torch.no_grad():
        logits = net(g)
        probs = logits.softmax(1)
        conf = probs.max(1).values
        pred = logits.argmax(1)
    ok = (pred == labels).float().mean().item()
    print(f"[B] 生成样本判对率 {ok * 100:.1f}% (n={len(labels)})，平均置信度 {conf.mean():.3f}")
    rows = []
    for c in range(10):
        m = labels == c
        a = (pred[m] == c).float().mean().item() * 100
        rows.append(f"{c}:{a:.0f}%")
    print("    按类判对率: " + "  ".join(rows))
    for c in range(10):
        m = labels == c
        cnt = torch.bincount(pred[m], minlength=10).tolist()
        acc_c = cnt[c] / int(m.sum())
        if acc_c < 0.6:
            wrong = sorted([(cnt[k], k) for k in range(10) if k != c], reverse=True)[:3]
            print(f"    class {c}: 判对 {acc_c * 100:.0f}%  误判到 " + ", ".join(f"{k}:{v}" for v, k in wrong if v))

    # 真实测试集对照组（每类同样 n 张）
    te = ImageDataset("mnist", "test")
    rng = np.random.RandomState(0)
    tidx = np.concatenate([rng.choice(np.where(te.y == c)[0], n, replace=False) for c in range(10)])
    rt = imgs_to_tensor(te.x[tidx]).squeeze(1)
    yt = torch.from_numpy(te.y[tidx]).to(device)
    with torch.no_grad():
        rlog = net(rt.unsqueeze(1))
        racc = (rlog.argmax(1) == yt).float().mean().item()
    print(f"[ref] 同一分类器对真实测试图判对率 {racc * 100:.1f}%")

    # C 最近邻
    tr = ImageDataset("mnist", "train")
    Xtr = imgs_to_tensor(tr.x).flatten(1)
    Ytr = torch.from_numpy(tr.y).to(device)

    @torch.no_grad()
    def nn_stats(q, yq, name):
        d = torch.cdist(q.flatten(1), Xtr)
        dmin, imin = d.min(1)
        same = (Ytr[imin] == yq).float().mean().item()
        print(f"[C] {name}: 最近邻 L2 距离 均值 {dmin.mean().item():.2f} 中位 {dmin.median().item():.2f}，"
              f"最近邻同标签率 {same * 100:.1f}%")

    nn_stats(g2, labels, "生成图→训练集")
    nn_stats(rt, yt, "测试图→训练集")

    # D 前景像素占比（白像素 = 笔画）
    fg = lambda t: (t > 0.3).float().mean().item()
    print(f"[D] 笔画像素占比: 生成 {fg(g2) * 100:.2f}%  真实 {fg(rt) * 100:.2f}%")

    # E 类内多样性
    dis = []
    with torch.no_grad():
        for c in range(10):
            a = g2[labels == c].flatten(1)
            b = rt[yt == c].flatten(1)
            dis.append((torch.pdist(a).mean().item(), torch.pdist(b).mean().item()))
    dis = np.array(dis)
    print(f"[E] 类内两两 L2 距离: 生成 {dis[:, 0].mean():.2f}  真实 {dis[:, 1].mean():.2f}")

    out = args.out or os.path.join(OUT_DIR, f"eval_{args.name}_step{ck['step']}.png")
    save_grid(g, out, labels=labels.cpu(), cols=n,
              title=f"eval {args.name} step {ck['step']} | ddim{args.ddim} cfg{args.cfg}")


if __name__ == "__main__":
    main()
