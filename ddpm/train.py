"""从零训练 DDPM。

用法示例：
  python train.py --data mnist   --name mnist_v1  --base 64  --steps 4000  --batch 128
  python train.py --data cifar10 --name cifar_v1  --base 128 --steps 20000 --batch 128

断点续训：再次运行相同 --name 会自动从 F:/imagemodel/ckpt/<name>.pt 恢复。
"""
import argparse
import copy
import csv
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import ImageDataset            # noqa: E402
from diffusion import Diffusion          # noqa: E402
from model import UNet, count_params     # noqa: E402
from viz import save_grid                # noqa: E402

CKPT_DIR = os.environ.get("IMG_CKPT_DIR", r"F:/imagemodel/ckpt")
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(d).add_(v.float(), alpha=1.0 - d)
            else:
                s.copy_(v.float())


def make_sampler(model, ema):
    """返回一份加载了 EMA 权重的推理副本（eval、无梯度）。"""
    m = copy.deepcopy(model).eval()
    m.load_state_dict(ema.shadow)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def fmt_time(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["mnist", "cifar10"], default="mnist")
    ap.add_argument("--name", default="mnist_v1")
    ap.add_argument("--base", type=int, default=64)
    ap.add_argument("--ch-mult", default="1,2,2,2")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--schedule", default="linear")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--fresh", action="store_true", help="忽略已有 checkpoint 从头训")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--low-t-frac", type=float, default=0.0, help="低 t 集中采样的样本比例（0=纯均匀）")
    ap.add_argument("--low-t-max", type=int, default=250, help="低 t 段的上界")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CKPT_DIR, f"{args.name}.pt")
    log_path = os.path.join(OUT_DIR, f"{args.name}_log.csv")

    in_ch = 1 if args.data == "mnist" else 3
    ch_mult = tuple(int(v) for v in args.ch_mult.split(","))
    cfg = dict(in_ch=in_ch, base=args.base, ch_mult=ch_mult,
               attn_res=(16, 8), num_classes=10, class_dropout=0.1)

    model = UNet(**cfg).to(device)
    print(f"[model] {args.name}: params={count_params(model) / 1e6:.2f}M cfg={cfg}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    diff = Diffusion(T=args.T, schedule=args.schedule, device=device)
    ema = EMA(model, decay=args.ema)
    start_step = 0
    if os.path.exists(ckpt_path) and not args.fresh:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        ema.shadow = ck["ema"]
        start_step = int(ck["step"])
        print(f"[resume] {ckpt_path} from step {start_step}", flush=True)
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "loss", "ms_per_step", "elapsed_s"])
    for g in opt.param_groups:          # 续训时以命令行的 --lr 为准，不被旧 checkpoint 覆盖
        g["lr"] = args.lr

    ds = ImageDataset(args.data, "train", flip=(args.data == "cifar10"))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=0)
    print(f"[data] {args.data}: {len(ds)} images, {len(loader)} batches/epoch", flush=True)

    def preview(step):
        # 每行 8 张：前 4 张固定 seed（看训练进展），后 4 张按 step 换 seed（看新构图）
        per = 4
        lab = torch.arange(10, device=device).repeat_interleave(per)
        sampler = make_sampler(model, ema)
        fixed = diff.sample(sampler, (10 * per, in_ch, 32, 32), labels=lab,
                            steps=50, cfg_scale=1.0, num_classes=10, seed=123)
        rand = diff.sample(sampler, (10 * per, in_ch, 32, 32), labels=lab,
                           steps=50, cfg_scale=1.0, num_classes=10,
                           seed=(step * 7919 + 17) % (2 ** 31 - 1))
        imgs = torch.cat([torch.cat([fixed[c * per:(c + 1) * per], rand[c * per:(c + 1) * per]])
                          for c in range(10)])
        labels8 = torch.arange(10, device=device).repeat_interleave(8)
        title = (f"{args.name} | step {step} | ddim50 cfg1.0 ema | 4 fixed-seed + 4 new-seed | "
                 + ("classes 0-9" if in_ch == 1 else "/".join(__import__("data").CIFAR_CLASSES)))
        save_grid(imgs, os.path.join(OUT_DIR, f"{args.name}_step{step}.png"),
                  labels=labels8.cpu(), cols=8, title=title)
        del sampler
        torch.cuda.empty_cache()

    def save_ckpt(step):
        payload = {"step": step, "model": model.state_dict(), "ema": ema.shadow,
                   "opt": opt.state_dict(), "cfg": cfg, "T": args.T,
                   "schedule": args.schedule, "data": args.data, "name": args.name}
        tmp = ckpt_path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, ckpt_path)
        print(f"[ckpt] saved {ckpt_path} step {step}", flush=True)

    amp = (not args.no_amp) and torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    step = start_step
    t0 = last_log = time.time()
    running = 0.0
    run_n = 0
    logf = open(log_path, "a", newline="")
    logw = csv.writer(logf)

    while step < args.steps:
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss = diff.loss(model, x, y, args.low_t_frac, args.low_t_max)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            ema.update(model, step)
            running += loss.item()
            run_n += 1

            if step % 50 == 0:
                now = time.time()
                ms = (now - last_log) * 1000.0 / 50
                avg = running / run_n
                el = now - t0
                eta = (args.steps - step) * ms / 1000.0
                print(f"[{args.name}] step {step}/{args.steps} loss {avg:.4f} "
                      f"{ms:.1f}ms/step elapsed {fmt_time(el)} eta {fmt_time(eta)}", flush=True)
                logw.writerow([step, f"{avg:.5f}", f"{ms:.2f}", f"{el:.1f}"])
                logf.flush()
                running, run_n, last_log = 0.0, 0, now

            if step % args.sample_every == 0 or step == args.steps:
                preview(step)

            if step % args.save_every == 0 or step == args.steps:
                save_ckpt(step)

            if step >= args.steps:
                break

    logf.close()
    print(f"[done] {args.name} step {step}", flush=True)


if __name__ == "__main__":
    main()
