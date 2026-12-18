# Zhifei-sodium · DDPM from Scratch

A minimal, from-scratch implementation of **DDPM** (Denoising Diffusion Probabilistic Models) with a small UNet, written in pure PyTorch — no `diffusers`, no `torchvision`.

从零实现的扩散模型（DDPM + 小型 UNet），不依赖 diffusers / torchvision，只用 PyTorch 原生算子。

---

## Features

- **DDPM**: T=1000, linear beta schedule (1e-4 → 0.02), ε-prediction, MSE loss
- **UNet**: 4 resolution levels (32→16→8→4), 2× ResBlock per level (GroupNorm + SiLU), sinusoidal time embedding, multi-head self-attention at 16×16 and 8×8, class conditioning (`Embedding(10+1)` + 10% label dropout for CFG)
- **Sampling**: DDIM (50 steps), CFG scale
- **Training**: AdamW, bf16 AMP, EMA (0.999), gradient clipping, periodic sampling, resumable checkpoints
- **Evaluation**: classifier accuracy, nearest-neighbor, stroke ratio, intra-class diversity
- **Runs on a single 8GB consumer GPU**

## Results

| Model | Params | Steps | Result |
|---|---|---|---|
| MNIST (1ch, base=64) | 7.59M | 3000 | 94.0% classifier accuracy (cfg=1.0) |
| CIFAR-10 (3ch, base=128) | 30.23M | 12000 | loss 0.0314, recognizable horse/ship/car/plane |

**Key finding — CFG must be 1.0.** On the same weights (200 samples each):

| Setting | Accuracy |
|---|---|
| cfg=1.0, ddim=50 | 94.5% |
| cfg=1.5, ddim=50 | 75.0% |
| cfg=2.0, ddim=50 | 32.0% |
| cfg=3.0, ddim=50 | 2.0% |

The degradation is caused by CFG, not by EMA or training. The model is already good at cfg=1.0.

## Quick start

```bash
cd ddpm
python data.py                      # preprocess data
python train.py --data mnist --name mnist_v1 --base 64 --steps 3000 --batch 128
python sample.py --name cifar_v1 --labels cat,dog,ship --per-class 4
python eval.py --name mnist_v1 --cfg 1.0
```

Checkpoints are saved to `ckpt/<name>.pt` by default (`IMG_CKPT_DIR` overrides it).

## Structure

```
ddpm/
  data.py       dataset & preprocessing
  model.py      UNet (time embedding, class embedding, ResBlock, attention)
  diffusion.py  DDPM forward / training loss / DDIM sampling (with CFG)
  train.py      training loop: EMA, resume, periodic sampling
  sample.py     standalone sampling
  eval.py       objective evaluation
  diag.py       sampling parameter ablation
  server.py     local training monitor
  monitor.html  monitor page
  bench.py      speed / memory benchmark
```

## Weights

- GitHub Release: [zhifei-sodium-v1.0.zip](https://github.com/WQMTNBL/zhifei-sodium/releases/download/v1.0/zhifei-sodium-v1.0.zip) (534 MB, code + weights + samples)
- ModelScope: https://www.modelscope.cn/models/wqmtnbl/zhifei-sodium

## License

MIT
