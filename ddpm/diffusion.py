"""DDPM 前向加噪、训练损失、DDIM 采样（全部从零实现）。"""
import math

import torch


def make_betas(T: int = 1000, kind: str = "linear") -> torch.Tensor:
    if kind == "linear":
        return torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    # cosine schedule (Nichol & Dhariwal)
    s = 0.008
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    ac = f / f[0]
    return torch.clamp(1 - ac[1:] / ac[:-1], 1e-4, 0.999)


class Diffusion:
    def __init__(self, T: int = 1000, schedule: str = "linear", device="cuda"):
        self.T = T
        self.device = device
        self.betas = make_betas(T, schedule).float().to(device)
        self.alphas = 1.0 - self.betas
        self.abar = torch.cumprod(self.alphas, dim=0)        # ᾱ_t

    def q_sample(self, x0, t, noise):
        """x_t = √ᾱ_t · x0 + √(1-ᾱ_t) · ε"""
        a = self.abar[t].view(-1, 1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss(self, model, x0, y=None, low_t_frac: float = 0.0, low_t_max: int = 250):
        """标准 ε-prediction 的简单 MSE 损失。
        low_t_frac>0 时，把这部分样本的 t 集中采到 [0, low_t_max)，其余仍均匀采。"""
        B = x0.size(0)
        if low_t_frac > 0:
            n_low = int(round(B * low_t_frac))
            t = torch.cat([
                torch.randint(0, self.T, (B - n_low,), device=x0.device),
                torch.randint(0, min(low_t_max, self.T), (n_low,), device=x0.device),
            ])
        else:
            t = torch.randint(0, self.T, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        pred = model(self.q_sample(x0, t, noise), t, y)
        return ((pred.float() - noise.float()) ** 2).mean()

    @torch.no_grad()
    def sample(self, model, shape, labels=None, steps: int = 50,
               cfg_scale: float = 1.0, num_classes: int = 0,
               eta: float = 0.0, seed=None, callback=None):
        """DDIM 采样（eta=0 确定性）。labels 为类别；cfg_scale>1 时做无分类器引导。"""
        dev = self.device
        g = torch.Generator(device=dev).manual_seed(seed) if seed is not None else None
        x = torch.randn(shape, device=dev, generator=g)
        if labels is not None:
            labels = labels.to(dev)
        ts = torch.linspace(self.T - 1, 0, steps).round().long().tolist()

        for i, t in enumerate(ts):
            tb = torch.full((shape[0],), t, device=dev, dtype=torch.long)
            eps = model(x, tb, labels)
            if cfg_scale != 1.0 and num_classes > 0:
                null = torch.full_like(labels, num_classes)
                eps_u = model(x, tb, null)
                eps = eps_u + cfg_scale * (eps - eps_u)

            ab = self.abar[t]
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            if i == len(ts) - 1:
                x = x0
                break
            ab_next = self.abar[ts[i + 1]]
            x = ab_next.sqrt() * x0 + (1 - ab_next).sqrt() * eps
            if eta > 0:
                sigma = eta * ((1 - ab_next) / (1 - ab) * (1 - ab / ab_next)).sqrt()
                x = x + sigma * torch.randn(shape, device=dev, generator=g)
            if callback is not None:
                callback(i + 1, len(ts))
        return x.clamp(-1, 1)
