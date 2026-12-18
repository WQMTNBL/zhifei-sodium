"""小型 UNet（从零实现，DDPM 用）。

结构：正弦时间嵌入 + 可选类别嵌入（带 label dropout，支持 CFG），
4 层分辨率 32->16->8->4，每级 2 个 ResBlock，16x16 与 8x8 处加自注意力。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int = 128) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) *
                      torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1)


def gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(32 if c % 32 == 0 else 8, c)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, temb_dim: int):
        super().__init__()
        self.norm1 = gn(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.temb = nn.Linear(temb_dim, cout)
        self.norm2 = gn(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb(F.silu(t))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    def __init__(self, c: int, heads: int = 4):
        super().__init__()
        assert c % heads == 0
        self.heads = heads
        self.c = c
        self.norm = gn(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.out = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, self.heads, C // self.heads, H * W)
        q, k, v = (t.transpose(-1, -2) for t in qkv.unbind(1))   # [B,heads,N,hd]
        o = F.scaled_dot_product_attention(q, k, v)
        o = o.transpose(-1, -2).reshape(B, C, H, W)
        return x + self.out(o)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, temb_dim: int, use_attn: bool = False):
        super().__init__()
        self.res = ResBlock(cin, cout, temb_dim)
        self.attn = AttnBlock(cout) if use_attn else None

    def forward(self, x, t):
        x = self.res(x, t)
        if self.attn is not None:
            x = self.attn(x)
        return x


class UNet(nn.Module):
    def __init__(self, in_ch: int = 1, base: int = 64, ch_mult=(1, 2, 2, 2),
                 attn_res=(16, 8), num_classes: int = 0, class_dropout: float = 0.1):
        super().__init__()
        self.in_ch = in_ch
        self.base = base
        self.ch_mult = tuple(ch_mult)
        self.attn_res = tuple(attn_res)
        self.num_classes = num_classes
        self.class_dropout = class_dropout

        temb_dim = base * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(128, temb_dim), nn.SiLU(), nn.Linear(temb_dim, temb_dim))
        if num_classes > 0:
            self.cls_emb = nn.Embedding(num_classes + 1, temb_dim)  # 最后一个 = null
        self.conv_in = nn.Conv2d(in_ch, base, 3, padding=1)

        chs = [base * m for m in ch_mult]
        res_levels = [32 >> i for i in range(len(chs))]

        # 下采样
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        cin = base
        for i, c in enumerate(chs):
            blocks = []
            for _ in range(2):
                blocks.append(Block(cin, c, temb_dim, use_attn=res_levels[i] in attn_res))
                cin = c
            self.down_blocks.append(nn.ModuleList(blocks))
            if i < len(chs) - 1:
                self.down_samples.append(nn.Conv2d(cin, cin, 3, stride=2, padding=1))

        # 中间
        self.mid = nn.ModuleList([Block(cin, cin, temb_dim), Block(cin, cin, temb_dim, True)])

        # 上采样（每级接两个 skip）
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        cur = cin
        for li in reversed(range(len(chs))):
            c = chs[li]
            a = res_levels[li] in attn_res
            blocks = nn.ModuleList([
                Block(cur + c, c, temb_dim, use_attn=a),
                Block(2 * c, c, temb_dim, use_attn=a),
            ])
            self.up_blocks.append(blocks)
            cur = c
            if li > 0:
                self.up_samples.append(nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv2d(c, c, 3, padding=1)))

        self.norm_out = gn(cur)
        self.conv_out = nn.Conv2d(cur, in_ch, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x, t, y=None):
        B = x.size(0)
        t = self.time_mlp(timestep_embedding(t, 128))
        if self.num_classes > 0:
            if y is None:
                y = torch.full((B,), self.num_classes, device=x.device, dtype=torch.long)
            if self.training and self.class_dropout > 0:
                drop = torch.rand(B, device=x.device) < self.class_dropout
                y = torch.where(drop, torch.full_like(y, self.num_classes), y)
            t = t + self.cls_emb(y)

        h = self.conv_in(x)
        skips = []
        for i, blocks in enumerate(self.down_blocks):
            for b in blocks:
                h = b(h, t)
                skips.append(h)
            if i < len(self.down_samples):
                h = self.down_samples[i](h)

        h = self.mid[0](h, t)
        h = self.mid[1](h, t)

        for i, blocks in enumerate(self.up_blocks):
            for b in blocks:
                h = torch.cat([h, skips.pop()], dim=1)
                h = b(h, t)
            if i < len(self.up_samples):
                h = self.up_samples[i](h)

        return self.conv_out(F.silu(self.norm_out(h)))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
