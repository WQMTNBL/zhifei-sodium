"""采样结果可视化：把 [-1,1] 张量拼成带标签的网格 PNG。"""
import os

import torch
from PIL import Image, ImageDraw, ImageFont

from data import CIFAR_CLASSES

NAMES = {0: [str(i) for i in range(10)], 1: [str(i) for i in range(10)],
         3: CIFAR_CLASSES}


def to_pil(img: torch.Tensor) -> Image.Image:
    x = ((img.detach().float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()
    if x.shape[0] == 1:
        return Image.fromarray(x[0].numpy(), "L").convert("RGB")
    return Image.fromarray(x.permute(1, 2, 0).numpy(), "RGB")


def save_grid(imgs: torch.Tensor, path: str, labels=None, cols: int = 8,
              scale: int = 4, gap: int = 4, title: str = None):
    """imgs: [N,C,H,W] ∈ [-1,1]。labels: 类别下标列表（画在左上角）。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n, c, h, w = imgs.shape
    rows = (n + cols - 1) // cols
    cw, ch = w * scale, h * scale
    top = 26 if title else 0
    W = cols * cw + (cols + 1) * gap
    H = rows * ch + (rows + 1) * gap + top
    canvas = Image.new("RGB", (W, H), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=13)
        tfont = ImageFont.load_default(size=16)
    except Exception:
        font = tfont = None
    if title:
        draw.text((gap, 5), title, fill=(20, 20, 20), font=tfont)
    names = NAMES.get(c)
    for i in range(n):
        r, col = divmod(i, cols)
        x = gap + col * (cw + gap)
        y = top + gap + r * (ch + gap)
        im = to_pil(imgs[i]).resize((cw, ch), Image.NEAREST if c == 1 else Image.BICUBIC)
        canvas.paste(im, (x, y))
        if labels is not None:
            txt = names[int(labels[i])] if names else str(int(labels[i]))
            # 小字 + 半透明底，方便辨认
            tw = draw.textlength(txt, font=font)
            bg = (255, 255, 255) if c == 1 else (0, 0, 0)
            fg = (0, 0, 0) if c == 1 else (255, 255, 255)
            draw.rectangle([x, y, x + tw + 4, y + 15], fill=bg)
            draw.text((x + 2, y + 1), txt, fill=fg, font=font)
    canvas.save(path)
    print(f"[viz] saved {path}  ({W}x{H})")
    return path
