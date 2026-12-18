"""数据准备与加载。

数据来自魔塔社区 ModelScope（已下载到 F:/imagemodel/data/raw）：
  - modelscope/mnist          parquet，PNG bytes + label，60000 训练 / 10000 测试
  - EFate1006/CIFAR-10        cifar-10-python.tar.gz，官方格式，50000 训练
准备后存成 npy（uint8），训练时整体读进内存。
"""
import io
import os
import pickle
import random
import tarfile

import numpy as np
import torch
from torch.utils.data import Dataset

DATA_DIR = os.environ.get("IMG_DATA_DIR", r"F:/imagemodel/data")
RAW_DIR = os.path.join(DATA_DIR, "raw")

CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]


def prepare_mnist(pad: int = 2):
    """28x28 灰度四周补零到 32x32，存成 uint8 npy。"""
    import pyarrow.parquet as pq
    from PIL import Image
    for split, fn in (("train", "mnist_train.parquet"), ("test", "mnist_test.parquet")):
        out_x = os.path.join(DATA_DIR, f"mnist_{split}_x.npy")
        out_y = os.path.join(DATA_DIR, f"mnist_{split}_y.npy")
        if os.path.exists(out_x) and os.path.exists(out_y):
            continue
        table = pq.read_table(os.path.join(RAW_DIR, fn), columns=["image", "label"])
        n = table.num_rows
        xs = np.zeros((n, 28 + 2 * pad, 28 + 2 * pad), dtype=np.uint8)
        ys = np.zeros(n, dtype=np.int64)
        for i, row in enumerate(table.to_pylist()):
            im = Image.open(io.BytesIO(row["image"]["bytes"])).convert("L")
            xs[i, pad:pad + 28, pad:pad + 28] = np.asarray(im, dtype=np.uint8)
            ys[i] = row["label"]
        np.save(out_x, xs)
        np.save(out_y, ys)
        print(f"[prepare] mnist {split}: {xs.shape}")


def prepare_cifar10():
    out_x = os.path.join(DATA_DIR, "cifar10_train_x.npy")
    out_y = os.path.join(DATA_DIR, "cifar10_train_y.npy")
    if os.path.exists(out_x) and os.path.exists(out_y):
        return
    with tarfile.open(os.path.join(RAW_DIR, "cifar-10-python.tar.gz")) as tf:
        tf.extractall(RAW_DIR, filter="data")
    base = os.path.join(RAW_DIR, "cifar-10-batches-py")
    xs, ys = [], []
    for i in range(1, 6):
        with open(os.path.join(base, f"data_batch_{i}"), "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        ys.extend(d[b"labels"])
    xs = np.concatenate(xs).astype(np.uint8)
    ys = np.asarray(ys, dtype=np.int64)
    np.save(out_x, xs)
    np.save(out_y, ys)
    print(f"[prepare] cifar10 train: {xs.shape}")


class ImageDataset(Dataset):
    """返回 (x[C,H,W] float32 ∈ [-1,1], label)。flip=True 时随机水平翻转。"""

    def __init__(self, name: str, split: str = "train", flip: bool = False):
        xf = os.path.join(DATA_DIR, f"{name}_{split}_x.npy")
        yf = os.path.join(DATA_DIR, f"{name}_{split}_y.npy")
        if name == "mnist" and not os.path.exists(xf):
            prepare_mnist()
        if name == "cifar10" and not os.path.exists(xf):
            prepare_cifar10()
        self.x = np.load(xf)   # uint8 [N,H,W] 或 [N,H,W,3]
        self.y = np.load(yf)
        self.flip = flip
        assert len(self.x) == len(self.y)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = self.x[i].astype(np.float32) / 127.5 - 1.0
        if img.ndim == 2:
            img = img[None]                       # [1,H,W]
        else:
            img = img.transpose(2, 0, 1)          # [C,H,W]
        if self.flip and random.random() < 0.5:
            img = img[:, :, ::-1]
        return torch.from_numpy(np.ascontiguousarray(img)), int(self.y[i])


if __name__ == "__main__":
    prepare_mnist()
    prepare_cifar10()
    for nm in ("mnist", "cifar10"):
        ds = ImageDataset(nm)
        x, y = ds[0]
        print(nm, len(ds), x.shape, x.dtype, float(x.min()), float(x.max()), "label", y)
