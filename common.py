"""Shared utilities: device, data loading, eval, bits-per-char."""
import math
import os
import pickle
import statistics

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
LN2 = math.log(2.0)


def get_device(prefer="auto"):
    if prefer and prefer != "auto":
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_meta():
    with open(os.path.join(DATA, "meta.pkl"), "rb") as f:
        return pickle.load(f)


def _memmap(split):
    return np.memmap(os.path.join(DATA, f"{split}.bin"), dtype=np.uint16, mode="r")


class DataLoader:
    def __init__(self, block_size, batch_size, device):
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.data = {"train": _memmap("train"), "val": _memmap("val")}

    def get_batch(self, split):
        d = self.data[split]
        ix = torch.randint(len(d) - self.block_size - 1, (self.batch_size,))
        x = torch.stack([torch.from_numpy(d[i:i + self.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(d[i + 1:i + 1 + self.block_size].astype(np.int64)) for i in ix])
        return x.to(self.device), y.to(self.device)


@torch.no_grad()
def evaluate(model, loader, split="val", n_batches=50):
    model.eval()
    losses = [model(*loader.get_batch(split))[1].item() for _ in range(n_batches)]
    model.train()
    m = statistics.mean(losses)
    return m, m / LN2  # (nats, bits-per-char)
