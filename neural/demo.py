"""Demonstração: treina uma rede em dígitos escritos à mão, com a interface aberta.

    python -m neural.demo --model resnet
"""

import argparse
import hashlib
import io
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import neural

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
MEAN, STD = 0.1307, 0.3081


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.norm = nn.BatchNorm2d(c)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return F.relu(x + self.conv2(self.relu(self.norm(self.conv1(x)))))


class PatchTransformer(nn.Module):
    """Transformer pequeno: divide a imagem em 16 blocos de 7×7."""

    def __init__(self, dim=48, heads=4):
        super().__init__()
        self.patches = nn.Conv2d(1, dim, 7, stride=7)
        self.position = nn.Parameter(torch.randn(1, 16, dim) * 0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        x = self.patches(x).flatten(2).transpose(1, 2) + self.position
        y = self.norm1(x)
        x = x + self.attention(y, y, y, average_attn_weights=False)[0]
        x = x + self.mlp(self.norm2(x))
        return self.head(x.mean(1))


class RowReader(nn.Module):
    """LSTM que lê a imagem linha por linha, como uma sequência de 28 itens."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(28, 48, batch_first=True)
        self.head = nn.Linear(48, 10)

    def forward(self, x):
        return self.head(self.lstm(x.squeeze(1))[0][:, -1])


def build(name):
    if name == "lstm":
        return RowReader()
    if name == "mlp":
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(),
                             nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
    if name == "resnet":
        return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                             Residual(16), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(784, 10))
    if name == "transformer":
        return PatchTransformer()
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 10))


def load_mnist():
    path = Path.home() / ".cache" / "neural" / "mnist.npz"
    if not path.exists():
        print("Baixando o MNIST (11 MB)...", flush=True)
        with urllib.request.urlopen(MNIST_URL, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != MNIST_SHA:
            raise OSError("o arquivo do MNIST está corrompido")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    with np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as d:
        return [torch.from_numpy(d[k]) for k in ("x_train", "y_train", "x_test", "y_test")]


def load_digits():
    """Conjunto pequeno do scikit-learn. Não precisa de internet."""
    from sklearn.datasets import load_digits as sk_digits
    d = sk_digits()
    x = torch.tensor(d.images, dtype=torch.float32)[:, None] / 16
    x = F.pad(F.interpolate(x, size=20, mode="bilinear"), (4, 4, 4, 4))[:, 0] * 255
    y = torch.tensor(d.target)
    return x[:1500], y[:1500], x[1500:], y[1500:]


def load(name):
    if name == "mnist":
        try:
            return load_mnist()
        except OSError as e:
            print(f"Não foi possível obter o MNIST ({e}). Uso o conjunto do scikit-learn.")
    return load_digits()


def center(x):
    """Deixa o desenho como o MNIST: dígito com 20 pixels, no centro de massa."""
    rows, cols = torch.nonzero(x[0] > 0.1, as_tuple=True)
    if len(rows) == 0:
        return (x - MEAN) / STD
    crop = x[:, rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    h, w = crop.shape[1:]
    scale = 20 / max(h, w)
    size = (max(1, round(h * scale)), max(1, round(w * scale)))
    crop = F.interpolate(crop[None], size=size, mode="bilinear", antialias=True)[0]
    mass = crop[0] / crop.sum()
    cy = float((mass.sum(1) * torch.arange(size[0])).sum())
    cx = float((mass.sum(0) * torch.arange(size[1])).sum())
    top = min(max(round(13.5 - cy), 0), 28 - size[0])
    left = min(max(round(13.5 - cx), 0), 28 - size[1])
    out = torch.zeros(1, 28, 28)
    out[:, top:top + size[0], left:left + size[1]] = crop
    return (out - MEAN) / STD


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=["cnn", "mlp", "resnet", "transformer", "lstm"], default="cnn")
    ap.add_argument("--data", choices=["mnist", "digits"], default="mnist")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--delay", type=float, default=0, help="segundos entre os passos")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    x, y, xt, yt = load(args.data)
    x, xt = [((v.float() / 255 - MEAN) / STD)[:, None] for v in (x, xt)]
    y, yt = y.long(), yt.long()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(args.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    w = neural.watch(model, optimizer, title=f"{args.model} · {args.data}", labels=range(10),
                     port=args.port, open_browser=not args.no_browser)
    w.playground(image_shape=(1, 28, 28), preprocess=center, samples=list(zip(xt, yt)))
    w.store.set(delay=args.delay)

    try:
        with w:
            for _ in range(args.epochs):
                model.train()
                for idx in torch.randperm(len(x)).split(args.batch):
                    xb, yb = x[idx].to(device), y[idx].to(device)
                    out = model(xb)
                    loss = F.cross_entropy(out, yb)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    w.log(loss=loss, acc=(out.argmax(1) == yb).float().mean())
                model.eval()
                with torch.no_grad():
                    hits = sum((model(a.to(device)).argmax(1).cpu() == b).sum()
                               for a, b in zip(xt.split(500), yt.split(500)))
                w.log(val_acc=hits / len(xt))
    except KeyboardInterrupt:
        print("Treino interrompido.")
    w.wait()


if __name__ == "__main__":
    main()
