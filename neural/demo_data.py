"""Dados da demonstração, em NumPy, para PyTorch e Keras."""

import argparse
import hashlib
import io
import urllib.request
from pathlib import Path

import numpy as np

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
MEAN, STD = 0.1307, 0.3081
MODELS = ["cnn", "mlp", "resnet", "transformer", "lstm"]


def arguments():
    ap = argparse.ArgumentParser(description="Treina uma rede em dígitos escritos à mão, com a "
                                             "interface aberta.")
    ap.add_argument("--framework", choices=["torch", "keras"], default="torch")
    ap.add_argument("--model", choices=MODELS, default="cnn")
    ap.add_argument("--data", choices=["mnist", "digits"], default="mnist")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--delay", type=float, default=0, help="segundos entre os passos")
    ap.add_argument("--no-browser", action="store_true")
    return ap.parse_args()


def _axis_weights(n, m):
    """Interpolação linear de n para m posições, com filtro ao reduzir."""
    scale = max(n / m, 1.0)
    centers = (np.arange(m) + 0.5) * n / m - 0.5
    w = np.clip(1 - np.abs(np.arange(n)[None] - centers[:, None]) / scale, 0, None)
    return w / w.sum(1, keepdims=True)


def resize(x, h, w):
    return (_axis_weights(x.shape[0], h) @ x @ _axis_weights(x.shape[1], w).T).astype(np.float32)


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
        return [d[k] for k in ("x_train", "y_train", "x_test", "y_test")]


def load_digits():
    """Conjunto pequeno do scikit-learn. Não precisa de internet."""
    from sklearn.datasets import load_digits as sk_digits
    d = sk_digits()
    x = np.stack([np.pad(resize(i / 16, 20, 20), 4) for i in d.images]) * 255
    return x[:1500], d.target[:1500], x[1500:], d.target[1500:]


def load(name):
    """(imagens de treino, classes, imagens de teste, classes). Imagens [N, 28, 28]."""
    data = None
    if name == "mnist":
        try:
            data = load_mnist()
        except OSError as e:
            print(f"Não foi possível obter o MNIST ({e}). Uso o conjunto do scikit-learn.")
    x, y, xt, yt = data or load_digits()
    return (normalize(x / np.float32(255)), y.astype(np.int64),
            normalize(xt / np.float32(255)), yt.astype(np.int64))


def normalize(x):
    return ((x - MEAN) / STD).astype(np.float32)


def center(x):
    """Deixa um desenho [28, 28] como o MNIST: 20 pixels, no centro de massa."""
    rows, cols = np.nonzero(x > 0.1)
    if len(rows) == 0:
        return normalize(x)
    crop = x[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    scale = 20 / max(crop.shape)
    h, w = (max(1, round(s * scale)) for s in crop.shape)
    crop = resize(crop, h, w)
    mass = crop / crop.sum()
    top = min(max(round(13.5 - float(mass.sum(1) @ np.arange(h))), 0), 28 - h)
    left = min(max(round(13.5 - float(mass.sum(0) @ np.arange(w))), 0), 28 - w)
    out = np.zeros((28, 28), np.float32)
    out[top:top + h, left:left + w] = crop
    return normalize(out)
