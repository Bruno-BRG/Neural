"""Demonstração em PyTorch. Treina uma rede em dígitos escritos à mão, com a interface aberta.

    python -m neural.demo --model resnet
"""

import torch
import torch.nn.functional as F
from torch import nn

import neural
from neural import demo_data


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


def center(x):
    """Desenho [1, 28, 28] no formato do MNIST."""
    return torch.from_numpy(demo_data.center(x[0].numpy()))[None]


def main(args):
    torch.manual_seed(0)
    x, y, xt, yt = (torch.from_numpy(a) for a in demo_data.load(args.data))
    x, xt = x[:, None], xt[:, None]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(args.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    w = neural.watch(model, optimizer, title=f"{args.model} · PyTorch", labels=range(10),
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
