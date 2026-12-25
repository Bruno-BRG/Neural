"""EEG de imagética motora na ferramenta: a pessoa imagina fechar a mão esquerda ou a direita.

Rede: EEGNet. Entrada: 16 eletrodos da região motora. Saída: um só valor, de 0 (esquerda) a 1 (direita).

Dados reais: EEG Motor Movement/Imagery Dataset, PhysioNet (Schalk et al., 2004; Goldberger et
al., 2000), licença ODC-By 1.0. O exemplo baixa cerca de 300 MB na primeira vez.

    python -m neural.demo_eeg
"""

import argparse
import os
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

import neural

URL = "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/S{0:03d}/S{0:03d}R{1:02d}.edf"
CACHE = Path.home() / ".cache" / "neural" / "eegmmidb"
RUNS = (4, 8, 12)  # imaginar o punho esquerdo ou o direito
# Na ordem de uma grade 4×4 vista de cima: da esquerda para a direita, da frente para trás.
CHANNELS = ["FC3", "FC1", "FC2", "FC4", "C3", "C1", "C2", "C4",
            "CP3", "CP1", "CP2", "CP4", "P3", "P1", "P2", "P4"]
LABELS = ["Esquerda", "Direita"]
RATE = 160            # amostras por segundo
BAND = (4, 38)        # Hz: contém os ritmos mu e beta
WINDOW = (0.5, 3.5)   # segundos depois do sinal para começar


def download(subject, run):
    path = CACHE / f"S{subject:03d}R{run:02d}.edf"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL.format(subject, run), timeout=60) as r:
            part = path.with_suffix(f".{os.getpid()}.part")  # outro treino pode baixar o mesmo
            part.write_bytes(r.read())
        part.replace(path)
    return path


def read_edf(path):
    """Lê um arquivo EDF+: (sinais em µV [canais, tempo], nomes, taxa, [(segundo, evento)])."""
    raw = path.read_bytes()
    n = int(raw[252:256])
    fields, at = {}, 256
    for name, width in (("label", 16), ("_", 80), ("unit", 8), ("pmin", 8), ("pmax", 8),
                        ("dmin", 8), ("dmax", 8), ("_", 80), ("size", 8), ("_", 32)):
        fields[name] = [raw[at + i * width:at + (i + 1) * width].decode("latin-1").strip()
                        for i in range(n)]
        at += n * width
    size = [int(v) for v in fields["size"]]
    records, seconds = int(raw[236:244]), float(raw[244:252])
    data = np.frombuffer(raw, "<i2", records * sum(size), at).reshape(records, -1)
    parts = np.split(data, np.cumsum(size)[:-1], axis=1)
    notes = fields["label"].index("EDF Annotations")
    signals = []
    for i in range(n):
        if i != notes:
            pmin, pmax, dmin, dmax = (float(fields[k][i]) for k in ("pmin", "pmax", "dmin", "dmax"))
            signals.append((parts[i].reshape(-1) - dmin) * (pmax - pmin) / (dmax - dmin) + pmin)
    names = [v.strip(".").upper() for i, v in enumerate(fields["label"]) if i != notes]
    events = []
    for record in parts[notes]:
        for item in record.tobytes().split(b"\x00"):
            time, *texts = item.rstrip(b"\x14").split(b"\x14")
            events += [(float(time.split(b"\x15")[0]), t.decode()) for t in texts if t]
    rate = size[0 if notes else 1] / seconds
    return np.array(signals), names, rate, events


def bandpass(x, rate, low, high):
    f = np.fft.rfftfreq(x.shape[1], 1 / rate)
    gain = np.clip((f - low + 1) / 2, 0, 1) * np.clip((high + 1 - f) / 2, 0, 1)
    return np.fft.irfft(np.fft.rfft(x) * gain, x.shape[1])


def trials(subject, run, band=BAND, window=WINDOW):
    """Trechos [16, tempo] de uma gravação e a mão que a pessoa imaginou."""
    signals, names, rate, events = read_edf(download(subject, run))
    if rate != RATE:
        raise ValueError(f"Taxa inesperada: {rate} Hz")
    x = bandpass(signals[[names.index(c) for c in CHANNELS]], rate, *band)
    x /= x.std()
    a, b = (int(s * RATE) for s in window)
    out = [(x[:, int(t * RATE) + a:int(t * RATE) + b:2], int(e == "T2"))
           for t, e in events if e in ("T1", "T2")]
    return [(s.astype(np.float32), y) for s, y in out if s.shape[1] == (b - a) // 2]


def load(subjects, band=BAND, window=WINDOW):
    """Treina com as gravações 4 e 8 de cada pessoa. Testa com a gravação 12.

    band: faixa em Hz. window: começo e fim do trecho, em segundos depois do sinal.
    """
    if not 0 < band[0] < band[1] <= RATE / 4:
        raise ValueError(f"Faixa de frequência: use valores crescentes, até {RATE // 4} Hz.")
    if not window[1] - window[0] >= .5:
        raise ValueError("Trecho: o fim deve ficar pelo menos 0,5 s depois do começo.")
    jobs = [(s, r) for s in range(1, subjects + 1) for r in RUNS]
    print(f"Preparo {len(jobs)} gravações de {subjects} pessoas...", flush=True)
    with ThreadPoolExecutor(8) as pool:
        done = list(pool.map(lambda j: trials(*j, band, window), jobs))
    sets = []
    for test in (False, True):
        part = [t for (_, r), ts in zip(jobs, done) if (r == RUNS[-1]) == test for t in ts]
        sets += [torch.from_numpy(np.stack([s for s, _ in part])),
                 torch.tensor([float(y) for _, y in part])]
    return sets


def prepare(band=BAND):
    """Função que deixa uma janela de EEG [16, tempo], a 80 Hz, como as do treino."""
    def run(x):
        x = bandpass(x - x.mean(1, keepdims=True), RATE / 2, *band)
        return x / (x.std() or 1)
    return run


def eegnet(filters=16, depth=4, dropout=0.25, channels=16, samples=240, kernel=41,
           activation="ELU", head=True):
    """EEGNet (Lawhern et al., 2018), com um só valor na saída.

    kernel: amostras de cada filtro no tempo. head=False: termina nas características, sem a
    resposta, para juntar várias redes.
    """
    f1, f2, kernel = filters, filters * depth, kernel | 1  # ímpar: a saída mantém o tamanho
    act = getattr(nn, activation)
    end = OrderedDict(mao=nn.Linear(f2 * (samples // 32), 1), sigmoide=nn.Sigmoid()) if head else {}
    return nn.Sequential(OrderedDict(
        # 1. Filtros no tempo: cada um aprende uma faixa de frequência.
        temporal=nn.Conv2d(1, f1, (1, kernel), padding=(0, kernel // 2), bias=False),
        norm1=nn.BatchNorm2d(f1),
        # 2. Filtros no espaço: cada um combina os eletrodos de uma faixa.
        espacial=nn.Conv2d(f1, f2, (channels, 1), groups=f1, bias=False),
        norm2=nn.BatchNorm2d(f2), ativa1=act(), pool1=nn.AvgPool2d((1, 4)),
        drop1=nn.Dropout(dropout),
        # 3. Convolução separável: resume cada mapa no tempo e depois mistura os mapas.
        separavel=nn.Conv2d(f2, f2, (1, 17), padding=(0, 8), groups=f2, bias=False),
        mistura=nn.Conv2d(f2, f2, 1, bias=False),
        norm3=nn.BatchNorm2d(f2), ativa2=act(), pool2=nn.AvgPool2d((1, 8)),
        drop2=nn.Dropout(dropout),
        junta=nn.Flatten(), **end))


@torch.no_grad()
def limit_weights(model):
    """O artigo limita a norma dos filtros espaciais (1) e da última camada (0,25)."""
    for name, layer in model.named_modules():  # também acha as redes dentro de um neural.team
        limit = {"espacial": 1.0, "mao": 0.25}.get(name.split(".")[-1])
        if limit:
            layer.weight.copy_(torch.renorm(layer.weight, 2, 0, limit))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subjects", type=int, default=40, help="quantas pessoas, de 1 a 80")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--filters", type=int, default=16, help="filtros no tempo (F1)")
    ap.add_argument("--depth", type=int, default=4, help="filtros no espaço para cada um (D)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--delay", type=float, default=0, help="segundos entre os passos")
    ap.add_argument("--connect", help="endereço do site Neural (a chave vem de NEURAL_KEY)")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-ui", action="store_true", help="só treina e mostra o acerto")
    args = ap.parse_args()
    torch.manual_seed(0)
    x, y, xt, yt = load(args.subjects)
    print(f"{len(x)} trechos de treino e {len(xt)} de teste.", flush=True)
    x, xt = x[:, None], xt[:, None]  # [lote, 1, eletrodos, tempo]
    model = eegnet(args.filters, args.depth)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    w = None
    if not args.no_ui:
        w = neural.watch(model, optimizer, title="EEGNet · mão esquerda ou direita", labels=LABELS,
                         inputs=CHANNELS, connect=args.connect, port=args.port, open_browser=not args.no_browser)
        w.playground(samples=list(zip(xt, yt)), window=prepare())
        w.store.set(delay=args.delay)
    try:
        for epoch in range(args.epochs):
            model.train()
            for idx in torch.randperm(len(x)).split(args.batch):
                if len(idx) < 2:
                    continue
                p = model(x[idx])[:, 0]
                loss = nn.functional.binary_cross_entropy(p, y[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                limit_weights(model)
                if w:
                    w.log(loss=loss, acerto=((p > 0.5) == y[idx]).float().mean())
            model.eval()
            with torch.no_grad():
                hits = ((model(xt)[:, 0] > 0.5) == yt).float().mean()
            if w:
                w.log(acerto_teste=hits)
            print(f"época {epoch + 1}: acerto no teste {hits:.1%}", flush=True)
    except KeyboardInterrupt:
        print("Treino interrompido.")
    if w:
        w.wait()


if __name__ == "__main__":
    main()
