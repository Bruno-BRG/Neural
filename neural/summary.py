"""Reduz tensores a dados pequenos (estatísticas, histogramas, imagens) para a interface.

Cada pixel de uma imagem é um valor real do tensor: tensores grandes são
amostrados em posições regulares, nunca misturados por média.
"""

import base64
import math

import torch

MAX_MAPS = 16
MAX_SIDE = 64
MAX_VECTOR = 1024
HIST_BINS = 32
HIST_SAMPLE = 100_000


def to_float(t):
    t = t.detach()
    if t.is_complex():
        t = t.abs()
    if t.layout != torch.strided:
        t = t.to_dense()
    return t.float()


def stats(t):
    """Estatísticas do tensor todo. Valores NaN/Inf são contados e excluídos."""
    t = to_float(t).reshape(-1)
    size = t.numel()
    if size == 0:
        return {"size": 0, "bad": 0}
    finite = torch.isfinite(t)
    bad = size - int(finite.sum())
    if bad:
        t = t[finite]
        if t.numel() == 0:
            return {"size": size, "bad": bad}
    mean, std, lo, hi, zeros, rms = torch.stack([
        t.mean(), t.std(unbiased=False), t.min(), t.max(),
        (t == 0).float().mean(), t.square().mean().sqrt(),
    ]).tolist()
    out = {"size": size, "bad": bad, "mean": mean, "std": std, "min": lo,
           "max": hi, "zeros": zeros, "rms": rms}
    # O quadrado de valores muito grandes pode passar do limite do float32.
    return {k: (v if math.isfinite(v) else None) for k, v in out.items()}


def histogram(t):
    t = to_float(t).reshape(-1)
    if t.numel() > HIST_SAMPLE:
        t = t[:: math.ceil(t.numel() / HIST_SAMPLE)]
    t = t[torch.isfinite(t)].cpu()
    if t.numel() == 0:
        return None
    lo, hi = float(t.min()), float(t.max())
    if lo == hi:
        pad = abs(lo) * 0.5 or 0.5
        lo, hi = lo - pad, hi + pad
    if not math.isfinite(hi - lo):
        return None
    counts = torch.histc(t, bins=HIST_BINS, min=lo, max=hi)
    return {"lo": lo, "hi": hi, "counts": [int(c) for c in counts.tolist()]}


def _sample(t, dim, limit):
    n = t.shape[dim]
    if n <= limit:
        return t
    idx = torch.linspace(0, n - 1, limit, device=t.device).round().long()
    return t.index_select(dim, idx)


def _encode(maps, kind, total, count=None):
    """`maps` tem formato [n, h, w]. Quantiza para 8 bits com uma só escala."""
    maps = torch.nan_to_num(maps, nan=0.0, posinf=0.0, neginf=0.0).cpu()
    lo, hi = float(maps.min()), float(maps.max())
    if lo < 0:
        hi = max(-lo, hi)
        lo = -hi  # escala simétrica: o zero fica no meio
    else:
        lo = 0.0
    span = hi - lo
    q = ((maps - lo) / span * 255 if span > 0 else maps * 0).round().clamp(0, 255)
    n, h, w = maps.shape
    raw = bytes(q.to(torch.uint8).reshape(-1).tolist())
    return {"kind": kind, "n": n, "h": h, "w": w, "total": total,
            "count": count if count is not None else n * h * w,
            "lo": lo, "hi": hi, "data": base64.b64encode(raw).decode()}


def _vector(v, side=None):
    total = v.numel()
    v = v.reshape(-1)[:MAX_VECTOR]
    count = v.numel()
    if count <= 64 and side is None:
        return _encode(v.reshape(1, 1, -1), "vector", total)
    w = math.ceil(math.sqrt(count))
    h = math.ceil(count / w)
    padded = torch.zeros(h * w, device=v.device)
    padded[:count] = v
    return _encode(padded.reshape(1, h, w), "vector", total, count)


def output_maps(t, max_maps=MAX_MAPS, side=MAX_SIDE):
    """Imagens da primeira amostra do lote."""
    if t.numel() == 0:
        return None
    if t.dim() >= 2:
        t = t[0]
    t = to_float(t)
    if t.dim() <= 1:
        return _vector(t)
    if t.dim() == 2:
        total = t.numel()
        return _encode(_sample(_sample(t, 0, side), 1, side)[None], "matrix", total)
    while t.dim() > 3:  # dados 3D: usa o corte do meio
        t = t.select(1, t.shape[1] // 2)
    total = t.shape[0]
    return _encode(_sample(_sample(t[:max_maps], 1, side), 2, side), "channels", total)


def attention_maps(w):
    """Pesos de atenção: [lote, T, T] ou [lote, cabeças, T, T]."""
    w = to_float(w[0])
    if w.dim() == 2:
        w = w[None]
    total = w.shape[0]
    w = _sample(_sample(w[:MAX_MAPS], 1, MAX_SIDE), 2, MAX_SIDE)
    return _encode(w, "attention", total)


def param_maps(p):
    p = to_float(p)
    if p.numel() == 0:
        return None
    if p.dim() <= 1:
        return _vector(p)
    if p.dim() == 2:
        return _encode(_sample(_sample(p, 0, MAX_SIDE), 1, MAX_SIDE)[None],
                       "matrix", p.numel())
    # Convolução [saída, entrada, ...]: um filtro por saída, na 1ª entrada.
    total = p.shape[0]
    p = p[:MAX_MAPS, 0]
    while p.dim() > 3:
        p = p.select(1, p.shape[1] // 2)
    if p.dim() == 2:
        p = p[:, None]
    return _encode(p, "filters", total)


def thumbnail(t):
    """Miniatura para o cartão da camada no grafo."""
    if t.numel() == 0:
        return None
    if t.dim() >= 2:
        t = t[0]
    t = to_float(t)
    if t.dim() <= 1:
        return _vector(t.reshape(-1)[:256], side=True)
    if t.dim() == 2:
        return _encode(_sample(_sample(t, 0, 16), 1, 16)[None], "matrix", 1)
    while t.dim() > 3:
        t = t.select(1, t.shape[1] // 2)
    return _encode(_sample(_sample(t[:4], 1, 16), 2, 16), "channels", t.shape[0])


def dead_fraction(t):
    """Fração de unidades (ou canais) que ficaram em zero em todo o lote."""
    if t.dim() < 2 or t.shape[0] < 8:  # lote pequeno demais para concluir algo
        return None
    dims = [d for d in range(t.dim()) if d != 1]
    return float((t.detach().abs().amax(dim=dims) == 0).float().mean())
