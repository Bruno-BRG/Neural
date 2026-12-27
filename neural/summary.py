"""Reduz tensores a dados pequenos (estatísticas, histogramas, imagens) para a interface.

Usa só NumPy, para servir a todos os frameworks. Cada pixel de uma imagem é um valor
real do tensor: tensores grandes são amostrados em posições regulares, nunca
misturados por média.
"""

import base64
import math

import numpy as np

MAX_MAPS = 16
MAX_SIDE = 64
MAX_VECTOR = 1024
HIST_BINS = 32
HIST_SAMPLE = 100_000


def to_float(a):
    a = np.asarray(a)
    if np.iscomplexobj(a):
        a = np.abs(a)
    return a.astype(np.float32, copy=False)


class Array:
    """Tensor visto pela ferramenta. Outros frameworks podem trocar as contas por versões na GPU.

    `channels_last`: imagens no formato [lote, altura, largura, canais].
    """

    def __init__(self, value, channels_last=False, batch_axis=0):
        self.raw = np.asarray(value)
        self.channels_last, self.batch_axis = channels_last, batch_axis

    @property
    def shape(self):
        return list(self.raw.shape)

    @property
    def size(self):
        return self.raw.size

    @property
    def nbytes(self):
        return self.raw.nbytes

    def first(self):
        """Primeira amostra do lote, sempre com os canais na frente em imagens."""
        a = self.raw
        if a.ndim >= 2 and a.size:
            a = np.take(a, 0, axis=self.batch_axis)
        a = to_float(a)
        return np.moveaxis(a, -1, 0) if self.channels_last and a.ndim >= 3 else a

    def flat(self, limit=HIST_SAMPLE):
        a = self.raw.reshape(-1)
        return to_float(a[:: math.ceil(a.size / limit)] if a.size > limit else a)

    def stats(self):
        """Estatísticas do tensor todo. Valores NaN/Inf são contados e excluídos."""
        a = to_float(self.raw).reshape(-1)
        size = a.size
        if size == 0:
            return {"size": 0, "bad": 0}
        finite = np.isfinite(a)
        bad = size - int(np.count_nonzero(finite))
        if bad:
            a = a[finite]
            if a.size == 0:
                return {"size": size, "bad": bad}
        return pack_stats(size, bad, a.mean(dtype=np.float64), a.std(dtype=np.float64), a.min(),
                          a.max(), 1 - np.count_nonzero(a) / a.size,
                          math.sqrt(np.square(a, dtype=np.float64).mean()))

    def dead(self):
        """Fração de unidades (ou canais) que ficaram em zero em todo o lote."""
        a = self.raw
        if a.ndim < 2 or a.shape[0] < 8:  # lote pequeno demais para concluir algo
            return None
        axis = a.ndim - 1 if self.channels_last else 1
        return float((~a.any(axis=tuple(d for d in range(a.ndim) if d != axis))).mean())

    def near(self, lo, hi):
        """Fração dos valores fora do intervalo (lo, hi)."""
        return float(((self.raw < lo) | (self.raw > hi)).mean())


class Opaque(Array):
    """Um valor sem números: um texto, por exemplo. Aparece no grafo, sem estatísticas."""

    def __init__(self, shape=()):
        super().__init__(np.zeros(0, np.float32))
        self._shape = list(shape)

    @property
    def shape(self):
        return self._shape


def pack_stats(size, bad, mean, std, lo, hi, zeros, rms):
    out = {"size": size, "bad": bad, "mean": float(mean), "std": float(std), "min": float(lo),
           "max": float(hi), "zeros": float(zeros), "rms": float(rms)}
    # O quadrado de valores muito grandes pode passar do limite do float32.
    return {k: (v if math.isfinite(v) else None) for k, v in out.items()}


def histogram(a):
    """`a`: vetor já reduzido, como o de Array.flat()."""
    a = a[np.isfinite(a)].astype(np.float64)
    if a.size == 0:
        return None
    lo, hi = float(a.min()), float(a.max())
    if hi - lo <= 1e-9 * max(abs(lo), abs(hi)):  # valores iguais, ou quase
        pad = abs(lo) * 0.5 or 0.5
        lo, hi = lo - pad, hi + pad
    if not math.isfinite(hi - lo):
        return None
    counts, _ = np.histogram(a, bins=HIST_BINS, range=(lo, hi))
    return {"lo": lo, "hi": hi, "counts": counts.tolist()}


def regular_index(n, limit):
    return np.linspace(0, n - 1, limit).round().astype(np.int64)


def sample(a, axis, limit):
    n = a.shape[axis]
    return a if n <= limit else np.take(a, regular_index(n, limit), axis=axis)


def encode(maps, kind, total, count=None):
    """`maps` tem formato [n, h, w]. Quantiza para 8 bits com uma só escala."""
    maps = np.nan_to_num(maps, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    lo, hi = float(maps.min()), float(maps.max())
    if lo < 0:
        hi = max(-lo, hi)
        lo = -hi  # escala simétrica: o zero fica no meio
    else:
        lo = 0.0
    span = hi - lo
    q = ((maps - lo) / span * 255 if span > 0 else maps * 0).round().clip(0, 255)
    n, h, w = maps.shape
    return {"kind": kind, "n": n, "h": h, "w": w, "total": total,
            "count": count if count is not None else n * h * w, "lo": lo, "hi": hi,
            "data": base64.b64encode(q.astype(np.uint8).tobytes()).decode()}


def _vector(v, block=False):
    total = v.size
    v = v.reshape(-1)[:MAX_VECTOR]
    count = v.size
    if count <= 64 and not block:
        return encode(v.reshape(1, 1, -1), "vector", total)
    w = math.ceil(math.sqrt(count))
    h = math.ceil(count / w)
    padded = np.zeros(h * w, np.float32)
    padded[:count] = v
    return encode(padded.reshape(1, h, w), "vector", total, count)


def _middle(a, axis, dims):
    """Dados 3D: usa o corte do meio."""
    while a.ndim > dims:
        a = np.take(a, a.shape[axis] // 2, axis=axis)
    return a


def output_maps(first):
    """Imagens de uma amostra."""
    if first.size == 0:
        return None
    if first.ndim <= 1:
        return _vector(first)
    if first.ndim == 2:
        return encode(sample(sample(first, 0, MAX_SIDE), 1, MAX_SIDE)[None], "matrix", first.size)
    first = _middle(first, 1, 3)
    total = first.shape[0]
    return encode(sample(sample(first[:MAX_MAPS], 1, MAX_SIDE), 2, MAX_SIDE), "channels", total)


def attention_maps(w):
    """Pesos de atenção de uma amostra: [T, T] ou [cabeças, T, T]."""
    w = to_float(w)
    if w.ndim == 2:
        w = w[None]
    return encode(sample(sample(w[:MAX_MAPS], 1, MAX_SIDE), 2, MAX_SIDE), "attention", w.shape[0])


def param_maps(p, filters_last=False):
    """`filters_last`: convoluções no formato [..., entrada, saída]."""
    p = to_float(p)
    if p.size == 0:
        return None
    if p.ndim <= 1:
        return _vector(p)
    if p.ndim == 2:
        return encode(sample(sample(p, 0, MAX_SIDE), 1, MAX_SIDE)[None], "matrix", p.size)
    if filters_last:
        p = np.moveaxis(p, (-1, -2), (0, 1))
    # Convolução [saída, entrada, ...]: um filtro por saída, na 1ª entrada.
    total = p.shape[0]
    p = _middle(p[:MAX_MAPS, 0], 1, 3)
    if p.ndim == 2:
        p = p[:, None]
    return encode(sample(sample(p, 1, MAX_SIDE), 2, MAX_SIDE), "filters", total)


def thumbnail(first, side=16):
    """Miniatura para o cartão da camada no grafo."""
    if first.size == 0:
        return None
    if first.ndim <= 1:
        return _vector(first.reshape(-1)[:side * side], block=True)
    if first.ndim == 2:
        return encode(sample(sample(first, 0, side), 1, side)[None], "matrix", 1)
    first = _middle(first, 1, 3)
    return encode(sample(sample(first[:4], 1, side), 2, side), "channels", first.shape[0])
