"""Monta a teia: cada neurônio e as ligações entre eles, com valores reais.

Uma coluna é um grupo de neurônios. Camadas com pesos, somas e entradas criam
colunas. Ativações, normalizações e pooling só atualizam o valor dos neurônios.
Em convoluções, um neurônio é um canal; o valor dele é a média do canal.

Usa só NumPy. Cada framework entrega os pesos no formato da classe Weights.
"""

import numpy as np

from . import summary

MAX_UNITS = 1024     # neurônios enviados por coluna
MAX_LINKS = 6000     # ligações enviadas por par de colunas
MAX_IMAGES = 64
IMAGE_SIDE = 28
WAVE_POINTS = 256    # amostras enviadas da onda de cada canal
CURVE_POINTS = 48    # pontos da curva de uma ativação
ACTIVATIONS = {
    "relu", "relu6", "leakyrelu", "prelu", "rrelu", "elu", "selu", "celu", "gelu", "silu", "swish",
    "mish", "sigmoid", "logsigmoid", "hardsigmoid", "hardswish", "hardsilu", "hardtanh", "tanh",
    "tanhshrink", "softplus", "softsign", "softmax", "logsoftmax", "softmin", "threshold",
    "hardshrink", "softshrink", "exponential", "quickgelu", "newgeluactivation", "geluactivation",
}
SHAPES = {"flatten", "unflatten", "reshape", "view", "permute", "identity", "zeropadding2d"}
MERGES = {"add", "sub", "mul", "div", "cat", "maximum", "minimum", "average"}


class Weights:
    """Pesos de uma camada como matriz [saída, entrada] e a entrada que ela recebeu.

    x:           primeira amostra da entrada.
    total:       quantidade de valores da entrada no lote inteiro.
    last:        os neurônios ficam na última dimensão (False: canais na primeira).
    interleaved: depois de um flatten, os canais ficam intercalados (canais por último).
    """

    def __init__(self, matrix, x, total, kind="weight", last=True, scale=1.0, interleaved=False):
        self.matrix, self.x, self.total, self.kind = matrix, x, total, kind
        self.last, self.scale, self.interleaved = last, scale, interleaved


def block_diag(blocks):
    """Camadas em grupos: põe cada bloco na posição certa da matriz completa."""
    out = np.zeros((sum(b.shape[0] for b in blocks), sum(b.shape[1] for b in blocks)), np.float32)
    r = c = 0
    for b in blocks:
        out[r:r + b.shape[0], c:c + b.shape[1]] = b
        r, c = r + b.shape[0], c + b.shape[1]
    return out


def _axis(t, count, prefer_last):
    """Dimensão dos neurônios em uma amostra, ou None se nenhuma combina."""
    if t.ndim == 0:
        return None
    order = [t.ndim - 1, 0] if prefer_last or t.ndim == 1 else [0, t.ndim - 1]
    return next((d for d in order if t.shape[d] == count), None)


def _unit_values(t, axis):
    others = tuple(d for d in range(t.ndim) if d != axis)
    if not t.size:
        return np.zeros(t.shape[axis], np.float32)
    return t.mean(axis=others) if others else t


def step_kind(name):
    """Família de uma etapa que só muda o valor dos neurônios."""
    n = name.lower().replace("_", "")
    if "dropout" in n or n in ("droppath", "stochasticdepth"):
        return "dropout"
    if n in ACTIVATIONS or n.rstrip("0123456789") in ACTIVATIONS:
        return "activation"
    return ("norm" if "norm" in n else "pool" if "pool" in n
            else "shape" if n in SHAPES else "other")


def _curve(x, y):
    """Pares reais (antes, depois), espaçados ao longo do eixo x."""
    x, y = x.ravel(), y.ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 2:
        return None
    order = np.argsort(x)
    x, y = x[order], y[order]
    at = np.searchsorted(x, np.linspace(x[0], x[-1], CURVE_POINTS)).clip(0, x.size - 1)
    at = np.unique(at)
    return {"x": _round(x[at]), "y": _round(y[at])}


def _wave(t):
    """Sinais [canais, tempo]. Em um sinal longo, guarda o mínimo e o máximo de cada trecho."""
    n = t.shape[1]
    if n > WAVE_POINTS:
        parts = [t[:, a[0]:a[-1] + 1] for a in np.array_split(np.arange(n), WAVE_POINTS // 2)]
        ends = [np.stack([p.argmin(1), p.argmax(1)], 1) for p in parts]
        t = np.concatenate([np.take_along_axis(p, np.sort(e, 1), 1)
                            for p, e in zip(parts, ends)], 1)
    return summary.encode(t[:, None], "wave", len(t)) | {"length": n}


def _clean(a):
    return np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)


def _round(values):
    return [float(f"{v:.4g}") for v in _clean(values).tolist()]


class Column:
    def __init__(self, nid, kind_name, count, last, sample, total, depth):
        self.id, self.type, self.count, self.last = nid, kind_name, count, last
        self.depth, self.total = depth, total
        self.nodes, self.steps = [nid], []
        self.sample = None
        self.signal = False  # entrada ou saída de uma convolução no tempo
        self.update(sample, total)

    def update(self, sample, total):
        axis = _axis(sample, self.count, self.last)
        if axis is None:
            return False
        self.sample, self.axis, self.total = sample, axis, total
        if sample.ndim > 1:
            self.last = axis == sample.ndim - 1  # um transpose pode ter mudado a posição
        return True

    def step(self, nid, name, before, sample, total):
        """Etapa sem pesos: guarda o valor de cada neurônio antes e depois dela."""
        kind, step = step_kind(name), {"id": nid, "type": name}
        same = before is not None and before.shape == sample.shape
        axis = self.axis if self.sample is not None else None
        if self.update(sample, total):
            step["after"] = _unit_values(sample, self.axis)
            if same and self.axis == axis:
                step["before"] = _unit_values(before, axis)
                if kind == "dropout" and not np.array_equal(before, sample):
                    # Parte dos valores de cada neurônio que o dropout trocou por zero.
                    step["off"] = _unit_values((sample == 0) & (before != 0), axis)
        if kind == "activation":
            step["zeros"] = _round(np.mean(sample == 0, keepdims=True).ravel())[0]
        if same and kind == "norm":
            step["std"] = _round(np.array([before.std(), sample.std()]))
        if kind == "pool" and before is not None and before.ndim == sample.ndim > 1:
            step["sizes"] = [list(before.shape[1:]), list(sample.shape[1:])]
        if same and kind == "activation" and (sample.ndim == 1 or "softm" not in name.lower()):
            step["curve"] = _curve(before, sample)
        self.steps.append({**step, "kind": kind, "exact": sample.ndim == 1})

    def _steps(self, idx):
        def units(v):  # um flatten pode ter mudado a quantidade de neurônios
            if v is None or len(v) != self.count:
                return None
            return _round(v if idx is None else v[idx])
        return [{**s, **{k: units(s.get(k)) for k in ("before", "after", "off")}}
                for s in self.steps]

    def index(self):
        return None if self.count <= MAX_UNITS else summary.regular_index(self.count, MAX_UNITS)

    def payload(self):
        out = {"id": self.id, "type": self.type, "count": self.count, "depth": self.depth,
               "nodes": self.nodes, "values": None, "images": None, "wave": None, "rows": None}
        idx = self.index()
        out["steps"] = self._steps(idx)
        out["index"] = idx.tolist() if idx is not None else None
        if self.sample is None:
            return out
        t = self.sample
        values = _unit_values(t, self.axis)
        out["values"] = _round(values if idx is None else values[idx])
        if (self.type == "Entrada" and t.ndim == 3 and t.shape[0] == 1 and 1 < t.shape[1] <= MAX_IMAGES
                and t.shape[2] >= 4 * t.shape[1]):
            out["rows"] = _wave(t[0])  # sinal em forma de imagem: [1, canais, tempo]
        if t.ndim == 3 and self.axis == 0 and min(t.shape[1:]) == 1 < max(t.shape[1:]):
            t, signal = t.reshape(len(t), -1), True  # imagem de uma linha: é um sinal
        else:
            signal = self.signal
        if t.ndim == 3 and self.axis == 0 and self.count <= MAX_IMAGES and min(t.shape[1:]) > 1:
            t = summary.sample(summary.sample(t, 1, IMAGE_SIDE), 2, IMAGE_SIDE)
            out["images"] = summary.encode(t, "channels", self.count)
        elif signal and t.ndim == 2 and self.count <= MAX_IMAGES and t.shape[1 - self.axis] > 3:
            out["wave"] = _wave(t if self.axis == 0 else t.T)
        return out


class WebBuilder:
    def __init__(self):
        self.columns, self.links, self.of = {}, [], {}
        self.samples = {}  # saída de cada nó, na primeira amostra

    def add(self, nid, kind_name, sources, sample, total, weights=None, role=None, via=None,
            raw=None):
        """Registra um nó do grafo, na ordem de execução.

        sample: primeira amostra da saída. total: valores da saída no lote inteiro.
        role:   "features" (neurônios na última dimensão), "conv" (canais na primeira),
                "embedding", "matrix" (mistura neurônios de forma desconhecida) ou None.
        via:    ativação aplicada dentro da própria camada.
        raw:    primeira amostra antes dessa ativação.
        """
        # Cópia: uma operação "in place" pode mudar o tensor depois.
        self.samples[nid] = sample = (sample.reshape(1) if sample.ndim == 0 else sample).copy()
        origins = list(dict.fromkeys(self.of[s] for s in sources if s in self.of))
        merge = len(origins) > 1
        if len(origins) == 1 and weights is None and role is None:
            col = self.columns[origins[0]]
            self.of[nid] = col.id
            col.nodes.append(nid)
            before = next((self.samples[s] for s in sources if s in self.samples), None)
            col.step(nid, kind_name, before, sample, total)
            return
        if weights:
            last = weights.last
        elif role in ("features", "embedding"):
            last = True
        else:
            last = role != "conv" and bool(origins) and all(self.columns[o].last for o in origins)
        count = sample.shape[-1 if last else 0]
        depth = max((self.columns[o].depth for o in origins), default=-1) + 1
        dst = self.columns[nid] = Column(nid, kind_name, count, last, sample, total, depth)
        if kind_name.lower().startswith(("conv1d", "depthwiseconv1d", "separableconv1d")):
            for col in (dst, *(self.columns[o] for o in origins)):
                col.signal = True
        if via:
            dst.step(nid, via, raw, sample, total)
        self.of[nid] = nid
        if origins and weights and self._weights(self.columns[origins[0]], dst, weights):
            origins = origins[1:]
        elif origins and role == "embedding" and self._embedding(self.columns[origins[0]], dst):
            origins = origins[1:]
        offset = 0
        width = sum(self.columns[o].count for o in origins)
        for o in origins:
            src = self.columns[o]
            if merge and kind_name == "cat" and width == count:
                self._identity(src, dst, offset)
                offset += src.count
            elif merge and kind_name in MERGES and src.count == count:
                self._identity(src, dst, 0)
            else:  # não há um peso único por par de neurônios
                self.links.append({"from": o, "to": nid, "kind": "group", "total": 0})

    def _embedding(self, src, dst):
        """Cada item da sequência ativa uma linha da tabela."""
        table = dst.sample
        if table is None or table.ndim != 2 or table.shape[0] != src.count:
            return False
        w = table.T if dst.index() is None else table.T[dst.index()]
        return self._matrix_link(src, dst, w, w, "embedding", False)

    def _identity(self, src, dst, offset):
        a = src.index() if src.index() is not None else np.arange(src.count)
        b = dst.index() if dst.index() is not None else np.arange(dst.count)
        where = {u: j for j, u in enumerate(b.tolist())}
        pairs = [(i, where[u + offset]) for i, u in enumerate(a.tolist()) if u + offset in where]
        self.links.append({"from": src.id, "to": dst.id, "kind": "identity", "total": src.count,
                           "a": [p[0] for p in pairs], "b": [p[1] for p in pairs]})

    def _weights(self, src, dst, weights):
        w, x = weights.matrix, weights.x
        size = w.shape[1]
        axis = _axis(x, size, weights.last)
        if axis is None or dst.count != w.shape[0]:
            return False
        if src.count != size:
            # O formato mudou no caminho (flatten ou reshape), sem perder valores.
            if src.sample is None or src.total != weights.total:
                return False
            flat_channels = x.ndim == 1 and not src.last and src.type != "Entrada"
            if not flat_channels:
                if any(k["from"] == src.id or k["to"] == src.id and k["kind"] != "group"
                       for k in self.links):
                    return False
                src.count, src.last, src.sample, src.axis = size, True, x.copy(), axis
        if dst.index() is not None:
            w = w[dst.index()]
        signal = w * _unit_values(x, axis) * weights.scale
        grouped = size != src.count
        if grouped:  # flatten: junta as posições de cada canal
            shape = ((w.shape[0], -1, src.count) if weights.interleaved
                     else (w.shape[0], src.count, -1))
            w, signal = (m.reshape(shape).sum(1 if weights.interleaved else 2) for m in (w, signal))
        return self._matrix_link(src, dst, w, signal, weights.kind, grouped)

    def _matrix_link(self, src, dst, w, signal, kind, grouped):
        """`w` e `signal`: [saídas mostradas, entradas]."""
        chosen = src.index()
        if chosen is not None:
            w, signal = w[:, chosen], signal[:, chosen]
        w, signal = _clean(w), _clean(signal)
        rows, cols = w.shape
        if rows * cols <= MAX_LINKS:
            keep = (w != 0) | (signal != 0)
        else:  # as mais fortes de cada neurônio, por peso e por sinal
            k = min(max(MAX_LINKS // rows // 2, 2), 12, cols)
            keep = np.zeros(w.shape, bool)
            for m in (w, signal):
                top = np.argpartition(np.abs(m), cols - k, axis=1)[:, cols - k:]
                np.put_along_axis(keep, top, True, axis=1)
        b, a = np.nonzero(keep)
        self.links.append({
            "from": src.id, "to": dst.id, "kind": kind, "total": dst.count * src.count,
            "a": a.tolist(), "b": b.tolist(), "w": _round(w[b, a]), "s": _round(signal[b, a]),
            "grouped": grouped})
        return True

    def payload(self):
        return {"columns": [c.payload() for c in self.columns.values()], "links": self.links}
