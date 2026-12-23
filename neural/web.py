"""Monta a teia: cada neurônio e as ligações entre eles, com valores reais.

Uma coluna é um grupo de neurônios. Camadas com pesos, somas e entradas criam
colunas. Ativações, normalizações e pooling só atualizam o valor dos neurônios.
Em convoluções, um neurônio é um canal; o valor dele é a média do canal.
"""

import torch
from torch import nn

from . import summary

MAX_UNITS = 1024     # neurônios enviados por coluna
MAX_LINKS = 6000     # ligações enviadas por par de colunas
MAX_IMAGES = 64
IMAGE_SIDE = 14
MERGES = {"add", "sub", "mul", "div", "cat", "maximum", "minimum"}
CONV_OPS = {"conv1d", "conv2d", "conv3d"}
UP_CONVS = nn.modules.conv._ConvTransposeNd
CONVS = (nn.Conv1d, nn.Conv2d, nn.Conv3d, UP_CONVS)
RECURRENT = (nn.RNNBase, nn.RNNCellBase)
FEATURES_LAST = (nn.Linear, nn.MultiheadAttention, nn.Embedding, nn.EmbeddingBag, nn.Bilinear,
                 *RECURRENT)


class Weights:
    """Pesos de uma camada como matriz [saída, entrada] e a entrada que ela recebeu."""

    def __init__(self, matrix, x, kind="weight", last=True, scale=1.0):
        self.matrix, self.x, self.kind = matrix, x, kind
        self.last, self.scale = last, scale
        self.total = 0  # valores no lote inteiro


def _first(t, module=None):
    """Primeira amostra do lote."""
    if t.dim() == 3 and getattr(module, "batch_first", True) is False:
        t = t[:, 0]  # formato [tempo, lote, valores]
    elif t.dim() >= 2:
        t = t[0]
    return summary.to_float(t)


def _spread_groups(w, groups):
    """Convolução em grupos: põe cada bloco na posição certa da matriz completa."""
    if groups == 1:
        return w
    return torch.block_diag(*w.chunk(groups))


def _read_weights(name, module, args, kwargs, out, params):
    """Encontra a matriz que liga entradas e saídas, ou None se ela não existe."""
    if not args or not isinstance(args[0], torch.Tensor):
        return None
    x = args[0]

    def param(i, key):
        v = args[i] if len(args) > i else kwargs.get(key)
        return v if isinstance(v, torch.Tensor) else None

    if module is None:  # pesos usados em operações soltas
        w = param(1, "weight")
        if name == "linear" and w is not None and w.dim() == 2:
            return Weights(summary.to_float(w), _first(x))
        if name in CONV_OPS and w is not None:
            groups = kwargs.get("groups", args[6] if len(args) > 6 else 1)
            return Weights(_spread_groups(summary.to_float(w).flatten(2).sum(2), groups),
                           _first(x), "conv", last=False)
        if name in ("matmul", "mm") and len(args) > 1 and id(args[1]) in params \
                and args[1].dim() == 2:
            return Weights(summary.to_float(args[1]).T, _first(x))
        return None
    if isinstance(module, nn.Linear):
        return Weights(summary.to_float(module.weight), _first(x))
    if type(module).__name__ == "Conv1D" and module.weight.dim() == 2:  # GPT-2, Hugging Face
        return Weights(summary.to_float(module.weight).T, _first(x))
    if isinstance(module, CONVS):
        w = summary.to_float(module.weight).flatten(2).sum(2)  # efeito na média do canal
        if x.dim() < module.weight.dim():  # entrada sem lote
            x, out = x[None], out[None]
        if isinstance(module, UP_CONVS):
            w = torch.block_diag(*w.chunk(module.groups)).T if module.groups > 1 else w.T
            scale = x[0, 0].numel() / out[0, 0].numel()  # a saída tem mais posições
            return Weights(w, _first(x), "conv", last=False, scale=scale)
        return Weights(_spread_groups(w, module.groups), _first(x), "conv", last=False)
    if isinstance(module, RECURRENT):
        if getattr(module, "num_layers", 1) > 1 or getattr(module, "proj_size", 0):
            return None
        names = ["weight_ih"] if isinstance(module, nn.RNNCellBase) else ["weight_ih_l0"]
        if getattr(module, "bidirectional", False):
            names.append("weight_ih_l0_reverse")
        gate = 2 if "LSTM" in type(module).__name__ or "GRU" in type(module).__name__ else 0
        size = module.hidden_size
        w = torch.cat([summary.to_float(getattr(module, n))[gate * size:(gate + 1) * size]
                       for n in names])
        return Weights(w, _first(x, module), "gate" if gate else "weight")
    if isinstance(module, nn.MultiheadAttention) and module._qkv_same_embed_dim:
        values = args[2] if len(args) > 2 else kwargs.get("value", x)
        v = summary.to_float(module.in_proj_weight).chunk(3)[2]
        return Weights(summary.to_float(module.out_proj.weight) @ v, _first(values, module), "value")
    return None


def _axis(t, count, prefer_last):
    """Dimensão dos neurônios em uma amostra, ou None se nenhuma combina."""
    if t.dim() == 0:
        return None
    order = [t.dim() - 1, 0] if prefer_last or t.dim() == 1 else [0, t.dim() - 1]
    return next((d for d in order if t.shape[d] == count), None)


def _unit_values(t, axis):
    others = [d for d in range(t.dim()) if d != axis]
    return t.mean(dim=others) if others else t


def _round(values):
    return [float(f"{v:.4g}") for v in torch.nan_to_num(values, posinf=0, neginf=0).tolist()]


def read_weights(name, module, args, kwargs, out, params):
    found = _read_weights(name, module, args, kwargs, out, params)
    if found:
        found.total = args[0].numel()
    return found


class Column:
    def __init__(self, nid, kind_name, count, last, sample, depth):
        self.id, self.type, self.count, self.last = nid, kind_name, count, last
        self.depth = depth
        self.nodes, self.via = [nid], []
        self.sample, self.total = None, 0
        self.update(sample)

    def update(self, sample):
        axis = _axis(sample, self.count, self.last)
        if axis is None:
            return False
        self.sample, self.axis = sample.clone(), axis
        if sample.dim() > 1:
            self.last = axis == sample.dim() - 1  # um transpose pode ter mudado a posição
        return True

    def index(self):
        if self.count <= MAX_UNITS:
            return None
        return torch.linspace(0, self.count - 1, MAX_UNITS).round().long()

    def payload(self):
        out = {"id": self.id, "type": self.type, "count": self.count, "depth": self.depth,
               "nodes": self.nodes, "via": self.via, "values": None, "images": None}
        idx = self.index()
        out["index"] = idx.tolist() if idx is not None else None
        if self.sample is None:
            return out
        t = self.sample
        values = _unit_values(t, self.axis).cpu()
        out["values"] = _round(values if idx is None else values[idx])
        if t.dim() == 3 and self.axis == 0 and self.count <= MAX_IMAGES and min(t.shape[1:]) > 1:
            t = summary._sample(summary._sample(t, 1, IMAGE_SIDE), 2, IMAGE_SIDE)
            out["images"] = summary._encode(t, "channels", self.count)
        return out


class WebBuilder:
    def __init__(self):
        self.columns, self.links, self.of = {}, [], {}

    def add(self, nid, kind_name, sources, out, module=None, args=(), kwargs=None, params=()):
        """Registra um nó do grafo, na ordem de execução."""
        origins = list(dict.fromkeys(self.of[s] for s in sources if s in self.of))
        sample = _first(out, module)
        weights = read_weights(kind_name, module, args, kwargs or {}, out, params)
        if isinstance(module, CONVS) and out.dim() < module.weight.dim():
            sample = summary.to_float(out)
        known = weights is not None or isinstance(module, (*FEATURES_LAST, *CONVS))
        merge = len(origins) > 1
        if len(origins) == 1 and not known:
            col = self.columns[origins[0]]
            if module is None or not self._has_matrix(module):
                self.of[nid] = col.id
                col.nodes.append(nid)
                if col.update(sample):
                    col.total = out.numel()
                    col.via.append(kind_name)
                return
        last = weights.last if weights else not isinstance(module, CONVS) and (
            known or bool(origins) and all(self.columns[o].last for o in origins))
        if sample.dim() == 0:
            sample = sample.reshape(1)
        count = sample.shape[-1 if last else 0]
        depth = max((self.columns[o].depth for o in origins), default=-1) + 1
        self.columns[nid] = Column(nid, kind_name, count, last, sample, depth)
        self.columns[nid].total = out.numel()
        self.of[nid] = nid
        if origins and weights and self._weights(self.columns[origins[0]], self.columns[nid], weights):
            origins = origins[1:]
        elif origins and isinstance(module, nn.Embedding) and self._embedding(
                self.columns[origins[0]], self.columns[nid]):
            origins = origins[1:]
        offset = 0
        for o in origins:
            src = self.columns[o]
            total = sum(self.columns[x].count for x in origins)
            if merge and kind_name == "cat" and total == count:
                self._identity(src, self.columns[nid], offset)
                offset += src.count
            elif merge and kind_name in MERGES and src.count == count:
                self._identity(src, self.columns[nid], 0)
            else:  # não há um peso único por par de neurônios
                self.links.append({"from": o, "to": nid, "kind": "group", "total": 0})

    @staticmethod
    def _has_matrix(module):
        """Camada própria do usuário que mistura neurônios (não é uma normalização)."""
        return any(p.dim() >= 2 for p in module.parameters(recurse=False))

    def _embedding(self, src, dst):
        """Cada item da sequência ativa uma linha da tabela."""
        table = dst.sample
        if table is None or table.dim() != 2 or table.shape[0] != src.count:
            return False
        return self._matrix_link(src, dst, table.T, table.T, "embedding", False)

    def _identity(self, src, dst, offset):
        a = src.index() if src.index() is not None else torch.arange(src.count)
        b = dst.index()
        if b is None:
            pairs = [(i, int(u) + offset) for i, u in enumerate(a)]
        else:
            where = {int(u): j for j, u in enumerate(b)}
            pairs = [(i, where[int(u) + offset]) for i, u in enumerate(a) if int(u) + offset in where]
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
            flat_channels = x.dim() == 1 and not src.last and src.type != "Entrada"
            if not flat_channels:
                if any(k["from"] == src.id or k["to"] == src.id and k["kind"] != "group"
                       for k in self.links):
                    return False
                src.count, src.last, src.sample, src.axis = size, True, x.clone(), axis
        picked = dst.index()
        if picked is not None:
            w = w[picked.to(w.device)]
        signal = w * _unit_values(x, axis) * weights.scale
        grouped = size != src.count
        if grouped:  # flatten: junta as posições de cada canal
            w = w.reshape(w.shape[0], src.count, -1).sum(2)
            signal = signal.reshape(w.shape[0], src.count, -1).sum(2)
        return self._matrix_link(src, dst, w, signal, weights.kind, grouped)

    def _matrix_link(self, src, dst, w, signal, kind, grouped):
        """`w` e `signal`: [saídas mostradas, entradas]."""
        if kind == "embedding" and dst.index() is not None:
            w = signal = w[dst.index().to(w.device)]
        chosen = src.index()
        if chosen is not None:
            w, signal = w[:, chosen.to(w.device)], signal[:, chosen.to(w.device)]
        w, signal = (torch.nan_to_num(v, nan=0, posinf=0, neginf=0) for v in (w, signal))
        rows, cols = w.shape
        if rows * cols <= MAX_LINKS:
            keep = (w != 0) | (signal != 0)
        else:  # as mais fortes de cada neurônio, por peso e por sinal
            k = min(max(MAX_LINKS // rows // 2, 2), 12, cols)
            keep = torch.zeros_like(w, dtype=torch.bool)
            for m in (w, signal):
                keep.scatter_(1, m.abs().topk(k, dim=1).indices, True)
        b, a = keep.nonzero(as_tuple=True)
        self.links.append({
            "from": src.id, "to": dst.id, "kind": kind,
            "total": dst.count * src.count, "a": a.tolist(), "b": b.tolist(),
            "w": _round(w[b, a].cpu()), "s": _round(signal[b, a].cpu()),
            "grouped": grouped})
        return True

    def payload(self):
        return {"columns": [c.payload() for c in self.columns.values()], "links": self.links}
