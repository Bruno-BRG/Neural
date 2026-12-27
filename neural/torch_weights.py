"""Lê os pesos de camadas e operações do PyTorch para a teia."""

import torch
from torch import nn

from .web import Weights, block_diag

CONV_OPS = {"conv1d", "conv2d", "conv3d"}
MIXERS = {"einsum", "matmul", "mm", "bmm", "tensordot", "bilinear", "linear", *CONV_OPS}  # misturam neurônios
UP_CONVS = nn.modules.conv._ConvTransposeNd
CONVS = (nn.Conv1d, nn.Conv2d, nn.Conv3d, UP_CONVS)
RECURRENT = (nn.RNNBase, nn.RNNCellBase)
FEATURES_LAST = (nn.Linear, nn.MultiheadAttention, nn.EmbeddingBag, nn.Bilinear, *RECURRENT)


def dense(t):
    """Tensor comum, a partir de um esparso, quantizado ou com linhas de tamanhos diferentes."""
    while torch._C._functorch.is_functorch_wrapped_tensor(t):  # dentro de vmap ou grad
        t = torch._C._functorch.get_unwrapped(t)
    if t.is_nested:
        return torch.nested.to_padded_tensor(t, 0.0)
    if t.is_quantized:
        return t.dequantize()
    return t.to_dense() if t.layout != torch.strided else t


def to_float(t):
    t = t.detach()
    t = dense(t)
    return (t.abs() if t.is_complex() else t).float()


def to_numpy(t):
    return to_float(t).cpu().numpy()


def batch_axis(t, module):
    """1 no formato [tempo, lote, valores] das redes recorrentes e de atenção."""
    return int(t.dim() == 3 and getattr(module, "batch_first", True) is False)


def _first(t, module=None):
    return to_numpy(t.select(batch_axis(t, module), 0) if t.dim() >= 2 else t)


def _grouped(w, groups):
    w = to_numpy(w.flatten(2).sum(2))  # efeito do filtro na média do canal
    return block_diag([b for b in w.reshape(groups, -1, w.shape[1])]) if groups > 1 else w


def role(module):
    if module is None:
        return None
    if isinstance(module, CONVS):
        return "conv"
    if isinstance(module, nn.Embedding):
        return "embedding"
    if isinstance(module, FEATURES_LAST) or type(module).__name__.endswith("Linear"):
        return "features"
    # Camada que mistura neurônios de uma forma que a ferramenta não conhece.
    return "matrix" if any(p.dim() >= 2 for p in module.parameters(recurse=False)) else None


def read(name, module, args, kwargs, out, params):
    """Encontra a matriz que liga entradas e saídas, ou None se ela não existe."""
    if not args or not isinstance(args[0], torch.Tensor):
        return None
    x = args[0]
    total = x.numel()

    def param(i, key):
        v = args[i] if len(args) > i else kwargs.get(key)
        return v if isinstance(v, torch.Tensor) else None

    if module is None:  # pesos usados em operações soltas
        w = param(1, "weight")
        if name == "linear" and w is not None and w.dim() == 2:
            return Weights(to_numpy(w), _first(x), total)
        if name in CONV_OPS and w is not None:
            groups = kwargs.get("groups", args[6] if len(args) > 6 else 1)
            return Weights(_grouped(to_float(w), groups), _first(x), total, "conv", last=False)
        if name in ("matmul", "mm") and len(args) > 1 and id(args[1]) in params \
                and args[1].dim() == 2:
            return Weights(to_numpy(args[1]).T, _first(x), total)
        return None
    if isinstance(module, nn.Linear):
        return Weights(to_numpy(module.weight), _first(x), total)
    if callable(getattr(module, "weight", None)) and type(module).__name__.endswith("Linear"):  # quantizada
        return Weights(to_numpy(module.weight()), _first(x), total)
    if type(module).__name__ == "Conv1D" and module.weight.dim() == 2:  # GPT-2, Hugging Face
        return Weights(to_numpy(module.weight).T, _first(x), total)
    if isinstance(module, CONVS):
        if x.dim() < module.weight.dim():  # entrada sem lote
            x, out = x[None], out[None]
        w = _grouped(to_float(module.weight), module.groups)
        if isinstance(module, UP_CONVS):
            scale = x[0, 0].numel() / out[0, 0].numel()  # a saída tem mais posições
            return Weights(w.T, _first(x), total, "conv", last=False, scale=scale)
        return Weights(w, _first(x), total, "conv", last=False)
    if isinstance(module, RECURRENT):
        if getattr(module, "num_layers", 1) > 1 or getattr(module, "proj_size", 0):
            return None
        names = ["weight_ih"] if isinstance(module, nn.RNNCellBase) else ["weight_ih_l0"]
        if getattr(module, "bidirectional", False):
            names.append("weight_ih_l0_reverse")
        gate = 2 if "LSTM" in type(module).__name__ or "GRU" in type(module).__name__ else 0
        size = module.hidden_size
        w = torch.cat([to_float(getattr(module, n))[gate * size:(gate + 1) * size]
                       for n in names])
        return Weights(to_numpy(w), _first(x, module), total, "gate" if gate else "weight")
    if isinstance(module, nn.MultiheadAttention) and module._qkv_same_embed_dim:
        values = args[2] if len(args) > 2 else kwargs.get("value", x)
        v = to_float(module.in_proj_weight).chunk(3)[2]
        return Weights(to_numpy(to_float(module.out_proj.weight) @ v), _first(values, module),
                       total, "value")
    return None
