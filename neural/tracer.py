"""Descobre o grafo real do modelo durante o forward, inclusive operações soltas.

Um TorchFunctionMode vê cada função do PyTorch que o modelo chama. Assim o grafo
inclui `x + y`, `torch.cat` ou `F.relu`, e funciona com `if` e `for` no forward.
"""

import weakref

import torch
from torch.overrides import TorchFunctionMode

# Operações que só mudam a forma ou o tipo: o resultado mantém a origem do tensor.
PASSTHROUGH = {
    "view", "reshape", "transpose", "permute", "contiguous", "squeeze", "unsqueeze",
    "expand", "to", "type_as", "float", "half", "double", "long", "int", "bool", "type",
    "detach", "clone", "getitem", "chunk", "split", "unbind", "t", "swapaxes",
    "swapdims", "movedim", "view_as", "reshape_as", "expand_as", "cpu", "cuda", "get",
    "requires_grad", "repeat", "tensor_split", "narrow", "select", "index_select",
}
ALIASES = {"iadd": "add", "radd": "add", "imul": "mul", "rmul": "mul", "isub": "sub",
           "rsub": "sub", "truediv": "div", "rtruediv": "div", "itruediv": "div",
           "concat": "cat", "concatenate": "cat", "scaled_dot_product_attention": "attention"}


def tensors(value):
    """Todos os tensores dentro de tuplas, listas e dicionários."""
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from tensors(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from tensors(v)
    elif hasattr(value, "to_tuple"):  # saídas do Hugging Face
        yield from tensors(value.to_tuple())


class Tags:
    """Liga cada tensor ao nó que o criou, sem prender o tensor na memória."""

    def __init__(self):
        self._map = {}

    def set(self, t, node):
        self._map[id(t)] = (weakref.ref(t), node)

    def get(self, t):
        entry = self._map.get(id(t))
        return entry[1] if entry and entry[0]() is t else None

    def sources(self, value):
        found = (self.get(t) for t in tensors(value))
        return list(dict.fromkeys(n for n in found if n))


class OpMode(TorchFunctionMode):
    def __init__(self, on_op, skip):
        super().__init__()
        self._on_op, self._skip = on_op, skip

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if not self._skip():
            name = getattr(func, "__name__", "op").strip("_")
            self._on_op(ALIASES.get(name, name), args, kwargs, out)
        return out
