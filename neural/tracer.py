"""Descobre o grafo real de um modelo PyTorch durante o forward, inclusive operações soltas.

Um TorchFunctionMode vê cada função do PyTorch que o modelo chama. Assim o grafo
inclui `x + y`, `torch.cat` ou `F.relu`, e funciona com `if` e `for` no forward.
"""

import torch
from torch.overrides import TorchFunctionMode

from .anything import walk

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
           "setitem": "cat", "concat": "cat", "concatenate": "cat", "scaled_dot_product_attention": "attention"}


def tensors(value):
    """Todos os tensores dentro de uma estrutura: tupla, dicionário ou um objeto qualquer."""
    if isinstance(value, torch.Tensor):  # o caso comum, sem custo
        yield value
        return
    for _, leaf in walk(value, torch.is_tensor):
        if torch.is_tensor(leaf):
            yield leaf


class OpMode(TorchFunctionMode):
    def __init__(self, on_op, skip):
        super().__init__()
        self._on_op, self._skip = on_op, skip

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if not self._skip():
            if out is None and args and getattr(func, "__name__", "") == "__setitem__":
                out = args[0]  # `x[i] = y` muda o x
            name = getattr(func, "__name__", "op").split(".")[0].strip("_")
            self._on_op(ALIASES.get(name, name), args, kwargs, out)
        return out
