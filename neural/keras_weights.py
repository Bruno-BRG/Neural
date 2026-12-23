"""Lê os pesos de camadas e operações do Keras/TensorFlow para a teia."""

import keras
import numpy as np
from keras import layers

from .web import Weights, block_diag

DEPTHWISE = (layers.DepthwiseConv1D, layers.DepthwiseConv2D)
SEPARABLE = (layers.SeparableConv1D, layers.SeparableConv2D)
UP_CONVS = (layers.Conv1DTranspose, layers.Conv2DTranspose, layers.Conv3DTranspose)
CONVS = (layers.Conv1D, layers.Conv2D, layers.Conv3D, *DEPTHWISE, *SEPARABLE, *UP_CONVS)
RECURRENT = (layers.LSTM, layers.GRU, layers.SimpleRNN)
FEATURES_LAST = (layers.Dense, layers.EinsumDense, layers.MultiHeadAttention, layers.RNN,
                 layers.Bidirectional)
MERGES = {"Add": "add", "Subtract": "sub", "Multiply": "mul", "Concatenate": "cat",
          "Maximum": "maximum", "Minimum": "minimum", "Average": "average"}


def value(variable):
    """Variável do Keras ou tensor em NumPy."""
    return keras.ops.convert_to_numpy(variable).astype(np.float32)


def role(layer, last):
    if layer is None:
        return None
    if isinstance(layer, CONVS):
        return "features" if last else "conv"
    if isinstance(layer, layers.Embedding):
        return "embedding"
    if isinstance(layer, FEATURES_LAST):
        return "features"
    if type(layer).__name__ in MERGES or isinstance(layer, layers.TimeDistributed):
        return None
    return "matrix" if any(len(w.shape) >= 2 for w in layer.weights) else None


def _spatial_sum(kernel):
    k = value(kernel)
    return k.sum(axis=tuple(range(k.ndim - 2)))


def _conv(layer):
    """Matriz [saída, entrada]: efeito do filtro na média do canal."""
    if isinstance(layer, SEPARABLE):
        depth = _spatial_sum(layer.depthwise_kernel)                 # [entrada, m]
        point = _spatial_sum(layer.pointwise_kernel)                 # [entrada * m, saída]
        return np.einsum("im,imo->oi", depth, point.reshape(*depth.shape, -1))
    k = _spatial_sum(layer.kernel)
    if isinstance(layer, DEPTHWISE):                                 # [entrada, m]
        return block_diag(list(k[:, :, None]))
    if isinstance(layer, UP_CONVS):                                  # [saída, entrada]
        return k
    groups = getattr(layer, "groups", 1)
    return block_diag([b.T for b in np.split(k, groups, axis=1)]) if groups > 1 else k.T


def _recurrent(layer):
    cell = getattr(layer, "cell", None)
    if not isinstance(layer, RECURRENT):
        return None, None
    k = value(cell.kernel)                                           # [entrada, portas * n]
    gated = k.shape[1] // cell.units >= 3
    return (k[:, 2 * cell.units:3 * cell.units] if gated else k).T, "gate" if gated else "weight"


def _einsum(layer):
    inputs, out = layer.equation.replace("...", "").split("->")
    x, k = inputs.split(",")
    if len(k) != 2 or len(layer.kernel.shape) != 2:
        return None
    if k == x[-1] + out[-1]:
        return value(layer.kernel).T
    return value(layer.kernel) if k == out[-1] + x[-1] else None


def read(layer, inputs, out_first, make_array, interleaved):
    """Encontra a matriz que liga entradas e saídas, ou None se ela não existe.

    inputs: tensores recebidos pela camada. make_array: cria um Array de um tensor.
    """
    if layer is None or not inputs:
        return None
    if isinstance(layer, layers.TimeDistributed):
        layer = layer.layer
        if not isinstance(layer, layers.Dense):
            return None
    source, kind, last, scale = inputs[0], "weight", True, 1.0
    if isinstance(layer, layers.Dense):
        matrix = value(layer.kernel).T
    elif isinstance(layer, layers.EinsumDense):
        matrix = _einsum(layer)
    elif isinstance(layer, CONVS):
        matrix, kind = _conv(layer), "conv"
        array = make_array(source)
        last = array.channels_last and array.raw.ndim == 3           # Conv1D: [tempo, canais]
        if isinstance(layer, UP_CONVS):
            x = array.first()
            axis = -1 if last else 0
            scale = (x.size / x.shape[axis]) / (out_first.size / out_first.shape[axis])
    elif isinstance(layer, RECURRENT):
        matrix, kind = _recurrent(layer)
    elif isinstance(layer, layers.Bidirectional) and layer.merge_mode == "concat":
        (a, kind), (b, _) = _recurrent(layer.forward_layer), _recurrent(layer.backward_layer)
        matrix = None if a is None or b is None else np.concatenate([a, b])
    elif isinstance(layer, layers.MultiHeadAttention):
        v, o = value(layer._value_dense.kernel), value(layer._output_dense.kernel)
        source, kind = inputs[1] if len(inputs) > 1 else inputs[0], "value"
        matrix = np.einsum("dhk,hko->od", v, o) if o.ndim == 3 else None
    else:
        matrix = None
    if matrix is None:
        return None
    array = make_array(source)
    return Weights(matrix, array.first(), array.size, kind, last, scale, interleaved)
