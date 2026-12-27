"""Entradas e saídas de qualquer tipo: tensores, textos, números e estruturas com tudo isso."""

import base64
import dataclasses
import io
import json
import math
from collections import deque
from collections.abc import Mapping

import numpy as np

from . import summary

MAX_PARTS, MAX_TEXT, MAX_LIST = 8, 4000, 16
MAX_SHOWN = 20_000   # valores de uma amostra copiada para o campo de texto
DEPTH = 6


def children(value):
    """[(nome, valor)] do que está dentro de uma estrutura, ou None se não há nada dentro."""
    if value is None or isinstance(value, (str, bytes, bool, int, float, complex, np.ndarray, type)):
        return None
    if isinstance(value, Mapping):
        return [(str(k), v) for k, v in value.items()]
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return list(zip(value._fields, value))
    if isinstance(value, (list, tuple, set, frozenset, deque)):
        return [(str(i), v) for i, v in enumerate(value)]
    if dataclasses.is_dataclass(value):
        return [(f.name, getattr(value, f.name, None)) for f in dataclasses.fields(value)]
    if callable(value) or not hasattr(value, "__dict__"):  # camadas e funções não são dados
        return None
    return list(vars(value).items())


def walk(value, is_tensor, name="", depth=0, seen=None):
    """(nome, folha) de cada valor, na ordem em que aparecem."""
    inside = None if is_tensor(value) or depth > DEPTH else children(value)
    if inside is None:
        yield name, value
        return
    seen = set() if seen is None else seen
    if id(value) in seen:  # um objeto que aponta para si mesmo
        return
    seen.add(id(value))
    for k, v in inside:
        path = name if len(inside) == 1 and isinstance(value, (list, tuple)) else f"{name}.{k}" if name else k
        yield from walk(v, is_tensor, path, depth + 1, seen)
    seen.discard(id(value))


def rebuild(value, change):
    """A mesma estrutura, com `change(folha)` no lugar de cada folha."""
    if isinstance(value, Mapping):
        new = {k: rebuild(v, change) for k, v in value.items()}
        try:
            return type(value)(new)
        except TypeError:
            return new
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(rebuild(v, change) for v in value))
    if isinstance(value, (list, tuple)):
        return type(value)(rebuild(v, change) for v in value)
    return change(value)


def numbers(value):
    """Uma lista só com números, que vale por um vetor ou por uma matriz."""
    if not isinstance(value, list) or not value:
        return False
    try:
        return np.asarray(value).dtype.kind in "biuf"
    except (ValueError, TypeError, RuntimeError, OverflowError):  # linhas de tamanhos diferentes
        return False


# ================= mostrar =================
def cut(text, limit=MAX_TEXT):
    return text if len(text) <= limit else f"{text[:limit]}… (mais {len(text) - limit} caracteres)"


def _number(v):
    if isinstance(v, (complex, np.complexfloating)):
        return str(complex(v))
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return float(v) if math.isfinite(v) else str(float(v))


def _array(a):
    """`a`: uma amostra."""
    if a.dtype.kind in "SUO":  # textos
        items = [t.decode("utf-8", "replace") if isinstance(t, bytes) else str(t) for t in a.reshape(-1)[:MAX_LIST]]
        return {"kind": "text", "text": cut("\n".join(items))}
    if a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] in (3, 4) and a.size:  # imagem colorida
        step = max(1, math.ceil(max(a.shape[:2]) / 256))
        small = np.ascontiguousarray(a[::step, ::step, :3])
        return {"kind": "image", "h": small.shape[0], "w": small.shape[1],
                "data": base64.b64encode(small.tobytes()).decode()}
    out = {"kind": "tensor", "values": [_number(v) for v in a.reshape(-1)[:MAX_LIST]], "size": int(a.size)}
    if a.size > MAX_LIST:
        out["maps"] = summary.thumbnail(summary.to_float(a), 48)
    return out


def _picture(value):
    """Imagem do Pillow."""
    return hasattr(value, "convert") and hasattr(value, "getbands")


def describe(value, is_tensor, read):
    """Partes de uma resposta, prontas para a tela. `read(tensor)`: (formato, tipo, amostra em NumPy)."""
    parts, more = [], 0
    if numbers(value):
        value = np.asarray(value)
    for name, leaf in walk(value, lambda v: is_tensor(v) or isinstance(v, np.ndarray) or _picture(v)):
        if len(parts) == MAX_PARTS:
            more += 1
            continue
        if _picture(leaf):
            leaf = np.asarray(leaf.convert("RGB"))
        if is_tensor(leaf) or isinstance(leaf, np.ndarray):
            shape, dtype, first = (leaf.shape, leaf.dtype, leaf) if isinstance(leaf, np.ndarray) else read(leaf)
            part = {**_array(first), "shape": [int(d) for d in shape], "dtype": str(dtype)}
        elif isinstance(leaf, (bool, int, float, complex, np.generic)):
            part = _array(np.asarray(leaf)) if isinstance(leaf, (np.str_, np.bytes_)) else {
                "kind": "tensor", "values": [_number(leaf)], "size": 1}
        elif isinstance(leaf, bytes):
            part = {"kind": "text", "text": cut(leaf.decode("utf-8", "replace"))}
        else:
            part = {"kind": "text", "text": cut("nada (None)" if leaf is None else str(leaf))}
        parts.append({"name": name, **part})
    if more:
        parts.append({"name": "", "kind": "text", "text": f"Mais {more} partes."})
    return parts


def brief(value, is_tensor, read):
    """Um valor em uma linha: o valor correto de uma amostra, por exemplo."""
    out = []
    for p in describe(value, is_tensor, read)[:4]:
        text = p["text"] if p["kind"] == "text" else (
            ", ".join(str(round(v, 4) if isinstance(v, float) else v) for v in p["values"])
            if p.get("size", 99) <= 8 else "valores " + "×".join(map(str, p.get("shape", []))))
        out.append(f"{p['name']}: {text}" if p["name"] else text)
    return cut("; ".join(out), 300)


# ================= receber =================
def _try_array(value):
    try:
        return np.asarray(value)
    except ValueError:
        raise ValueError("As linhas devem ter o mesmo tamanho.") from None


def _table(text):
    """Números separados por vírgula, ponto e vírgula ou espaço, um por linha. None se há texto."""
    rows = [line for line in text.lstrip("\ufeff").splitlines() if line.strip() and not line.startswith("#")]
    if not rows:
        return None
    mark = next((m for m in (";", "\t", ",") if m in rows[0]), None)
    cells = [[c.strip() for c in r.split(mark)] for r in rows]
    if mark == ";":
        cells = [[c.replace(",", ".") for c in r] for r in cells]
    for skip in (0, 1):  # a primeira linha pode ter os nomes das colunas
        try:
            values = [[float(c) for c in r] for r in cells[skip:]]
        except ValueError:
            continue
        if values and len({len(r) for r in values}) == 1:
            a = np.array(values)
            return a[0] if len(a) == 1 else a[:, 0] if a.shape[1] == 1 else a
    return None


def parse(text):
    """Um texto digitado: JSON, números ou só texto."""
    try:
        return json.loads(text)
    except ValueError:
        table = _table(text)
        return text if table is None else table


def load(data, name):
    """Um arquivo: .npy, .npz, .json, .csv, .txt, .wav ou imagem."""
    end = name.lower().rsplit(".", 1)[-1]
    if end in ("npy", "npz"):
        found = np.load(io.BytesIO(data), allow_pickle=False)
        return found if end == "npy" else {k: found[k] for k in found.files}
    if end == "wav":
        import wave
        with wave.open(io.BytesIO(data)) as w:
            width, rows, raw = w.getsampwidth(), w.getnchannels(), w.readframes(w.getnframes())
        kinds = {1: np.uint8, 2: "<i2", 4: "<i4"}
        if width not in kinds:
            raise ValueError("Use um áudio WAV de 8, 16 ou 32 bits.")
        a = np.frombuffer(raw, kinds[width]).astype(np.float32)
        return ((a - 128) / 128 if width == 1 else a / 2.0 ** (8 * width - 1)).reshape(-1, rows).T
    if end in ("png", "jpg", "jpeg", "bmp", "gif", "webp", "tif", "tiff"):
        try:
            from PIL import Image
        except ImportError:
            raise ValueError("Para abrir imagens, instale o Pillow: pip install pillow.") from None
        return Image.open(io.BytesIO(data))
    try:
        return parse(data.decode("utf-8"))
    except UnicodeDecodeError:
        raise ValueError(f"Não sei ler um arquivo .{end}. Use a opção `read` de w.playground.") from None


def _image(picture, shape):
    """Imagem no formato da amostra: [C, A, L], [A, L, C] ou [A, L], de 0 a 1."""
    first = len(shape) == 3 and shape[0] in (1, 3, 4)
    size = shape[1:] if first else shape[:2]
    channels = 1 if len(shape) == 2 else shape[0] if first else shape[-1]
    modes = {1: "L", 3: "RGB", 4: "RGBA"}
    if len(shape) not in (2, 3) or channels not in modes:
        raise ValueError("Este modelo não recebe imagens.")
    a = np.asarray(picture.convert(modes[channels]).resize((size[1], size[0])), np.float32) / 255
    if len(shape) == 2:
        return a
    a = a.reshape(*size, channels)
    return a.transpose(2, 0, 1) if first else a


def fit(value, sample, spec, where="A entrada"):
    """`value` com a estrutura de `sample`.

    `spec(folha)`: (formato, tipo NumPy, função que cria o tensor), ou None se não é um tensor.
    O tamanho de um eixo pode mudar: quem decide se serve é o modelo.
    """
    leaf = spec(sample)
    if leaf is not None:
        shape, dtype, make = leaf
        if _picture(value):
            a = _image(value, shape)
            if dtype.kind in "iu":
                a = np.rint(a * 255)
        else:
            if isinstance(value, dict) and len(value) == 1:
                value, = value.values()
            if isinstance(value, (str, dict)) or value is None:
                raise ValueError(f"{where} deve ter números no formato {_shape(shape)}.")
            a = _try_array(value)
        if a.dtype.kind not in "biufc":
            raise ValueError(f"{where} deve ter só números, com linhas do mesmo tamanho.")
        if dtype.kind in "iu" and a.dtype.kind == "f" and not np.array_equal(a, np.rint(a)):
            raise ValueError(f"{where} deve ter números inteiros.")
        if a.ndim != len(shape):
            if a.size == math.prod(shape):
                a = a.reshape(shape)
            else:
                a = a.reshape([d for d in a.shape if d != 1])
                a = a.reshape((1,) * (len(shape) - a.ndim) + a.shape)
        if a.ndim != len(shape):
            raise ValueError(f"{where} deve ter o formato {_shape(shape)}. Veio {_shape(a.shape)}.")
        return make(a.astype(dtype))
    if isinstance(sample, (str, bytes)):
        if not isinstance(value, str):
            value = json.dumps(value.tolist() if isinstance(value, np.ndarray) else value, ensure_ascii=False)
        return value if isinstance(sample, str) else value.encode()
    if isinstance(sample, Mapping):
        if not isinstance(value, Mapping) or (missing := [k for k in sample if str(k) not in value]):
            raise ValueError(f"{where} deve ser um objeto com: {', '.join(map(str, sample if not isinstance(value, Mapping) else missing))}.")
        new = {k: fit(value[str(k)], v, spec, f"`{k}`") for k, v in sample.items()}
        try:
            return type(sample)(new)
        except TypeError:
            return new
    if isinstance(sample, (list, tuple)):
        if isinstance(value, Mapping):
            value = list(value.values())
        value = list(value) if isinstance(value, (list, tuple, np.ndarray)) else [value]
        if len(value) != len(sample):
            if isinstance(sample, list) and sample:  # uma lista pode ter outro tamanho
                return [fit(v, sample[0], spec, f"O item {i}") for i, v in enumerate(value)]
            raise ValueError(f"{where} deve ter {len(sample)} partes. Vieram {len(value)}.")
        new = [fit(v, s, spec, f"A parte {i}") for i, (v, s) in enumerate(zip(value, sample))]
        return type(sample)(*new) if hasattr(sample, "_fields") else type(sample)(new)
    return value


def _shape(shape):
    return "×".join(map(str, shape)) if len(shape) else "de um só valor"


def hint(sample, spec, depth=0):
    """O que a pessoa deve escrever, em poucas palavras."""
    leaf = spec(sample)
    if leaf is not None:
        kind = "números inteiros" if leaf[1].kind in "iu" else "verdadeiro ou falso" if leaf[1].kind == "b" else "números"
        return f"{kind}, {_shape(leaf[0])}"
    if isinstance(sample, (str, bytes)):
        return "texto"
    if depth < 2 and isinstance(sample, Mapping):
        return "objeto com " + "; ".join(f"{k} ({hint(v, spec, depth + 1)})" for k, v in list(sample.items())[:6])
    if depth < 2 and isinstance(sample, (list, tuple)):
        return f"lista com {len(sample)} partes: " + "; ".join(hint(v, spec, depth + 1) for v in sample[:4])
    return "um valor"


def dump(sample, plain):
    """Uma amostra em texto, para a pessoa mudar. `plain(tensor)`: NumPy, ou None se não é um tensor."""
    left = [MAX_SHOWN]

    def convert(v):
        a = v if isinstance(v, np.ndarray) else plain(v)
        if a is None:
            return convert_other(v)
        left[0] -= a.size
        if a.dtype.kind == "c":
            raise ValueError("O campo de texto não aceita números complexos. Use um arquivo .npy.")
        if left[0] < 0:
            raise ValueError("Esta amostra é grande demais para o campo de texto. Use um arquivo.")
        if a.dtype.kind == "f":  # sem casas que não existem no tipo original
            digits = 7 if a.dtype.itemsize <= 4 else 12
            return np.array([float(f"{x:.{digits}g}") for x in a.reshape(-1).tolist()]).reshape(a.shape).tolist()
        return a.tolist()

    def convert_other(v):
        if isinstance(v, Mapping):
            return {str(k): convert(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [convert(x) for x in v]
        if v is None or isinstance(v, (str, bool, int, float)):
            return v
        raise ValueError("Esta amostra não tem uma forma em texto.")

    if isinstance(sample, str):
        return sample
    return json.dumps(convert(sample), ensure_ascii=False)
