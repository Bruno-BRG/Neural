"""O Neural aceita entradas e saídas de qualquer tipo."""

import base64
import io
import json
import threading
import wave
from collections import namedtuple
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from torch import nn

import neural
from neural import anything

from tests.helpers import start  # noqa: F401
from tests.test_hub import Browser, site, until  # noqa: F401


class Any(nn.Module):
    """Uma rede com qualquer entrada e qualquer saída."""

    def __init__(self, run):
        super().__init__()
        self.layer, self.run = nn.Linear(4, 4), run

    def forward(self, *args, **kwargs):
        return self.run(self.layer, *args, **kwargs)


Pair = namedtuple("Pair", "a b")


@dataclass
class Boxes:
    boxes: torch.Tensor
    names: list


class Plain:
    def __init__(self, x):
        self.x, self.me = x, self  # aponta para si mesmo


def frame(w):
    return json.loads(list(w.store.frames.values())[-1][0])


X = torch.arange(8.0).reshape(2, 4)
CASES = {
    # nome: (modelo, chamada, amostra, partes da resposta)
    "tupla": (lambda f, p: f(p[0]) + p[1], ((X, X),), (X[0], X[1]), [""]),
    "dois argumentos": (lambda f, a, b: (f(a), b), (X, X), (X[0], X[1]), ["0", "1"]),
    "dicionario": (lambda f, d: {"y": f(d["a"]), "b": d["b"]}, ({"a": X, "b": X},), {"a": X[0], "b": X[1]}, ["y", "b"]),
    "namedtuple": (lambda f, p: Pair(f(p.a), p.b), (Pair(X, X),), Pair(X[0], X[1]), ["a", "b"]),
    "objeto": (lambda f, x: Boxes(f(x), ["gato", "cão"]), (X,), X[0], ["boxes", "names.0", "names.1"]),
    "ciclo": (lambda f, x: Plain(f(x)), (X,), X[0], ["x"]),
    "texto": (lambda f, t: f(torch.tensor([[float(len(s))] * 4 for s in t])), (["oi", "olá"],), "bom dia", [""]),
    "saida texto": (lambda f, x: ["sim" if v > 0 else "não" for v in f(x).sum(1)], (X,), X[0], [""]),
    "nada": (lambda f, x: f(x) is x or None, (X,), X[0], [""]),
    "sem entrada": (lambda f: f(torch.ones(1, 4)), (), None, [""]),
    "numero": (lambda f, n: f(torch.full((1, 4), float(n))), (3,), 3, [""]),
    "sem lote": (lambda f, x: f(x), (X[0],), X[0], [""]),
    "escalar": (lambda f, x: f(x).mean(), (X,), X[0], [""]),
    "inteiros": (lambda f, x: f(x.float()), (X.long(),), X[0].long(), [""]),
    "booleanos": (lambda f, x: f(x.float()) > 0, (X > 1,), X[0] > 1, [""]),
    "esparso": (lambda f, x: f(x.to_dense()).to_sparse(), (X.to_sparse(),), X[0].to_sparse(), [""]),
    "complexo": (lambda f, x: torch.fft.fft(f(x.real)), (torch.complex(X, X),), torch.complex(X[0], X[0]), [""]),
    "bfloat16": (lambda f, x: f(x.float()).bfloat16(), (X.bfloat16(),), X[0].bfloat16(), [""]),
    "linhas desiguais": (lambda f, x: torch.nested.nested_tensor([f(x)[0], f(x)[1, :2]]) if len(x) > 1 else f(x),
                         (X,), X[0], [""]),
    "vazio": (lambda f, x: f(x)[:0], (X,), X[0], [""]),
}


@pytest.mark.parametrize("name", CASES)
def test_any_input_and_output(start, name):  # noqa: F811
    run, args, sample, parts = CASES[name]
    model = Any(run).eval()
    w = start(model)
    with torch.no_grad():
        model(*args)
    assert frame(w)["nodes"]["output"] is not None
    w.playground(samples=[(sample, None)])
    w._infer({"index": 0})
    answer = frame(w)["answer"]
    assert [p["name"] for p in answer][:len(parts)] == parts
    if name in ("complexo", "vazio", "sem entrada"):
        return
    text = w._infer({"index": 0, "export": "text"})["text"]  # a pessoa copia, muda e testa
    w._infer({"text": text})
    assert frame(w)["info"]["own"] and frame(w)["answer"] == answer


@pytest.mark.parametrize("mode", ["dict", "tuple"])
def test_the_first_test_needs_no_earlier_call(start, mode):  # noqa: F811
    class Two(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(4, 2)

        def forward(self, ids, mask, scale=1.0):
            return self.layer(ids.float()) * mask

    ids, mask = torch.arange(4), torch.tensor([1.0])
    w = start(Two().eval())
    w.playground(samples=[{"ids": ids, "mask": mask}] if mode == "dict" else [((ids, mask), 1)])
    w._infer({"index": 0})
    assert frame(w)["answer"][0]["shape"] == [1, 2]
    w._infer({"text": '{"ids": [4, 3, 2, 1], "mask": [0]}'})
    assert frame(w)["answer"][0]["values"] == [0, 0]
    with pytest.raises(ValueError, match="mask" if mode == "dict" else "2 partes"):
        w._infer({"text": '{"ids": [1, 2, 3, 4]}'})
    with pytest.raises(ValueError, match="inteiros"):
        w._infer({"text": '{"ids": [1.5, 2, 3, 4], "mask": [0]}'})


def test_training_with_a_text_answer_does_not_stop(start):  # noqa: F811
    model = Any(lambda f, x: {"loss": f(x).sum(), "text": "oi"})
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    w = start(model, opt)
    for _ in range(3):
        model(X)["loss"].backward()
        opt.step()
    assert w.step == 3 and frame(w)["mode"] == "train"


def test_an_error_in_the_model_stays_an_error(start):  # noqa: F811
    model = Any(lambda f, x: f(x[:, :2])).eval()
    w = start(model)
    with pytest.raises(RuntimeError, match="mat1"):
        model(X)
    assert not w.store.frames


def test_answer_and_predict_and_read(start):  # noqa: F811
    model = nn.Sequential(nn.Embedding(200, 4), nn.Linear(4, 3)).eval()
    seen = []
    w = start(model, answer=lambda out: {"frase": f"{out.shape[1]} letras", "foto": np.zeros((9, 5, 3), np.uint8)})
    w.playground(read=lambda content, name: seen.append((content, name)) or torch.tensor([ord(c) for c in str(content)[:7]]),
                 predict=lambda x: model(x[None]))
    assert w.store.playground["free"] == {"hint": "", "text": False, "copy": False}
    w._infer({"text": "bom dia"})
    text, photo = frame(w)["answer"]
    assert text == {"name": "frase", "kind": "text", "text": "7 letras"}
    assert (photo["kind"], photo["h"], photo["w"]) == ("image", 9, 5)
    w._infer({"file": {"name": "a.xyz", "data": base64.b64encode(b"\xff\x00").decode()}})
    assert seen == [("bom dia", None), (b"\xff\x00", "a.xyz")]


def test_an_error_in_answer_shows_on_the_screen(start):  # noqa: F811
    model = nn.Linear(4, 2).eval()
    w = start(model, answer=lambda out: out["nada"])
    model(X)
    assert "Error" in frame(w)["answer"][0]["text"]


def test_answer_may_use_the_model(start):  # noqa: F811
    model = nn.Linear(4, 4).eval()
    w = start(model, answer=lambda out: model(out))
    model(X)
    assert len(w.store.frames) == 1


def test_expected_answers(start):  # noqa: F811
    w = start(nn.Linear(4, 2).eval(), labels=["gato", "cão"])
    w.playground(samples=[(X[0], "cão"), (X[0], 0), (X[0], torch.ones(3, 3)), (X[0], {"nome": "Rex"}), X[0]])
    got = []
    for i in range(5):
        w._infer({"index": i})
        got.append({k: v for k, v in frame(w)["info"].items() if k != "index"})
    assert got == [{"label": "cão"}, {"label": "gato"}, {"expected": "valores 3×3"}, {"expected": "nome: Rex"}, {}]
    w._infer({"label": 1})
    assert frame(w)["info"]["index"] == 0


def test_samples_may_be_a_generator(start):  # noqa: F811
    w = start(nn.Linear(4, 2).eval())
    w.playground(samples=((x, 0) for x in X))
    assert w.store.playground["samples"] == 2


# ================= arquivos e textos =================
def saved(save, value):
    f = io.BytesIO()
    save(f, value)
    return f.getvalue()


def test_files():
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert np.array_equal(anything.load(saved(np.save, a), "x.npy"), a)
    f = io.BytesIO()
    np.savez(f, ids=a, mask=a)
    assert list(anything.load(f.getvalue(), "x.npz")) == ["ids", "mask"]
    for text in ("a,b,c\n0,1,2\n3,4,5\n", "0 1 2\n3 4 5", "0;1;2\n3,0;4;5", "[[0,1,2],[3,4,5]]"):
        assert np.array_equal(anything.load(text.encode(), "x.csv"), a)
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(8000)
        w.writeframes(np.array([[16384, 0], [-16384, 0]], "<i2").tobytes())
    assert np.array_equal(anything.load(f.getvalue(), "x.WAV"), [[.5, -.5], [0, 0]])
    with pytest.raises(ValueError, match="read"):
        anything.load(b"\xff\xfe\x00", "x.bin")
    with pytest.raises(ValueError):  # um arquivo de outra pessoa não executa código
        anything.load(saved(lambda f, v: np.save(f, v, allow_pickle=True), np.array([{}], dtype=object)), "x.npy")


def test_a_picture_gets_the_shape_of_the_sample(start):  # noqa: F811
    Image = pytest.importorskip("PIL.Image")
    f = io.BytesIO()
    Image.new("RGB", (40, 20), (255, 0, 0)).save(f, "PNG")
    seen = []
    model = nn.Conv2d(3, 1, 1).eval()
    w = start(model)
    model.register_forward_pre_hook(lambda m, a: seen.append(a[0]))
    w.playground(samples=[(torch.zeros(3, 8, 6), 0)])
    w._infer({"file": {"name": "a.png", "data": base64.b64encode(f.getvalue()).decode()}})
    assert seen[0].shape == (1, 3, 8, 6) and seen[0][0, :, 0, 0].tolist() == [1, 0, 0]


def test_a_large_answer_stays_small():
    parts = anything.describe({str(i): "x" * 9000 for i in range(20)}, lambda v: False, None)
    assert len(parts) == 9 and parts[-1]["text"] == "Mais 12 partes." and len(parts[0]["text"]) < 4100
    assert [p["name"] for p in anything.describe([[1, 2], [3]], lambda v: False, None)] == ["0.0", "0.1", "1"]
    assert anything.describe(float("nan"), lambda v: False, None)[0]["values"] == ["nan"]


def test_a_signal_uses_the_window_area(start):  # noqa: F811
    """Ela aplica `window`: a outra entrada daria uma resposta diferente."""
    w = start(nn.Linear(64, 2).eval())
    w.playground(samples=[(torch.zeros(3, 64), 0)], window=lambda x: x)
    assert w.store.playground["window"] and w.store.playground["free"] is None
    with pytest.raises(ValueError, match="outras entradas"):
        w._infer({"text": "1"})


def test_any_input_through_the_site(site):  # noqa: F811
    ana = Browser(site.url).sign_up(site.invite)
    w = neural.watch(Any(CASES["texto"][0]).eval(), connect=site.url, key=ana.key, max_fps=1e9,
                     answer=lambda out: "olá, " + str(tuple(out.shape)))
    try:
        w.playground(samples=[("oi", "certo")])
        store = site.run(w.url.rstrip("/").split("/")[-1])
        until(lambda: store.playground)
        assert store.playground["free"] == {"hint": "texto", "text": True, "copy": True}
        threading.Thread(target=w.wait, daemon=True).start()
        big = base64.b64encode(b"a" * 5_000_000).decode()  # maior que os outros pedidos
        path = f"/r/{store.id}/api/infer"
        code, answer = ana(path, {"file": {"name": "a.txt", "data": big}})
        assert code == 200
        until(lambda: answer["seq"] in store.frames)
        got = json.loads(store.frames[answer["seq"]][0])
        assert got["answer"][0]["text"] == "olá, (1, 4)" and len(got["info"]["input"]) < 1100
        try:  # sem conta, o limite é o de sempre: o site recusa sem ler o envio
            assert Browser(site.url)(path, {"file": {"name": "a.txt", "data": big}})[0] == 413
        except OSError:
            pass
    finally:
        w.close()
