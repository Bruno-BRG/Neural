"""Arquiteturas que já deram erro: pesos divididos, peso constante, compilação, NLP e valores escritos no lugar."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from neural import summary

from tests.helpers import last, start, web_of  # noqa: F401


class Language(nn.Module):
    """Modelo de linguagem pequeno: a saída usa a mesma matriz da entrada."""

    def __init__(self, vocab=20, size=16):
        super().__init__()
        self.words = nn.Embedding(vocab, size)
        self.body = nn.TransformerEncoderLayer(size, 2, 32, batch_first=True, dropout=0)
        self.out = nn.Linear(size, vocab, bias=False)
        self.out.weight = self.words.weight

    def forward(self, ids):
        mask = nn.Transformer.generate_square_subsequent_mask(ids.shape[1])
        return self.out(self.body(self.words(ids), src_mask=mask))


def step(model, x, opt=None):
    out = model(x)
    out.float().pow(2).mean().backward()
    if opt:
        opt.step()
        opt.zero_grad()


def test_language_model_with_tied_weights(start):
    model = Language()
    opt = torch.optim.Adam(model.parameters())
    w = start(model, opt)
    for _ in range(2):
        step(model, torch.randint(0, 20, (2, 5)), opt)
    columns, links = web_of(w)
    assert {"words", "out"} <= set(columns) and links


def test_almost_equal_values_have_a_histogram():
    for values in ([1e8, 1e8 + 1], [1.0, 1.0 + 1e-7], [3.0] * 5, [1e-45, 0]):
        json.dumps(summary.histogram(np.array(values, np.float32)))


def test_values_written_in_place_keep_the_path(start):
    class Place(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(4, 4), nn.Linear(4, 2)

        def forward(self, x):
            out = torch.zeros(len(x), 4)
            out[:, :4] = self.a(x)
            return self.b(out)

    model = Place()
    opt = torch.optim.SGD(model.parameters(), .1)
    w = start(model, opt)
    step(model, torch.rand(3, 4), opt)
    parents = {n["id"]: n["inputs"] for n in last(w)[2]["nodes"]}
    seen, todo = set(), ["b"]
    while todo:
        node = todo.pop()
        if node not in seen:
            seen.add(node)
            todo += parents[node]
    assert "a" in seen


def test_compiled_model_shows_its_layers(start):
    model = torch.compile(nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2)), backend="eager")
    opt = torch.optim.SGD(model.parameters(), .1)
    w = start(model, opt)
    step(model, torch.rand(3, 4), opt)
    assert {"0", "2"} <= set(web_of(w)[0])


def test_read_with_one_argument(start):
    w = start(Language())
    w.playground(read=lambda text: torch.tensor([len(p) for p in text.split()]))
    w._infer({"text": "o filme é bom"})
    frame = last(w)[0]
    assert frame["nodes"]["input"]["shape"] == [1, 4]


def test_keras_shared_embedding(start):
    keras = pytest.importorskip("keras")

    class Tied(keras.Model):
        def __init__(self):
            super().__init__()
            self.words = keras.layers.Embedding(10, 4)

        def call(self, x):
            return keras.ops.matmul(self.words(x), keras.ops.transpose(self.words.embeddings))

    model = Tied()
    w = start(model)
    model.compile("sgd", "mse")
    model.fit(np.arange(8).reshape(2, 4), np.zeros((2, 4, 10)), verbose=0)
    assert last(w)[0]["nodes"]
