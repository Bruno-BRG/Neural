import json

import pytest
import torch
from torch import nn

from neural.demo_torch import build
from tests.helpers import last, start, web_of  # noqa: F401
from tests.test_watch import train_step


def test_every_neuron_and_link_has_the_real_value(start):  # noqa: F811
    model = nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 3)).eval()
    w = start(model)
    x = torch.randn(2, 4)
    with torch.no_grad():
        model(x)
        hidden = model[1](model[0].forward(x))[0]
    # as chamadas soltas acima não são do modelo raiz e não criam quadros
    cols, links = web_of(w)
    assert [c["count"] for c in cols.values()] == [4, 5, 3]
    assert cols["0"]["values"] == pytest.approx(hidden.tolist(), rel=1e-3)
    link = links["0", "2"]
    assert len(link["a"]) == 15
    for a, b, weight, signal in zip(link["a"], link["b"], link["w"], link["s"]):
        assert weight == pytest.approx(model[2].weight[b, a].item(), rel=1e-3)
        assert signal == pytest.approx((model[2].weight[b, a] * hidden[a]).item(), rel=1e-3, abs=1e-6)


def test_mlp_input_shows_each_pixel(start):  # noqa: F811
    model = build("mlp").eval()
    w = start(model)
    x = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        model(x)
    cols, links = web_of(w)
    assert [c["count"] for c in cols.values()] == [784, 128, 64, 10]
    assert cols["input"]["values"][100] == pytest.approx(x.flatten()[100].item(), rel=1e-3)
    link = links["input", "1"]
    assert link["total"] == 784 * 128 and set(link["b"]) == set(range(128))
    i = max(range(len(link["w"])), key=lambda i: abs(link["w"][i]))
    assert abs(link["w"][i]) == pytest.approx(model[1].weight.abs().max().item(), rel=1e-3)


def test_flatten_groups_positions_by_channel(start):  # noqa: F811
    model = nn.Sequential(nn.Conv2d(1, 3, 3), nn.Flatten(), nn.Linear(3 * 4 * 4, 2)).eval()
    w = start(model)
    with torch.no_grad():
        out = model(torch.randn(1, 1, 6, 6))
    cols, links = web_of(w)
    assert cols["0"]["count"] == 3
    link = links["0", "2"]
    assert link["grouped"]
    for unit in range(2):  # a soma dos sinais mais o bias é a saída exata
        total = sum(s for s, b in zip(link["s"], link["b"]) if b == unit)
        assert total + model[2].bias[unit].item() == pytest.approx(out[0, unit].item(), abs=2e-3)


def test_residual_and_attention_models(start):  # noqa: F811
    w = start(build("resnet").eval())
    w.model(torch.randn(1, 1, 28, 28))
    _, links = web_of(w)
    assert links["0", "3.add"]["kind"] == links["3.conv2", "3.add"]["kind"] == "identity"
    t = start(build("transformer").eval())
    t.model(torch.randn(1, 1, 28, 28))
    cols, links = web_of(t)
    assert links["patches", "attention"]["kind"] == "value"
    assert links["patches", "add#2"]["kind"] == links["attention", "add#2"]["kind"] == "identity"
    assert cols["mlp.0"]["count"] == 96 and cols["head"]["count"] == 10


def test_grouped_conv_and_large_layers(start):  # noqa: F811
    model = nn.Sequential(nn.Conv2d(4, 8, 3, groups=4), nn.Flatten(), nn.Linear(8 * 16, 3000),
                          nn.Linear(3000, 2)).eval()
    w = start(model)
    model(torch.randn(1, 4, 6, 6))
    cols, links = web_of(w)
    conv = links["input", "0"]
    assert sorted(zip(conv["a"], conv["b"])) == sorted((b // 2, b) for b in range(8))
    assert cols["2"]["count"] == 3000 and len(cols["2"]["values"]) == 1024
    assert max(links["2", "3"]["a"]) < 1024


@pytest.mark.parametrize("module,shape", [
    (nn.LSTM(4, 6, batch_first=True), (2, 5, 4)), (nn.ConvTranspose2d(2, 3, 2), (1, 2, 4, 4)),
    (nn.Conv1d(2, 3, 2), (1, 2, 8)), (nn.Conv3d(1, 2, 2), (1, 1, 4, 4, 4)),
    (nn.Linear(4, 2), (4,)), (nn.Conv2d(2, 3, 2), (2, 5, 5))])
def test_unusual_layers_keep_the_web(start, module, shape, recwarn):  # noqa: F811
    w = start(nn.Sequential(module).eval())
    w.model(torch.randn(*shape))
    assert last(w)[1]["@web"]["links"]
    assert not [r for r in recwarn if "Neural" in str(r.message)]


def test_training_frame_has_web(start):  # noqa: F811
    model = build("cnn")
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    w = start(model, opt)
    train_step(model, opt, torch.randn(8, 1, 28, 28), torch.arange(8))
    cols, _ = web_of(w)
    assert cols["0"]["images"]["n"] == 8 and [s["type"] for s in cols["0"]["steps"]] == ["ReLU", "MaxPool2d"]
    relu, pool = cols["0"]["steps"]
    assert 0 < relu["zeros"] < 1 and pool["sizes"] == [[28, 28], [14, 14]]
    assert len(json.dumps(last(w)[1]["@web"])) < 1_000_000


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Conv2d(1, 4, 3, padding=1), nn.Conv2d(4, 8, 3, 2, 1)
        self.up, self.out = nn.ConvTranspose2d(8, 4, 2, 2), nn.Conv2d(8, 1, 1)

    def forward(self, x):
        a = torch.relu(self.a(x))
        return self.out(torch.cat([a, self.up(torch.relu(self.b(a)))], 1))


class GCN(nn.Module):
    """Rede de grafos com pesos próprios, sem nn.Linear."""

    def __init__(self):
        super().__init__()
        self.w1, self.w2 = nn.Parameter(torch.randn(5, 7)), nn.Parameter(torch.randn(7, 2))

    def forward(self, x, adj):
        return adj @ (torch.relu(adj @ (x @ self.w1)) @ self.w2)


class Text(nn.Module):
    def __init__(self, cell):
        super().__init__()
        self.emb, self.rnn = nn.Embedding(50, 6), cell
        self.head = nn.LazyLinear(3)

    def forward(self, ids):
        return self.head(self.rnn(self.emb(ids))[0][:, -1])


class SplitAttention(nn.Module):
    """Atenção escrita com camadas separadas, como em modelos do Hugging Face."""

    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(8, 8) for _ in range(4))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (f(x).view(b, t, 2, 4).transpose(1, 2) for f in (self.q, self.k, self.v))
        y = nn.functional.scaled_dot_product_attention(q, k, v)
        return self.o(y.transpose(1, 2).reshape(b, t, d))


def ids():
    return torch.randint(0, 50, (2, 9))


ZOO = {
    "unet": (UNet, lambda: (torch.randn(2, 1, 8, 8),), {("b", "up"): "conv", ("up", "cat"): "identity"}),
    "gcn": (GCN, lambda: (torch.randn(6, 5), torch.eye(6)), {("input", "matmul"): "weight"}),
    "lstm": (lambda: Text(nn.LSTM(6, 5, batch_first=True)), lambda: (ids(),),
             {("input", "emb"): "embedding", ("emb", "rnn"): "gate", ("rnn", "head"): "weight"}),
    "bigru": (lambda: Text(nn.GRU(6, 5, batch_first=True, bidirectional=True)), lambda: (ids(),),
              {("emb", "rnn"): "gate"}),
    "deep_lstm": (lambda: Text(nn.LSTM(6, 5, 2, batch_first=True)), lambda: (ids(),),
                  {("emb", "rnn"): "group"}),
    "encoder": (lambda: nn.TransformerEncoder(nn.TransformerEncoderLayer(8, 2, 16), 2),
                lambda: (torch.randn(5, 2, 8),), {("input", "layers.0.self_attn"): "value"}),
    "split_attention": (SplitAttention, lambda: (torch.randn(2, 5, 8),),
                        {("input", "q"): "weight", ("attention", "o"): "weight"}),
    "autoencoder": (lambda: nn.Sequential(nn.Linear(12, 3), nn.Tanh(), nn.Linear(3, 12)),
                    lambda: (torch.randn(2, 12),), {("0", "2"): "weight"}),
    "weight_norm": (lambda: nn.Sequential(nn.utils.parametrizations.weight_norm(nn.Linear(4, 3))),
                    lambda: (torch.randn(2, 4),), {("input", "0"): "weight"}),
}


@pytest.mark.parametrize("name", ZOO)
def test_architectures(start, name, recwarn):  # noqa: F811
    make, inputs, expected = ZOO[name]
    model, x = make(), inputs()
    model(*x)  # inicializa camadas preguiçosas
    for training in (False, True):
        w = start(model, torch.optim.SGD(model.parameters(), lr=1e-3))
        model.train(training)
        out = model(*x)
        if training:
            out.square().mean().backward()
            w.optimizer.step()
        cols, links = web_of(w)
        for pair, kind in expected.items():
            assert links[pair]["kind"] == kind, (pair, list(links))
        for link in links.values():
            for side, col in (("a", cols[link["from"]]), ("b", cols[link["to"]])):
                assert all(0 <= i < len(col["values"] or []) for i in link.get(side, []))
        reached = {a for a, _ in links} | {b for _, b in links}
        assert reached == set(cols)
        w.close()
    assert not [r for r in recwarn if "Neural" in str(r.message)]


def test_signals_explain_the_output(start):  # noqa: F811
    """Sinais + bias = saída, para camadas em que a conta é exata."""
    model = nn.Sequential(nn.ConvTranspose2d(2, 3, 2, 2)).eval()
    w = start(model)
    out = model(torch.randn(1, 2, 4, 4))
    link = web_of(w)[1]["input", "0"]
    for unit in range(3):
        total = sum(s for s, b in zip(link["s"], link["b"]) if b == unit)
        assert total + model[0].bias[unit].item() == pytest.approx(out[0, unit].mean().item(), abs=2e-3)

    split = SplitAttention().eval()
    w = start(split)
    out = split(torch.randn(1, 5, 8))
    link = web_of(w)[1]["attention", "o"]
    total = sum(s for s, b in zip(link["s"], link["b"]) if b == 0)
    assert total + split.o.bias[0].item() == pytest.approx(out[0, :, 0].mean().item(), abs=2e-3)


def steps_of(col):
    return {s["type"]: s for s in col["steps"]}


def test_steps_show_values_before_and_after(start):  # noqa: F811
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 200), nn.ReLU(inplace=True), nn.Dropout(0.5),
                          nn.Linear(200, 2))
    x = torch.randn(3, 4)
    w = start(model)
    model(x)
    model(x)  # sem otimizador, o próximo forward fecha o quadro
    col = web_of(w)[0]["0"]
    relu, drop = steps_of(col)["ReLU"], steps_of(col)["Dropout"]
    raw = (x @ model[0].weight.T + model[0].bias)[0].tolist()
    assert relu["kind"] == "activation" and relu["before"] == pytest.approx(raw, rel=1e-3, abs=1e-6)
    assert relu["after"] == drop["before"] == pytest.approx([max(v, 0) for v in raw], rel=1e-3)
    curve = relu["curve"]
    assert curve["y"] == pytest.approx([max(v, 0) for v in curve["x"]])
    off = [i for i, v in enumerate(drop["off"]) if v == 1]
    assert 25 < len(off) < 75  # metade dos neurônios que não estavam em zero
    assert all(drop["after"][i] == 0 and drop["before"][i] > 0 for i in off)
    model.eval()(x)
    assert steps_of(web_of(w)[0]["0"])["Dropout"]["off"] is None


def test_steps_in_parallel_branches(start):  # noqa: F811
    class Two(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(3, 5), nn.Linear(5, 5)

        def forward(self, x):
            y = self.a(x)
            return self.b(torch.relu(y)) + torch.tanh(y)

    w = start(Two().eval())
    w.model(torch.randn(2, 3))
    steps = steps_of(web_of(w)[0]["a"])
    assert steps["tanh"]["before"] == steps["relu"]["before"]


def test_normalization_step_shows_the_spread(start):  # noqa: F811
    w = start(nn.Sequential(nn.Linear(4, 32), nn.LayerNorm(32)).eval())
    w.model(torch.randn(2, 4) * 9)
    before, after = web_of(w)[0]["0"]["steps"][0]["std"]
    assert after == pytest.approx(1, abs=0.02) and before != pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("sigmoid", [True, False])
def test_signal_with_one_binary_output(start, sigmoid):  # noqa: F811
    layers = [nn.Conv1d(16, 8, 5), nn.ELU(), nn.Flatten(), nn.Linear(8 * 596, 1)]
    model = nn.Sequential(*layers, *[nn.Sigmoid()] * sigmoid).eval()
    names = [f"E{i}" for i in range(16)]
    w = start(model, labels=["Esquerda", "Direita"], inputs=names)
    x = torch.randn(2, 16, 600)
    with torch.no_grad():
        out = model(x)[0].item()
    chance = out if sigmoid else torch.tensor(out).sigmoid().item()
    prediction = dict(last(w)[0]["prediction"])
    assert prediction["Direita"] == pytest.approx(chance, abs=1e-5)
    assert prediction["Esquerda"] == pytest.approx(1 - chance, abs=1e-5)
    cols, _ = web_of(w)
    wave = cols["input"]["wave"]
    assert (wave["n"], wave["w"], wave["length"]) == (16, 256, 600)
    assert wave["hi"] == pytest.approx(x[0].abs().max().item(), rel=1e-4)  # o pico não se perde
    assert cols["0"]["wave"]["n"] == 8 and cols["3"]["wave"] is None


def test_only_time_convolutions_have_waves(start):  # noqa: F811
    model = build("transformer").eval()
    w = start(model)
    with torch.no_grad():
        model(torch.randn(1, 1, 28, 28))
    assert all(c["wave"] is None for c in web_of(w)[0].values())


def test_eegnet_shows_electrodes_and_waves(start):  # noqa: F811
    from neural.demo_eeg import CHANNELS, LABELS, eegnet
    model = eegnet().eval()
    w = start(model, labels=LABELS, inputs=CHANNELS)
    x = torch.randn(1, 1, 16, 240)
    with torch.no_grad():
        chance = model(x).item()
    assert dict(last(w)[0]["prediction"])["Direita"] == pytest.approx(chance, abs=1e-5)
    cols, links = web_of(w)
    assert [c["count"] for c in cols.values()] == [1, 16, 64, 64, 64, 1]
    rows = cols["input"]["rows"]
    assert (rows["n"], rows["w"]) == (16, 240) and cols["input"]["images"]
    assert cols["temporal"]["images"] and cols["espacial"]["wave"]["w"] == 60
    assert all("w" in link for link in links.values())  # toda ligação tem um peso real


def test_every_script_of_the_page_is_served():
    import re

    from neural.server import FILES, STATIC

    page = (STATIC / "index.html").read_text()
    todo, seen = re.findall(r'<script type="module" src="([^"]+)"', page), set()
    while todo:
        name = todo.pop()
        assert FILES["/" + name][0] == name
        if name not in seen:
            seen.add(name)
            todo += re.findall(r'from "\./([^"]+)"', (STATIC / name).read_text())
    assert "layout.js" in seen
