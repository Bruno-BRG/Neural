import json

import numpy as np
import pytest
import torch
from torch import nn

import neural
from neural import knobs
from neural.demo_eeg import CHANNELS, LABELS, eegnet, limit_weights
from neural.hub import wheel

from tests.helpers import last, start, web_of  # noqa: F401


def small(out=1, end=nn.Sigmoid):
    return nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, out), *([end()] if end else []))


@pytest.mark.parametrize("fusion", ["mean", "weights", "product"])
def test_team_answers_and_shows_each_net(start, fusion):  # noqa: F811
    model = neural.team({"A": small(), "B": small()}, fusion)
    w = start(model.eval(), labels=["não", "sim"])
    x = torch.randn(3, 4)
    with torch.no_grad():
        out = model(x)
        a, b = model.redes["A"](x), model.redes["B"](x)
    odds = a / (1 - a) * b / (1 - b)
    want = odds / (1 + odds) if fusion == "product" else (a + b) / 2
    assert torch.allclose(out, want, atol=1e-5)
    frame, _, graph = last(w)
    # A resposta já é uma probabilidade: não pode passar por outra sigmoide.
    assert dict(frame["prediction"])["sim"] == pytest.approx(float(out[0]), abs=1e-5)
    assert [n for n, _ in frame["members"]] == ["A", "B"]
    assert dict(frame["members"][1][1])["sim"] == pytest.approx(float(b[0]), abs=1e-5)
    assert {"redes.A.0", "redes.B.0"} <= {n["id"] for n in graph["nodes"]}
    assert web_of(w)[0]


@pytest.mark.parametrize("fusion", ["mean", "weights", "product", "features"])
def test_team_trains_every_net(start, fusion):  # noqa: F811
    head = nn.Sequential(nn.Linear(6, 3)) if fusion == "features" else None
    model = neural.team({"A": small(3, None), "B": small(3, None)}, fusion, head=head,
                        views={"B": lambda x: x * 2})
    opt = torch.optim.SGD(model.parameters(), .1)
    w = start(model, opt, labels=["a", "b", "c"])
    before = [p.detach().clone() for p in model.parameters()]
    loss = nn.functional.cross_entropy(model(torch.randn(8, 4)), torch.arange(8) % 3)
    loss.backward()
    opt.step()
    assert all(not torch.equal(p, q) for p, q in zip(model.parameters(), before))
    assert bool(model.outputs) == (fusion != "features")
    assert (last(w)[0]["members"] is None) == (fusion == "features")


def test_team_refuses_bad_options():
    for kw in ({"fusion": "x"}, {"fusion": "features"}, {"head": small()}, {"views": {"Z": abs}}):
        with pytest.raises(ValueError):
            neural.team({"A": small()}, **kw)
    with pytest.raises(ValueError):
        neural.team({})


def test_eegnet_options_and_limits():
    x = torch.randn(2, 1, 8, 200)
    nets = {n: eegnet(4, 2, channels=8, samples=200, kernel=k, activation="GELU") for n, k in
            (("A", 60), ("B", 9))}
    model = neural.team(nets)
    assert model(x).shape == (2, 1)
    with torch.no_grad():
        nets["B"].espacial.weight.mul_(100)
    limit_weights(model)
    assert nets["B"].espacial.weight.flatten(1).norm(dim=1).max() <= 1.001
    assert eegnet(4, 2, channels=8, samples=200, head=False)(x).shape == (2, 8 * 6)


# ---------- janelas ----------
@pytest.fixture
def signal(start):  # noqa: F811
    model = eegnet(2, 1).eval()
    w = start(model, labels=LABELS, inputs=CHANNELS)
    x = torch.randn(6, 1, 16, 240)
    w.playground(samples=[(a, i % 2) for i, a in enumerate(x)], window=lambda v: v * 2)
    seen = []
    model.register_forward_pre_hook(lambda m, a: seen.append(a[0][0, 0].numpy()))
    return w, x[:, 0].numpy(), seen


def test_playground_chooses_a_class(signal):
    w, x, seen = signal
    assert w.store.playground["window"] == {"channels": CHANNELS, "length": 240, "prepare": True}
    for label in (0, 1, 1, 0):
        w._infer({"label": label})
        info = last(w)[0]["info"]
        assert info["label"] == LABELS[label] and info["index"] % 2 == label
        assert np.array_equal(seen[-1], x[info["index"]])
    for bad in ({"label": 2}, {"label": "x"}, {"index": 6}, {"index": "1"}):
        with pytest.raises(ValueError):
            w._infer(bad)


def test_playground_accepts_a_window(signal):
    w, x, seen = signal
    own = np.arange(16 * 240).reshape(16, 240) / 100
    w._infer({"window": own.tolist(), "label": 1})
    assert np.allclose(seen[-1], own * 2) and last(w)[0]["info"] == {"own": True, "label": LABELS[1]}
    copy = w._infer({"index": 3, "export": True})["window"]
    w._infer({"window": copy, "ready": True})
    assert np.array_equal(seen[-1], x[3])
    for bad in ([[1]], [[1, 2], [3]], "x", np.full((16, 240), np.nan).tolist()):
        with pytest.raises(ValueError, match="janela"):
            w._infer({"window": bad})


def test_playground_edits_the_input(signal):
    w, x, seen = signal
    keep = x[2].copy()
    w._infer({"index": 2, "edit": {"gain": 3, "off": [4], "shift": 10}})
    want = np.zeros_like(keep)
    want[:, 10:] = keep[:, :-10] * 3
    want[4] = 0
    assert np.allclose(seen[-1], want) and last(w)[0]["info"]["edited"]
    w._infer({"index": 2, "edit": {"shift": -240}})
    assert not seen[-1].any()
    w._infer({"index": 2, "edit": {"noise": 1}})
    w._infer({"index": 2, "edit": {"noise": 1}})
    assert np.array_equal(seen[-1], seen[-2]) and not np.allclose(seen[-1], keep)
    assert np.array_equal(x[2], keep)  # a amostra original não muda
    for bad in ({"off": [16]}, {"gain": -1}, {"noise": "x"}, [1]):
        with pytest.raises(ValueError):
            w._infer({"index": 2, "edit": bad})


def test_images_do_not_accept_windows(start):  # noqa: F811
    w = start(nn.Sequential(nn.Flatten(), nn.Linear(784, 2)).eval())
    w.playground(samples=[(torch.zeros(1, 28, 28), 0)])
    assert w.store.playground["window"] is None
    with pytest.raises(ValueError):
        w._infer({"window": [[0]]})


def test_knob_groups_travel_to_the_site():
    made = knobs.describe({"redes": neural.param(2, 1, 3, group="Sistema"),
                           "b": neural.param(1, group="Rede B", when={"redes": [2, 3]})})
    assert made[1]["when"] == ["redes", [2, 3]]
    assert knobs.load_knobs(json.loads(json.dumps(made))) == made
    with pytest.raises(ValueError):
        knobs.describe({"b": neural.param(1, when={"x": [1]})})


def test_package_keeps_the_version_an_old_notebook_asks_for():
    assert b"neural_watch-0.2.0.dist-info" in wheel("0.2.0")


def test_public_names_are_still_functions_after_use():
    import neural.center  # noqa: F401
    import neural.multi  # noqa: F401
    assert all(callable(getattr(neural, n)) and not hasattr(getattr(neural, n), "__file__")
               for n in neural.__all__)
