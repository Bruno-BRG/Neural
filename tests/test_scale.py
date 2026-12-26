"""Redes que respondem com um número em uma escala, e sinais de um só canal."""

import numpy as np
import pytest
import torch
from torch import nn

import neural
from neural.watcher import Scale

from tests.helpers import last, start  # noqa: F401
from tests.test_hub import Browser, site, until  # noqa: F401

BANDS, LIMITS = ["Profunda", "Geral", "Leve", "Acordado"], [0, 40, 60, 80, 100]
OPTIONS = {"labels": BANDS, "scale": {"BIS": LIMITS}, "inputs": ["EEG"]}


class Bis(nn.Module):
    """Responde com um número por amostra, [lote], como uma rede de BIS."""

    def __init__(self):
        super().__init__()
        self.conv, self.out = nn.Conv1d(1, 3, 5, padding=2), nn.Linear(3, 1)

    def forward(self, x):
        return 100 * torch.sigmoid(self.out(self.conv(x).mean(-1)).squeeze(-1))


def test_the_answer_is_a_value_with_its_band(start):  # noqa: F811
    model = Bis().eval()
    w = start(model, **OPTIONS)
    x, y = torch.randn(4, 1, 640), [39.9, 40.0, 79.0, 100.0]
    w.playground(samples=list(zip(x, y)), window=lambda v: v)
    assert w.store.playground["scale"] == "BIS"
    assert w.store.playground["window"] == {"channels": ["EEG"], "length": 640, "prepare": True}
    for i, band in enumerate(["Profunda", "Geral", "Leve", "Acordado"]):
        w._infer({"label": i})
        frame = last(w)[0]
        assert frame["info"] == {"index": i, "target": y[i], "label": band}
        got = frame["prediction"]
        assert got["value"] == pytest.approx(model(x[i:i + 1]).item(), abs=1e-3)
        assert got["name"] == "BIS" and got["limits"] == LIMITS
        assert got["label"] == BANDS[np.digitize(got["value"], LIMITS[1:-1])]


def test_a_window_with_one_channel(start):  # noqa: F811
    model, seen = Bis().eval(), []
    w = start(model, **OPTIONS)
    w.playground(samples=[(a, 50.0) for a in torch.randn(3, 1, 64)], window=lambda v: v * 2)
    model.register_forward_pre_hook(lambda m, a: seen.append(a[0].numpy()))
    own = np.arange(64)[None] / 10
    w._infer({"window": own.tolist(), "label": 2})
    assert np.allclose(seen[-1], own[None] * 2)
    assert last(w)[0]["info"] == {"own": True, "label": "Leve"}
    w._infer({"window": own.tolist(), "edit": {"off": [0]}})
    assert not seen[-1].any()
    assert np.shape(w._infer({"index": 1, "export": True})["window"]) == (1, 64)
    with pytest.raises(ValueError, match="1 canal e 64"):
        w._infer({"window": [[1, 2]]})


def test_each_net_of_a_team_shows_its_value(start):  # noqa: F811
    model = neural.team({"A": Bis(), "B": Bis()}).eval()
    w = start(model, **OPTIONS)
    model(torch.randn(2, 1, 64))
    frame = last(w)[0]
    values = [m[1]["value"] for m in frame["members"]]
    assert [m[0] for m in frame["members"]] == ["A", "B"]
    assert frame["prediction"]["value"] == pytest.approx(sum(values) / 2, abs=1e-3)


def test_scale_without_bands_and_bad_scales():
    assert Scale({"Idade": [0, 120]}, None).band(50) == 0
    for scale, labels in (({"BIS": [0]}, None), ({"BIS": [0, 60, 40]}, None), ([0, 100], None),
                          ({"BIS": LIMITS}, ["Uma"]), ({"BIS": [0, float("nan")]}, None)):
        with pytest.raises(ValueError):
            Scale(scale, labels)


def test_numbers_that_are_not_an_answer_have_no_prediction(start):  # noqa: F811
    w = start(nn.Linear(4, 3).eval(), scale={"BIS": [0, 100]})
    w.model(torch.randn(2, 4))
    assert last(w)[0]["prediction"] is None


def test_the_scale_reaches_the_site(site):  # noqa: F811
    ana = Browser(site.url).sign_up(site.invite)
    w = neural.watch(Bis().eval(), **OPTIONS, connect=site.url, key=ana.key, max_fps=1e9)
    try:
        w.playground(samples=[(a, 50.0) for a in torch.randn(3, 1, 64)])
        store = site.run(w.url.rstrip("/").split("/")[-1])
        until(lambda: store.playground)
        assert store.playground["scale"] == "BIS" and store.playground["window"]["channels"] == ["EEG"]
    finally:
        w.close()
