import json
import threading
import time

import pytest
import torch
from torch import nn

import neural
from neural.center import Studio
from tests.test_hub import Browser, connect, site, until  # noqa: F401

X, Y = torch.randn(24, 4), torch.randint(0, 3, (24,))
SAMPLES = [(x, int(y)) for x, y in zip(X, Y)]
PARAMS = {"epocas": neural.param(2, 1, 1000), "lr": neural.param(.1, 0, 1, live=True),
          "largura": 6, "ligado": True, "ativacao": neural.param("ReLU", choices=["ReLU", "Tanh"])}


def train(p, watch):
    if p.largura == 13:
        raise RuntimeError("largura sem sorte")
    model = nn.Sequential(nn.Linear(4, p.largura), getattr(nn, p.ativacao)(), nn.Linear(p.largura, 3))
    opt = torch.optim.SGD(model.parameters(), lr=p.lr)
    w = watch(model, opt)
    w.playground(samples=SAMPLES)
    for _ in w.epochs(p.epocas):
        model.train()
        for i in w.batches(torch.arange(24).split(8)):
            loss = nn.functional.cross_entropy(model(X[i]), Y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            w.log(loss=loss)
            time.sleep(.002)
        model.eval()
        with torch.no_grad():
            for i in w.batches([0, 1], "test"):
                model(X[i:i + 1])
        w.log(acerto=.5)


@pytest.fixture
def studio():
    opened = []

    def _start(**kw):
        s = Studio(kw.pop("train", train), PARAMS, open_browser=False, max_fps=1e9, goal="acerto",
                   **{"port": 0, **kw})
        t = threading.Thread(target=s.run, daemon=True)
        t.start()
        opened.append((s, t))
        return s

    yield _start
    for s, t in opened:
        s.store.control({"stop": True})
        s.server.stopping or s.server.stop()
        t.join(10)
        assert not t.is_alive()


def ended(s, n):
    return until(lambda: len(s.store.rounds) == n and s.store.rounds[-1]["state"] != "running"
                 and s.store.rounds[-1])


def test_waits_then_trains_with_the_chosen_values(studio):
    s = studio()
    assert s.store.status()["progress"] == {"phase": "ready"} and s.store.state == "waiting"
    s.store.control({"start": {"largura": 9, "ativacao": "Tanh", "epocas": 3}})
    done = ended(s, 1)
    assert done["state"] == "finished" and done["params"] == {
        "epocas": 3, "lr": .1, "largura": 9, "ligado": True, "ativacao": "Tanh"}
    assert set(done["results"]) == {"loss", "acerto"}
    p = s.store.progress
    assert (p["phase"], p["epoch"], p["epochs"], p["batch"], p["batches"]) == ("done", 3, 3, 2, 2)
    frame = json.loads(next(iter(s.store.frames.values()))[0])
    assert frame["round"] == 1 and frame["epoch"] == 1


def test_a_new_training_is_separate_from_the_last_one(studio):
    s = studio(start=True)
    ended(s, 1)
    s.store.control({"start": {"largura": 8}})
    assert ended(s, 2)["params"]["largura"] == 8
    assert s.store.step == 6 and {m[4] for m in s.store.metrics} == {1, 2}
    assert max(m[1] for m in s.store.metrics if m[4] == 2) == 6
    seqs = list(s.store.frames)
    assert seqs == sorted(set(seqs))


def test_stop_even_when_paused(studio):
    s = studio()
    s.store.control({"start": {"epocas": 1000}})
    until(lambda: s.store.step > 2)
    s.store.control({"paused": True})
    s.store.control({"stop": True})
    assert ended(s, 1)["state"] == "stopped" and s.store.state == "stopped" and not s.store.paused
    s.store.control({"start": {}})  # guarda os valores do treino anterior
    until(lambda: s.store.round == 2 and s.store.step > 0)
    s.store.control({"start": {"epocas": 1}})  # para o atual e começa outro
    assert ended(s, 3)["state"] == "finished"
    assert [r["state"] for r in s.store.rounds] == ["stopped", "stopped", "finished"]


def test_learning_rate_changes_during_training(studio):
    s = studio()
    s.store.control({"start": {"epocas": 1000}})
    until(lambda: s.store.step > 2)
    s.store.control({"params": {"lr": .025}})
    until(lambda: s.watcher._learning_rate() == .025)
    until(lambda: json.loads(next(reversed(s.store.frames.values()))[0])["lr"] == .025)
    with pytest.raises(ValueError, match="treino novo"):
        s.store.control({"params": {"largura": 3}})
    assert s.store.params["largura"] == 6 and s.store.state == "running"


def test_an_error_does_not_end_the_studio(studio):
    s = studio()
    s.store.control({"start": {"largura": 13}})
    assert ended(s, 1)["state"] == "error" and "sem sorte" in s.store.error
    s.store.control({"start": {"largura": 5}})
    assert ended(s, 2)["state"] == "finished" and s.store.error is None


@pytest.mark.parametrize("bad", [{"epocas": 0}, {"epocas": 2.5}, {"epocas": True}, {"lr": "x"},
                                 {"lr": float("nan")}, {"lr": 2}, {"ligado": 1}, {"outro": 1},
                                 {"ativacao": "Sigmoid"}, [1], None])
def test_refuses_bad_values(studio, bad):
    s = studio()
    with pytest.raises(ValueError):
        s.store.control({"start": bad})
    assert s.store.order is None


def test_plain_watch_has_no_studio_but_shows_the_epoch():
    model = nn.Linear(4, 3)
    opt = torch.optim.SGD(model.parameters(), .1)
    w = neural.watch(model, opt, open_browser=False, port=0)
    try:
        for body in ({"start": {}}, {"params": {}}, {"stop": True}):
            with pytest.raises(ValueError):
                w.store.control(body)
        for epoch in w.epochs(2):
            for i in w.batches(torch.arange(24).split(8)):
                model(X[i]).sum().backward()
                opt.step()
        assert w.store.progress["epoch"] == 2 and w.store.progress["batch"] == 3
    finally:
        w.close()


def test_control_through_the_site(studio, site):  # noqa: F811
    ana = Browser(site.url).sign_up(site.invite)
    bia = Browser(site.url).sign_up(site.invite, "bia")
    s = studio(connect=site.url, key=ana.key)
    rid = s.url.rstrip("/").split("/")[-1]
    path, store = f"/r/{rid}/api/control", site.run(rid)
    until(lambda: store.knobs)
    assert bia(path, {"start": {}})[0] == 404
    code, answer = ana(path, {"start": {"epocas": 0}})
    assert code == 400 and "mínimo" in answer["error"]
    assert ana(path, {"start": {"epocas": 1000, "largura": 7}})[0] == 200
    until(lambda: store.step > 2 and store.progress["epoch"])
    assert ana(path, {"params": {"lr": .05}})[0] == 200
    until(lambda: s.watcher._learning_rate() == .05)
    assert ana(path, {"stop": True})[0] == 200
    until(lambda: store.state == "stopped" and store.rounds[-1]["state"] == "stopped")
    assert ana(path, {"start": {"epocas": 1}})[0] == 200
    until(lambda: store.round == 2 and store.state == "finished")
    assert ana(f"/r/{rid}/api/infer", {"index": 0})[0] == 200  # testa o modelo do último treino
    until(lambda: any(m[4] == 2 for m in store.metrics))
    card = ana("/api/runs")[1]["runs"][0]
    assert card["round"] == 2 and card["control"] and card["metric"] == "acerto"
    site.runs.clear()  # como depois de um deploy
    again = site.run(rid)
    assert again.knobs == store.knobs and len(again.rounds) == 2
    assert {m[4] for m in again.metrics} == {1, 2}


def test_old_database_and_old_package_still_work(tmp_path):
    import sqlite3
    from neural.hub import Database
    db = sqlite3.connect(tmp_path / "neural.db")
    db.execute("CREATE TABLE metrics(id INTEGER PRIMARY KEY, run TEXT, step INTEGER, name TEXT, value REAL)")
    db.execute("INSERT INTO metrics(run, step, name, value) VALUES('a', 1, 'loss', 2)")
    db.commit()
    db.close()
    for _ in range(2):
        new = Database(tmp_path)
        assert new.row("SELECT round, value FROM metrics")[:] == (1, 2.0)
        new.close()


def test_old_package_metrics_without_a_round(site):  # noqa: F811
    from neural.hub import RunStore
    ana = Browser(site.url).sign_up(site.invite)
    user = site.db.row("SELECT id FROM users")["id"]
    store: RunStore = site.run(site.new_run(user, "antigo"))
    store.ingest({"status": {"state": "running", "step": 3}, "metrics": [[1, "loss", .5]]})
    assert store.metrics[-1][1:] == (1, "loss", .5, 1) and store.knobs is None
    assert ana("/api/runs")[1]["runs"][0]["last"] == .5


def test_choices_from_the_site_keep_their_type(site):
    seen = []

    def run(p, watch):
        seen.append((p.tamanho, p["taxa"], p.nome))
        nn.Embedding(3, p.tamanho)

    ana = Browser(site.url).sign_up(site.invite)
    params = {"tamanho": neural.param(64, choices=[32, 64]), "taxa": neural.param(.5, choices=[.5, None]),
              "nome": neural.param("a", choices=["a", "b"]),
              "extra": neural.param(1, when={"tamanho": [32]})}
    s = Studio(run, params, open_browser=False, connect=site.url, key=ana.key)
    t = threading.Thread(target=s.run, daemon=True)
    t.start()
    path = "/r/" + s.url.split("/")[-2]
    try:
        for order in ({}, {"tamanho": "32", "taxa": "None", "nome": "b"}):
            n = len(seen)
            until(lambda: ana(path + "/api/control", {"start": order})[0] == 200)
            until(lambda: len(seen) > n)
            until(lambda: s.store.state == "finished")
        assert seen == [(64, .5, "a"), (32, None, "b")]
        assert s.store.knobs[-1]["when"] == ["tamanho", ["32"]]
    finally:
        s.server.stop()
        t.join(10)
