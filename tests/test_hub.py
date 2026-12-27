import base64
import gzip
import json
import threading
import time
import urllib.error
import urllib.request
import zipfile
from io import BytesIO

import numpy as np
import pytest
import torch
from torch import nn

import neural
from neural import hub as hub_module
from neural import remote
from neural.hub import WHEEL, Hub
from tests.test_watch import train_step


class Browser:
    def __init__(self, url):
        self.url, self.cookie = url, None

    def __call__(self, path, body=None, raw=False, **headers):
        headers = {k.replace("_", "-"): v for k, v in headers.items()}
        if body is not None:
            headers.setdefault("Content-Type", "application/json")
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
        if self.cookie:
            headers["Cookie"] = self.cookie
        req = urllib.request.Request(self.url + path, body, headers)
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                if r.headers.get("Set-Cookie"):
                    self.cookie = r.headers["Set-Cookie"].split(";")[0]
                data = r.read()
                return r.status, data if raw else json.loads(data)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def sign_up(self, invite, name="ana"):
        assert self("/api/criar", {"name": name, "password": "senha-longa-1", "invite": invite})[0] == 200
        self.key = self("/api/chave", {})[1]["key"]
        return self


def until(check, seconds=10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        value = check()
        if value:
            return value
        time.sleep(0.03)
    raise AssertionError("tempo esgotado")


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "EVERY", 0.1)
    hub = Hub(port=0, data=tmp_path)
    yield hub
    if not hub.stopping:
        hub.stop()


def model_of(n=3):
    return nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, n))


def connect(site, who, model=None, opt=None, **kw):
    return neural.watch(model or model_of(), opt, connect=site.url, key=who.key, max_fps=1e9, **kw)


def test_run_arrives_and_survives_a_restart(site, tmp_path):
    ana = Browser(site.url).sign_up(site.invite)
    model = model_of()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    w = connect(site, ana, model, opt, title="Meu treino", labels=["a", "b", "c"])
    rid = w.url.split("/")[-2]
    with w:
        for i in range(30):
            loss = train_step(model, opt, torch.randn(5, 4), torch.randint(0, 3, (5,)))
            w.log(loss=loss)
    store = site.run(rid)
    until(lambda: store.state == "finished" and store.detail(store._frame_seq, "0"))
    assert store.step == 30 and [m[1] for m in store.metrics] == list(range(1, 31))
    seq = store._frame_seq
    code, web = ana(f"/r/{rid}/api/detail?seq={seq}&node=@web")
    assert code == 200 and web == json.loads(w.store.detail(seq, "@web"))
    assert json.loads(store.frames[seq][0]) == json.loads(w.store.frames[seq][0])
    w.close()
    site.stop()
    again = Hub(port=0, data=tmp_path)
    try:
        run = Browser(again.url)
        run.cookie = ana.cookie
        (item,) = run("/api/runs")[1]["runs"]
        assert (item["title"], item["state"], item["step"], item["metric"]) == (
            "Meu treino", "finished", 30, "loss")
        assert run(f"/r/{rid}/api/detail?seq={seq}&node=0")[0] == 200  # sem o treino ligado
        assert run(f"/r/{rid}/api/infer", {})[0] == 409
        assert run(f"/r/{rid}/api/control", {"paused": True})[0] == 409
    finally:
        again.stop()


def test_control_sample_and_missing_detail(site):
    ana = Browser(site.url).sign_up(site.invite)
    model = model_of()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    x, y = torch.randn(5, 4), torch.randint(0, 3, (5,))
    w = connect(site, ana, model, opt, labels=["a", "b", "c"])
    w.playground(samples=list(zip(x, y)))
    path, store = "/r/" + w.url.split("/")[-2], site.run(w.url.split("/")[-2])
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            train_step(model, opt, x, y)
            time.sleep(0.002)

    t = threading.Thread(target=loop)
    t.start()
    try:
        until(lambda: store.frames)
        assert ana(path + "/api/control", {"paused": True})[1]["paused"] is True
        until(lambda: w.store.paused)
        until(lambda: store.step == w.step)
        time.sleep(0.4)
        before = w.step
        assert store.paused  # uma notícia antiga do treino não desfaz o comando
        ana(path + "/api/control", {"step": True})
        until(lambda: w.step == before + 1)
        # Só a teia vai com cada quadro. A tela busca o resto no treino.
        seq = until(lambda: store._frame_seq == w.store._frame_seq and store._frame_seq)
        assert store.detail(seq, "0") is None
        code, detail = ana(f"{path}/api/detail?seq={seq}&node=0")
        assert code == 200 and detail == json.loads(w.store.detail(seq, "0"))
        assert ana(f"{path}/api/detail?seq={seq}&node=nada")[0] == 404
        code, res = ana(path + "/api/infer", {"index": 2})
        assert code == 200
        frame = json.loads(store.frames[res["seq"]][0])
        assert frame["origin"] == "playground" and frame["info"]["index"] == 2
        assert "índice" in ana(path + "/api/infer", {"index": 99})[1]["error"]
    finally:
        stop.set()
        ana(path + "/api/control", {"paused": False})
        t.join(8)
        w.close()
    assert not t.is_alive()
    until(lambda: store.state == "stopped")


def test_training_continues_when_the_site_goes_away(site, capsys):
    ana = Browser(site.url).sign_up(site.invite)
    w = connect(site, ana, model_of().eval())
    path = "/r/" + w.url.split("/")[-2]
    store = site.run(path[3:])
    ana(path + "/api/control", {"paused": True})
    until(lambda: w.store.paused)
    assert ana(path + "/api/delete", {})[0] == 200
    until(lambda: not w.store.paused)  # ninguém mais poderia tirar da pausa
    assert store.closed and ana("/api/runs")[1]["runs"] == []
    for table in ("runs", "frames", "details", "metrics", "graphs"):
        assert site.db.rows(f"SELECT * FROM {table}") == []
    w.model(torch.randn(1, 4))
    w.close()
    assert "O treino continua" in capsys.readouterr().out


def test_lost_connection_is_retried(site, monkeypatch, capsys):
    ana = Browser(site.url).sign_up(site.invite)
    w = connect(site, ana, model_of().eval())
    store, real = site.run(w.url.split("/")[-2]), w.server._call
    broken = threading.Event()
    broken.set()

    def call(path, *args, **kw):
        if broken.is_set() and "commands" not in path:
            raise OSError("sem rede")
        return real(path, *args, **kw)

    monkeypatch.setattr(w.server, "_call", call)
    for i in range(5):
        w.log(valor=i)
    until(lambda: "sem conexão" in capsys.readouterr().out)
    broken.clear()
    until(lambda: len(store.metrics) == 5)
    time.sleep(0.3)
    assert [m[3] for m in store.metrics] == [0, 1, 2, 3, 4]  # nada se perde nem se repete
    w.close()


def test_only_the_site_can_end_a_run(site, monkeypatch):
    """Em um redeploy, o proxy responde 404 no lugar do site. O treino deve esperar."""
    ana = Browser(site.url).sign_up(site.invite)
    w = connect(site, ana, model_of().eval())
    w.close()

    def answer(body):
        def fail(*args, **kw):
            raise urllib.error.HTTPError(site.url, 404, "", {}, BytesIO(body))
        return fail

    monkeypatch.setattr(w.server, "_open", answer(b"404 page not found"))
    with pytest.raises(OSError):
        w.server._call("/api/push/x", {})
    monkeypatch.setattr(w.server, "_open", answer(b'{"error": "apagado"}'))
    with pytest.raises(remote.Refused, match="apagado"):
        w.server._call("/api/push/x", {})


def test_accounts_are_isolated(site):
    ana = Browser(site.url).sign_up(site.invite)
    bia = Browser(site.url).sign_up(site.invite, "bia")
    guest = Browser(site.url)
    w = connect(site, ana, model_of().eval())
    path = "/r/" + w.url.split("/")[-2]
    w.model(torch.randn(1, 4))
    store = site.run(path[3:])
    seq = until(lambda: store._frame_seq)
    detail = f"{path}/api/detail?seq={seq}&node=@web"
    for who in (bia, guest):
        assert who(detail)[0] == 404 and who(path + "/api/events")[0] == 404
        assert who(path + "/api/control", {"paused": True})[0] in (401, 404)
        assert who(path + "/api/delete", {})[0] in (401, 404)
        assert who(path + "/api/public", {"public": True})[0] in (401, 404)
    assert bia("/api/runs")[1]["runs"] == [] and guest("/api/runs")[0] == 401
    push = {"Authorization": f"Bearer {bia.key}"}
    assert guest(path.replace("/r/", "/api/push/"), {"status": {}}, **push)[0] == 404
    # Um link público só permite ver.
    assert ana(path + "/api/public", {"public": True})[0] == 200
    assert guest(detail)[0] == 200
    assert guest(f"{path}/api/detail?seq={seq}&node=0")[0] == 404  # não faz pedidos ao treino
    assert guest(path + "/api/control", {"paused": True})[0] == 401
    assert bia(path + "/api/infer", {})[0] == 404
    with urllib.request.urlopen(site.url + path + "/api/events", timeout=5) as r:
        while not (line := r.readline().decode()).startswith("data:"):
            pass
    assert json.loads(line[5:])["readonly"] is True
    w.close()


def test_login_and_origin_rules(site, monkeypatch):
    ana = Browser(site.url).sign_up(site.invite)
    guest = Browser(site.url)
    good = {"name": "ana", "password": "senha-longa-1"}
    assert guest("/api/criar", {**good, "name": "eva", "invite": "errado"})[0] == 403
    assert guest("/api/criar", {**good, "invite": site.invite})[0] == 409
    assert guest("/api/criar", {"name": "eva", "password": "curta", "invite": site.invite})[0] == 400
    assert guest("/api/entrar", {**good, "password": "outra-senha"})[0] == 403
    assert guest("/api/entrar", good, Origin="http://evil.example")[0] == 403
    assert guest("/api/entrar", json.dumps(good).encode(), Content_Type="text/plain")[0] == 415
    assert guest("/api/entrar", good, Origin=site.url)[0] == 200
    # Trocar a senha encerra as outras sessões.
    assert guest("/api/senha", {"old": "errada", "new": "senha-nova-22"})[0] == 403
    assert guest("/api/senha", {"old": good["password"], "new": "senha-nova-22"})[0] == 200
    assert ana("/api/runs")[0] == 401 and guest("/api/runs")[0] == 200
    saved = json.dumps([list(r) for r in site.db.rows("SELECT * FROM users")]
                       + [list(r) for r in site.db.rows("SELECT * FROM sessions")])
    for secret in ("senha-nova-22", ana.key, guest.cookie.split("=")[1]):
        assert secret not in saved
    assert guest("/api/apagar-conta", {"password": "senha-nova-22"})[0] == 200
    assert site.db.rows("SELECT * FROM users") == []
    site.by_ip.hits.clear()
    codes = [Browser(site.url)("/api/entrar", good)[0] for _ in range(22)]
    assert codes[0] == 403 and codes[-1] == 429


def test_bad_pushes_are_refused(site, monkeypatch):
    ana = Browser(site.url).sign_up(site.invite)
    with pytest.raises(ValueError, match="chave"):
        neural.watch(model_of(), connect=site.url, key="nk_errada")
    with pytest.raises(ValueError, match="https"):
        neural.watch(model_of(), connect="http://exemplo.com", key="x")
    with pytest.raises(ConnectionError):
        neural.watch(model_of(), connect="http://127.0.0.1:9", key="x")
    auth = {"Authorization": f"Bearer {ana.key}"}
    rid = ana("/api/push", {"title": "x"}, **auth)[1]["id"]
    for bad in (b"[]", b"{", b'{"frames": [1]}', b'{"frames": [{"light": "NaN"}]}',
                b'{"metrics": [[1, "a", "b"]]}', b'{"status": {"step": "x"}}'):
        assert ana(f"/api/push/{rid}", bad, **auth)[0] == 400, bad
    monkeypatch.setattr(hub_module, "MAX_TEXT", 1000)
    bomb = gzip.compress(b'{"a": "' + b"0" * 100_000 + b'"}')
    assert ana(f"/api/push/{rid}", bomb, Content_Encoding="gzip", **auth)[0] == 413
    monkeypatch.setattr(hub_module, "MAX_RUNS", 1)
    assert ana("/api/push", {"title": "y"}, **auth)[0] == 409


def test_classic_model_on_the_site(site):
    svm = pytest.importorskip("sklearn.svm")
    ana = Browser(site.url).sign_up(site.invite)
    model = svm.SVC()
    x = np.random.default_rng(0).normal(size=(60, 2)).round(3)
    y = (x[:, 0] > 0).astype(int)
    w = connect(site, ana, model, data=(x, y))
    model.fit(x, y)
    rid = w.url.split("/")[-2]
    until(lambda: site.run(rid).frames)
    seq = next(iter(site.run(rid).frames))
    status, data = until(lambda: (lambda r: r[0] == 200 and r)(ana(f"/r/{rid}/api/detail?seq={seq}&node=@map")))
    assert data["map"]["ring"] and data["score"]["table"]
    w.close()


def test_history_has_a_limit(site, monkeypatch):
    monkeypatch.setattr(hub_module, "MAX_FRAMES", 3)
    ana = Browser(site.url).sign_up(site.invite)
    w = connect(site, ana, model_of().eval())
    store = site.run(w.url.split("/")[-2])
    for i in range(6):
        w.model(torch.randn(1, 4))
        until(lambda: store._frame_seq == i + 1)
    assert list(store.frames) == [4, 5, 6]
    assert {r["seq"] for r in site.db.rows("SELECT seq FROM details")} == {4, 5, 6}
    w.close()


def test_package_and_notebook(site):
    ana = Browser(site.url).sign_up(site.invite)
    assert Browser(site.url)(f"/pacote/{WHEEL}")[0] == 401
    auth = "Basic " + base64.b64encode(f"neural:{ana.key}".encode()).decode()
    data = ana(f"/pacote/{WHEEL}", raw=True, Authorization=auth)[1]
    names = zipfile.ZipFile(BytesIO(data)).namelist()
    assert "neural/remote.py" in names and "neural/static/web.js" in names and "neural/classic.py" in names
    assert "neural/static/map.js" in names
    assert "neural/hub.py" not in names
    for name in ("controle", "eegnet", "brainsniffer", "classicos"):
        book = json.loads(ana(f"/{name}_colab.ipynb", raw=True)[1])
        text = "".join("".join(c["source"]) for c in book["cells"])
        assert f'SITE = "{site.url}"' in text and "SEU-SITE" not in text and WHEEL in text
