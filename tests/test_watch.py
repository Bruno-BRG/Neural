import json
import threading
import time
import urllib.error
import urllib.request

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import neural
from neural import summary
from neural.demo import build, center


@pytest.fixture
def start():
    opened = []

    def _start(model, opt=None, **kw):
        kw = {"open_browser": False, "port": 0, "max_fps": 1e9, **kw}
        w = neural.watch(model, opt, **kw)
        opened.append(w)
        return w

    yield _start
    for w in opened:
        w.close()


def train_step(model, opt, x, y):
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss


def last(w):
    light, details, _ = next(reversed(w.store.frames.values()))
    frame = json.loads(light)
    return frame, {k: json.loads(v) for k, v in details.items()}, json.loads(
        w.store.graphs[frame["graph"]])


def post(w, path, body, **headers):
    req = urllib.request.Request(w.url + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.mark.parametrize("name", ["cnn", "mlp", "resnet", "transformer"])
def test_training_frame_is_complete(start, name):
    model = build(name)
    opt = torch.optim.Adam(model.parameters())
    w = start(model, opt)
    train_step(model, opt, torch.randn(16, 1, 28, 28), torch.randint(0, 10, (16,)))
    frame, details, graph = last(w)
    assert frame["mode"] == "train" and frame["step"] == 1
    assert set(frame["phases"]) == {"forward", "loss", "backward", "optimizer"}
    assert all(v >= 0 for v in frame["phases"].values())
    for n in graph["nodes"]:
        if n["kind"] != "input":
            assert n["inputs"], n["id"]
        if n["size"]:
            assert frame["nodes"][n["id"]]["pgrad"] > 0
            assert frame["nodes"][n["id"]]["update"] > 0
            assert "grad" in frame["nodes"][n["id"]]
            assert details[n["id"]]["params"]
    assert sum(n["size"] for n in graph["nodes"]) == graph["total"]


def test_values_match_pytorch(start):
    model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    w = start(model, opt)
    x, y = torch.randn(8, 4), torch.randint(0, 2, (8,))
    before = [p.detach().clone() for p in model[0].parameters()]
    expected = model[0](x)
    out = model(x)
    w.store.frames.clear()
    F.cross_entropy(out, y).backward()
    opt.step()
    node = last(w)[0]["nodes"]["0"]
    grads = torch.cat([p.grad.reshape(-1) for p in model[0].parameters()])
    old = torch.cat([p.reshape(-1) for p in before])
    assert node["act"]["mean"] == pytest.approx(expected.mean().item(), abs=1e-6)
    assert node["pgrad"] == pytest.approx(grads.norm().item(), rel=1e-4)
    assert node["update"] == pytest.approx((0.1 * grads.norm() / old.norm()).item(), rel=1e-3)


def test_capture_does_not_change_training(start):
    def run(watched):
        torch.manual_seed(1)
        model = build("cnn")
        opt = torch.optim.Adam(model.parameters())
        if watched:
            w = start(model, opt)
            w.playground(image_shape=(1, 28, 28), preprocess=center)
        x, y = torch.randn(16, 1, 28, 28), torch.arange(16) % 10
        for _ in range(3):
            train_step(model, opt, x, y)
        return torch.cat([p.detach().reshape(-1) for p in model.parameters()])

    assert torch.equal(run(False), run(True))


def test_graph_has_loose_operations_and_skip_edges(start):
    model = build("resnet")
    start_w = start(model.eval())
    with torch.no_grad():
        model(torch.randn(2, 1, 28, 28))
    frame, _, graph = last(start_w)
    nodes = {n["id"]: n for n in graph["nodes"]}
    assert frame["mode"] == "infer"
    assert nodes["3.add"]["inputs"] == ["2", "3.conv2"]
    assert nodes["3.relu#2"]["inputs"] == ["3.add"]


def test_attention_and_loose_parameter(start):
    w = start(build("transformer").eval())
    with torch.no_grad():
        w.model(torch.randn(2, 1, 28, 28))
    _, details, graph = last(w)
    att = details["attention"]["attention"]
    assert (att["n"], att["h"], att["w"]) == (4, 16, 16)
    assert next(n for n in graph["nodes"] if n["id"] == "add")["size"] == 16 * 48


def test_module_called_twice(start):
    class Twice(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Linear(4, 4)

        def forward(self, x):
            return self.f(self.f(x))

    w = start(Twice().eval())
    w.model(torch.randn(2, 4))
    ids = [n["id"] for n in last(w)[2]["nodes"]]
    assert ids == ["input", "f", "f#2", "output"]


def test_model_error_leaves_watcher_usable(start):
    model = nn.Sequential(nn.Linear(4, 2)).eval()
    w = start(model)
    with pytest.raises(RuntimeError):
        model(torch.randn(2, 5))
    model(torch.randn(2, 4))
    assert last(w)[0]["mode"] == "infer"
    assert torch.overrides._get_current_function_mode() is None


def test_alerts(start):
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2)).eval()
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].bias.fill_(-1)
        model[2].bias[0] = float("nan")
    w = start(model)
    model(torch.randn(16, 4))
    nodes = last(w)[0]["nodes"]
    assert nodes["1"]["alerts"][0][0] == "warning"
    assert nodes["2"]["alerts"][0][0] == "critical"


def test_metrics_belong_to_the_right_step(start):
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    w = start(model, opt)
    loss = F.cross_entropy(model(torch.randn(4, 4)), torch.tensor([0, 1, 0, 1]))
    w.log(before=loss)
    loss.backward()
    opt.step()
    w.log(after=float("nan"))
    assert [m[1:] for m in w.store.metrics] == [
        (1, "before", pytest.approx(loss.item())), (1, "after", None)]


def test_pause_step_and_infer_while_paused(start):
    model = build("mlp")
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    w = start(model, opt, labels=range(10))
    w.playground(image_shape=(1, 28, 28), preprocess=center)
    assert post(w, "/api/control", {"paused": True})[0] == 200
    x, y = torch.randn(4, 1, 28, 28), torch.arange(4)
    stop = threading.Event()

    def loop():
        while not stop.is_set():
            train_step(model, opt, x, y)
            time.sleep(0.001)

    t = threading.Thread(target=loop)
    t.start()
    try:
        time.sleep(0.3)
        assert w.step == 1
        post(w, "/api/control", {"step": True})
        time.sleep(0.3)
        assert w.step == 2
        pixels = [0.0] * 784
        pixels[300:310] = [1.0] * 10
        code, res = post(w, "/api/infer", {"pixels": pixels})
        assert code == 200 and res["seq"]
        frame = last(w)[0]
        assert frame["origin"] == "playground" and len(frame["prediction"]) == 10
        assert model.training
        assert post(w, "/api/infer", {"pixels": [1]})[0] == 400
        assert w.step == 2
    finally:
        stop.set()
        post(w, "/api/control", {"paused": False})
        t.join(5)
    assert not t.is_alive()


def test_server_rejects_other_origins(start):
    w = start(nn.Linear(2, 2))
    assert post(w, "/api/control", {}, Origin="http://evil.example")[0] == 403
    assert post(w, "/api/control", {}, Host="evil.example")[0] == 403
    assert post(w, "/api/control", {}, Origin=w.url)[0] == 200


def test_stream_sends_current_state_to_new_client(start):
    w = start(nn.Linear(4, 2).eval())
    w.model(torch.randn(1, 4))
    w.log(a=1)
    with urllib.request.urlopen(w.url + "/api/events", timeout=5) as r:
        seen = set()
        while len(seen) < 4:
            line = r.readline().decode()
            if line.startswith("event:"):
                seen.add(line.split()[1])
    assert seen == {"status", "graph", "metrics", "frame"}


def test_history_respects_memory_limit(start):
    w = start(nn.Linear(4, 2).eval(), max_frames=5)
    for _ in range(12):
        w.model(torch.randn(1, 4))
    assert list(w.store.frames) == [8, 9, 10, 11, 12]


def test_summaries_handle_unusual_tensors():
    for t in (torch.zeros(0, 3), torch.tensor(3), torch.full((2, 3), float("nan")),
              torch.ones(2, 3, dtype=torch.bool), torch.randn(2, 3, 4, 5, 6),
              torch.randn(2, 3, dtype=torch.complex64), torch.randn(2, 5000)):
        json.dumps([summary.stats(t), summary.histogram(t), summary.output_maps(t),
                    summary.thumbnail(t)], allow_nan=False)


def test_close_removes_hooks(start):
    model = build("resnet")
    w = start(model)
    w.close()
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
