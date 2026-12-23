import json

import pytest

import neural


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


def last(w):
    light, details, _ = next(reversed(w.store.frames.values()))
    frame = json.loads(light)
    return frame, {k: json.loads(v) for k, v in details.items()}, json.loads(
        w.store.graphs[frame["graph"]])


def web_of(w):
    web = last(w)[1]["@web"]
    return {c["id"]: c for c in web["columns"]}, {(x["from"], x["to"]): x for x in web["links"]}
