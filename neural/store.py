"""Estado compartilhado entre o treino e a interface. Não depende do framework."""

import json
import threading
import time
from collections import OrderedDict, deque


class Store:
    missing = "Este quadro já saiu da memória."  # resposta quando não há o detalhe pedido
    closed = False

    def __init__(self, title, max_frames=300, max_bytes=256 * 2**20):
        self.cond = threading.Condition()
        self.title = title
        self.graphs = {}
        self.frames = OrderedDict()   # seq -> (json leve, {nó: json detalhado}, bytes)
        self.metrics = deque(maxlen=20_000)  # (seq, passo, nome, valor)
        self.max_frames, self.max_bytes = max_frames, max_bytes
        self._bytes = 0
        self._frame_seq = 0
        self._metric_seq = 0
        self.playground = None
        self.note = None
        # Controles, alterados pela interface.
        self.paused = False
        self.delay = 0.0
        self.allowed = 0
        self.state = "waiting"
        self.error = None
        self.step = 0
        self.rate = None
        self.requests = deque()

    # ---------- escrita ----------
    def add_graph(self, gid, graph):
        with self.cond:
            if gid not in self.graphs:
                self.graphs[gid] = json.dumps({**graph, "id": gid})
                self.cond.notify_all()

    def add_frame(self, frame, details):
        with self.cond:
            self._frame_seq += 1
            seq = frame["seq"] = self._frame_seq
        light = json.dumps(frame, allow_nan=False)
        details = {k: json.dumps(v, allow_nan=False) for k, v in details.items()}
        size = len(light) + sum(map(len, details.values()))
        with self.cond:
            self.frames[seq] = (light, details, size)
            self._bytes += size
            while len(self.frames) > 1 and (
                    len(self.frames) > self.max_frames or self._bytes > self.max_bytes):
                _, (_, _, old) = self.frames.popitem(last=False)
                self._bytes -= old
            self.cond.notify_all()
        return seq

    def add_metrics(self, step, values):
        with self.cond:
            for name, value in values.items():
                self._metric_seq += 1
                self.metrics.append((self._metric_seq, step, name, value))
            self.cond.notify_all()

    def set(self, **values):
        with self.cond:
            for k, v in values.items():
                setattr(self, k, v)
            self.cond.notify_all()

    def control(self, body):
        """Pausa, câmera lenta e avanço de um passo. ValueError se o atraso não for um número."""
        delay = None
        if "delay" in body:
            try:
                delay = min(max(float(body["delay"]), 0.0), 60.0)
            except (TypeError, ValueError):
                raise ValueError("atraso inválido") from None
        with self.cond:
            if "paused" in body:
                self.paused = bool(body["paused"])
                self.allowed = 0
            if delay is not None:
                self.delay = delay
            if body.get("step"):
                self.paused = True
                self.allowed += 1
            self.cond.notify_all()
            return self.status()

    def ask(self, request):
        """Pede uma inferência à thread do modelo."""
        with self.cond:
            self.requests.append(request)
            self.cond.notify_all()

    # ---------- leitura ----------
    def status(self):
        return {"title": self.title, "state": self.state, "error": self.error,
                "paused": self.paused, "delay": self.delay, "step": self.step,
                "rate": self.rate, "playground": self.playground, "note": self.note,
                "oldest": next(iter(self.frames), 0)}

    def stream(self, stopped, extra=None):
        """Gera as novidades para um cliente. Junta o que chegou desde o último envio.

        extra: campos a mais no estado, só para este cliente.
        """
        sent_graphs, frame_seq, metric_seq, last_status = set(), 0, 0, None
        beat = time.monotonic()
        while not stopped():
            out = []
            with self.cond:
                status = json.dumps({**self.status(), **(extra or {})})
                if status != last_status:
                    out.append(("status", status))
                    last_status = status
                for gid, graph in self.graphs.items():
                    if gid not in sent_graphs:
                        sent_graphs.add(gid)
                        out.append(("graph", graph))
                if self._metric_seq > metric_seq:
                    new = []
                    for m in reversed(self.metrics):
                        if m[0] <= metric_seq:
                            break
                        new.append(m[1:])
                    metric_seq = self._metric_seq
                    out.append(("metrics", json.dumps(new[::-1])))
                if self._frame_seq > frame_seq:
                    new = []
                    for seq in reversed(self.frames):
                        if seq <= frame_seq:
                            break
                        new.append(seq)
                    if new:
                        frame_seq = new[0]
                        for seq in reversed(new):
                            out.append(("frame", self.frames[seq][0]))
                if not out:
                    self.cond.wait(1.0)
            if out:
                beat = time.monotonic()
                yield out
                time.sleep(0.05)
            elif time.monotonic() - beat > 10:
                beat = time.monotonic()
                yield []  # mantém a conexão viva

    def detail(self, seq, node):
        with self.cond:
            entry = self.frames.get(seq)
            return entry and entry[1].get(node)
