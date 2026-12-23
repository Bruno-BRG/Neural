"""Parte comum a todos os frameworks: quadros, passos, controles, alertas e testes."""

import math
import random
import time
import warnings
import weakref
import webbrowser
from collections import deque

import numpy as np

from . import summary
from .remote import Remote
from .server import Server
from .store import Store
from .web import WebBuilder

VANISHING, EXPLODING = 1e-7, 1e2
SATURATING = {"sigmoid": (0.0, 1.0), "tanh": (-1.0, 1.0)}


class Tags:
    """Liga cada tensor ao nó que o criou, sem prender o tensor na memória."""

    def __init__(self):
        self._map = {}

    def set(self, t, node):
        self._map[id(t)] = (weakref.ref(t), node)

    def get(self, t):
        entry = self._map.get(id(t))
        return entry[1] if entry and entry[0]() is t else None

    def sources(self, tensors):
        return list(dict.fromkeys(n for n in map(self.get, tensors) if n))


class Pass:
    """Dados de uma passada pelo modelo."""

    def __init__(self, mode):
        self.mode = mode
        self.tags = Tags()
        self.nodes = {}      # id -> {type, kind, inputs, params, info}
        self.data = {}       # id -> estatísticas leves
        self.details = {}    # id -> imagens e histogramas
        self.calls = {}
        self.scopes = []
        self.open = True
        self.output = None
        self.overhead = self.backward_overhead = 0.0
        self.t_start = self.t_forward = self.t_backward = None
        self.phases = {}
        self.web = WebBuilder()

    def unique(self, name):
        n = self.calls[name] = self.calls.get(name, 0) + 1
        return name if n == 1 else f"{name}#{n}"


class Watcher:
    """Cada framework implementa os métodos marcados com NotImplementedError."""

    note = None  # aviso mostrado na interface

    def __init__(self, model, optimizer=None, *, title=None, labels=None, inputs=None,
                 host="127.0.0.1", port=8765, open_browser=True, max_fps=8,
                 max_frames=300, max_bytes=256 * 2**20, connect=None, key=None):
        self.model, self.optimizer = model, optimizer
        self.labels = [str(x) for x in labels] if labels is not None else None
        self.inputs = [str(x) for x in inputs] if inputs is not None else None
        self.store = Store(title or type(model).__name__, max_frames, max_bytes)
        self.store.note = self.note
        self._interval = 1 / max_fps
        self._last_capture = {"train": -math.inf, "infer": -math.inf}
        self._pass = None       # forward em andamento
        self._pending = None    # treino à espera do otimizador
        self._depth = 0         # chamadas aninhadas do modelo raiz
        self._leaf = 0
        self._busy = False
        self._origin = "model"
        self._origin_info = None
        self._forwarded = False
        self._last_end = None
        self._step_times = deque(maxlen=30)
        self._last_rate = 0.0
        self._last_seq = None
        self._play = None
        if connect:
            self.server, open_browser = Remote(self.store, connect, key), False
        else:
            try:
                self.server = Server(self.store, host, port)
            except OSError:
                self.server = Server(self.store, host, 0)  # porta ocupada
        try:
            self._install()
        except BaseException:
            self.server.stop()
            raise
        print(f"Neural: {self.server.url}", flush=True)
        if open_browser:
            webbrowser.open(self.server.url)

    # ================= cada framework =================
    def _install(self):
        raise NotImplementedError

    def _uninstall(self):
        raise NotImplementedError

    def _sync(self):
        """Espera a GPU terminar. Sem isso, os tempos seriam falsos."""

    def _params(self):
        """{nome: (formato, treinável)}"""
        raise NotImplementedError

    def _param(self, name):
        """Pesos em NumPy."""
        raise NotImplementedError

    def _param_image(self, name, value):
        return summary.param_maps(value)

    def _update(self, name):
        """(soma dos quadrados do peso, do gradiente e da mudança, gradiente em NumPy).

        Gradiente e mudança podem ser None.
        """
        raise NotImplementedError

    def _learning_rate(self):
        raise NotImplementedError

    def _drawing(self, pixels, shape, preprocess):
        """Entrada do modelo, sem o lote, a partir de pixels [altura, largura]."""
        raise NotImplementedError

    def _predict(self, x):
        """Executa o modelo em inferência com uma amostra."""
        raise NotImplementedError

    def _image_size(self, shape):
        """(canais, altura, largura)"""
        return tuple(shape)

    # ================= API pública =================
    @property
    def url(self):
        return self.server.url

    @property
    def step(self):
        return self.store.step

    def log(self, **values):
        """Envia métricas, como `w.log(loss=loss, acc=0.9)`."""
        clean = {}
        for name, value in values.items():
            value = float(value.detach() if hasattr(value, "detach") else value)
            clean[name] = value if math.isfinite(value) else None
        # Antes do otimizador, a métrica pertence ao passo que vai terminar.
        self.store.add_metrics(self.store.step + self._forwarded, clean)

    def playground(self, image_shape=None, preprocess=None, samples=None):
        """Permite testar o modelo na interface.

        image_shape: formato da entrada para desenhar. PyTorch: (C, H, W). Keras: (H, W, C)
                     ou (H, W). Os pixels vão de 0 a 1.
        preprocess:  função aplicada ao desenho antes do modelo.
        samples:     sequência de (entrada, classe), por exemplo o conjunto de teste.
        """
        if image_shape is None and samples is None:
            raise ValueError("Informe image_shape, samples ou os dois.")
        self._play = (image_shape, preprocess, samples)
        self.store.set(playground={
            "image": list(self._image_size(image_shape)) if image_shape else None,
            "samples": len(samples) if samples is not None else 0})
        return self

    def wait(self):
        """Mantém a interface aberta para testes até Ctrl+C."""
        self.store.set(state="finished" if self.store.error is None else "error")
        print(f"Interface aberta em {self.url}. Use Ctrl+C para sair.", flush=True)
        try:
            while not self.server.stopping:
                self._serve_requests()
                with self.store.cond:
                    if not self.store.requests:
                        self.store.cond.wait(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def close(self):
        """Deixa o modelo como antes e para o servidor."""
        self._uninstall()
        if not self.server.stopping:
            self.server.stop()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        if error is None:
            self.store.set(state="finished")
        else:
            self.store.set(state="error", error=f"{kind.__name__}: {error}")

    # ================= forward =================
    def _should_capture(self, mode):
        s = self.store
        if self._origin == "playground" or s.paused or mode == "train" and s.delay:
            return True
        return time.monotonic() - self._last_capture[mode] >= self._interval

    def _begin(self, mode, inputs):
        """Começa um quadro. `inputs`: [(tensor, Array)]"""
        self._last_capture[mode] = time.monotonic()
        rec = self._pass = Pass(mode)
        self._leaf = 0
        self._sync()
        if mode == "train" and self._last_end is not None:
            rec.phases["data"] = (time.perf_counter() - self._last_end) * 1e3
        for i, (t, array) in enumerate(inputs):
            nid = "input" if i == 0 else f"input_{i + 1}"
            self._node(rec, nid, "Entrada", "input", [], array)
            rec.tags.set(t, nid)
        rec.overhead = 0.0
        return rec

    def _end_forward(self, rec, sources, array):
        self._sync()
        rec.t_forward = time.perf_counter()
        rec.phases["forward"] = (rec.t_forward - rec.t_start - rec.overhead) * 1e3
        self._node(rec, "output", "Saída", "output", sources, array)
        rec.output = self._prediction(array, rec.web)
        rec.details["@web"] = ({**rec.web.payload(), "labels": self.labels, "inputs": self.inputs}
                               if rec.web else None)
        rec.t_forward = time.perf_counter()
        if rec.mode == "infer":
            self._publish(rec)
        else:
            self._pending = rec

    def _node(self, rec, nid, kind_name, kind, inputs, array, ms=None, params=(), info="",
              activation=None, web=None):
        """Registra uma camada ou operação. `web`: argumentos extras de WebBuilder.add."""
        rec.nodes[nid] = {"type": kind_name, "kind": kind, "inputs": inputs,
                          "params": list(params), "info": info}
        s, first = array.stats(), array.first()
        alerts = []
        rec.data[nid] = {"shape": array.shape, "act": s, "ms": ms, "alerts": alerts,
                         "bytes": array.nbytes, "thumb": summary.thumbnail(first)}
        rec.details[nid] = {"act": {"maps": summary.output_maps(first),
                                    "hist": summary.histogram(array.flat())}}
        if rec.web is not None:
            try:
                rec.web.add(nid, kind_name, inputs, first, array.size,
                            **(web() if callable(web) else {}))
            except Exception as e:  # um modelo incomum não pode parar o treino por causa da teia
                rec.web = None
                warnings.warn(f"Neural: a teia não está disponível para este modelo ({e!r})")
        activation = (activation or kind_name).lower()
        if s["bad"]:
            alerts.append(["critical", f"{s['bad']} valores NaN ou infinitos na saída"])
        elif activation == "relu":
            dead = array.dead()
            if dead and dead >= 0.5:
                alerts.append(["warning", f"{dead:.0%} das unidades ficaram em zero neste lote"])
        elif activation in SATURATING and s["size"]:
            lo, hi = SATURATING[activation]
            margin = (hi - lo) * 0.02
            sat = array.near(lo + margin, hi - margin)
            if sat >= 0.5:
                alerts.append(["warning", f"{sat:.0%} das ativações estão saturadas"])

    def _mark_backward(self, rec):
        if rec.open and rec.t_backward is None:
            self._sync()
            rec.t_backward = time.perf_counter()

    def _record_grad(self, rec, nid, make_array):
        if not rec.open:
            return
        self._mark_backward(rec)
        now = time.perf_counter()
        array = make_array()
        rec.data[nid]["grad"] = array.stats()
        rec.details[nid]["grad"] = {"maps": summary.output_maps(array.first()),
                                    "hist": summary.histogram(array.flat())}
        rec.backward_overhead += time.perf_counter() - now

    # ================= fim do passo =================
    def _before_optimizer(self, rec, save_weights):
        self._sync()
        now = time.perf_counter()
        if rec.t_backward is not None:
            rec.phases["loss"] = (rec.t_backward - rec.t_forward) * 1e3
            rec.phases["backward"] = (now - rec.t_backward - rec.backward_overhead) * 1e3
        save_weights()
        self._sync()
        rec.t_optimizer = time.perf_counter()

    def _after_optimizer(self, rec):
        self._sync()
        rec.phases["optimizer"] = (time.perf_counter() - rec.t_optimizer) * 1e3

    def _finish_step(self, count=1):
        rec, self._pending = self._pending, None
        self._forwarded = False
        self.store.step += count
        now = time.monotonic()
        self._step_times.append((now, self.store.step))
        if now - self._last_rate > 0.5:
            self._last_rate = now
            (t0, s0), (t1, s1) = self._step_times[0], self._step_times[-1]
            self.store.set(rate=(s1 - s0) / (t1 - t0) if t1 > t0 else None)
        if rec is not None:
            self._collect_params(rec)
            self._publish(rec)
        self._gate()
        self._last_end = time.perf_counter()

    def _collect_params(self, rec):
        info = self._params()
        for nid, node in rec.nodes.items():
            grad_sq = weight_sq = delta_sq = 0.0
            size, seen_grad, seen_delta = 0, False, False
            for name in node["params"]:
                shape, trainable = info[name]
                if not trainable:
                    continue
                w, g, d, grad = self._update(name)
                size += math.prod(shape)
                weight_sq += w
                if g is not None:
                    seen_grad = True
                    grad_sq += g
                    rec.details[nid].setdefault("pgrad", {})[name] = {
                        "maps": self._param_image(name, grad),
                        "hist": summary.histogram(summary.Array(grad).flat())}
                if d is not None:
                    seen_delta = True
                    delta_sq += d
            if not size:
                continue
            data, alerts = rec.data[nid], rec.data[nid]["alerts"]
            if not seen_grad:
                alerts.append(["warning", "Os pesos não receberam gradiente"])
                continue
            if not math.isfinite(grad_sq):
                alerts.append(["critical", "NaN ou infinito no gradiente dos pesos"])
                continue
            rms = math.sqrt(grad_sq / size)
            data["pgrad"] = math.sqrt(grad_sq)
            if seen_delta and weight_sq > 0 and math.isfinite(delta_sq):
                data["update"] = math.sqrt(delta_sq / weight_sq)
            if rms < VANISHING:
                alerts.append(["warning", f"Gradiente quase zero (RMS {rms:.1e})"])
            elif data["pgrad"] > EXPLODING:
                alerts.append(["warning", f"Gradiente muito alto (norma {data['pgrad']:.1e})"])

    def _prediction(self, array, web):
        """Previsão da primeira amostra, só quando o usuário informou as classes."""
        if self.labels and len(self.labels) == 2 and tuple(array.shape[1:]) in ((), (1,)):
            return self._binary(float(array.first().reshape(-1)[0]), web)
        if not self.labels or len(array.shape) != 2 or array.shape[1] != len(self.labels):
            return None
        row = array.first().astype(np.float64)
        if not np.isfinite(row).all():
            return None
        if (row >= 0).all() and abs(row.sum() - 1) < 1e-3:
            prob = row
        elif (row <= 0).all() and abs(np.exp(row).sum() - 1) < 1e-3:
            prob = np.exp(row)
        else:
            prob = np.exp(row - row.max())
            prob /= prob.sum()
        return [[self.labels[i], float(prob[i])] for i in np.argsort(-prob)[:10]]

    def _binary(self, value, web):
        """Um só valor no fim: a chance da segunda classe. Sem sigmoide na rede, é um logit."""
        if not math.isfinite(value):
            return None
        last = web.columns[web.of["output"]].steps if web else []
        if not any(s["type"].lower().startswith("sigmoid") for s in last):
            value = 1 / (1 + math.exp(-min(max(value, -500), 500)))
        value = min(max(value, 0.0), 1.0)
        pair = [[self.labels[1], value], [self.labels[0], 1 - value]]
        return sorted(pair, key=lambda p: -p[1])

    def _publish(self, rec):
        rec.open = False
        info = self._params()
        for nid, node in rec.nodes.items():
            if node["params"]:
                views = rec.details[nid]["params"] = {}
                for name in node["params"]:
                    value = self._param(name)
                    views[name] = {"shape": list(info[name][0]),
                                   "maps": self._param_image(name, value),
                                   "hist": summary.histogram(summary.Array(value).flat())}
        nodes = [{"id": nid, "type": n["type"], "kind": n["kind"], "inputs": n["inputs"],
                  "info": n["info"], "size": sum(math.prod(info[p][0]) for p in n["params"]),
                  "trainable": any(info[p][1] for p in n["params"])}
                 for nid, n in rec.nodes.items()]
        gid = f"{hash(tuple((n['id'], n['type'], *n['inputs']) for n in nodes)) & 0xffffffffffff:x}"
        self.store.add_graph(gid, {
            "nodes": nodes, "total": sum(math.prod(shape) for shape, _ in info.values())})
        frame = {"graph": gid, "mode": rec.mode, "origin": self._origin,
                 "info": self._origin_info, "step": self.store.step, "time": time.time(),
                 "phases": rec.phases, "lr": self._learning_rate(),
                 "prediction": rec.output, "nodes": rec.data}
        self._last_seq = self.store.add_frame(frame, rec.details)

    # ================= controle e testes =================
    def _gate(self):
        """Ponto seguro entre passos: pausa, câmera lenta e pedidos da interface."""
        start = time.monotonic()
        store = self.store
        while not self.server.stopping:
            self._serve_requests()
            with store.cond:
                if store.requests:
                    continue
                if store.paused:
                    if store.allowed > 0:
                        store.allowed -= 1
                        return
                    store.cond.wait(0.5)
                else:
                    left = store.delay - (time.monotonic() - start)
                    if left <= 0:
                        return
                    store.cond.wait(left)

    def _serve_requests(self):
        while True:
            with self.store.cond:
                if not self.store.requests:
                    return
                req = self.store.requests.popleft()
            if req.cancelled:
                continue
            try:
                req.result = self._infer(req.payload)
            except Exception as e:  # o erro vai para a interface; o treino continua
                req.error = f"{type(e).__name__}: {e}"
            finally:
                req.done.set()

    def _infer(self, payload):
        shape, preprocess, samples = self._play
        info = {}
        if "pixels" in payload:
            if shape is None:
                raise ValueError("Este modelo não aceita desenhos.")
            _, h, w = self._image_size(shape)
            pixels = np.asarray(payload["pixels"], dtype=np.float32)
            if pixels.size != h * w or not np.isfinite(pixels).all():
                raise ValueError(f"O desenho deve ter {h}×{w} pixels.")
            x = self._drawing(pixels.clip(0, 1).reshape(h, w), shape, preprocess)
        else:
            if not samples:
                raise ValueError("Não há amostras configuradas.")
            index = payload.get("index")
            index = random.Random().randrange(len(samples)) if index is None else int(index)
            if not 0 <= index < len(samples):
                raise ValueError(f"Use um índice de 0 a {len(samples) - 1}.")
            x, y = samples[index]
            y = int(y)
            known = self.labels and 0 <= y < len(self.labels)
            info = {"index": index, "label": self.labels[y] if known else str(y)}
        self._origin, self._origin_info = "playground", info
        try:
            self._predict(x)
        finally:
            self._origin, self._origin_info = "model", None
        return {"seq": self._last_seq}
