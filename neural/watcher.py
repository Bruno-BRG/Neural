"""Parte comum a todos os frameworks: quadros, passos, controles, alertas e testes."""

import base64
import inspect
import math
import random
import time
import warnings
import weakref
import webbrowser
from collections import deque
from itertools import islice

import numpy as np

from . import anything, summary
from .remote import Remote
from .server import Server
from .store import Store
from .web import WebBuilder

VANISHING, EXPLODING = 1e-7, 1e2
WINDOW_ROWS, WINDOW_VALUES = 256, 200_000  # maior janela que a tela aceita
SATURATING = {"sigmoid": (0.0, 1.0), "tanh": (-1.0, 1.0)}


class Stopped(BaseException):
    """A tela pediu para parar. Como KeyboardInterrupt, passa por um `except Exception`."""


def open_server(store, host, port, connect, key):
    if connect:
        return Remote(store, connect, key)
    try:
        return Server(store, host, port)
    except OSError:
        return Server(store, host, 0)  # porta ocupada


class Scale:
    """Uma saída que é um número, como {"BIS": [0, 40, 60, 80, 100]}. `labels` são os nomes das faixas."""

    def __init__(self, scale, labels):
        if not isinstance(scale, dict) or len(scale) != 1:
            raise ValueError('scale: use {"nome": [mínimo, ..., máximo]}.')
        (name, limits), = scale.items()
        self.name, self.limits = str(name), [float(v) for v in limits]
        if len(self.limits) < 2 or not all(map(math.isfinite, self.limits)) or any(
                a >= b for a, b in zip(self.limits, self.limits[1:])):
            raise ValueError("scale: use pelo menos dois limites, em ordem crescente.")
        if labels and len(labels) != len(self.limits) - 1:
            raise ValueError(f"labels: a escala tem {len(self.limits) - 1} faixas.")

    def band(self, value):
        """Número da faixa. Um limite pertence à faixa de cima."""
        return sum(value >= limit for limit in self.limits[1:-1])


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
        self.output = self.members = self.answer = None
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
    classic = False  # um modelo sem camadas de verdade: a tela tem outras etapas e o mapa

    def __init__(self, model, optimizer=None, *, title=None, labels=None, inputs=None, scale=None,
                 answer=None, host="127.0.0.1", port=8765, open_browser=True, max_fps=8,
                 max_frames=300, max_bytes=256 * 2**20, connect=None, key=None, shared=None):
        self.model, self.optimizer = model, optimizer
        self.labels = [str(x) for x in labels] if labels is not None else None
        self.inputs = [str(x) for x in inputs] if inputs is not None else None
        self.scale = Scale(scale, self.labels) if scale is not None else None
        self.answer = answer
        self._shared = shared is not None  # shared: (store, server) de neural.studio
        self.store = shared[0] if shared else Store(title or type(model).__name__, max_frames, max_bytes)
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
        self._play = self._runner = self._reader = self._template = None
        self._clock = None      # começo da primeira época
        self._waited = 0.0      # tempo em pausa, fora da estimativa
        self._last_notice = 0.0
        self.server = shared[1] if shared else open_server(self.store, host, port, connect, key)
        try:
            self._install()
        except BaseException:
            if not shared:
                self.server.stop()
            raise
        if shared:
            return
        print(f"Neural: {self.server.url}", flush=True)
        if open_browser and not connect:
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

    def _set_learning_rate(self, value):
        raise NotImplementedError

    def _drawing(self, pixels, shape, preprocess):
        """Entrada do modelo, sem o lote, a partir de pixels [altura, largura]."""
        raise NotImplementedError

    def _predict(self, x):
        """Executa o modelo em inferência com uma amostra."""
        raise NotImplementedError

    def _numpy(self, x):
        """Uma amostra em NumPy."""
        return np.asarray(x)

    def _is_tensor(self, x):
        raise NotImplementedError

    def _plain(self, x):
        """Um tensor inteiro em NumPy, com o tipo original, ou None se `x` não é um tensor."""
        raise NotImplementedError

    def _answers(self, output):
        """[Array] de cada tensor da saída."""
        raise NotImplementedError

    def _spec(self, x):
        """(formato, tipo NumPy, função que cria um igual), ou None se `x` não é feito de números."""
        a = self._plain(x)
        if a is None:
            if not (isinstance(x, (np.ndarray, np.generic, bool, int, float, complex)) or anything.numbers(x)):
                return None
            a = np.asarray(x)
        if a.dtype.kind not in "biufc":
            return None
        return a.shape, a.dtype, (lambda v: v) if a.shape or isinstance(x, np.ndarray) else (lambda v: v.item())

    def _look(self, batched):
        """Leitor de tensores para `anything.describe`. `batched`: mostra a primeira amostra."""
        def read(t):
            a = self._plain(t)
            first = a[0] if batched and a.ndim >= 2 and len(a) else a
            return a.shape, str(getattr(t, "dtype", a.dtype)).replace("torch.", "").replace("<dtype: '", "").replace("'>", ""), first
        return read

    def _members(self):
        """{nome: Array} com a resposta de cada rede, em um modelo de `neural.team`."""
        return {}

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

    def epochs(self, count):
        """Use no lugar de `range`: vai de 1 a `count` e mostra a época na interface."""
        self._clock, self._waited = time.monotonic(), 0.0
        for epoch in range(1, count + 1):
            self._advance(phase="train", epoch=epoch, epochs=count, batch=0, batches=None)
            yield epoch

    def batches(self, data, phase="train"):
        """Percorre os lotes e mostra o avanço. `phase`: "train" ou "test"."""
        if phase not in ("train", "test"):
            raise ValueError('phase: use "train" ou "test".')
        total = len(data) if hasattr(data, "__len__") else None
        self._advance(phase=phase, batch=0, batches=total)
        for i, item in enumerate(data, 1):
            self._advance(batch=i)
            yield item

    def _advance(self, **values):
        if self.store.halt:
            raise Stopped
        p = {**(self.store.progress or {}), **values}
        p["eta"], now = None, time.monotonic()
        if p.get("epochs") and self._clock is not None:
            part = p["batch"] / p["batches"] if p.get("batches") else 0
            done = (p["epoch"] - 1 + (1 if p["phase"] == "test" else part)) / p["epochs"]
            spent = now - self._clock - self._waited
            if done > 0 and spent > 2:
                p["eta"] = round(spent * (1 - done) / done)
        with self.store.cond:
            self.store.progress = p
            if "phase" in values or now - self._last_notice > 0.1:
                self._last_notice = now
                self.store.cond.notify_all()

    def playground(self, image_shape=None, preprocess=None, samples=None, window=None,
                   read=None, predict=None):
        """Permite testar o modelo na interface.

        image_shape: formato da entrada para desenhar. PyTorch: (C, H, W). Keras: (H, W, C)
                     ou (H, W). Os pixels vão de 0 a 1.
        preprocess:  função aplicada ao desenho antes do modelo.
        samples:     sequência de (entrada, resposta certa) ou só de entradas, por exemplo o conjunto
                     de teste. A entrada pode ser de qualquer tipo: tensor, texto, dicionário ou
                     tupla. A tela aceita outra entrada com a mesma estrutura. Com sinais
                     [canais, tempo], a tela também aceita uma janela sua e muda a entrada. Com
                     `scale`, no lugar da classe vai o valor correto.
        window:      função aplicada à janela da pessoa, [canais, tempo] em NumPy, antes do modelo.
                     Use para filtrar e ajustar a escala como no treino.
        read:        função (conteúdo, nome), ou só (conteúdo), que transforma o que a pessoa envia em uma entrada, sem
                     o lote. O conteúdo é str, com nome None, se ela escreveu; é bytes se ela abriu
                     um arquivo. Aceita qualquer formato.
        predict:     função que recebe uma amostra e chama o modelo. Use se ele não recebe um lote,
                     ou se a chamada é diferente.
        """
        if image_shape is None and samples is None and read is None:
            raise ValueError("Informe image_shape, samples ou read.")
        if samples is not None and not (hasattr(samples, "__len__") and hasattr(samples, "__getitem__")):
            samples = list(islice(samples, 1000))  # um gerador
        self._play = (image_shape, preprocess, samples, window)
        self._reader, self._runner = read, predict
        has = samples is not None and len(samples) > 0
        self._template = self._pair(samples[0])[0] if has else None
        self._window = self._window_of(self._template) if has else None
        free = None
        # Um sinal tem a área de janela, que também aplica `window`.
        if self._template is not None and self._window is None or read is not None:
            free = {"hint": anything.hint(self._template, self._spec) if read is None else "",
                    "text": isinstance(self._template, str), "copy": read is None}
        self.store.set(playground={
            "image": list(self._image_size(image_shape)) if image_shape else None,
            "samples": len(samples) if samples is not None else 0,
            "free": free, "labels": self.labels, "scale": self.scale and self.scale.name, "window": self._window and {
                "channels": self._window[1], "length": self._window[0][1],
                "prepare": window is not None}})
        return self

    @staticmethod
    def _pair(item):
        """(entrada, resposta certa). Um item que não é um par é só a entrada."""
        return item if isinstance(item, (tuple, list)) and len(item) == 2 else (item, None)

    def _window_of(self, sample):
        """((canais, tempo), nomes dos canais, formato da amostra), ou None se ela não é um sinal."""
        if self._spec(sample) is None:
            return None
        full = self._numpy(sample).shape
        shape = tuple(d for d in full if d != 1)
        if len(shape) == 1 and self.inputs is not None and len(self.inputs) == 1:  # um só canal
            shape = (1, *shape)
        if len(shape) != 2 or shape[0] > WINDOW_ROWS or math.prod(shape) > WINDOW_VALUES:
            return None
        named = self.inputs is not None and len(self.inputs) == shape[0]
        if not named and shape[1] < 4 * shape[0]:  # parece uma imagem
            return None
        return shape, self.inputs if named else [f"Canal {i + 1}" for i in range(shape[0])], full

    def wait(self):
        """Mantém a interface aberta para testes até Ctrl+C."""
        if self._shared:  # quem espera é o centro de controle
            return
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
        if not self._shared and not self.server.stopping:
            self.server.stop()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        if self._shared:  # o centro de controle registra o fim
            return
        if error is None:
            self.store.set(state="finished", progress=self.store.progress and {
                **self.store.progress, "phase": "done", "eta": None})
        else:
            self.store.set(state="error", error=f"{kind.__name__}: {error}")

    # ================= forward =================
    def _should_capture(self, mode):
        s = self.store
        if self._origin == "playground" or s.paused or mode == "train" and s.delay:
            return True
        return time.perf_counter() - self._last_capture[mode] >= self._interval

    def _begin(self, mode, inputs):
        """Começa um quadro. `inputs`: [(tensor, Array)]"""
        self._last_capture[mode] = time.perf_counter()  # no Windows, monotonic anda de 15 em 15 ms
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

    def _end_forward(self, rec, sources, array, members=None, output=None):
        self._sync()
        rec.t_forward = time.perf_counter()
        rec.phases["forward"] = (rec.t_forward - rec.t_start - rec.overhead) * 1e3
        if array is None:  # a resposta não tem números: um texto, por exemplo
            array, sources = summary.Opaque(), []
        # Sem origem conhecida (o cálculo passou pelo NumPy, por exemplo), liga à última etapa.
        sources = sources or list(rec.nodes)[-1:]
        self._node(rec, "output", "Saída", "output", sources, array)
        rec.output = self._prediction(array, rec.web)
        if rec.mode == "infer":
            others = self._answers(output)[1:] if rec.output is None and (self.labels or self.scale) else []
            rec.output = next((p for a in others if (p := self._prediction(a, None))), rec.output)
            rec.answer = self._describe(output)
        rec.members = [[name, p] for name, a in (members or {}).items()
                       if (p := self._prediction(a, None))] or None
        rec.details["@web"] = ({**rec.web.payload(), "labels": self.labels, "inputs": self.inputs}
                               if rec.web else None)
        rec.t_forward = time.perf_counter()
        if rec.mode == "infer":
            self._publish(rec)
        else:
            self._pending = rec

    def _describe(self, output):
        """A resposta inteira, de qualquer tipo, pronta para a tela."""
        self._depth += 1  # `answer` pode usar o modelo
        try:
            shown = output if self.answer is None else self.answer(output)
            return anything.describe(shown, self._is_tensor, self._look(self.answer is None))
        except Exception as e:
            if self.answer is None:
                return None
            return [{"name": "answer", "kind": "text", "text": f"{type(e).__name__}: {e}"}]
        finally:
            self._depth -= 1

    def _node(self, rec, nid, kind_name, kind, inputs, array, ms=None, params=(), info="",
              activation=None, web=None):
        """Registra uma camada ou operação. `web`: argumentos extras de WebBuilder.add."""
        rec.nodes[nid] = {"type": kind_name, "kind": kind, "inputs": inputs,
                          "params": list(params), "info": info}
        try:
            s, first = array.stats(), array.first()
        except Exception as e:  # um tipo de tensor que não sabemos ler não pode parar o treino
            warnings.warn(f"Neural: não foi possível mostrar {nid} ({e!r})")
            array = summary.Opaque(array.shape)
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
        """Previsão da primeira amostra, só quando o usuário informou as classes ou a escala."""
        if self.scale is not None:
            if tuple(array.shape[1:]) not in ((), (1,)):
                return None
            return self._measure(float(array.first().reshape(-1)[0]))
        if self.labels and len(self.labels) == 2 and tuple(array.shape[1:]) in ((), (1,)):
            return self._binary(float(array.first().reshape(-1)[0]), web)
        if not self.labels or len(array.shape) not in (1, 2) or array.shape[-1] != len(self.labels):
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

    def _measure(self, value):
        """Um valor na escala, com o nome da faixa."""
        if not math.isfinite(value):
            return None
        s = self.scale
        return {"name": s.name, "value": value, "limits": s.limits, "labels": self.labels,
                "label": self.labels[s.band(value)] if self.labels else None}

    def _binary(self, value, web):
        """Um só valor no fim: a chance da segunda classe. Sem sigmoide na rede, é um logit."""
        if not math.isfinite(value):
            return None
        ready = getattr(self.model, "probability", None)  # neural.team sabe a resposta
        if ready is None:
            last = web.columns[web.of["output"]].steps if web else []
            ready = any(s["type"].lower().startswith("sigmoid") for s in last)
        if not ready:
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
                 "info": self._origin_info, "step": self.store.step,
                 "round": self.store.round, "epoch": (self.store.progress or {}).get("epoch"), "time": time.time(),
                 "phases": rec.phases, "lr": self._learning_rate(),
                 "prediction": rec.output, "members": rec.members, "answer": rec.answer, "nodes": rec.data}
        if self.classic:
            frame["classic"] = True
        self._last_seq = self.store.add_frame(frame, rec.details)

    # ================= controle e testes =================
    def _gate(self):
        """Ponto seguro entre passos: pausa, câmera lenta e pedidos da interface."""
        start = time.monotonic()
        store = self.store
        try:
            while not self.server.stopping:
                self._serve_requests()
                with store.cond:
                    if store.halt:
                        raise Stopped
                    if store.tuned:
                        tuned, store.tuned = store.tuned, {}
                        if "lr" in tuned:
                            self._set_learning_rate(tuned["lr"])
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
        finally:
            self._waited += time.monotonic() - start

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
        if self._play is None:
            raise ValueError("O modelo ainda não está pronto para testes.")
        shape, preprocess, samples, _ = self._play
        info = {}
        if "pixels" in payload:
            if shape is None:
                raise ValueError("Este modelo não aceita desenhos.")
            _, h, w = self._image_size(shape)
            pixels = np.asarray(payload["pixels"], dtype=np.float32)
            if pixels.size != h * w or not np.isfinite(pixels).all():
                raise ValueError(f"O desenho deve ter {h}×{w} pixels.")
            x = self._drawing(pixels.clip(0, 1).reshape(h, w), shape, preprocess)
        elif "window" in payload:
            x, info = self._own_window(payload), {"own": True}
            y = payload.get("label")
            if y is not None:
                info["label"] = self._label(self._class(y))
        elif "text" in payload or "file" in payload:
            x, info = self._own_input(payload), {"own": True}
        else:
            index = self._choose(samples, payload)
            x, y = self._pair(samples[index])
            info = {"index": index, **self._expected(y)}
        if payload.get("export") == "text":
            return {"text": anything.dump(x, self._plain)}
        if payload.get("export"):  # a tela baixa a janela, sem executar o modelo
            return {"window": self._as_window(x).tolist()}
        if payload.get("edit"):
            x, info["edited"] = self._edit(x, payload["edit"]), True
        if isinstance(x, str):
            info["input"] = anything.cut(x, 1000)
        self._origin, self._origin_info = "playground", info
        seq = self._last_seq
        try:
            self._predict(x)
        finally:
            self._origin, self._origin_info = "model", None
        if self._last_seq == seq:
            raise ValueError("A função `predict` não chamou o modelo.")
        return {"seq": self._last_seq}

    def _number(self, y):
        """A resposta certa como um número, ou None se ela é outra coisa."""
        if isinstance(y, str) or y is None:
            return None
        try:
            return float(y)
        except (TypeError, ValueError, RuntimeError):
            return None

    def _expected(self, y):
        """A resposta certa de uma amostra: uma classe, um valor na escala ou qualquer outra coisa."""
        if y is None:
            return {}
        value = self._number(y)
        if value is not None and self.scale is not None:
            return {"target": value, **({"label": self.labels[self.scale.band(value)]} if self.labels else {})}
        if value is not None and value == int(value) and (self.labels or isinstance(y, (int, np.integer))):
            return {"label": self._label(int(value))}
        if isinstance(y, str) and self.labels and y in self.labels:
            return {"label": y}
        return {"expected": anything.brief(y, self._is_tensor, self._look(False))}

    def _own_input(self, payload):
        """O que a pessoa escreveu ou o arquivo que ela abriu, como uma entrada do modelo."""
        if not (self.store.playground or {}).get("free"):
            raise ValueError("Este modelo não aceita outras entradas. Use samples ou read em w.playground.")
        file = payload.get("file")
        if file is not None:
            try:
                name, content = str(file["name"]), base64.b64decode(file["data"], validate=True)
            except (KeyError, TypeError, ValueError):
                raise ValueError("Arquivo inválido.") from None
        else:
            name, content = None, str(payload["text"])
        if self._reader is not None:
            try:  # `read=ler` com um só argumento também serve
                inspect.signature(self._reader).bind(content, name)
            except (TypeError, ValueError):
                return self._reader(content)
            return self._reader(content, name)
        if name is not None:
            text = isinstance(self._template, str) and name.lower().endswith((".txt", ".md", ".csv", ".json"))
            value = content.decode("utf-8") if text else anything.load(content, name)
        else:
            value = content if isinstance(self._template, str) else anything.parse(content)
        return anything.fit(value, self._template, self._spec)

    def _label(self, y):
        return self.labels[y] if self.labels and 0 <= y < len(self.labels) else str(y)

    def _class(self, value):
        if not self.labels or not isinstance(value, int) or not 0 <= value < len(self.labels):
            raise ValueError("Escolha uma das classes.")
        return value

    def _choose(self, samples, payload):
        """Índice da amostra pedida: um número, uma classe ou qualquer uma."""
        if samples is None or not len(samples):
            raise ValueError("Não há amostras configuradas.")
        count, index = len(samples), payload.get("index")
        if index is not None:
            if not isinstance(index, int) or not 0 <= index < count:
                raise ValueError(f"Use um índice de 0 a {count - 1}.")
            return index
        pick = random.Random()
        if payload.get("label") is None:
            return pick.randrange(count)
        label = self._class(payload["label"])
        # Ler uma amostra pode ser lento (arquivos em disco): há um limite de tentativas.
        for i in pick.sample(range(count), min(count, 2000)):
            y = self._pair(samples[i])[1]
            value = self._number(y)
            if value is None:
                found = y == self.labels[label] if isinstance(y, str) else False
            else:
                found = (int(value) if self.scale is None else self.scale.band(value)) == label
            if found:
                return i
        raise ValueError(f"Não achei uma amostra da classe {self._label(label)}.")

    def _own_window(self, payload):
        if self._window is None:
            raise ValueError("Este modelo não aceita janelas de sinal.")
        (rows, length), _, full = self._window
        try:
            x = np.asarray(payload["window"], dtype=np.float32)
        except (TypeError, ValueError):
            raise ValueError("A janela deve ter só números, e o mesmo tamanho em todos os canais.") from None
        if x.shape != (rows, length) or not np.isfinite(x).all():
            raise ValueError(f"A janela deve ter {rows} {'canal' if rows == 1 else 'canais'} "
                             f"e {length} valores em cada um.")
        if self._play[3] is not None and not payload.get("ready"):  # ready: já está como no treino
            x = np.asarray(self._play[3](x), dtype=np.float32)
            if x.shape != (rows, length) or not np.isfinite(x).all():
                raise ValueError("A função `window` do programa devolveu uma janela que não serve.")
        return x.reshape(full)

    def _as_window(self, x):
        if self._window is None:
            raise ValueError("Este modelo não aceita janelas de sinal.")
        return np.array(self._numpy(x), dtype=np.float32).reshape(self._window[0])

    def _edit(self, x, edit):
        """Muda uma janela: volume, ruído, deslocamento no tempo e canais desligados."""
        x = self._as_window(x)
        try:
            gain, noise = float(edit.get("gain", 1)), float(edit.get("noise", 0))
            shift = int(edit.get("shift", 0))
            off = [int(i) for i in edit.get("off", [])]
        except (AttributeError, TypeError, ValueError, OverflowError):
            raise ValueError("Mudança inválida.") from None
        if not (0 <= gain <= 100 and 0 <= noise <= 100 and all(0 <= i < len(x) for i in off)):
            raise ValueError("Mudança inválida.")
        std = float(x.std())
        if shift:
            shift = max(-x.shape[1], min(shift, x.shape[1]))
            moved = np.zeros_like(x)
            if shift > 0:
                moved[:, shift:] = x[:, :-shift]
            else:
                moved[:, :shift] = x[:, -shift:]
            x = moved
        x = x * gain
        if noise:  # sempre o mesmo ruído: só a força dele muda entre dois testes
            x = x + np.random.default_rng(0).normal(0, noise * std, x.shape)
        x[off] = 0
        return x.astype(np.float32).reshape(self._window[2])
