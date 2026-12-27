"""Centro de controle: a tela inicia, para e refaz o treino, com os parâmetros que a pessoa escolher."""

import gc
import math
import time
import traceback
import webbrowser

from . import knobs
from .store import Store
from .watcher import Stopped, open_server


class Params:
    """Valores atuais dos parâmetros: `p.lr` já traz uma mudança feita na tela."""

    def __init__(self, store, options=None):
        object.__setattr__(self, "_store", store)
        object.__setattr__(self, "_options", options or {})

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"Parâmetro desconhecido: {name}") from None

    def __setattr__(self, name, value):
        raise AttributeError("Os parâmetros mudam pela tela.")

    def __getitem__(self, name):
        value = self._store.params[name]
        return self._options.get(name, {}).get(value, value)  # a tela só conhece o texto da opção

    def __repr__(self):
        return ", ".join(f"{k}={v}" for k, v in self._store.params.items())


class Studio:
    def __init__(self, train, params, *, title=None, labels=None, inputs=None, scale=None, answer=None,
                 goal=None, start=False, host="127.0.0.1", port=8765, open_browser=True, max_fps=8,
                 max_frames=300, max_bytes=256 * 2**20, connect=None, key=None):
        self.train = train
        self.store = store = Store(title or "Neural", max_frames, max_bytes)
        store.knobs = knobs.describe(params)
        self.choices = knobs.choices(params)
        store.params = {k["name"]: k["default"] for k in store.knobs}
        store.goal, store.round = goal, 0
        store.progress = {"phase": "ready"}
        if start:
            store.order = dict(store.params)
        self.options = {"labels": labels, "inputs": inputs, "scale": scale, "answer": answer,
                        "max_fps": max_fps}
        self.watcher = None
        self.server = open_server(store, host, port, connect, key)
        print(f"Neural: {self.server.url}", flush=True)
        if open_browser and not connect:
            webbrowser.open(self.server.url)

    @property
    def url(self):
        return self.server.url

    def run(self):
        """Espera os pedidos da tela até Ctrl+C."""
        store = self.store
        print("Abra o endereço acima e controle o treino por lá. Use Ctrl+C para sair.", flush=True)
        try:
            while not self.server.stopping:
                if self.watcher is not None:
                    self.watcher._serve_requests()
                with store.cond:
                    if store.order is None:
                        if not store.requests or self.watcher is None:
                            store.cond.wait(0.5)
                        continue
                    order, store.order, store.halt = store.order, None, False
                self._round(order)
        except KeyboardInterrupt:
            print("Encerrado.", flush=True)
        finally:
            self.close()

    def close(self):
        self._drop()
        if not self.server.stopping:
            self.server.stop()

    def _drop(self):
        if self.watcher is not None:
            self.watcher._uninstall()
            self.watcher = None

    def _watch(self, model, optimizer=None, **options):
        from . import backend
        self._drop()
        self.watcher = backend(model)(model, optimizer, shared=(self.store, self.server),
                                      **{**self.options, **options})
        return self.watcher

    def _size(self):
        """Quantidade de pesos do modelo, para comparar os treinos."""
        info = self.watcher._params() if self.watcher else {}
        return sum(math.prod(shape) for shape, _ in info.values()) or None

    def _round(self, params):
        """Um treino, do começo ao fim. Um erro nele não derruba o centro de controle."""
        store = self.store
        self._drop()
        gc.collect()  # o modelo anterior libera a memória antes do novo
        with store.cond:
            store.round += 1
            store.step, store.rate, store.error = 0, None, None
            store.params, store.playground, store.tuned = params, None, {}
            store.paused, store.allowed, store.state = False, 0, "running"
            store.progress = {"phase": "prepare"}
            store.rounds = [*store.rounds, {"n": store.round, "state": "running", "params": params,
                                            "results": {}, "seconds": None,
                                            "size": None}][-knobs.MAX_ROUNDS:]
            store.cond.notify_all()
        print(f"Treino {store.round}: {Params(store)}", flush=True)
        start, state, error = time.monotonic(), "finished", None
        try:
            self.train(Params(store, self.choices), self._watch)
        except Stopped:
            state = "stopped"
        except KeyboardInterrupt:
            state = "stopped"
            raise
        except Exception as e:
            state, error = "error", f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            with store.cond:
                results = {m[2]: m[3] for m in store.metrics if m[4] == store.round}
                store.state, store.error = state, error
                store.progress = {**store.progress, "phase": {"finished": "done"}.get(state, state),
                                  "eta": None}
                store.rounds = [*store.rounds[:-1], {
                    "n": store.round, "state": state, "params": store.params, "results": results,
                    "seconds": time.monotonic() - start, "size": self._size()}]
                store.cond.notify_all()
        print(f"Treino {store.round}: " + {"finished": "concluído.", "stopped": "parado.",
                                           "error": "parou com erro."}[state], flush=True)
