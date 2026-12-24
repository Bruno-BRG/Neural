"""Liga um treino a um site Neural. Só faz pedidos de saída: funciona no Google Colab.

Uma thread envia as novidades e outra espera os comandos da tela. O treino nunca espera a rede.
"""

import atexit
import gzip
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from urllib.parse import urlparse

from .server import LOCAL, Request

EVERY = 1.0               # segundos entre dois envios
IDLE = 10.0               # sem novidades, avisa que está vivo
CHUNK = 6 * 2**20         # texto máximo de detalhes em um envio
AGENT = "neural-watch/0.1"


class Refused(Exception):
    """O site respondeu que não aceita este treino. Tentar de novo não resolve."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):  # a chave não pode ir para outro endereço
        return None


class Remote:
    """Tem a mesma forma de Server: url, stopping e stop()."""

    def __init__(self, store, site, key=None):
        self.store, self.site = store, site.rstrip("/")
        self._key = (key or os.environ.get("NEURAL_KEY") or "").strip()
        parts = urlparse(self.site)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("connect: use o endereço completo do site, com https://")
        if parts.scheme == "http" and parts.hostname not in LOCAL:
            raise ValueError("connect: use https://. Com http://, a chave iria sem proteção.")
        if not self._key:
            raise ValueError("Informe key=... com a chave da sua conta no site.")
        self._open = urllib.request.build_opener(_NoRedirect).open
        self.stopping = False
        self._rev = self._after = 0       # último comando aplicado
        self._graphs, self._metric, self._frame = set(), 0, 0
        self._pending = OrderedDict()     # id do comando -> pedido de inferência
        self._wanted = []                 # detalhes pedidos pela tela
        self._status = None
        self._final = False
        self._lock = threading.Lock()     # um envio por vez
        try:
            run = self._call("/api/push", {"title": store.title})
        except Refused as e:
            raise ValueError(f"O site não aceitou a conexão: {e}") from None
        except OSError as e:
            raise ConnectionError(f"Não foi possível conectar a {self.site}: {e}") from None
        self._path, self.url = f"/api/push/{run['id']}", f"{self.site}/r/{run['id']}/"
        self._threads = [threading.Thread(target=t, daemon=True, name=f"neural-{t.__name__}")
                         for t in (self._send_loop, self._listen_loop)]
        for t in self._threads:
            t.start()
        atexit.register(self.stop)

    # ---------- rede ----------
    def _call(self, path, body=None, timeout=30):
        data = None if body is None else gzip.compress(json.dumps(body).encode(), 5)
        headers = {"Authorization": f"Bearer {self._key}", "User-Agent": AGENT}
        if data is not None:
            headers |= {"Content-Type": "application/json", "Content-Encoding": "gzip"}
        req = urllib.request.Request(self.site + path, data, headers)
        try:
            with self._open(req, timeout=timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            if e.code >= 500 or e.code in (408, 429):
                raise  # é um OSError: tenta de novo
            try:
                text = json.loads(e.read())["error"]
            except (ValueError, KeyError, TypeError):  # um proxy, com o site desligado
                raise OSError(f"resposta {e.code} sem o site Neural neste endereço") from None
            raise Refused(text) from None
        except ValueError:
            raise Refused("o endereço não é de um site Neural.") from None
        except urllib.error.URLError:
            raise
        except Exception as e:  # conexão cortada no meio (http.client)
            raise OSError(str(e) or type(e).__name__) from None

    # ---------- envio ----------
    def _news(self):
        """Novidades desde o último envio e a função que confirma a entrega."""
        store = self.store
        with store.cond:
            status = {k: getattr(store, k) for k in (
                "title", "state", "error", "step", "rate", "playground", "note", "paused", "delay",
                "progress", "knobs", "params", "goal", "round", "rounds")}
            status["rev"] = self._rev
            graphs = {g: v for g, v in store.graphs.items() if g not in self._graphs}
            metrics, metric = [], store._metric_seq
            for m in reversed(store.metrics):
                if m[0] <= self._metric:
                    break
                metrics.append(m[1:])
            fresh, newest = [], store._frame_seq
            for seq in reversed(store.frames):
                if seq <= self._frame:
                    break
                fresh.append((seq, store.frames[seq]))
            done = {i: r for i, r in self._pending.items() if r.done.is_set()}
            wanted, self._wanted = self._wanted, []
            ended = status["state"] in ("finished", "error", "stopped")
            final = ended and not self._final
            keep = list(store.frames.items()) if final else []
        # O quadro mais novo de cada modo e todos os testes feitos pela tela.
        frames, modes = [], set()
        for seq, (light, details, _) in fresh:
            head = json.loads(light)
            if head["origin"] == "playground" or head["mode"] not in modes:
                modes.add(head["mode"])
                frames.append({"light": light, "web": details.get("@web")})
        details = [{"seq": s, "node": n, "json": store.detail(s, n)} for s, n in wanted]
        if final:  # o site continua completo depois que este programa desligar
            modes = set()
            for seq, (light, parts, _) in reversed(keep):
                mode = json.loads(light)["mode"]
                if mode not in modes:
                    modes.add(mode)
                    details += [{"seq": seq, "node": n, "json": v} for n, v in parts.items()]
        body = {"status": status, "graphs": list(graphs.values()), "metrics": metrics[::-1],
                "frames": frames[::-1], "details": [],
                "results": [{"id": i, "result": r.result, "error": r.error}
                            for i, r in done.items()]}
        news = status != self._status or any(body[k] for k in ("graphs", "metrics", "frames",
                                                               "results")) or details

        def sent():
            self._graphs |= set(graphs)
            self._metric, self._frame = metric, max(self._frame, newest)
            self._status, self._final = status, ended
            for i in done:
                self._pending.pop(i, None)
        return body, details, sent, bool(news)

    def _push(self, always=False, closed=False, timeout=30):
        with self._lock:
            body, details, sent, news = self._news()
            if closed:
                body["closed"] = True
            if not (news or always):
                return False
            parts, size = [[]], 0
            for d in details:
                if size > CHUNK:
                    parts.append([])
                    size = 0
                parts[-1].append(d)
                size += len(d["json"] or "")
            try:
                self._call(self._path, {**body, "details": parts[0]}, timeout)
                for part in parts[1:]:
                    self._call(self._path, {"details": part}, timeout)
            except OSError:
                self._wanted += [(d["seq"], d["node"]) for d in details][:50]
                raise
            sent()
            return True

    def _send_loop(self):
        last, wait = time.monotonic(), 0.0
        while not self.stopping:
            time.sleep(0.05)
            now = time.monotonic()
            urgent = (self._wanted or self._status and self._status["rev"] != self._rev
                      or any(r.done.is_set() for r in list(self._pending.values())))
            if now - last < (wait or (0.05 if urgent else EVERY)):
                continue
            try:
                if self._push(always=now - last > IDLE):
                    last = time.monotonic()
                if wait:
                    print("Neural: a conexão com o site voltou.", flush=True)
                wait = 0.0
            except Refused as e:
                return self._give_up(e)
            except OSError as e:
                if not wait:
                    print(f"Neural: sem conexão com o site ({e}). O treino continua.", flush=True)
                last, wait = time.monotonic(), min(max(wait * 2, 1.0), 30.0)

    def _listen_loop(self):
        wait = 0.0
        while not self.stopping:
            try:
                answer = self._call(f"{self._path}/commands?after={self._after}", timeout=40)
                wait = 0.0
                for c in answer["commands"]:
                    self._run(c)
            except Refused as e:
                return self._give_up(e)
            except OSError:
                wait = min(max(wait * 2, 1.0), 30.0)
                time.sleep(wait)

    def _run(self, command):
        self._after = command["id"]
        store = self.store
        if "control" in command:
            with store.cond:
                try:
                    store.control(command["control"])
                except ValueError as e:  # o site e este programa usam versões diferentes
                    print(f"Neural: comando recusado: {e}", flush=True)
                self._rev = command["id"]
        elif "infer" in command and store.playground is not None:
            req = Request(command["infer"])
            self._pending[command["id"]] = req
            with store.cond:
                store.requests.append(req)
                store.cond.notify_all()
        elif "want" in command:
            with store.cond:
                self._wanted.append(tuple(command["want"]))

    def _give_up(self, error):
        if not self.stopping:
            print(f"Neural: o site parou de receber este treino: {error} O treino continua.",
                  flush=True)
            # Sem a tela, ninguém poderia tirar o treino da pausa.
            self.store.control({"paused": False, "delay": 0})
            self.stopping = True

    def stop(self):
        """Envia o que falta e encerra."""
        if self.stopping:
            return
        self.stopping = True
        atexit.unregister(self.stop)
        with self.store.cond:
            if self.store.state in ("waiting", "running"):
                self.store.state = "stopped"
            self.store.cond.notify_all()
        try:
            self._push(always=True, closed=True, timeout=15)
        except (OSError, Refused):
            print("Neural: os últimos dados não chegaram ao site.", flush=True)
