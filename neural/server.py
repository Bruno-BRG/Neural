"""Servidor local: páginas estáticas, eventos em tempo real (SSE) e controles."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

STATIC = Path(__file__).parent / "static"
FILES = {"/": ("index.html", "text/html"),
         "/app.js": ("app.js", "text/javascript"),
         "/web.js": ("web.js", "text/javascript"),
         "/scene.js": ("scene.js", "text/javascript"),
         "/charts.js": ("charts.js", "text/javascript"),
         "/style.css": ("style.css", "text/css"),
         "/font.woff2": ("font.woff2", "font/woff2")}
LOCAL = {"127.0.0.1", "localhost", "::1"}
MAX_BODY = 4 * 2**20
REQUEST_TIMEOUT = 15


class Request:
    """Pedido de inferência. Quem executa é a thread do modelo, nunca o servidor."""

    def __init__(self, payload):
        self.payload = payload
        self.done = threading.Event()
        self.result = self.error = None
        self.cancelled = False


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, store, host, port):
        self.store = store
        self.local_only = host in LOCAL
        self.stopping = False
        super().__init__((host, port), Handler)
        self.url = f"http://{'127.0.0.1' if self.local_only else host}:{self.server_port}"
        threading.Thread(target=self.serve_forever, daemon=True, name="neural-server").start()

    def handle_error(self, request, client_address):
        pass  # o navegador fechou a conexão

    def stop(self):
        self.stopping = True
        with self.store.cond:
            self.store.cond.notify_all()
        self.shutdown()
        self.server_close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _allowed(self):
        """Impede que outro site aberto no navegador leia ou controle o treino."""
        host = self.headers.get("Host", "")
        if self.server.local_only and urlparse("//" + host).hostname not in LOCAL:
            return False
        origin = self.headers.get("Origin")
        return origin is None or urlparse(origin).netloc == host

    def _send(self, code, body, ctype="application/json"):
        if not isinstance(body, (bytes, str)):
            body = json.dumps(body)
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._allowed():
            return self._send(403, {"error": "origem não permitida"})
        url = urlparse(self.path)
        if url.path in FILES:
            name, ctype = FILES[url.path]
            return self._send(200, (STATIC / name).read_bytes(), ctype)
        if url.path == "/api/events":
            return self._events()
        if url.path == "/api/detail":
            q = parse_qs(url.query)
            try:
                seq, node = int(q["seq"][0]), q["node"][0]
            except (KeyError, ValueError):
                return self._send(400, {"error": "parâmetros inválidos"})
            detail = self.server.store.detail(seq, node)
            if detail is None:
                return self._send(404, {"error": "Este quadro já saiu da memória."})
            return self._send(200, detail)
        self._send(404, {"error": "não encontrado"})

    def _events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        for batch in self.server.store.stream(lambda: self.server.stopping):
            text = "".join(f"event: {k}\ndata: {v}\n\n" for k, v in batch) or ": ok\n\n"
            self.wfile.write(text.encode())
            self.wfile.flush()

    def do_POST(self):
        if not self._allowed():
            return self._send(403, {"error": "origem não permitida"})
        if "application/json" not in self.headers.get("Content-Type", ""):
            return self._send(415, {"error": "envie JSON"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 <= size <= MAX_BODY:
                return self._send(413, {"error": "pedido grande demais"})
            body = json.loads(self.rfile.read(size) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._send(400, {"error": "JSON inválido"})
        path = urlparse(self.path).path
        if path == "/api/control":
            return self._control(body)
        if path == "/api/infer":
            return self._infer(body)
        self._send(404, {"error": "não encontrado"})

    def _control(self, body):
        store = self.server.store
        with store.cond:
            if "paused" in body:
                store.paused = bool(body["paused"])
                store.allowed = 0
            if "delay" in body:
                try:
                    store.delay = min(max(float(body["delay"]), 0.0), 60.0)
                except (TypeError, ValueError):
                    return self._send(400, {"error": "atraso inválido"})
            if body.get("step"):
                store.paused = True
                store.allowed += 1
            store.cond.notify_all()
            status = store.status()
        self._send(200, status)

    def _infer(self, body):
        store = self.server.store
        if store.playground is None:
            return self._send(409, {"error": "Este modelo não tem uma área de teste configurada."})
        req = Request(body)
        with store.cond:
            store.requests.append(req)
            store.cond.notify_all()
        if not req.done.wait(REQUEST_TIMEOUT):
            req.cancelled = True
            return self._send(504, {"error": "O modelo está ocupado. Tente de novo."})
        if req.error:
            return self._send(400, {"error": req.error})
        self._send(200, req.result)
