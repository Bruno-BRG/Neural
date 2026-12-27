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
         "/layout.js": ("layout.js", "text/javascript"),
         "/scene.js": ("scene.js", "text/javascript"),
         "/map.js": ("map.js", "text/javascript"),
         "/charts.js": ("charts.js", "text/javascript"),
         "/style.css": ("style.css", "text/css"),
         "/font.woff2": ("font.woff2", "font/woff2")}
LOCAL = {"127.0.0.1", "localhost", "::1"}
MAX_BODY = 4 * 2**20
MAX_INPUT = 24 * 2**20    # uma entrada para testar o modelo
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

    def __init__(self, store, host, port, handler=None):
        self.store = store
        self.local_only = host in LOCAL
        self.stopping = False
        super().__init__((host, port), handler or Handler)
        self.url = f"http://{'127.0.0.1' if self.local_only else host}:{self.server_port}"
        threading.Thread(target=self.serve_forever, daemon=True, name="neural-server").start()

    def handle_error(self, request, client_address):
        pass  # o navegador fechou a conexão

    def stop(self):
        self.stopping = True
        if self.store is not None:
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
            return self._file(url.path)
        if url.path == "/api/events":
            return self._events(self.server.store)
        if url.path == "/api/detail":
            return self._detail(self.server.store, url.query)
        self._send(404, {"error": "não encontrado"})

    def _file(self, path):
        name, ctype = FILES[path]
        self._send(200, (STATIC / name).read_bytes(), ctype)

    def _detail(self, store, query, **options):
        q = parse_qs(query)
        try:
            seq, node = int(q["seq"][0]), q["node"][0]
        except (KeyError, ValueError):
            return self._send(400, {"error": "parâmetros inválidos"})
        detail = store.detail(seq, node, **options)
        if detail is None:
            return self._send(404, {"error": store.missing})
        self._send(200, detail)

    def _events(self, store, extra=None):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        # Um proxy não deve segurar os eventos: nginx, e a compressão do Traefik (Coolify).
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Content-Encoding", "identity")
        self.end_headers()
        for batch in store.stream(lambda: self.server.stopping or store.closed, extra):
            text = "".join(f"event: {k}\ndata: {v}\n\n" for k, v in batch) or ": ok\n\n"
            self.wfile.write(text.encode())
            self.wfile.flush()

    def _accepts_input(self):
        return urlparse(self.path).path.endswith("/api/infer")

    def _body(self):
        """Corpo do pedido em JSON, ou None depois de responder com o erro."""
        if "application/json" not in self.headers.get("Content-Type", ""):
            return self._send(415, {"error": "envie JSON"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            limit = MAX_INPUT if self._accepts_input() else MAX_BODY
            if not 0 <= size <= limit:
                return self._send(413, {"error": "pedido grande demais"})
            body = json.loads(self.rfile.read(size) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
            return body
        except ValueError:
            return self._send(400, {"error": "JSON inválido"})

    def do_POST(self):
        if not self._allowed():
            return self._send(403, {"error": "origem não permitida"})
        body = self._body()
        if body is None:
            return
        path = urlparse(self.path).path
        if path == "/api/control":
            return self._control(self.server.store, body)
        if path == "/api/infer":
            return self._infer(self.server.store, body)
        self._send(404, {"error": "não encontrado"})

    def _control(self, store, body):
        try:
            self._send(200, store.control(body))
        except ValueError as e:
            self._send(400, {"error": str(e)})

    def _infer(self, store, body):
        if store.playground is None:
            return self._send(409, {"error": "Este modelo não tem uma área de teste configurada."})
        req = Request(body)
        store.ask(req)
        if not req.done.wait(REQUEST_TIMEOUT):
            req.cancelled = True
            return self._send(504, {"error": "O modelo está ocupado. Tente de novo."})
        if req.error:
            return self._send(400, {"error": req.error})
        self._send(200, req.result)
