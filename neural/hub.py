"""O site Neural: contas, lista de treinos e a tela de cada treino, ao vivo.

    python -m neural.hub                       # http://127.0.0.1:8000
    python -m neural.hub reset <usuário>       # cria uma senha nova

Variáveis: PORT, HOST, NEURAL_DATA (pasta dos dados), NEURAL_INVITE (código para criar conta; vazio
gera um código e mostra no log), NEURAL_SIGNUP=open (qualquer pessoa cria conta) e NEURAL_DEMO (id de
um treino público, para o botão da página inicial).
"""

import base64
import gzip
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import signal
import sqlite3
import sys
import threading
import time
import zipfile
import zlib
from collections import OrderedDict, deque
from http.cookies import SimpleCookie
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import knobs
from .server import FILES, STATIC, Handler, Server
from .store import Store

VERSION = "0.5.3"
WHEEL = f"neural_watch-{VERSION}-py3-none-any.whl"
NOTEBOOKS = {"/controle_colab.ipynb", "/eegnet_colab.ipynb", "/brainsniffer_colab.ipynb",
             "/classicos_colab.ipynb", "/floresta_colab.ipynb", "/xgboost_colab.ipynb", "/svm_colab.ipynb",
             "/regressao_colab.ipynb", "/transformer_colab.ipynb"}
SITE = {"/site.css": "text/css", "/site.js": "text/javascript", "/hero.webp": "image/webp"}
MAX_PUSH, MAX_TEXT = 24 * 2**20, 96 * 2**20   # envio comprimido e aberto
MAX_FRAMES, MAX_BYTES = 120, 48 * 2**20       # guardados por treino
MAX_METRICS = 20_000
MAX_RUNS = 40                                 # por conta
SESSION = 30 * 86400
LOST = 30                                     # segundos sem notícia do treino
FORGET = 600                                  # tira da memória um treino parado
SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, name TEXT UNIQUE, password TEXT,
    key TEXT UNIQUE, created REAL);
CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user INTEGER, expires REAL);
CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, user INTEGER, title TEXT, created REAL,
    seen REAL, public INTEGER DEFAULT 0, status TEXT);
CREATE TABLE IF NOT EXISTS graphs(run TEXT, gid TEXT, json BLOB, PRIMARY KEY(run, gid));
CREATE TABLE IF NOT EXISTS frames(run TEXT, seq INTEGER, light BLOB, size INTEGER,
    PRIMARY KEY(run, seq));
CREATE TABLE IF NOT EXISTS details(run TEXT, seq INTEGER, node TEXT, json BLOB,
    PRIMARY KEY(run, seq, node));
CREATE TABLE IF NOT EXISTS metrics(id INTEGER PRIMARY KEY, run TEXT, step INTEGER, name TEXT,
    value REAL, round INTEGER DEFAULT 1);
CREATE INDEX IF NOT EXISTS metrics_run ON metrics(run, id);
CREATE INDEX IF NOT EXISTS runs_user ON runs(user);
CREATE TABLE IF NOT EXISTS settings(name TEXT PRIMARY KEY, value TEXT);
"""


class Problem(Exception):
    def __init__(self, code, text):
        super().__init__(text)
        self.code = code


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    key = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"{salt.hex()}:{key.hex()}"


def check_password(password, saved):
    return hmac.compare_digest(hash_password(password, bytes.fromhex(saved.split(":")[0])), saved)


NOBODY = hash_password(secrets.token_hex())  # um nome que não existe leva o mesmo tempo


class Database:
    def __init__(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(folder / "neural.db", check_same_thread=False)
        self._lock = threading.RLock()
        self._db.executescript("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;" + SCHEMA)
        if "round" not in {c[1] for c in self._db.execute("PRAGMA table_info(metrics)")}:
            self._db.execute("ALTER TABLE metrics ADD COLUMN round INTEGER DEFAULT 1")
        self._db.row_factory = sqlite3.Row

    def __enter__(self):
        """Várias escritas juntas: todas valem ou nenhuma vale."""
        self._lock.acquire()
        return self._db.execute

    def __exit__(self, kind, *_):
        try:
            self._db.rollback() if kind else self._db.commit()
        finally:
            self._lock.release()

    def rows(self, sql, *args):
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def row(self, sql, *args):
        return next(iter(self.rows(sql, *args)), None)

    def close(self):
        with self._lock:
            self._db.close()


def pack(text):
    return gzip.compress(text.encode(), 5)


def unpack(blob):
    return gzip.decompress(blob).decode()


def clean(value):
    """Refaz o JSON recebido. Recusa NaN e texto que não é JSON."""
    def refuse(name):
        raise ValueError(name)
    return json.dumps(json.loads(value, parse_constant=refuse), allow_nan=False)


class RunStore(Store):
    """Um treino que roda em outro computador. Os detalhes ficam em disco."""

    missing = "Este detalhe não foi guardado. Com o treino ligado, a tela busca o detalhe nele."

    def __init__(self, db, run):
        super().__init__(run["title"], MAX_FRAMES, MAX_BYTES)
        self.db, self.id, self.owner = db, run["id"], run["user"]
        self.public, self.seen = bool(run["public"]), run["seen"]
        self.used, self.left = time.time(), False  # left: o programa avisou que encerrou
        self.commands = deque()
        self._last = int(time.time() * 1000)  # maior que os ids de antes de um reinício
        self._rev = 0
        self._waiting = {}                     # id do comando -> Request
        self._asked = {}                       # (quadro, nó) -> quando a tela pediu
        self._empty = set()                    # detalhes que o treino não tem mais
        for k, v in json.loads(run["status"] or "{}").items():
            setattr(self, k, v)
        self.graphs = {r["gid"]: unpack(r["json"]) for r in db.rows(
            "SELECT gid, json FROM graphs WHERE run=?", self.id)}
        for r in db.rows("SELECT seq, light, size FROM frames WHERE run=? ORDER BY seq", self.id):
            self.frames[r["seq"]] = (unpack(r["light"]), None, r["size"])
            self._bytes += r["size"]
            self._frame_seq = r["seq"]
        for r in db.rows("SELECT step, name, value, round FROM metrics WHERE run=? ORDER BY id", self.id):
            self._metric_seq += 1
            self.metrics.append((self._metric_seq, r["step"], r["name"], r["value"], r["round"]))

    @property
    def online(self):
        return time.time() - self.seen < LOST and not self.left and not self.closed

    def status(self):
        state = self.state
        if state in ("waiting", "running") and not self.online:
            state = "lost"
        return {**super().status(), "state": state, "online": self.online, "site": True}

    # ---------- o treino envia ----------
    def ingest(self, body):
        status = body.get("status") or {}
        frames = [(clean(f["light"]), clean(f["web"]) if f.get("web") else None)
                  for f in body.get("frames", [])[:64]]
        frames = [(json.loads(light), light, web) for light, web in frames]
        graphs = [(str(json.loads(g)["id"]), clean(g)) for g in body.get("graphs", [])[:64]]
        details = [(int(d["seq"]), str(d["node"]), clean(d["json"]) if d.get("json") else None)
                   for d in body.get("details", [])]
        metrics = [(int(s), str(n)[:80], None if v is None else float(v), int(r[0]) if r else 1)
                   for s, n, v, *r in body.get("metrics", [])[-MAX_METRICS:]]
        with self.cond, self.db as run:
            if self.closed:
                raise Problem(410, "este treino foi apagado.")
            self.seen = time.time()
            if status:
                self._apply(status)
                self.left = bool(body.get("closed"))
            for gid, text in graphs:
                if len(self.graphs) < 64:
                    self.graphs.setdefault(gid, text)
                    run("INSERT OR IGNORE INTO graphs VALUES(?,?,?)", (self.id, gid, pack(text)))
            for head, light, web in frames:
                seq = int(head["seq"])
                if seq <= self._frame_seq or head["graph"] not in self.graphs:
                    continue
                blob, view = pack(light), pack(web) if web else b""
                size = len(blob) + len(view)
                self.frames[seq] = (light, None, size)
                self._frame_seq, self._bytes = seq, self._bytes + size
                run("INSERT OR REPLACE INTO frames VALUES(?,?,?,?)", (self.id, seq, blob, size))
                if view:
                    run("INSERT OR REPLACE INTO details VALUES(?,?,?,?)",
                        (self.id, seq, "@web", view))
            for seq, node, text in details:
                self._asked.pop((seq, node), None)
                if text is None:
                    self._empty.add((seq, node))
                elif seq in self.frames:
                    blob = pack(text)
                    light, _, size = self.frames[seq]
                    self.frames[seq] = (light, None, size + len(blob))
                    self._bytes += len(blob)
                    run("INSERT OR REPLACE INTO details VALUES(?,?,?,?)",
                        (self.id, seq, node, blob))
                    run("UPDATE frames SET size=? WHERE run=? AND seq=?",
                        (size + len(blob), self.id, seq))
            while len(self.frames) > 1 and (
                    len(self.frames) > self.max_frames or self._bytes > self.max_bytes):
                old, (_, _, size) = self.frames.popitem(last=False)
                self._bytes -= size
                for table in ("frames", "details"):
                    run(f"DELETE FROM {table} WHERE run=? AND seq=?", (self.id, old))
            for step, name, value, number in metrics:
                self._metric_seq += 1
                self.metrics.append((self._metric_seq, step, name, value, number))
                run("INSERT INTO metrics(run, step, name, value, round) VALUES(?,?,?,?,?)",
                    (self.id, step, name, value, number))
            if metrics:
                run("DELETE FROM metrics WHERE run=? AND id <= (SELECT id FROM metrics WHERE run=? "
                    "ORDER BY id DESC LIMIT 1 OFFSET ?)", (self.id, self.id, MAX_METRICS))
            for r in body.get("results", []):
                req = self._waiting.pop(r.get("id"), None)
                if req is not None:
                    req.result, req.error = r.get("result"), r.get("error")
                    req.done.set()
            saved = {k: getattr(self, k) for k in ("title", "state", "error", "step", "rate",
                                                   "playground", "note", "paused", "delay", "left",
                                                   "progress", "knobs", "params", "goal", "round",
                                                   "rounds")}
            run("UPDATE runs SET title=?, seen=?, status=? WHERE id=?",
                (self.title, self.seen, json.dumps(saved), self.id))
            self.cond.notify_all()

    def _apply(self, s):
        self.title = str(s.get("title") or "Treino")[:120]
        self.state = s["state"] if s.get("state") in (
            "waiting", "running", "finished", "error", "stopped") else "running"
        self.error = str(s["error"])[:2000] if s.get("error") else None
        self.note = str(s["note"])[:500] if s.get("note") else None
        self.step = int(s.get("step") or 0)
        self.rate = float(s["rate"]) if s.get("rate") is not None else None
        self.progress = knobs.load_progress(s.get("progress"))
        self.knobs = knobs.load_knobs(s.get("knobs"))
        self.goal = str(s["goal"])[:80] if s.get("goal") else None
        self.round, self.rounds = int(s.get("round") or 0), knobs.load_rounds(s.get("rounds"))
        play = s.get("playground")
        self.playground = None if not play else {
            "image": [int(v) for v in play["image"]][:3] if play.get("image") else None,
            "samples": int(play.get("samples") or 0),
            "labels": [str(v)[:80] for v in play["labels"][:1000]] if play.get("labels") else None,
            "free": {"hint": str(play["free"]["hint"])[:400], "text": bool(play["free"].get("text")),
                     "copy": bool(play["free"].get("copy"))} if play.get("free") else None,
            "scale": str(play["scale"])[:40] if play.get("scale") else None,
            "window": {"channels": [str(v)[:40] for v in play["window"]["channels"][:256]],
                       "length": int(play["window"]["length"]),
                       "prepare": bool(play["window"].get("prepare"))} if play.get("window") else None}
        if int(s.get("rev") or 0) >= self._rev:  # o treino já aplicou o último comando
            self.paused, self.delay = bool(s.get("paused")), float(s.get("delay") or 0)
            self.params = knobs.load_values(s.get("params"))

    # ---------- a tela pede ----------
    def _command(self, **command):
        if not self.online:
            raise Problem(409, "O treino não está conectado.")
        self._last += 1
        self.commands.append({"id": self._last, **command})
        self.cond.notify_all()
        return self._last

    def wait_commands(self, after, stopped, seconds=20):
        """Comandos novos para o treino. Espera um pouco se não há nenhum."""
        end = time.monotonic() + seconds
        with self.cond:
            self.seen = time.time()
            while self.commands and self.commands[0]["id"] <= after:
                self.commands.popleft()
            while not self.commands and not self.closed and not stopped():
                left = end - time.monotonic()
                if left <= 0:
                    break
                self.cond.wait(min(left, 1.0))
            self.seen = time.time()
            if self.closed:
                raise Problem(410, "este treino foi apagado.")
            return list(self.commands)

    def control(self, body):
        with self.cond:
            if not self.online:
                raise Problem(409, "O treino não está conectado.")
            super().control(body)
            self._rev = self._command(control={
                k: body[k] for k in ("paused", "delay", "step", "params", "start", "stop") if k in body})
            return self.status()

    def ask(self, req):
        with self.cond:
            number = self._command(infer=req.payload)
            self._waiting[number] = req
            for old in [i for i, r in self._waiting.items() if r.cancelled]:
                del self._waiting[old]

    def detail(self, seq, node, ask=False):
        """`ask`: pede ao treino um detalhe que não está guardado."""
        def saved():
            r = self.db.row("SELECT json FROM details WHERE run=? AND seq=? AND node=?",
                            self.id, seq, node)
            return unpack(r["json"]) if r else None
        found = saved()
        if found or not ask:
            return found
        key, end = (seq, node), time.monotonic() + 12
        with self.cond:
            if seq not in self.frames or key in self._empty or not self.online:
                return None
            if key not in self._asked:
                self._asked[key] = True
                self._command(want=[seq, node])
            while key in self._asked and not self.closed and time.monotonic() < end:
                self.cond.wait(0.5)
            self._asked.pop(key, None)
        return saved()


class Limit:
    """Tentativas por janela de tempo."""

    def __init__(self, count, seconds):
        self.count, self.seconds = count, seconds
        self.hits, self.lock = OrderedDict(), threading.Lock()

    def check(self, key):
        now = time.monotonic()
        with self.lock:
            hits = [t for t in self.hits.pop(key, []) if now - t < self.seconds]
            if len(hits) >= self.count:
                self.hits[key] = hits
                raise Problem(429, "Muitas tentativas. Espere alguns minutos.")
            self.hits[key] = [*hits, now]
            while len(self.hits) > 10_000:
                self.hits.popitem(last=False)


class Hub(Server):
    def __init__(self, host="127.0.0.1", port=8000, data="dados", invite=None, signup_open=False,
                 demo=None):
        self.db = Database(data)
        self.runs, self.lock = {}, threading.RLock()
        self.signup_open, self.demo = signup_open, demo
        if not invite:
            row = self.db.row("SELECT value FROM settings WHERE name='invite'")
            invite = row["value"] if row else secrets.token_hex(4)
            if not row:
                with self.db as run:
                    run("INSERT INTO settings VALUES('invite', ?)", (invite,))
        self.invite = invite
        self.by_ip, self.by_name = Limit(20, 900), Limit(30, 900)
        super().__init__(None, host, port, SiteHandler)

    def stop(self):
        super().stop()
        self.db.close()

    def run(self, rid):
        with self.lock:
            now = time.time()
            for old in [k for k, s in self.runs.items()
                        if now - max(s.seen, s.used) > FORGET and not s.viewers]:
                del self.runs[old]
            store = self.runs.get(rid)
            if store is None:
                row = self.db.row("SELECT * FROM runs WHERE id=?", rid)
                if row is None:
                    raise Problem(404, "Treino não encontrado.")
                store = self.runs[rid] = RunStore(self.db, row)
                store.viewers = 0
            store.used = now
            return store

    def new_run(self, user, title):
        with self.lock, self.db as run:
            count = run("SELECT COUNT(*) FROM runs WHERE user=?", (user,)).fetchone()[0]
            if count >= MAX_RUNS:
                raise Problem(409, f"sua conta já tem {MAX_RUNS} treinos. Apague um no site.")
            rid, now = secrets.token_urlsafe(9), time.time()
            run("INSERT INTO runs(id, user, title, created, seen) VALUES(?,?,?,?,?)",
                (rid, user, str(title or "Treino")[:120], now, now))
        return rid

    def delete_run(self, rid):
        store = self.run(rid)
        with self.lock, store.cond, self.db as run:
            store.closed = True
            store.cond.notify_all()
            self.runs.pop(rid, None)
            for table in ("graphs", "frames", "details", "metrics"):
                run(f"DELETE FROM {table} WHERE run=?", (rid,))
            run("DELETE FROM runs WHERE id=?", (rid,))

    def list_runs(self, user):
        out = []
        for r in self.db.rows("SELECT * FROM runs WHERE user=? ORDER BY created DESC", user):
            status = json.loads(r["status"] or "{}")
            live = self.runs.get(r["id"])
            seen = live.seen if live else r["seen"]
            state = status.get("state", "waiting")
            if state in ("waiting", "running") and time.time() - seen > LOST:
                state = "lost"
            last = self.db.row("SELECT MAX(round) AS n FROM metrics WHERE run=?", r["id"])["n"]
            name = self.db.row("SELECT name FROM metrics WHERE run=? AND round=? "
                               "ORDER BY name=? DESC, id LIMIT 1", r["id"], last, status.get("goal"))
            points = [] if not name else [m["value"] for m in self.db.rows(
                "SELECT value FROM metrics WHERE run=? AND name=? AND round=? "
                "AND value IS NOT NULL ORDER BY id DESC LIMIT 400", r["id"], name["name"], last)][::-1]
            step = max(1, len(points) // 60)
            out.append({"id": r["id"], "title": r["title"], "created": r["created"], "seen": seen,
                        "public": bool(r["public"]), "state": state,
                        "paused": bool(status.get("paused")), "step": status.get("step", 0),
                        "round": status.get("round", 1), "progress": status.get("progress"),
                        "control": bool(status.get("knobs")),
                        "metric": name and name["name"], "last": points[-1] if points else None,
                        "points": points[::step]})
        return out


def wheel(version=VERSION):
    """Pacote para o `pip install`, feito com os arquivos deste servidor.

    version: um notebook antigo pede o nome antigo do pacote, e o pip confere se ele combina.
    """
    root, out, record = Path(__file__).parent, io.BytesIO(), []
    info = f"neural_watch-{version}.dist-info"
    files = {f"neural/{p.relative_to(root).as_posix()}": p.read_bytes()
             for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts
             and p.name != "hub.py" and "site" not in p.relative_to(root).parts}
    files[f"{info}/METADATA"] = (f"Metadata-Version: 2.1\nName: neural-watch\nVersion: {version}\n"
                                 "Requires-Python: >=3.10\nRequires-Dist: numpy\n").encode()
    files[f"{info}/WHEEL"] = (b"Wheel-Version: 1.0\nGenerator: neural\nRoot-Is-Purelib: true\n"
                              b"Tag: py3-none-any\n")
    for name, data in files.items():
        check = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.append(f"{name},sha256={check},{len(data)}")
    files[f"{info}/RECORD"] = "\n".join([*record, f"{info}/RECORD,,", ""]).encode()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(zipfile.ZipInfo(name, (2024, 1, 1, 0, 0, 0)), data)
    return out.getvalue()


def policy():
    """Só o código do próprio site pode rodar na página."""
    scripts = re.findall(r"<script>(.*?)</script>", (STATIC / "index.html").read_text("utf-8"), re.S)
    allowed = " ".join(f"'sha256-{base64.b64encode(hashlib.sha256(s.encode()).digest()).decode()}'"
                       for s in scripts)
    return (f"default-src 'self'; script-src 'self' {allowed}; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'; "
            "form-action 'self'; object-src 'none'")


POLICY = policy()


class SiteHandler(Handler):
    timeout = 60  # uma conexão parada não prende uma thread para sempre

    # ---------- base ----------
    def end_headers(self):
        self.send_header("Content-Security-Policy", POLICY)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        if self._https():
            self.send_header("Strict-Transport-Security", "max-age=31536000")
        super().end_headers()

    def _https(self):
        return self.headers is not None and self.headers.get("X-Forwarded-Proto") == "https"

    def _ip(self):  # o último endereço é o que o proxy da hospedagem escreveu
        return self.headers.get("X-Forwarded-For", self.client_address[0]).split(",")[-1].strip()

    def _allowed(self):
        origin = self.headers.get("Origin")
        return origin is None or urlparse(origin).netloc == self.headers.get("Host", "")

    def _page(self, name):
        self._send(200, (STATIC / "site" / name).read_bytes(), "text/html")

    def _redirect(self, to):
        self.send_response(303)
        self.send_header("Location", to)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _cookie(self, value, age):
        secure = "; Secure" if self._https() else ""
        return f"neural={value}; Path=/; HttpOnly; SameSite=Lax; Max-Age={age}{secure}"

    def _accepts_input(self):  # um envio grande, só de quem tem conta
        return super()._accepts_input() and bool(self._user())

    def _user(self):
        """Conta de quem abriu a página, ou None."""
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
        except Exception:
            return None
        token = cookie.get("neural")
        return token and self.server.db.row(
            "SELECT users.* FROM sessions JOIN users ON users.id = sessions.user "
            "WHERE token=? AND expires>?", digest(token.value), time.time())

    def _need_user(self):
        user = self._user()
        if user is None:
            raise Problem(401, "Entre na sua conta.")
        return user

    def _by_key(self, key):
        user = self.server.db.row("SELECT * FROM users WHERE key=?", digest(key)) if key else None
        if user is None:
            raise Problem(401, "a chave não é válida. Crie uma chave nova no site.")
        return user

    def _mine(self, rid, user):
        store = self.server.run(rid)
        if store.owner != user["id"]:
            raise Problem(404, "Treino não encontrado.")
        return store

    def _guard(self, action):
        try:
            if not self._allowed():
                raise Problem(403, "origem não permitida")
            action()
        except Problem as e:
            self._send(e.code, {"error": str(e)})

    def do_GET(self):
        self._guard(self._get)

    def do_POST(self):
        self._guard(self._post)

    # ---------- páginas e leitura ----------
    def _get(self):
        url, server = urlparse(self.path), self.server
        path, parts = url.path, url.path.split("/")
        if path == "/":
            return self._page("home.html")
        if path in ("/entrar", "/painel"):
            if (self._user() is None) != (path == "/entrar"):
                return self._redirect("/painel" if path == "/entrar" else "/entrar")
            return self._page("entrar.html" if path == "/entrar" else "painel.html")
        if path in SITE:
            return self._send(200, (STATIC / "site" / path[1:]).read_bytes(), SITE[path])
        if path in ("/style.css", "/font.woff2", "/charts.js"):
            return self._file(path)
        if path == "/saude":
            return self._send(200, {"ok": True})
        if path == "/api/site":
            user = self._user()
            return self._send(200, {"user": user and user["name"], "has_key": bool(user and user["key"]),
                                    "open": server.signup_open, "demo": server.demo, "wheel": WHEEL})
        if path == "/api/runs":
            return self._send(200, {"runs": server.list_runs(self._need_user()["id"])})
        if path in NOTEBOOKS:
            self._need_user()
            return self._notebook(path[1:])
        package = re.fullmatch(r"/pacote/neural_watch-(\d{1,3}\.\d{1,3}\.\d{1,3})-py3-none-any\.whl", path)
        if package:
            return self._wheel(package[1])
        if path.startswith("/api/push/") and len(parts) == 5 and parts[4] == "commands":
            store = self._mine(parts[3], self._by_key(self._bearer()))
            try:
                after = int(parse_qs(url.query)["after"][0])
            except (KeyError, ValueError):
                raise Problem(400, "parâmetros inválidos") from None
            return self._send(200, {"commands": store.wait_commands(after, lambda: server.stopping)})
        if parts[1] == "r" and len(parts) >= 3:
            return self._run_get(parts[2], "/" + "/".join(parts[3:]), url, len(parts) == 3)
        raise Problem(404, "Página não encontrada.")

    def _run_get(self, rid, path, url, bare):
        user = self._user()
        try:
            store = self.server.run(rid)
            if not store.public and (user is None or store.owner != user["id"]):
                raise Problem(404, "")
        except Problem:
            if path == "/" and user is None:
                return self._redirect("/entrar")
            raise Problem(404, "Treino não encontrado.") from None
        owner = user is not None and store.owner == user["id"]
        if bare:
            return self._redirect(f"/r/{rid}/")
        if path in FILES:
            return self._file(path)
        if path == "/api/detail":
            return self._detail(store, url.query, ask=owner)
        if path == "/api/events":
            with self.server.lock:
                store.viewers += 1
            try:
                return self._events(store, {"readonly": not owner})
            finally:
                with self.server.lock:
                    store.viewers -= 1
                    store.used = time.time()
        raise Problem(404, "Página não encontrada.")

    def _bearer(self):
        head = self.headers.get("Authorization", "")
        return head[7:] if head.startswith("Bearer ") else ""

    def _wheel(self, version):
        """O pip envia a chave como senha: https://neural:CHAVE@site/pacote/..."""
        head = self.headers.get("Authorization", "")
        try:
            key = base64.b64decode(head[6:]).decode().split(":", 1)[1] if head[:6] == "Basic " else ""
        except (ValueError, IndexError):
            key = ""
        self._by_key(key)
        self._send(200, wheel(version), "application/octet-stream")

    def _notebook(self, name):
        host = self.headers.get("Host", "")
        if not re.fullmatch(r"[\w.\-:\[\]]+", host):
            raise Problem(400, "endereço inválido")
        site = f"{'https' if self._https() else 'http'}://{host}"
        text = (STATIC / name).read_text("utf-8").replace("https://SEU-SITE", site)
        body = text.encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ipynb+json")
        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ---------- escrita ----------
    def _post(self):
        path, server = urlparse(self.path).path, self.server
        parts = path.split("/")
        if path == "/api/push" or path.startswith("/api/push/"):
            return self._push(parts)
        body = self._body()
        if body is None:
            return
        if path == "/api/entrar":
            return self._login(body)
        if path == "/api/criar":
            return self._signup(body)
        user = self._need_user()
        if path == "/api/sair":
            cookie = SimpleCookie(self.headers.get("Cookie", ""))
            with server.db as run:
                run("DELETE FROM sessions WHERE token=?", (digest(cookie["neural"].value),))
            return self._session("", 0)
        if path == "/api/chave":
            key = "nk_" + secrets.token_urlsafe(24)
            with server.db as run:
                run("UPDATE users SET key=? WHERE id=?", (digest(key), user["id"]))
            return self._send(200, {"key": key})
        if path == "/api/senha":
            self._limit(user["name"])
            if not check_password(str(body.get("old", "")), user["password"]):
                raise Problem(403, "A senha atual está errada.")
            password = self._new_password(body.get("new"))
            token = secrets.token_urlsafe(32)
            with server.db as run:  # sai de todos os outros aparelhos
                run("UPDATE users SET password=? WHERE id=?", (password, user["id"]))
                run("DELETE FROM sessions WHERE user=?", (user["id"],))
                run("INSERT INTO sessions VALUES(?,?,?)",
                    (digest(token), user["id"], time.time() + SESSION))
            return self._session(token, SESSION)
        if path == "/api/apagar-conta":
            self._limit(user["name"])
            if not check_password(str(body.get("password", "")), user["password"]):
                raise Problem(403, "A senha está errada.")
            for r in server.db.rows("SELECT id FROM runs WHERE user=?", user["id"]):
                server.delete_run(r["id"])
            with server.db as run:
                run("DELETE FROM sessions WHERE user=?", (user["id"],))
                run("DELETE FROM users WHERE id=?", (user["id"],))
            return self._session("", 0)
        if parts[1] == "r" and len(parts) == 5 and parts[3] == "api":
            store, action = self._mine(parts[2], user), parts[4]
            if action == "control":
                return self._control(store, body)
            if action == "infer":
                return self._infer(store, body)
            if action == "public":
                with server.db as run:
                    run("UPDATE runs SET public=? WHERE id=?", (bool(body.get("public")), store.id))
                store.public = bool(body.get("public"))
                return self._send(200, {"public": store.public})
            if action == "delete":
                server.delete_run(store.id)
                return self._send(200, {})
        raise Problem(404, "não encontrado")

    def _push(self, parts):
        user = self._by_key(self._bearer())
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_PUSH:
                raise Problem(413, "envio grande demais.")
            raw = self.rfile.read(size)
            if self.headers.get("Content-Encoding") == "gzip":
                opener = zlib.decompressobj(31)
                raw = opener.decompress(raw, MAX_TEXT)
                if opener.unconsumed_tail:
                    raise Problem(413, "envio grande demais.")
            body = json.loads(raw)
            if len(parts) == 3:
                return self._send(200, {"id": self.server.new_run(user["id"], body.get("title"))})
            self._mine(parts[3], user).ingest(body)
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError,
                zlib.error):
            raise Problem(400, "envio inválido. Atualize o pacote neural.") from None
        self._send(200, {})

    def _limit(self, name):
        self.server.by_ip.check(self._ip())
        self.server.by_name.check(name)

    def _session(self, token, age):
        body = b"{}"
        self.send_response(200)
        self.send_header("Set-Cookie", self._cookie(token, age))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _open_session(self, uid):
        token, now = secrets.token_urlsafe(32), time.time()
        with self.server.db as run:
            run("DELETE FROM sessions WHERE expires<?", (now,))
            run("INSERT INTO sessions VALUES(?,?,?)", (digest(token), uid, now + SESSION))
        self._session(token, SESSION)

    def _login(self, body):
        name = str(body.get("name", "")).strip().lower()[:40]
        self._limit(name)
        user = self.server.db.row("SELECT * FROM users WHERE name=?", name)
        good = check_password(str(body.get("password", ""))[:200], user["password"] if user else NOBODY)
        if user is None or not good:
            raise Problem(403, "Usuário ou senha errados.")
        self._open_session(user["id"])

    @staticmethod
    def _new_password(value):
        value = str(value or "")
        if not 10 <= len(value) <= 200:
            raise Problem(400, "Use uma senha de 10 a 200 caracteres.")
        return hash_password(value)

    def _signup(self, body):
        name = str(body.get("name", "")).strip().lower()
        self.server.by_ip.check(self._ip())
        if not self.server.signup_open and not hmac.compare_digest(
                str(body.get("invite", "")).strip().encode(), self.server.invite.encode()):
            raise Problem(403, "O código de convite está errado.")
        if not re.fullmatch(r"[a-z0-9._-]{3,30}", name):
            raise Problem(400, "O usuário deve ter de 3 a 30 letras sem acento, números, ponto, - ou _.")
        password = self._new_password(body.get("password"))
        try:
            with self.server.db as run:
                uid = run("INSERT INTO users(name, password, created) VALUES(?,?,?)",
                          (name, password, time.time())).lastrowid
        except sqlite3.IntegrityError:
            raise Problem(409, "Este usuário já existe.") from None
        self._open_session(uid)

    def _control(self, store, body):
        try:
            self._send(200, store.control(body))
        except ValueError as e:
            raise Problem(400, str(e)) from None


def main():
    env = os.environ
    data = env.get("NEURAL_DATA", "dados")
    if sys.argv[1:2] == ["reset"] and len(sys.argv) == 3:
        db, password = Database(data), secrets.token_urlsafe(12)
        with db as run:
            found = run("UPDATE users SET password=? WHERE name=?",
                        (hash_password(password), sys.argv[2].lower())).rowcount
            run("DELETE FROM sessions WHERE user=(SELECT id FROM users WHERE name=?)",
                (sys.argv[2].lower(),))
        sys.exit(f"Senha nova: {password}" if found else "Usuário não encontrado.")
    signup_open = env.get("NEURAL_SIGNUP") == "open"
    hub = Hub(env.get("HOST", "127.0.0.1"), int(env.get("PORT", 8000)), data,
              env.get("NEURAL_INVITE"), signup_open, env.get("NEURAL_DEMO"))
    print(f"Site Neural: {hub.url}", flush=True)
    if not signup_open:
        print(f"Código de convite para criar conta: {hub.invite}", flush=True)
    end = threading.Event()
    for name in (signal.SIGINT, signal.SIGTERM):  # a hospedagem encerra com SIGTERM
        signal.signal(name, lambda *_: end.set())
    end.wait()
    hub.stop()


if __name__ == "__main__":
    main()
