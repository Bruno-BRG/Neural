"""Captura de modelos PyTorch: ativações, gradientes, pesos e tempos."""

import math
import random
import time
import warnings
import webbrowser
from collections import deque

import torch
from torch import nn

from . import summary
from .server import Server
from .store import Store
from .tracer import PASSTHROUGH, OpMode, Tags, tensors
from .web import WebBuilder

VANISHING, EXPLODING = 1e-7, 1e2
SATURATING = {"Sigmoid": (0.0, 1.0), "Tanh": (-1.0, 1.0)}


def watch(model, optimizer=None, **options):
    """Abre a interface e mostra o modelo por dentro, em tempo real.

    Opções:
        title:        nome mostrado na interface.
        labels:       nomes das classes. Ativa o painel de previsão (softmax).
        host, port:   endereço do servidor. Porta 0 escolhe uma porta livre.
        open_browser: abre o navegador ao iniciar.
        max_fps:      limite de quadros completos por segundo.
        max_frames, max_bytes: limites do histórico na memória.
    """
    return TorchWatcher(model, optimizer, **options)


class _Pass:
    """Dados de uma passada pelo modelo."""

    def __init__(self, mode):
        self.mode = mode
        self.tags = Tags()
        self.nodes = {}      # id -> {type, scope, kind, inputs, params}
        self.data = {}       # id -> estatísticas leves
        self.details = {}    # id -> imagens e histogramas
        self.calls = {}
        self.started = {}
        self.open = True
        self.output = None
        self.overhead = 0.0
        self.t_start = self.t_forward = self.t_backward = None
        self.backward_overhead = 0.0
        self.phases = {}
        self.web = WebBuilder()


class TorchWatcher:
    def __init__(self, model, optimizer=None, *, title=None, labels=None,
                 host="127.0.0.1", port=8765, open_browser=True, max_fps=8,
                 max_frames=300, max_bytes=256 * 2**20):
        self.model, self.optimizer = model, optimizer
        self.labels = [str(x) for x in labels] if labels is not None else None
        self.store = Store(title or type(model).__name__, max_frames, max_bytes)
        self._interval = 1 / max_fps
        self._last_capture = {"train": -math.inf, "infer": -math.inf}
        self._names = {m: n for n, m in model.named_modules()}
        self._param_names = {id(p): n for n, p in model.named_parameters()}
        self._pass = None       # forward em andamento
        self._pending = None    # treino à espera do optimizer.step()
        self._mode = None
        self._depth = 0         # chamadas aninhadas do modelo raiz
        self._leaf = 0
        self._busy = False
        self._origin = "model"
        self._origin_info = None
        self._forwarded = False
        self._last_end = None
        self._before = None
        self._step_times = deque(maxlen=30)
        self._last_rate = 0.0
        self._play = None
        self._handles = []
        try:
            self.server = Server(self.store, host, port)
        except OSError:
            self.server = Server(self.store, host, 0)  # porta ocupada
        self._install()
        print(f"Neural: {self.server.url}", flush=True)
        if open_browser:
            webbrowser.open(self.server.url)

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
            value = float(value.detach() if isinstance(value, torch.Tensor) else value)
            clean[name] = value if math.isfinite(value) else None
        # Antes de optimizer.step(), a métrica pertence ao passo que vai terminar.
        self.store.add_metrics(self.store.step + self._forwarded, clean)

    def playground(self, image_shape=None, preprocess=None, samples=None):
        """Permite testar o modelo na interface.

        image_shape: (C, H, W) para desenhar a entrada. Os pixels vão de 0 a 1.
        preprocess:  função aplicada ao desenho antes do modelo.
        samples:     sequência de (tensor, classe), por exemplo o conjunto de teste.
        """
        if image_shape is None and samples is None:
            raise ValueError("Informe image_shape, samples ou os dois.")
        self._play = (image_shape, preprocess, samples)
        self.store.set(playground={
            "image": list(image_shape) if image_shape else None,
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
        """Remove os hooks do modelo e para o servidor."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if not self.server.stopping:
            self.server.stop()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        if error is None:
            self.store.set(state="finished")
        else:
            self.store.set(state="error", error=f"{kind.__name__}: {error}")

    # ================= hooks =================
    def _install(self):
        add = self._handles.append
        add(self.model.register_forward_pre_hook(self._root_pre, with_kwargs=True))
        for name, module in self.model.named_modules():
            if "parametrizations" in name.split("."):
                continue
            if self._is_leaf(module):
                add(module.register_forward_pre_hook(self._leaf_pre, with_kwargs=True))
                add(module.register_forward_hook(self._leaf_post, with_kwargs=True))
            elif module is not self.model:
                add(module.register_forward_pre_hook(self._scope_pre))
                add(module.register_forward_hook(self._scope_post))
        add(self.model.register_forward_hook(self._root_post, always_call=True))
        if self.optimizer is not None:
            add(self.optimizer.register_step_pre_hook(self._step_pre))
            add(self.optimizer.register_step_post_hook(self._step_post))

    def _is_leaf(self, module):
        # weight_norm e similares guardam os cálculos em um submódulo "parametrizations".
        children = [n for n, _ in module.named_children() if n != "parametrizations"]
        if children:
            return isinstance(module, nn.MultiheadAttention)
        if type(module).__module__.startswith("torch.") or type(module).__name__ == "Conv1D":
            return True
        # Camada própria com matriz de pesos: mostra as operações de dentro dela.
        return module is not self.model and all(
            p.dim() < 2 for p in module.parameters(recurse=False))

    def _sync(self):
        """GPUs executam em segundo plano. Sem esta espera, os tempos seriam falsos."""
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()

    def _should_capture(self, mode):
        s = self.store
        if self._origin == "playground" or s.paused:
            return True
        if mode == "train" and s.delay:
            return True
        return time.monotonic() - self._last_capture[mode] >= self._interval

    def _root_pre(self, module, args, kwargs):
        self._depth += 1
        if self._depth > 1:
            return
        mode = "train" if module.training and torch.is_grad_enabled() else "infer"
        if mode == "train":
            if self.optimizer is None and self._forwarded:
                self._finish_step()
            self._forwarded = True
        if self.store.state == "waiting":
            self.store.set(state="running")
        if not self._should_capture(mode):
            return
        self._last_capture[mode] = time.monotonic()
        rec = self._pass = _Pass(mode)
        rec.scopes, self._leaf = [], 0
        self._sync()
        now = time.perf_counter()
        if mode == "train" and self._last_end is not None:
            rec.phases["data"] = (now - self._last_end) * 1e3
        inputs = list(tensors((args, kwargs)))
        for i, t in enumerate(inputs):
            nid = "input" if i == 0 else f"input_{i + 1}"
            self._node(rec, nid, "Entrada", "input", [], t)
            rec.tags.set(t, nid)
        rec.overhead = 0.0
        self._mode = OpMode(self._on_op, lambda: self._busy or self._leaf > 0)
        self._mode.__enter__()
        rec.t_start = time.perf_counter()

    def _root_post(self, module, args, output):
        self._depth -= 1
        if self._depth > 0:
            return
        rec, self._pass = self._pass, None
        if rec is not None:
            self._mode.__exit__(None, None, None)
            self._mode = None
            self._sync()
            rec.t_forward = time.perf_counter()
            rec.phases["forward"] = (rec.t_forward - rec.t_start - rec.overhead) * 1e3
            out = next(tensors(output), None)
            if out is None:  # o forward terminou com erro
                return
            sources = rec.tags.sources(output)
            self._node(rec, "output", "Saída", "output", sources, out)
            rec.output = self._prediction(out)
            rec.details["@web"] = {**rec.web.payload(), "labels": self.labels} if rec.web else None
            rec.t_forward = time.perf_counter()
            if rec.mode == "infer":
                self._publish(rec)
            else:
                self._pending = rec
        # Script só de inferência: pausa e velocidade controlam cada chamada.
        if self._origin == "model" and self.store.step == 0 and not self._forwarded:
            self._gate()

    def _scope_pre(self, module, args):
        if self._pass:
            self._pass.scopes.append(self._names[module])

    def _scope_post(self, module, args, output):
        if self._pass and self._pass.scopes:
            self._pass.scopes.pop()

    def _leaf_pre(self, module, args, kwargs):
        rec = self._pass
        if not rec:
            return
        self._leaf += 1
        if self._leaf > 1:
            return
        rec.inputs = rec.tags.sources((args, kwargs))
        self._sync()
        rec.t_leaf = time.perf_counter()

    def _leaf_post(self, module, args, kwargs, output):
        rec = self._pass
        if not rec:
            return
        self._leaf -= 1
        if self._leaf > 0:
            return
        self._sync()
        now = time.perf_counter()
        out = next(tensors(output), None)
        if out is None:
            return
        name = self._names[module] or type(module).__name__
        nid = self._unique(rec, name)
        self._busy = True
        try:
            self._node(rec, nid, type(module).__name__, "module", rec.inputs, out,
                       ms=(now - rec.t_leaf) * 1e3, module=module, args=args, kwargs=kwargs)
            if (isinstance(module, nn.MultiheadAttention) and len(output) > 1
                    and output[1] is not None):
                rec.details[nid]["attention"] = summary.attention_maps(output[1])
            for t in tensors(output):
                rec.tags.set(t, nid)
        finally:
            self._busy = False
        rec.overhead += time.perf_counter() - now

    def _on_op(self, name, args, kwargs, out):
        """Operação solta, fora de qualquer camada."""
        rec = self._pass
        now = time.perf_counter()
        self._busy = True
        try:
            outs = list(tensors(out))
            sources = rec.tags.sources((args, kwargs))
            if not outs or not sources:
                return
            nid = sources[0]
            if name not in PASSTHROUGH:
                scope = rec.scopes[-1] + "." if rec.scopes else ""
                nid = self._unique(rec, scope + name)
                params = [self._param_names[id(t)] for t in tensors((args, kwargs))
                          if id(t) in self._param_names]
                self._node(rec, nid, name, "op", sources, outs[0], params=params,
                           args=args, kwargs=kwargs)
            for t in outs:
                rec.tags.set(t, nid)
        finally:
            self._busy = False
            rec.overhead += time.perf_counter() - now

    @staticmethod
    def _unique(rec, name):
        n = rec.calls[name] = rec.calls.get(name, 0) + 1
        return name if n == 1 else f"{name}#{n}"

    @torch.no_grad()
    def _node(self, rec, nid, kind_name, kind, inputs, t, ms=None, module=None, params=(),
              args=(), kwargs=None):
        own = []
        if module is not None:
            prefix = self._names[module]
            own = [(f"{prefix}.{n}" if prefix else n) for n, _ in module.named_parameters()]
        own = own or list(params)
        rec.nodes[nid] = {"type": kind_name, "kind": kind, "inputs": inputs, "params": own,
                          "info": module.extra_repr() if module is not None else ""}
        s = summary.stats(t)
        rec.data[nid] = {"shape": list(t.shape), "act": s, "ms": ms, "alerts": [],
                         "bytes": t.numel() * t.element_size(),
                         "thumb": summary.thumbnail(t)}
        rec.details[nid] = {"act": {"maps": summary.output_maps(t),
                                    "hist": summary.histogram(t)}}
        self._add_to_web(rec, nid, kind_name, inputs, t, module, args, kwargs,
                         self._param_names)
        alerts = rec.data[nid]["alerts"]
        if s["bad"]:
            alerts.append(["critical", f"{s['bad']} valores NaN ou infinitos na saída"])
        elif kind_name in ("ReLU", "relu"):
            dead = summary.dead_fraction(t)
            if dead and dead >= 0.5:
                alerts.append(["warning", f"{dead:.0%} das unidades ficaram em zero neste lote"])
        elif kind_name in SATURATING and s["size"]:
            lo, hi = SATURATING[kind_name]
            margin = (hi - lo) * 0.02
            sat = float(((t < lo + margin) | (t > hi - margin)).float().mean())
            if sat >= 0.5:
                alerts.append(["warning", f"{sat:.0%} das ativações estão saturadas"])
        if rec.mode == "train" and t.requires_grad and kind != "output":
            t.register_hook(lambda g: self._on_grad(rec, nid, g))
        elif rec.mode == "train" and t.requires_grad:
            t.register_hook(lambda g: self._mark_backward(rec))

    @staticmethod
    def _add_to_web(rec, *node):
        if rec.web is None:
            return
        try:
            rec.web.add(*node)
        except Exception as e:  # um modelo incomum não pode parar o treino por causa da teia
            rec.web = None
            warnings.warn(f"Neural: a teia não está disponível para este modelo ({e!r})")

    def _mark_backward(self, rec):
        if rec.open and rec.t_backward is None:
            self._sync()
            rec.t_backward = time.perf_counter()

    @torch.no_grad()
    def _on_grad(self, rec, nid, grad):
        if not rec.open:
            return
        self._mark_backward(rec)
        now = time.perf_counter()
        rec.data[nid]["grad"] = summary.stats(grad)
        rec.details[nid]["grad"] = {"maps": summary.output_maps(grad),
                                    "hist": summary.histogram(grad)}
        rec.backward_overhead += time.perf_counter() - now

    # ================= fim do passo =================
    def _step_pre(self, optimizer, args, kwargs):
        rec = self._pending
        if rec is None:
            return
        self._sync()
        now = time.perf_counter()
        if rec.t_backward is not None:
            rec.phases["loss"] = (rec.t_backward - rec.t_forward) * 1e3
            rec.phases["backward"] = (now - rec.t_backward - rec.backward_overhead) * 1e3
        self._before = {n: p.detach().clone() for n, p in self.model.named_parameters()
                        if p.requires_grad and p.grad is not None}
        self._sync()
        rec.t_optimizer = time.perf_counter()

    def _step_post(self, optimizer, args, kwargs):
        rec = self._pending
        if rec is not None:
            self._sync()
            rec.phases["optimizer"] = (time.perf_counter() - rec.t_optimizer) * 1e3
        self._finish_step()

    def _finish_step(self):
        rec, self._pending = self._pending, None
        self._forwarded = False
        self.store.step += 1
        now = time.monotonic()
        self._step_times.append(now)
        if now - self._last_rate > 0.5:
            self._last_rate = now
            span = self._step_times[-1] - self._step_times[0]
            self.store.set(rate=(len(self._step_times) - 1) / span if span > 0 else None)
        if rec is not None:
            self._collect_params(rec)
            self._publish(rec)
        self._gate()
        self._last_end = time.perf_counter()

    @torch.no_grad()
    def _collect_params(self, rec):
        params = dict(self.model.named_parameters())
        before, self._before = self._before or {}, None
        for nid, node in rec.nodes.items():
            if not node["params"]:
                continue
            grad_sq = weight_sq = delta_sq = 0.0
            size, seen_grad = 0, False
            for name in node["params"]:
                p = params[name]
                if not p.requires_grad:
                    continue
                ref = before.get(name, p)
                weight_sq += float(ref.float().square().sum())
                size += p.numel()
                if p.grad is not None:
                    seen_grad = True
                    grad = summary.to_float(p.grad)
                    grad_sq += float(grad.square().sum())
                    rec.details[nid].setdefault("pgrad", {})[name] = {
                        "maps": summary.param_maps(grad), "hist": summary.histogram(grad)}
                if name in before:
                    delta_sq += float((p.float() - ref.float()).square().sum())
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
            if before and weight_sq > 0 and math.isfinite(delta_sq):
                data["update"] = math.sqrt(delta_sq / weight_sq)
            if rms < VANISHING:
                alerts.append(["warning", f"Gradiente quase zero (RMS {rms:.1e})"])
            elif data["pgrad"] > EXPLODING:
                alerts.append(["warning", f"Gradiente muito alto (norma {data['pgrad']:.1e})"])

    @torch.no_grad()
    def _prediction(self, out):
        """Previsão da primeira amostra, só quando o usuário informou as classes."""
        if not self.labels or out.dim() != 2 or out.shape[1] != len(self.labels):
            return None
        row = summary.to_float(out[0]).cpu()
        if not torch.isfinite(row).all():
            return None
        is_prob = bool((row >= 0).all()) and abs(float(row.sum()) - 1) < 1e-3
        is_log = bool((row <= 0).all()) and abs(float(row.exp().sum()) - 1) < 1e-3
        prob = row if is_prob else row.exp() if is_log else row.softmax(0)
        top = prob.topk(min(10, len(row)))
        return [[self.labels[i], p] for p, i in zip(top.values.tolist(), top.indices.tolist())]

    @torch.no_grad()
    def _publish(self, rec):
        rec.open = False
        params = dict(self.model.named_parameters())
        for nid, node in rec.nodes.items():
            if node["params"]:
                rec.details[nid]["params"] = {
                    n: {"shape": list(params[n].shape), "maps": summary.param_maps(params[n]),
                        "hist": summary.histogram(params[n])} for n in node["params"]}
        nodes = [{"id": nid, "type": n["type"], "kind": n["kind"], "inputs": n["inputs"],
                  "info": n["info"], "size": sum(params[p].numel() for p in n["params"]),
                  "trainable": any(params[p].requires_grad for p in n["params"])}
                 for nid, n in rec.nodes.items()]
        gid = f"{hash(tuple((n['id'], n['type'], *n['inputs']) for n in nodes)) & 0xffffffffffff:x}"
        self.store.add_graph(gid, {
            "nodes": nodes, "total": sum(p.numel() for p in params.values())})
        lr = self.optimizer.param_groups[0].get("lr") if self.optimizer else None
        frame = {"graph": gid, "mode": rec.mode, "origin": self._origin,
                 "info": self._origin_info, "step": self.store.step, "time": time.time(),
                 "phases": rec.phases, "lr": float(lr) if lr is not None else None,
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
            c, h, w = shape
            x = torch.tensor(payload["pixels"], dtype=torch.float32)
            if x.numel() != h * w or not torch.isfinite(x).all():
                raise ValueError(f"O desenho deve ter {h}×{w} pixels.")
            x = x.clamp(0, 1).reshape(1, h, w).expand(c, h, w).clone()
            if preprocess:
                x = preprocess(x)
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
        device = next((p.device for p in self.model.parameters()), "cpu")
        modes = [(m, m.training) for m in self.model.modules()]
        self._origin, self._origin_info = "playground", info
        try:
            self.model.eval()
            with torch.no_grad():
                self.model(x.unsqueeze(0).to(device))
        finally:
            self._origin, self._origin_info = "model", None
            for m, training in modes:
                m.training = training
        return {"seq": self._last_seq}
