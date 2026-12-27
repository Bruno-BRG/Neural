"""Captura de modelos PyTorch: ativações, gradientes, pesos e tempos."""

import inspect
import math
import sys
import time

import numpy as np
import torch
from torch import nn

from . import anything, summary, torch_weights
from .multi import Team
from .torch_weights import to_float, to_numpy
from .tracer import PASSTHROUGH, OpMode, tensors
from .watcher import Watcher


class TorchArray(summary.Array):
    """Faz as contas do tensor inteiro onde ele está e copia só a parte mostrada."""

    def __init__(self, t, batch_axis=0):
        self.raw, self.batch_axis = torch_weights.dense(t.detach()), batch_axis

    @property
    def size(self):
        return self.raw.numel()

    @property
    def nbytes(self):
        return self.raw.numel() * self.raw.element_size()

    def first(self):
        t = self.raw
        return to_numpy(t.select(self.batch_axis, 0) if t.dim() >= 2 and t.numel() else t)

    def flat(self, limit=summary.HIST_SAMPLE):
        t = self.raw.reshape(-1)
        return to_numpy(t[:: math.ceil(t.numel() / limit)] if t.numel() > limit else t)

    @torch.no_grad()
    def stats(self):
        t = to_float(self.raw).reshape(-1)
        size = t.numel()
        if size == 0:
            return {"size": 0, "bad": 0}
        finite = torch.isfinite(t)
        bad = size - int(finite.sum())
        if bad:
            t = t[finite]
            if t.numel() == 0:
                return {"size": size, "bad": bad}
        return summary.pack_stats(size, bad, *torch.stack([
            t.mean(), t.std(unbiased=False), t.min(), t.max(),
            (t == 0).float().mean(), t.square().mean().sqrt()]).tolist())

    def dead(self):
        t = self.raw
        if t.dim() < 2 or t.shape[0] < 8:
            return None
        dims = [d for d in range(t.dim()) if d != 1]
        return float((t.abs().amax(dim=dims) == 0).float().mean())

    def near(self, lo, hi):
        return float(((self.raw < lo) | (self.raw > hi)).float().mean())


class TorchWatcher(Watcher):
    # ================= hooks =================
    def _install(self):
        """Só o modelo inteiro fica com hooks o tempo todo. As camadas recebem os seus em cada captura:
        os outros passos ficam rápidos, e um modelo de `torch.compile` continua compilado."""
        self._root = getattr(self.model, "_orig_mod", self.model)
        self._mode, self._before, self._handles, self._inner = None, None, [], []
        self._stance = self._compiled = None
        self._scan()
        add = self._handles.append
        if getattr(self.model, "_compiled_call_impl", None) is not None:  # model.compile()
            self._compiled = self.model._compiled_call_impl
            self.model._compiled_call_impl = self._call_compiled
        else:
            add(self.model.register_forward_pre_hook(self._hook_pre, with_kwargs=True))
            if self._is_leaf(self.model):  # o modelo é uma só camada
                self._hook(self.model, add)
            add(self.model.register_forward_hook(self._hook_post, always_call=True))
        if self.optimizer is not None:
            add(self.optimizer.register_step_pre_hook(self._step_pre))
            add(self.optimizer.register_step_post_hook(self._step_post))

    def _uninstall(self):
        self._stop_pass()
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self._compiled is not None:
            self.model._compiled_call_impl, self._compiled = self._compiled, None

    def _call_compiled(self, *args, **kwargs):
        self._root_pre(self.model, args, kwargs)
        output = None
        try:
            output = self._compiled(*args, **kwargs)
            return output
        finally:
            self._root_post(self.model, args, output)

    def _scan(self):
        """Nomes das camadas e dos pesos. O modelo pode mudar durante o treino."""
        def clean(name):
            return ".".join(p for p in name.split(".") if p != "_orig_mod")
        self._names = {m: clean(n) for n, m in self._root.named_modules()}
        self._weights = {clean(n): p for n, p in self._root.named_parameters()}
        self._param_names = {id(p): n for n, p in self._weights.items()}

    def _hook(self, module, add):
        if self._is_leaf(module):
            add(module.register_forward_pre_hook(self._leaf_pre, with_kwargs=True))
            add(module.register_forward_hook(self._leaf_post, with_kwargs=True))
        elif module is not self._root:
            add(module.register_forward_pre_hook(self._scope_pre))
            add(module.register_forward_hook(self._scope_post))

    def _start_pass(self):
        self._scan()
        if self._root is not self.model or self._compiled is not None or any(
                "_orig_mod" in m._modules or getattr(m, "_compiled_call_impl", None) for m in self._names):
            if hasattr(torch.compiler, "set_stance"):  # PyTorch 2.6 ou mais novo
                self._stance = torch.compiler.set_stance("force_eager")  # só este passo, sem compilar
                self._stance.__enter__()
        for module, name in self._names.items():
            if module is not self.model and "parametrizations" not in name.split("."):
                self._hook(module, self._inner.append)

    def _stop_pass(self):
        for h in self._inner:
            h.remove()
        self._inner.clear()
        if self._stance is not None:
            self._stance.__exit__(None, None, None)
            self._stance = None

    def _is_leaf(self, module):
        # weight_norm e similares guardam os cálculos em um submódulo "parametrizations".
        children = [n for n, _ in module.named_children() if n != "parametrizations"]
        if children:
            return isinstance(module, nn.MultiheadAttention)
        if type(module).__module__.startswith("torch.") or type(module).__name__ == "Conv1D":
            return True
        # Camada própria com matriz de pesos: mostra as operações de dentro dela.
        return module is not self._root and all(
            p.dim() < 2 for p in module.parameters(recurse=False))

    def _sync(self):
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()

    # O programa pode chamar torch.compile(model) depois do watch. Os hooks não entram na compilação.
    def _hook_pre(self, module, args, kwargs):
        if not torch.compiler.is_compiling():
            self._root_pre(module, args, kwargs)

    def _hook_post(self, module, args, output):
        if not torch.compiler.is_compiling():
            self._root_post(module, args, output)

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
        self._start_pass()
        given = list(tensors((args, kwargs)))
        if self._origin == "model":  # para montar os testes do mesmo modo
            self._call = (len(args), list(kwargs), given[0].dim() if given else None)
        rec = self._begin(mode, [(t, TorchArray(t)) for t in given])
        self._mode = OpMode(self._on_op, lambda: self._busy or self._leaf > 0)
        self._mode.__enter__()
        rec.t_start = time.perf_counter()

    def _root_post(self, module, args, output):
        self._depth -= 1
        if self._depth > 0:
            return
        rec, self._pass = self._pass, None
        if rec is not None:
            self._stop_pass()
            self._mode.__exit__(None, None, None)
            self._mode = None
            out = next(tensors(output), None)
            if output is None and sys.exc_info()[0] is not None:  # o forward terminou com erro
                return
            if rec.mode == "train" and out is not None and out.requires_grad:
                out.register_hook(lambda g: self._mark_backward(rec))
            self._end_forward(rec, rec.tags.sources(tensors(output)),
                              None if out is None else TorchArray(out), self._members(), output)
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
        given = list(tensors((args, kwargs)))
        rec.inputs = rec.tags.sources(given)
        if not rec.inputs and any(torch._C._functorch.is_functorch_wrapped_tensor(t) for t in given):
            rec.inputs = list(rec.nodes)[-1:]  # o vmap troca o tensor por outro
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
        prefix, kind = self._names[module], type(module).__name__
        nid = rec.unique(prefix or kind)
        self._busy = True
        try:
            params = [self._param_names[id(p)] for p in module.parameters() if id(p) in self._param_names]
            self._add(rec, nid, kind, "module", rec.inputs, out, args, kwargs, module,
                      ms=(now - rec.t_leaf) * 1e3, params=params, info=module.extra_repr())
            if (isinstance(module, nn.MultiheadAttention) and len(output) > 1
                    and output[1] is not None):
                rec.details[nid]["attention"] = summary.attention_maps(to_numpy(output[1][0]))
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
            sources = rec.tags.sources(tensors((args, kwargs)))
            if not outs or not sources:
                return
            nid = sources[0]
            if name not in PASSTHROUGH:
                scope = rec.scopes[-1] + "." if rec.scopes else ""
                nid = rec.unique(scope + name)
                params = [self._param_names[id(t)] for t in tensors((args, kwargs))
                          if id(t) in self._param_names]
                self._add(rec, nid, name, "op", sources, outs[0], args, kwargs, params=params)
            for t in outs:
                rec.tags.set(t, nid)
        finally:
            self._busy = False
            rec.overhead += time.perf_counter() - now

    @torch.no_grad()
    def _add(self, rec, nid, kind_name, kind, inputs, t, args, kwargs, module=None, **node):
        unbatched = isinstance(module, torch_weights.CONVS) and t.dim() < module.weight.dim()
        array = TorchArray(t[None] if unbatched else t, torch_weights.batch_axis(t, module))
        self._node(rec, nid, kind_name, kind, inputs, array, **node, web=lambda: {
            "weights": torch_weights.read(kind_name, module, args, kwargs, t, self._param_names),
            "role": "matrix" if module is None and node.get("params") and kind_name in torch_weights.MIXERS
                    else torch_weights.role(module)})
        if rec.mode == "train" and t.requires_grad:
            t.register_hook(lambda g: self._record_grad(
                rec, nid, lambda: TorchArray(g, array.batch_axis)))

    # ================= pesos =================
    def _step_pre(self, optimizer, args, kwargs):
        def save():
            self._before = {n: p.detach().clone() for n, p in self._weights.items()
                            if p.requires_grad and p.grad is not None}
        if self._pending is not None:
            self._before_optimizer(self._pending, save)

    def _step_post(self, optimizer, args, kwargs):
        if self._pending is not None:
            self._after_optimizer(self._pending)
        if not self._forwarded and self._last_seq is None and self.store.step == 3 \
                and "torch._dynamo" in sys.modules:
            self.store.set(note="O modelo foi compilado depois do neural.watch, e a tela não vê as camadas. "
                                "Use neural.watch(torch.compile(model), ...).")
        try:
            self._finish_step()
        finally:
            self._before = None

    def _params(self):
        return {n: (tuple(p.shape), p.requires_grad) for n, p in self._weights.items()}

    def _param(self, name):
        return to_numpy(self._weights[name])

    @torch.no_grad()
    def _update(self, name):
        p = self._weights[name]
        before = (self._before or {}).get(name)
        weight = to_float(p if before is None else before)
        grad = None if p.grad is None else to_float(p.grad)
        return (float(weight.square().sum()),
                None if grad is None else float(grad.square().sum()),
                None if before is None else float((to_float(p) - weight).square().sum()),
                None if grad is None else to_numpy(grad))

    def _learning_rate(self):
        lr = self.optimizer.param_groups[0].get("lr") if self.optimizer else None
        return float(lr) if lr is not None else None

    def _set_learning_rate(self, value):
        for group in self.optimizer.param_groups if self.optimizer else ():
            if torch.is_tensor(group.get("lr")):
                group["lr"].fill_(value)
            else:
                group["lr"] = value

    # ================= testes =================
    _call = None   # (argumentos, nomes, dimensões do primeiro tensor) na última chamada do programa

    def _numpy(self, x):
        return to_numpy(x) if torch.is_tensor(x) else super()._numpy(x)

    def _is_tensor(self, x):
        return torch.is_tensor(x)

    def _plain(self, x):
        if not torch.is_tensor(x):
            return None
        x = torch_weights.dense(x.detach()).cpu().resolve_conj().resolve_neg()
        try:
            return x.numpy()
        except TypeError:  # bfloat16 e outros tipos que o NumPy não tem
            return x.float().numpy()

    def _answers(self, output):
        return [TorchArray(t) for t in tensors(output)]

    def _spec(self, x):
        if not torch.is_tensor(x):
            return super()._spec(x)
        a = self._plain(x[:0] if x.dim() and x.layout == torch.strided and not x.is_nested else x)
        return tuple(x.shape), a.dtype, lambda v: torch.from_numpy(np.array(v)).to(x.dtype)

    def _members(self):
        if not isinstance(self.model, Team) or len(self.model.outputs) < 2:
            return {}
        return {name: TorchArray(t) for name, t in self.model.outputs.items()}

    def _drawing(self, pixels, shape, preprocess):
        x = torch.from_numpy(pixels)[None].expand(*shape).clone()
        return preprocess(x) if preprocess else x

    def _arguments(self, x, device):
        """Um lote com uma amostra, dado ao modelo como o programa faz."""
        count, names, dims = self._call or (None, [], None)
        if x is None and (count == 0 or count is None and not self._needed()):
            return (), {}
        first = next(tensors(x), None)
        alone = first is not None and dims is not None and first.dim() == dims  # sem o eixo do lote

        def batch(v):
            if isinstance(v, (np.ndarray, np.generic)) and v.dtype.kind in "biufc":
                v = torch.from_numpy(np.array(v))
            elif isinstance(v, (bool, int, float, complex)):
                return torch.tensor(v if alone else [v], device=device)
            if torch.is_tensor(v):
                return (v if alone else v.unsqueeze(0)).to(device)
            return [v] if isinstance(v, (str, bytes)) and not alone else v

        if anything.numbers(x):
            x = torch.as_tensor(x)
            alone = x.dim() == dims
        x = anything.rebuild(x, batch)
        if isinstance(x, dict) and (names and not count or count is None and self._takes(x)):
            return (), dict(x)
        if isinstance(x, (tuple, list)) and len(x) > 1 and (
                count == len(x) if count is not None else self._needed() == len(x)):
            return tuple(x), {}
        if isinstance(x, (tuple, list)) and names and count is not None and count + len(names) == len(x):
            return tuple(x[:count]), dict(zip(names, x[count:]))
        return (x,), {}

    def _parameters(self):
        try:
            return [p for p in inspect.signature(self.model.forward).parameters.values()
                    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
        except (TypeError, ValueError):
            return []

    def _needed(self):
        """Quantos valores o forward exige."""
        return sum(p.default is p.empty for p in self._parameters())

    def _takes(self, names):
        """O forward tem um parâmetro para cada nome."""
        return bool(names) and set(names) <= {p.name for p in self._parameters()}

    def _predict(self, x):
        device = next((p.device for p in self.model.parameters()), "cpu")
        modes = [(m, m.training) for m in self.model.modules()]
        try:
            try:
                self.model.eval()
            except NotImplementedError:  # um modelo de torch.export
                pass
            with torch.no_grad():
                if self._runner is not None:
                    return self._runner(x)
                args, kwargs = self._arguments(x, device)
                self.model(*args, **kwargs)
        finally:
            for m, training in modes:
                m.training = training
