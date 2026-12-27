"""Captura de modelos clássicos: regressões, SVM, vizinhos, árvores, grupos e qualquer objeto com `predict`."""

import functools
import inspect
import json
import math
import time
import warnings

import numpy as np

from . import classic_layers as layers
from . import summary
from .classic_layers import dense, numeric
from .classic_panel import Panel
from .watcher import Stopped, Watcher
from .web import Column, WebBuilder

BATCH = 256
FITS = ("fit", "partial_fit", "fit_transform", "fit_predict")
USES = ("predict", "predict_proba", "decision_function", "transform")


SETS = {"validation_0": "treino", "validation_1": "teste", "learn": "treino", "validation": "teste",  # nomes que
        "training": "treino", "valid_0": "treino", "valid_1": "teste"}                                 # cada um usa


class Booster:
    """O xgboost.Booster só aceita DMatrix. Este recebe uma tabela comum."""

    def __init__(self, booster):
        self._booster = booster

    def get_booster(self):
        return self._booster

    def predict(self, x):
        import xgboost
        return self._booster.predict(xgboost.DMatrix(x))


class Hook:
    """Fica no lugar de um método do modelo."""

    def __init__(self, model, name, run):
        self.model, self.name, self.run = model, name, run
        self.original = getattr(model, name)
        functools.update_wrapper(self, self.original)

    def __call__(self, *args, **kwargs):
        return self.run(self.original, *args, **kwargs)

def rows(x, index):
    """Algumas linhas de uma tabela, lista, matriz esparsa ou vetor."""
    if x is None:
        return None
    if hasattr(x, "iloc"):
        return x.iloc[index]
    if hasattr(x, "shape") or hasattr(x, "toarray"):
        return x[index]
    return x[index] if isinstance(index, (slice, int)) else [x[i] for i in index]


def count(x):
    return x.shape[0] if hasattr(x, "shape") else len(x)


class Samples:
    """Os exemplos de teste, com a classe como posição na lista de classes."""

    def __init__(self, x, y, classes):
        self.x, self.y, self.classes = x, None if y is None else np.asarray(y), classes

    def __len__(self):
        return count(self.x)

    def __getitem__(self, i):
        if hasattr(self.x, "columns"):  # um valor vazio aparece como null
            x = {k: None if isinstance(v, float) and v != v else v for k, v in self.x.iloc[i].to_dict().items()}
        else:
            x = rows(self.x, i)
        x = dense(x).reshape(-1) if hasattr(x, "toarray") else x
        if self.y is None or self.y.ndim > 1:
            return x, None if self.y is None else self.y[i]
        y = self.y[i]
        where = np.flatnonzero(np.asarray(self.classes) == y) if self.classes is not None else []
        return x, int(where[0]) if len(where) else y


class ClassicWatcher(Watcher):
    classic = True

    def __init__(self, model, optimizer=None, *, data=None, **options):
        """`data`: (X, y) de teste, ou só X. As notas e a área de teste usam estes exemplos."""
        if data is not None and not isinstance(data, (tuple, list)):
            data = (data, None)
        elif data is not None and (len(data) != 2 or isinstance(data[0], (str, int, float))):
            data = (data, None)
        self._test, self._seen, self._read = data, None, []
        self._inside, self._panel, self._ready, self._given_labels = 0, None, False, options.get("labels")
        self._last_params = {}
        if type(model).__name__ == "Booster" and type(model).__module__.startswith("xgboost"):
            model = Booster(model)
        super().__init__(model, optimizer, **options)

    # ================= o modelo do usuário =================
    def _install(self):
        self._hooked = []
        for name in FITS + USES:
            if isinstance(getattr(type(self.model), name, None), type(None)) or not self._has(name):
                continue
            run = self._fit if name in FITS else self._use
            try:
                object.__setattr__(self.model, name, Hook(self.model, name, functools.partial(run, name)))
                self._hooked.append(name)
            except (AttributeError, TypeError):  # objeto sem atributos: use w.show(X)
                break
        if self._hooked and hasattr(self.model, "__getstate__"):
            # pickle, joblib e deepcopy salvam o modelo sem o Neural.
            original = self.model.__getstate__

            def state():
                now = original()
                return {k: v for k, v in now.items() if not isinstance(v, Hook) and v is not state} \
                    if isinstance(now, dict) else now
            object.__setattr__(self.model, "__getstate__", state)
            self._hooked.append("__getstate__")
        if self._is_fitted() and self._test is not None:
            self._after_fit(self._test[0], self._test[1], None, trained=False)

    def _has(self, name):
        try:
            return callable(getattr(self.model, name))
        except AttributeError:  # predict_proba, antes de escolher probability=True
            return False

    def _uninstall(self):
        for name in self._hooked:
            try:
                object.__delattr__(self.model, name)
            except AttributeError:
                pass
        self._hooked = []

    def _is_fitted(self):
        m = layers.steps(self.model)[1]
        if not hasattr(self.model, "fit"):
            return True  # uma função, um Booster, um resultado do statsmodels
        return any(k.endswith("_") and not k.startswith("_") for k in getattr(m, "__dict__", {})) or bool(
            getattr(m, "is_fitted", lambda: False)())

    def _fit(self, name, original, *args, **kwargs):
        if self._inside:
            return original(*args, **kwargs)
        try:
            given = inspect.signature(original).bind_partial(*args, **kwargs).arguments
        except (TypeError, ValueError):
            given = {}
        x = args[0] if args else next((given[k] for k in ("X", "x", "data", "raw_documents") if k in given), None)
        y = args[1] if len(args) > 1 else given.get("y", given.get("Y"))
        self.store.set(state="running")
        self._inside += 1
        self._live = 0
        undo = None
        start = time.perf_counter()
        try:
            if name in ("fit", "fit_predict", "fit_transform"):
                undo = self._follow(kwargs, x, y)
            result = original(*args, **kwargs)
        finally:
            self._inside -= 1
            if undo:
                undo()
        spent = (time.perf_counter() - start) * 1e3
        if x is not None:
            self._after_fit(x, y, spent, partial=name == "partial_fit")
        return result

    def _use(self, name, original, *args, **kwargs):
        if self._inside or not args and "X" not in kwargs:
            return original(*args, **kwargs)
        self._inside += 1
        try:
            start = time.perf_counter()
            out = original(*args, **kwargs)
            spent = (time.perf_counter() - start) * 1e3
            if self._should_capture("infer"):
                self._show("infer", args[0] if args else kwargs["X"], {"forward": spent})
        finally:
            self._inside -= 1
        if self.store.step == 0 and self._origin == "model":
            self._gate()
        return out

    # ---------- treino por rodadas ----------
    def _follow(self, kwargs, x, y):
        """Acompanha ao vivo os modelos que treinam em rodadas. Devolve a função que desfaz."""
        m = self.model
        root = type(m).__module__.split(".")[0]
        total = next((getattr(m, k, None) for k in ("n_estimators", "iterations") if getattr(m, k, None)), None)
        test = self._test if self._test is not None and self._test[1] is not None else None

        def names():
            return {**SETS, **self._sets(kwargs.get("eval_set"), x)}

        def tick(i, values):
            self._live = i
            self._advance(phase="train", batch=i, batches=total, unit="Rodada")
            self.store.step = i - 1
            self._forwarded = True
            self.log(**values)
            self._forwarded = False
            self.store.step = i
            self._gate()

        if root == "sklearn" and "monitor" in inspect.signature(type(m).fit).parameters:
            theirs = kwargs.get("monitor")

            def monitor(i, model, local):
                tick(i + 1, {"loss": model.train_score_[i]})
                return bool(theirs and theirs(i, model, local))
            kwargs["monitor"] = monitor
        elif root == "xgboost" and hasattr(m, "get_xgb_params"):
            import xgboost

            class Follow(xgboost.callback.TrainingCallback):
                def after_iteration(self, model, epoch, evals_log):
                    tick(epoch + 1, flat(evals_log, names()))
                    return False
            old = m.callbacks
            m.callbacks = [*(old or []), Follow()]
            self._add_eval(kwargs, m, x, y, test)
            return lambda: setattr(m, "callbacks", old)
        elif root == "lightgbm" and hasattr(m, "fit"):
            def follow(env):
                tick(env.iteration + 1, {f"{b} {names().get(a, a)}": v for a, b, v, *_ in env.evaluation_result_list or []})
            kwargs["callbacks"] = [*(kwargs.get("callbacks") or []), follow]
            self._add_eval(kwargs, m, x, y, test)
        elif root == "catboost" and hasattr(m, "fit"):
            class Follow:
                def after_iteration(self, info):
                    tick(info.iteration, flat(info.metrics or {}))
                    return True
            if str(getattr(m, "get_param", lambda _: "")("task_type")).upper() != "GPU":
                kwargs["callbacks"] = [*(kwargs.get("callbacks") or []), Follow()]
        return None

    def _sets(self, given, x):
        """O nome de cada conjunto da curva: treino, teste ou validação."""
        if not isinstance(given, (list, tuple)) or not all(isinstance(p, (list, tuple)) and p for p in given):
            return {}
        test = self._test[0] if self._test is not None else None
        out, extra = {}, 0
        for i, (data, *_) in enumerate(given):
            name = "treino" if data is x else "teste" if data is test else "validação"
            if name == "validação":
                extra += 1
                name += f" {extra}" if extra > 1 else ""
            out |= {f"validation_{i}": name, f"valid_{i}": name}
        return out

    def _add_eval(self, kwargs, m, x, y, test):
        """A loss do treino e do teste em cada rodada. Não muda o modelo."""
        if kwargs.get("eval_set") is None and "eval_X" not in kwargs and not getattr(m, "early_stopping_rounds", None):
            kwargs["eval_set"] = [(x, y)] + ([tuple(test)] if test else [])
            if type(m).__module__.startswith("xgboost"):
                kwargs.setdefault("verbose", False)

    # ================= depois do treino =================
    def _after_fit(self, x, y, spent, partial=False, trained=True):
        self._seen = (x, y)
        final = layers.steps(self.model)[1]
        classes = layers.known_classes(final)
        if self.labels is None and classes is not None and len(classes) <= 200:
            self.labels = [str(c) for c in classes]
        self._inside += 1
        try:
            start = time.perf_counter()
            self._panel = Panel(self, x, y, self._test)
            notes = self._panel.notes
            phases = {"fit": spent, "score": (time.perf_counter() - start) * 1e3}
            self._history(self._live if trained else 0, partial)
            self._offer(classes)
            if trained:
                self._forwarded = True
                self.log(**notes)
                self._show("train", x, phases)
                self._finish_step()
            else:
                self.store.set(state="running")
                self._show("infer", x, {})
        finally:
            self._inside -= 1

    def _history(self, live, partial):
        """As curvas que o modelo guardou enquanto treinava."""
        m = layers.steps(self.model)[1]
        curve = {}
        search = getattr(self.model, "cv_results_", None)
        if search is not None:
            curve["nota da busca"] = search.get("mean_test_score")
        elif live:
            self.store.step = live - 1  # o quadro pertence à última rodada
        elif not partial:
            for name, key in (("loss", "loss_curve_"), ("nota de validação", "validation_scores_"), ("loss", "train_score_")):
                if getattr(m, key, None) is not None and name not in curve:
                    curve[name] = getattr(m, key)
        for name, values in curve.items():
            values = np.asarray(values if values is not None else [], float).reshape(-1)
            for i, v in enumerate(values, 1):
                self.store.add_metrics(i, {name: float(v) if math.isfinite(v) else None})
            self.store.step = max(self.store.step, len(values) - 1)

    def _offer(self, classes):
        """A área de teste, com os exemplos de teste ou de treino."""
        if self._play is not None and not self._ready:
            return  # a pessoa configurou com w.playground
        if not (hasattr(self.model, "predict") or callable(self.model)):
            return
        x, y = self._test if self._test is not None else self._seen
        self._ready = True
        super().playground(samples=Samples(x, y, classes))

    def playground(self, *args, **kwargs):
        self._ready = False
        return super().playground(*args, **kwargs)

    def _image_size(self, shape):
        return (1, *shape) if len(shape) == 2 else tuple(shape)

    # ================= API =================
    def show(self, x):
        """Mostra o modelo com estas amostras, sem treinar."""
        self._inside += 1
        try:
            self._show("infer", x, {})
        finally:
            self._inside -= 1
        return self

    def learn(self, x, y=None, parts=10, seed=0):
        """Treina com cada vez mais exemplos e mostra a curva de aprendizado.

        No fim, o modelo está treinado com todos os exemplos, como em `model.fit(x, y)`. Use para ver um
        modelo que aprende de uma só vez, como o SVM ou os vizinhos.
        """
        total = count(x)
        order = np.random.default_rng(seed).permutation(total)
        labels = None if y is None else np.asarray(y)
        if labels is not None and labels.ndim == 1 and hasattr(layers.steps(self.model)[1], "predict_proba") or \
                labels is not None and labels.ndim == 1 and labels.dtype.kind in "OUSb":
            # Dois exemplos de cada classe vêm primeiro: o modelo precisa conhecer todas.
            known, code = np.unique(labels, return_inverse=True)
            if len(known) <= max(2, total // 10):
                first = [i for c in range(len(known)) for i in order[code[order] == c][:2]]
                order = np.concatenate([first, order[~np.isin(order, first)]]).astype(int)
                least = len(first)
            else:
                least = 2
        else:
            least = 2
        sizes = np.unique(np.linspace(max(least, total // parts), total, parts).round().astype(int))
        for i in self.epochs(len(sizes)):
            self._advance(unit="Etapa")
            n = int(sizes[i - 1])
            keep = np.sort(order[:n]) if n < total else slice(None)
            self._forwarded = True  # a métrica vai para o passo que começa
            self.log(exemplos=n)
            try:
                self.model.fit(rows(x, keep), *([] if y is None else [rows(y, keep)]))
            except ValueError:
                if n == total:
                    raise
                continue  # poucos exemplos para este modelo
        return self.model

    # ================= quadro =================
    def _show(self, mode, x, phases):
        try:
            self._frame(mode, x, phases)
        except Stopped:
            raise
        except Exception as e:  # um modelo incomum não pode parar o programa
            self._pass = None
            if self._origin == "playground":
                raise
            warnings.warn(f"Neural: não foi possível mostrar este modelo ({type(e).__name__}: {e})")

    def _frame(self, mode, x, phases):
        batch = rows(x, slice(0, BATCH))
        if not hasattr(batch, "toarray") and not hasattr(batch, "iloc") and numeric(batch) is not None:
            batch = np.asarray(batch)
        start = time.perf_counter()
        names = self.inputs
        read = layers.Reader(self.model, batch, names, self.labels).layers
        self._read = read
        self._last_params = {f"{a.id}.{k}": v for a in read for k, v in a.weights.items()}
        rec = self._begin(mode, [])
        rec.phases = {**phases}
        rec.phases.setdefault("forward", (time.perf_counter() - start) * 1e3)
        web = WebBuilder()
        web.add = lambda *a, **k: None  # as colunas vêm das camadas, com as ligações
        rec.web = web
        for a in read:
            draw(web, a)
            info = a.info
            self._node(rec, a.id, a.type, {"input": "input", "output": "output"}.get(a.id, "module"), a.inputs,
                       summary.Array(a.out.astype(np.float32)), info=info,
                       params=[f"{a.id}.{k}" for k in a.weights])
        self._answer(rec, read[-1])
        rec.details["@web"] = {**web.payload(), "labels": self.labels if read[-1].names else None, "inputs": None}
        if self._panel is not None:
            rec.details["@map"] = self._panel.payload(batch, mode)
        self._publish(rec)

    def _answer(self, rec, out):
        row = out.out[0]
        m = layers.steps(self.model)[1]
        if out.names and len(row) > 1 and np.isfinite(row).all():
            if hasattr(m, "predict_proba") and abs(row.sum() - 1) < 1e-3 and (row >= 0).all():
                rec.output = [[out.names[i], float(row[i])] for i in np.argsort(-row)[:10]]
            elif rec.mode == "infer":
                name = "Classe" if layers.known_classes(m) is not None else "Grupo"
                rec.answer = [{"name": name, "kind": "text", "text": out.names[int(row.argmax())]}]
        elif self.scale is not None and len(row) == 1:
            rec.output = self._measure(float(row[0]))
        elif rec.mode == "infer":
            rec.answer = self._describe({"Resposta": float(row[0])} if len(row) == 1 else out.out)
        if rec.mode == "infer" and self.answer is not None:
            rec.answer = self._describe(out.out)

    # ================= Watcher =================
    def _params(self):
        return {k: (np.shape(v), True) for k, v in self._last_params.items()}

    def _param(self, name):
        return np.asarray(self._last_params[name], np.float32)

    def _collect_params(self, rec):
        pass

    def _learning_rate(self):
        return None

    def _set_learning_rate(self, value):
        pass

    def _is_tensor(self, x):
        return False

    def _plain(self, x):
        return None

    def _numpy(self, x):
        return np.asarray(x, np.float32)

    def _answers(self, output):
        return []

    def _drawing(self, pixels, shape, preprocess):
        x = pixels.reshape(shape)
        x = np.asarray(preprocess(x)) if preprocess else x
        like = (self._test or self._seen or (None,))[0]
        # Uma tabela tem um pixel em cada coluna.
        return x.reshape(-1) if x.ndim > 1 and np.ndim(like) == 2 else x

    def _own_input(self, payload):
        """Uma linha de tabela pode ter valores vazios: `null` no texto."""
        like, given = self._template, None
        if isinstance(like, dict) and isinstance(payload.get("text"), str):
            try:
                given = json.loads(payload["text"])
            except ValueError:
                pass
        if self._reader is not None or not isinstance(given, dict):
            return super()._own_input(payload)
        empty = [k for k in like if str(k) in given and given[str(k)] is None]
        full = {**given, **{str(k): like[k] for k in empty}}
        text = json.dumps(full, ensure_ascii=False, default=lambda v: v.item())
        return {**super()._own_input({**payload, "text": text}), **dict.fromkeys(empty)}

    def _predict(self, x):
        if self._runner is not None:
            return self._runner(x)
        like = (self._test or self._seen or (None,))[0]
        if isinstance(x, dict):
            import pandas
            for k, t in getattr(like, "dtypes", {}).items():
                known = getattr(t, "categories", None)
                if known is not None and x.get(k) is not None and x[k] not in known:
                    raise ValueError(f"{k}: use uma destas opções: {', '.join(map(str, known[:40]))}.")
            x = pandas.DataFrame([x])
            if hasattr(like, "dtypes"):
                x = x.astype({k: t for k, t in like.dtypes.items() if k in x and str(t) != str(x[k].dtype)
                              and not (getattr(t, "kind", "") in "iub" and x[k].isna().any())})
                x = x.astype({k: float for k in x if x[k].dtype == object and x[k].isna().any()
                              and getattr(like.dtypes.get(k), "kind", "O") in "iub"})
        elif isinstance(x, (str, bytes)):
            x = [x]
        else:
            x = np.asarray(x)[None]
        self._show_one(x)

    def _show_one(self, x):
        self._inside += 1
        try:
            self._show("infer", x, {})
        finally:
            self._inside -= 1


def draw(web, a):
    """Uma camada como coluna da teia."""
    sample = np.asarray(a.out[0], np.float32)
    depth = max((web.columns[i].depth for i in a.inputs if i in web.columns), default=-1) + 1
    col = web.columns[a.id] = ClassicColumn(a.id, a.type, len(sample), True, sample, a.out.size, depth)
    col.tags, col.unit, col.whole = a.names, a.unit, a.total
    web.of[a.id] = a.id
    linked = {k.source for k in a.links}
    for k in a.links:
        web._matrix_link(web.columns[k.source], col, np.asarray(k.weight, np.float64), np.asarray(k.signal, np.float64),
                         k.kind if k.kind != "identity" else "weight", False)
    web.links += [{"from": i, "to": a.id, "kind": "group", "total": 0} for i in a.inputs if i not in linked]


class ClassicColumn(Column):
    def payload(self):
        return {**super().payload(), "tags": self.tags, "unit": self.unit,
                "count": self.count, "whole": self.whole}


def flat(log, names=SETS):
    """{"loss de teste": valor} a partir de {conjunto: {medida: [valores]}}."""
    return {f"{metric} {names.get(where, where)}": values[-1] if not isinstance(values[-1], tuple) else values[-1][0]
            for where, metrics in log.items() for metric, values in metrics.items() if len(values)}
