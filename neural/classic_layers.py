"""Lê modelos clássicos (scikit-learn, XGBoost, LightGBM...) como camadas de neurônios.

Cada camada é uma etapa real do cálculo, para um lote de amostras. Em um SVM, por exemplo, os neurônios
são os vetores de suporte e o valor é o kernel. Os sinais das ligações são as parcelas da conta da
primeira amostra. Um modelo que não conhecemos usa o efeito medido de cada entrada na resposta.
"""

from dataclasses import dataclass, field

import numpy as np

MAX_UNITS = 400      # neurônios por camada; ficam os que mais pesam na primeira amostra
MAX_TREES = 200
MAX_ROUNDS = 64      # rodadas de um XGBoost, medidas uma a uma
MAX_LEVELS = 8       # níveis de uma árvore
LEVEL_UNITS = 128
EFFECT_INPUTS = 120  # entradas medidas em um modelo desconhecido
EFFECT_ROWS = 16


@dataclass
class Link:
    source: str
    weight: np.ndarray        # [neurônios desta camada, neurônios da origem]
    signal: np.ndarray        # a parcela da primeira amostra, no mesmo formato
    kind: str = "weight"


@dataclass
class Layer:
    id: str
    type: str
    out: np.ndarray           # [amostras, neurônios]
    inputs: list
    links: list = field(default_factory=list)
    names: list = None        # nome de cada neurônio
    unit: str = "neurônio"
    info: str = ""
    weights: dict = field(default_factory=dict)
    total: int = None         # neurônios de verdade, se nem todos aparecem


def dense(x):
    if hasattr(x, "toarray"):
        x = x.toarray()
    a = np.asarray(x)
    return a.astype(np.float64) if a.dtype.kind in "biuf" else a


def numeric(x):
    """[amostras, valores] em NumPy, ou None se há textos ou outros tipos."""
    if hasattr(x, "toarray"):
        return x if x.dtype.kind in "biuf" else None
    try:
        a = np.asarray(x)
        if a.dtype.kind == "O":
            a = a.astype(np.float64)
    except (TypeError, ValueError):
        return None
    return a.reshape(len(a), -1).astype(np.float64) if a.dtype.kind in "biuf" and a.ndim >= 1 else None


class Table:
    """Uma tabela com categorias ou textos em colunas. Cada categoria vira um número, e volta."""

    def __init__(self, x):
        self.columns, self.kinds = list(x.columns), []
        for c in range(len(self.columns)):
            col = x.iloc[:, c]
            if getattr(col.dtype, "kind", "O") in "biuf":
                self.kinds.append(None)
            else:
                known = getattr(col.dtype, "categories", None)
                self.kinds.append(list(known if known is not None else dict.fromkeys(col.dropna())))
        self.numbers = np.array([i for i, k in enumerate(self.kinds) if k is None], int)
        codes = self.encode(x)
        self.usual = np.array([middle(codes[:, i]) if k is None else most_common(codes[:, i])
                               for i, k in enumerate(self.kinds)], float)

    @staticmethod
    def fits(x):
        return hasattr(x, "iloc") and hasattr(x, "columns") and any(
            getattr(t, "kind", "O") not in "biuf" for t in x.dtypes)

    def encode(self, x):
        out = np.full((len(x), len(self.columns)), np.nan)
        for i, known in enumerate(self.kinds):
            col = x.iloc[:, i]
            if known is None:
                out[:, i] = np.asarray(col, float)
            else:
                at = {k: j for j, k in enumerate(known)}
                out[:, i] = [at.get(v, np.nan) if v == v and v is not None else np.nan for v in col.astype(object)]
        return out

    def decode(self, codes, like):
        """A tabela com os mesmos nomes e tipos de `like`."""
        import pandas
        out = {}
        for i, known in enumerate(self.kinds):
            v = codes[:, i]
            if known is not None:
                v = np.array([None if a != a else known[int(a)] for a in v], object)
            out[i] = pandas.Series(v, dtype=like.dtypes.iloc[i] if known is not None else None)
        out = pandas.DataFrame(out)
        out.columns = self.columns
        return out

    def text(self, i, v):
        """O valor como a pessoa conhece. Um número continua número."""
        if v != v:
            return "vazio"
        return float(v) if self.kinds[i] is None else str(self.kinds[i][int(v)])


def middle(v):
    v = v[~np.isnan(v)]
    return float(np.median(v)) if len(v) else 0.0


def most_common(v):
    v = v[~np.isnan(v)].astype(int)
    return float(np.bincount(v).argmax()) if len(v) else np.nan


def short(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (float, np.floating)):
        return f"{v:.3g}".replace(".", ",")
    return str(v)


def known_classes(m):
    c = getattr(m, "classes_", None)
    return None if c is None or isinstance(c, list) or not len(c) else c


def is_outlier(m):
    """Procura exemplos diferentes: a resposta é -1 ou 1."""
    return hasattr(m, "offset_") and hasattr(m, "predict") and known_classes(m) is None


def inner(model):
    """O modelo treinado dentro de uma busca de parâmetros."""
    while hasattr(model, "best_estimator_"):
        model = model.best_estimator_
    return model


def steps(model):
    """([(nome, etapa que prepara)], modelo final)"""
    model = inner(model)
    if not (hasattr(model, "steps") and hasattr(model, "named_steps")):
        return [], model
    before, final = [], None
    for name, step in model.steps:
        if step is None or isinstance(step, str):  # "passthrough"
            continue
        if final is not None:
            before.append(final)
        final = (name, step)
    if final is None:
        return [], None
    more, last = steps(final[1])
    return before + more, last


def prepare(model, x, until=None):
    """Os dados como o modelo final recebe."""
    for _, step in steps(model)[0]:
        x = step.transform(x)
    return x


def is_classifier(model):
    m = steps(model)[1]
    return getattr(m, "classes_", None) is not None or getattr(m, "_estimator_type", None) == "classifier"


def scores(model, x):
    """[amostras, respostas]: probabilidades, decisão ou valor. Serve para medir efeitos."""
    for name in ("predict_proba", "decision_function", "score_samples", "predict", "transform"):
        f = getattr(model, name, None)
        if f is None:
            continue
        try:
            out = f(x)
            if isinstance(out, list):  # várias respostas
                out = np.concatenate([np.asarray(o) for o in out], 1)
            out = dense(out)
            if out.dtype.kind == "f":
                return out.reshape(len(out), -1)
            if name == "predict":
                known, code = np.unique(out, return_inverse=True)
                return np.eye(len(known))[code.reshape(-1)]
        except (AttributeError, NotImplementedError, ValueError, TypeError):
            continue
    if callable(model):
        out = dense(model(x))
        return out.reshape(len(out), -1)
    raise TypeError(f"{type(model).__name__} não tem predict nem transform.")


def one_hot(model, x, classes=None):
    y = np.asarray(model.predict(x)).reshape(-1)
    known = list(classes if classes is not None else np.unique(y))
    where = {k: i for i, k in enumerate(np.asarray(known).tolist())}
    out = np.zeros((len(y), len(known)))
    for i, v in enumerate(y.tolist()):
        if v in where:
            out[i, where[v]] = 1
    return out, known


class Reader:
    """Monta a lista de camadas de um modelo treinado."""

    def __init__(self, model, x, names=None, labels=None):
        self.layers, self.labels = [], labels
        before, final = steps(model)
        n = numeric(x)
        if n is None:
            names = names or ([str(c) for c in x.columns] if hasattr(x, "columns") else None)
            count = len(names) if names else 1
            self.add(Layer("input", "Entrada", np.zeros((len(x), count)), [], names=names, unit="coluna"
                           if names else "texto"))
            self.keep = None
        else:
            if names is None:
                names = ([str(c) for c in x.columns] if hasattr(x, "columns")
                         else list(getattr(final, "feature_names_in_", [])) if not before else None) or None
            if not hasattr(n, "toarray") and np.isnan(n).any():  # um valor vazio não acende
                n = np.nan_to_num(n)
            self.data("input", "Entrada", n, [], names)
        for name, step in before:
            x = self.transform(name, step, x)
        if final is not None:
            self.final(final, x)

    def add(self, layer):
        self.layers.append(layer)
        return layer

    @property
    def last(self):
        return self.layers[-1]

    def data(self, id, type, x, inputs, names=None, unit="entrada", info="", weights=None):
        """Uma camada de valores. Se há muitos, ficam os maiores da primeira amostra."""
        total, keep = x.shape[1], None
        if hasattr(x, "toarray") or total > 1024:
            row = np.abs(dense(x[:1])).reshape(-1)
            limit = max(1, min(MAX_UNITS, int((row != 0).sum())) if hasattr(x, "toarray") else MAX_UNITS)
            if total > limit:
                keep = np.sort(np.argsort(-row, kind="stable")[:limit])
                x = x[:, keep]
        self.keep, self.x = keep, dense(x)
        if names is not None and len(names) == total:
            names = [str(n) for n in (names if keep is None else np.asarray(names, object)[keep])]
        else:
            names = None if keep is None else [str(k) for k in keep]
        return self.add(Layer(id, type, self.x, inputs, names=names, unit=unit, info=info,
                              weights=weights or {}, total=total))

    def cut(self, w):
        """Só as colunas da entrada que aparecem."""
        w = dense(w)
        w = w.reshape(1, -1) if w.ndim == 1 else w
        return w if self.keep is None else w[:, self.keep]

    # ---------- preparação ----------
    def transform(self, name, step, x):
        before, old = self.last, self.keep
        out = step.transform(x)
        n = numeric(out)
        kind = type(step).__name__
        if n is None:
            self.add(Layer(name, kind, np.zeros((len(out), 1)), [before.id], unit="texto"))
            return out
        try:
            names = [str(f).split("__")[-1] for f in step.get_feature_names_out()]
        except Exception:
            names = list(before.names) if before.names and n.shape[1] == len(before.names) else None
        layer = self.data(name, kind, n, [before.id], names, info=settings(step),
                          weights=learned(step))
        w = None
        parts = getattr(step, "components_", None)
        width = before.total or before.out.shape[1]
        if parts is not None and np.shape(parts) == (n.shape[1], width):
            w = dense(parts)
        elif np.shape(getattr(step, "scalings_", None)) == (width, n.shape[1]):
            w = dense(step.scalings_).T
        if w is not None:
            w = (w if old is None else w[:, old])
            w = w if self.keep is None else w[self.keep]
            layer.links.append(Link(before.id, w, w * before.out[0]))
            return out
        chosen = None
        if hasattr(step, "get_support"):
            chosen = np.flatnonzero(step.get_support())
        elif n.shape[1] == width and before.names is not None or n.shape[1] == width and hasattr(step, "scale_"):
            chosen = np.arange(width)
        if chosen is not None:
            a = np.arange(width) if old is None else old
            b = np.arange(n.shape[1]) if self.keep is None else self.keep
            w = (chosen[b][:, None] == a[None]).astype(float)
            scale = getattr(step, "scale_", None)
            if scale is not None and np.shape(scale) == (width,) and hasattr(step, "with_std"):
                w /= np.where(np.asarray(scale)[a] == 0, 1, np.asarray(scale)[a])
            layer.links.append(Link(before.id, w, (w != 0) * layer.out[0][:, None], "identity"))
        return out

    # ---------- resposta ----------
    def final(self, m, x):
        try:
            found = self.read(m, x)
        except Exception:  # uma versão diferente da biblioteca, por exemplo
            del self.layers[next((i for i, a in enumerate(self.layers) if a.id.startswith("modelo.")), len(self.layers)):]
            found = False
        if not found:
            self.unknown(m, x)

    def answer(self, m, x):
        """(valores, nomes) da saída."""
        classes = known_classes(m)
        if not hasattr(m, "predict") and not hasattr(m, "transform") and not callable(m):
            # DBSCAN, t-SNE...: só têm a resposta dos dados do treino, na mesma ordem.
            n = len(x) if not hasattr(x, "shape") else x.shape[0]
            if getattr(m, "labels_", None) is not None:
                known = np.unique(m.labels_)
                return ((np.asarray(m.labels_)[:n, None] == known).astype(float),
                        ["fora" if k == -1 else f"grupo {k}" for k in known])
            if getattr(m, "embedding_", None) is not None:
                return dense(m.embedding_)[:n], None
        if hasattr(m, "predict_proba"):
            try:
                out = m.predict_proba(x)
                if not isinstance(out, list):
                    out = dense(out)
                    if out.ndim == 2:
                        return out, self.named(classes, out.shape[1])
            except (AttributeError, NotImplementedError):
                pass
        if classes is not None:
            return one_hot(m, x, classes)[0], self.named(classes, len(classes))
        if is_outlier(m):
            return one_hot(m, x, [-1, 1])[0], ["diferente", "normal"]
        groups = centers(m)
        if groups is None:
            groups = getattr(m, "labels_", None) if hasattr(m, "predict") else None
            known = None if groups is None else np.unique(groups)
        else:
            known = np.arange(len(groups))
        if known is not None and hasattr(m, "predict"):
            return one_hot(m, x, known)[0], [f"grupo {k}" for k in known]
        out = scores(m, x) if not hasattr(m, "predict") else dense(m.predict(x))
        out = out.reshape(len(out), -1)
        return out, None

    def named(self, classes, count):
        if self.labels and len(self.labels) == count:
            return list(self.labels)
        return [str(c) for c in classes] if classes is not None else [f"grupo {i}" for i in range(count)]

    def output(self, m, x, links=(), inputs=None, info=""):
        out, names = self.answer(m, x)
        layer = Layer("output", "Saída", out, inputs or [self.last.id], names=names, unit="resposta", info=info)
        self.add(layer)
        for link in links:
            if link.weight.shape[0] == out.shape[1]:
                layer.links.append(link)
        return layer

    def linear(self, m, w, b, x, info="", type="Decisão", source=None, weights=None):
        """Soma de entradas com pesos, e a resposta."""
        src = source or self.last
        out = src.out @ w.T + b if source else None
        if out is None:
            out = scores_linear(m, x, w, b, self)
        many = w.shape[0] > 1
        classes = known_classes(m)
        names = self.named(classes, w.shape[0]) if classes is not None and w.shape[0] == len(classes) else None
        if classes is None and out.shape[1:] == np.shape(self.answer(m, x)[0])[1:]:  # regressão: a soma já é a resposta
            layer = self.output(m, x, [Link(src.id, w, w * src.out[0])], [src.id], info)
            layer.weights = weights or {}
            return True
        layer = self.add(Layer("modelo.decisao", type, out, [src.id], [Link(src.id, w, w * src.out[0])],
                               names=names, unit="decisão", info=info, weights=weights or {}))
        count = self.answer(m, x)[0].shape[1]
        up = np.eye(count) if many and count == w.shape[0] else np.array([[-1.0], [1.0]]) if count == 2 and not many \
            else np.ones((count, w.shape[0]))
        self.output(m, x, [Link(layer.id, up, up * layer.out[0])])
        return True

    def read(self, m, x):
        src = self.last
        if hasattr(m, "support_vectors_"):
            return self.svm(m, x)
        if hasattr(m, "kneighbors") and getattr(m, "_fit_X", None) is not None:
            return self.neighbors(m, x)
        if hasattr(m, "tree_"):
            return self.tree(m, x)
        if centers(m) is not None:
            return self.centers(m, x)
        if hasattr(m, "coefs_") and hasattr(m, "intercepts_"):
            return self.mlp(m, x)
        if hasattr(m, "theta_") and hasattr(m, "var_") or hasattr(m, "feature_log_prob_"):
            return self.bayes(m, x)
        if hasattr(m, "alpha_") and hasattr(m, "X_train_") and hasattr(m, "kernel_"):
            return self.kernel(m, x, m.X_train_, m.kernel_(dense(x), m.X_train_), m.alpha_, "Exemplos de treino")
        if hasattr(m, "dual_coef_") and hasattr(m, "X_fit_"):
            from sklearn.metrics.pairwise import pairwise_kernels
            params = m.kernel_params or {} if callable(m.kernel) else {"gamma": m.gamma, "degree": m.degree, "coef0": m.coef0}
            k = pairwise_kernels(x, m.X_fit_, metric=m.kernel, filter_params=True, **params)
            return self.kernel(m, x, m.X_fit_, k, m.dual_coef_, "Exemplos de treino")
        booster = contributions(m, x)
        if booster is not None:
            c, bias, info = booster  # [respostas, entradas]
            c = self.cut(c)
            mean = np.abs(c)
            gain = getattr(m, "feature_importances_", None)
            if gain is not None and len(np.atleast_1d(gain)) == (src.total or 0):
                mean = np.repeat(self.cut(gain), len(c), 0)
            margin = c.sum(1) + bias
            try:
                link = self.rounds(m, x, c)
            except Exception:  # uma versão do XGBoost sem estas funções
                link = None
            link = link or Link(src.id, mean, c)
            layer = self.add(Layer("modelo.decisao", "Soma das árvores", margin[None], [link.source],
                                   [link], unit="decisão", info=info,
                                   names=self.named(getattr(m, "classes_", None), len(c)) if len(c) > 1 else None,
                                   weights={"importância": np.atleast_1d(gain)} if gain is not None else {}))
            count = self.answer(m, x)[0].shape[1]
            up = np.eye(count) if count == len(c) else np.array([[-1.0], [1.0]])[:count] if count == 2 else np.ones((count, len(c)))
            self.output(m, x, [Link(layer.id, up, up * margin)])
            return True
        if hasattr(m, "final_estimator_") and hasattr(m, "transform"):
            z = m.transform(x)
            names = [str(n) for n in m.get_feature_names_out()]
            self.data("modelo.redes", "Modelos da base", dense(z), [src.id], names, unit="modelo")
            self.final(m.final_estimator_, z)
            return True
        if getattr(m, "estimators_", None) is not None and len(m.estimators_):
            return self.ensemble(m, x)
        coef = getattr(m, "coef_", None)
        if coef is not None:
            w = self.cut(coef)
            b = np.atleast_1d(np.asarray(getattr(m, "intercept_", 0.0), float))
            return self.linear(m, w, b, x, settings(m), weights=learned(m))
        params = getattr(m, "params", None)  # statsmodels
        if params is not None and np.shape(params) == (src.total,):
            w = self.cut(np.asarray(params, float))
            self.output(m, x, [Link(src.id, w, w * src.out[0])]).weights = {"params": np.asarray(params, float)}
            return True
        return False

    def rounds(self, m, x, c):
        """As árvores do XGBoost, uma rodada por neurônio, com a parcela de cada entrada."""
        if not hasattr(m, "get_booster") or getattr(m, "booster", None) == "dart":
            return None
        import xgboost
        b, total, src = m.get_booster(), used_rounds(m), self.last
        if total < 2:
            return None
        one, few = (x.iloc[:1], x.iloc[:32]) if hasattr(x, "iloc") else (x[:1], x[:32])
        one, few = (xgboost.DMatrix(v, enable_categorical=True) for v in (one, few))

        def margin(a, z):
            out = b.predict(few, output_margin=True, iteration_range=(a, z))
            return np.asarray(out, float).reshape(out.shape[0], -1)
        start = margin(0, 1) + margin(1, 2) - margin(0, 2)  # o valor antes da primeira árvore
        chosen = np.unique(np.linspace(0, total - 1, min(total, MAX_ROUNDS)).round().astype(int))
        out = np.stack([margin(i, i + 1) - start for i in chosen], 1)  # [amostras, rodadas, respostas]
        if out.shape[2] != len(c):
            return None
        col = int(c.sum(1).argmax())
        parts = np.stack([b[int(i):int(i) + 1].predict(one, pred_contribs=True)
                          .reshape(len(c), -1)[col, :-1] for i in chosen]).astype(float)
        parts = self.cut(parts)
        info = f"{len(chosen)} de {total} rodadas na tela" if len(chosen) < total else f"{total} rodadas"
        layer = self.add(Layer("modelo.arvores", "Árvores", out[:, :, col], [src.id],
                               [Link(src.id, np.abs(parts), parts)], [f"nº {i + 1}" for i in chosen], "rodada", info, total=total))
        return Link(layer.id, np.ones((len(c), len(chosen))), out[0].T)

    def most(self, strength, limit=MAX_UNITS):
        """Os neurônios que mais pesam, na ordem original."""
        n = len(strength)
        return np.arange(n) if n <= limit else np.sort(np.argsort(-strength, kind="stable")[:limit])

    def distances(self, points):
        """Ligações de um modelo que compara: o sinal é o que cada entrada afasta."""
        p = self.cut(points)
        return p, -np.square(self.last.out[0] - p)

    # ---------- SVM ----------
    def svm(self, m, x):
        src = self.last
        kernel = m.kernel
        if callable(kernel) or kernel == "precomputed":
            return False
        from sklearn.metrics.pairwise import pairwise_kernels
        sv, gamma = m.support_vectors_, getattr(m, "_gamma", m.gamma)
        k = pairwise_kernels(x, sv, metric=kernel, filter_params=True, gamma=gamma, degree=m.degree, coef0=m.coef0)
        dual, b = dense(m.dual_coef_), np.atleast_1d(m.intercept_)
        classes = getattr(m, "classes_", None)
        if classes is None or len(classes) == 2:
            w, pairs = dual, None
        else:  # uma decisão para cada par de classes
            pairs = [(i, j) for i in range(len(classes)) for j in range(i + 1, len(classes))]
            ends = np.cumsum(m.n_support_)
            of = [slice(e - n, e) for e, n in zip(ends, m.n_support_)]
            w = np.zeros((len(pairs), len(k[0])))
            for p, (i, j) in enumerate(pairs):
                w[p, of[i]] = dual[j - 1, of[i]]
                w[p, of[j]] = dual[i, of[j]]
        keep = self.most(np.abs(w * k[0]).sum(0))
        p, away = self.distances(sv[keep])
        signal = away * gamma if kernel == "rbf" else p * src.out[0]
        names = [f"nº {int(i)}" for i in np.asarray(m.support_)[keep]]
        if classes is not None:
            owner = np.repeat(self.named(classes, len(classes)), m.n_support_)[keep]
            names = [f"{n}, {c}" for n, c in zip(names, owner)]
        info = settings(m) + (f". {len(keep)} de {k.shape[1]} vetores na tela" if len(keep) < k.shape[1] else "")
        layer = self.add(Layer("modelo.vetores", "Vetores de suporte", k[:, keep], [src.id],
                               [Link(src.id, p, signal)], names, "vetor de suporte", info,
                               {"support_vectors": dense(sv)}, k.shape[1]))
        out = k @ w.T + b
        if classes is None and not hasattr(m, "offset_"):
            self.output(m, x, [Link(layer.id, w[:, keep], (w * k[0])[:, keep])]).weights = {"dual_coef": dual}
            return True
        names = [f"{a} ou {c}" for a, c in ((self.named(classes, len(classes))[i], self.named(classes, len(classes))[j])
                                            for i, j in pairs)] if pairs else None
        layer = self.add(Layer("modelo.decisao", "Decisão", out, [layer.id],
                               [Link(layer.id, w[:, keep], (w * k[0])[:, keep])], names, "decisão",
                               weights={"dual_coef": dual, "intercept": b}))
        if pairs:
            up = np.zeros((len(classes), len(pairs)))
            for p, (i, j) in enumerate(pairs):
                up[i, p], up[j, p] = 1, -1
        else:
            up = np.array([[-1.0], [1.0]])
        self.output(m, x, [Link(layer.id, up, up * out[0])])
        return True

    # ---------- vizinhos ----------
    def neighbors(self, m, x):
        src, k = self.last, m.n_neighbors
        count = min(max(3 * k, 24), 64, m.n_samples_fit_)
        count = max(count, min(k, MAX_UNITS))
        dist, idx = m.kneighbors(x, count)
        near = idx[0]
        p, away = self.distances(m._fit_X[near])
        y = getattr(m, "_y", None)
        classes = getattr(m, "classes_", None)
        names = [f"nº {i}" for i in near]
        if y is not None and np.ndim(y) == 1:
            tag = self.named(classes, len(classes)) if classes is not None else None
            names = [f"{n}, {tag[int(y[i])] if tag else short(float(y[i]))}" for n, i in zip(names, near)]
        layer = self.add(Layer("modelo.vizinhos", "Vizinhos", 1 / (1 + dist), [src.id],
                               [Link(src.id, p, away)], names, "vizinho",
                               f"{settings(m)}. Do mais próximo ao mais distante; os {k} primeiros votam",
                               total=m.n_samples_fit_))
        if not hasattr(m, "predict") or y is None:
            layer.id = "output"
            return True
        vote = np.zeros(count)
        vote[:k] = 1
        if m.weights == "distance":
            d = dist[0][:k]
            vote[:k] = (d == 0) if (d == 0).any() else 1 / d
        elif callable(m.weights):
            vote[:k] = m.weights(dist[:1, :k])[0]
        vote /= vote.sum()
        if classes is not None and np.ndim(y) == 1:
            w = (np.arange(len(classes))[:, None] == np.asarray(y)[near][None]) * vote
            s = w
        else:
            values = np.asarray(y, float)[near].reshape(count, -1).T
            w, s = np.repeat(vote[None], len(values), 0), values * vote
        self.output(m, x, [Link(layer.id, w, s)])
        return True

    # ---------- árvore ----------
    def tree(self, m, x):
        src, t = self.last, m.tree_
        path = dense(m.decision_path(x))
        left, right = t.children_left, t.children_right
        depth = np.zeros(t.node_count, int)
        for i in range(t.node_count):  # o pai vem antes dos filhos
            if left[i] != -1:
                depth[left[i]] = depth[right[i]] = depth[i] + 1
        value = node_values(t)
        classes = getattr(m, "classes_", None)
        tags = self.named(classes, len(classes)) if classes is not None and not isinstance(classes, list) else None
        width, bottom = src.out.shape[1], min(int(depth.max()), MAX_LEVELS)
        where = {f: i for i, f in enumerate(range(width) if self.keep is None else self.keep.tolist())}
        gain = split_gain(t)
        info, ends, above = settings(m), [], None
        for level in range(bottom + 1):
            nodes = np.flatnonzero(depth == level)
            nodes = nodes[self.most(t.n_node_samples[nodes] + 1e12 * path[0, nodes], LEVEL_UNITS)]
            w, names = np.zeros((len(nodes), width)), []
            for r, i in enumerate(nodes):
                f = t.feature[i]
                if left[i] == -1:
                    names.append(f"folha: {tags[int(value[i].argmax())] if tags else short(float(value[i][0]))}")
                    continue
                if f in where:
                    w[r, where[f]] = gain[i]
                names.append(f"{src.names[where[f]] if src.names and f in where else f'entrada {f}'} ≤ {short(float(t.threshold[i]))}")
            links, inputs = [], []
            if (w != 0).any():
                links.append(Link(src.id, w, w * path[0, nodes][:, None]))
                inputs.append(src.id)
            if above is not None:
                up = above[1]
                parts = np.zeros((len(nodes), len(up)))
                for r, i in enumerate(nodes):
                    parent = np.flatnonzero((left[up] == i) | (right[up] == i))
                    parts[r, parent] = t.n_node_samples[i] / t.n_node_samples[up[parent]]
                links.append(Link(above[0].id, parts, parts * path[0, nodes][:, None]))
                inputs.append(above[0].id)
            layer = self.add(Layer(f"modelo.nivel_{level + 1}", f"Nível {level + 1}", path[:, nodes], inputs,
                                   links, names, "regra", info if level == 0 else "", total=int((depth == level).sum())))
            above = (layer, nodes)
            stop = np.flatnonzero((left[nodes] == -1) | (level == bottom))
            if len(stop):
                w = np.zeros((value.shape[1], len(nodes)))
                w[:, stop] = value[nodes[stop]].T
                ends.append(Link(layer.id, w, w * path[0, nodes]))
        self.output(m, x, ends, [e.source for e in ends],
                    f"A árvore tem {int(depth.max()) + 1} níveis; a tela mostra {bottom + 1}" if depth.max() > bottom else "")
        return True

    # ---------- vários modelos ----------
    def ensemble(self, m, x):
        src = self.last
        nets = np.asarray(m.estimators_, dtype=object)
        boost = nets.ndim == 2  # GradientBoosting: [árvores, classes]
        chosen = np.unique(np.linspace(0, len(nets) - 1, min(len(nets), MAX_TREES)).round().astype(int))
        classes = getattr(m, "classes_", None)
        k = np.size(classes) if classes is not None else 1
        share = np.asarray(getattr(m, "estimator_weights_", np.ones(len(nets))), float)[:len(nets)]
        share = share / share.sum() if share.sum() else np.ones(len(nets)) / len(nets)
        if getattr(m, "weights", None) is not None and len(m.weights) == len(nets):  # Voting
            share = np.asarray(m.weights, float) / np.sum(m.weights)
        used = getattr(m, "estimators_features_", None)
        full, sub = dense(x) if used is not None or boost or hasattr(nets.flat[0], "tree_") else x, []
        parts = []
        for i in chosen:
            if boost:
                got = np.stack([e.predict(full) for e in nets[i]], 1) * m.learning_rate
            else:
                e = nets[i]
                xi = full[:, used[i]] if used is not None else full
                if classes is not None:
                    try:
                        got = dense(e.predict_proba(xi))
                    except (AttributeError, NotImplementedError):
                        got = one_hot(e, xi, getattr(e, "classes_", None))[0]
                    if got.shape[1] != k:
                        if got.shape[1] != 2 or k == 2:
                            return False
                        got = got[:, 1:]  # um contra todos
                else:
                    got = dense(e.predict(xi)).reshape(len(full), -1)
            parts.append(got)
        one_each = classes is not None and not boost and parts[0].shape[1] == 1  # OneVsRest
        parts = np.stack(parts, 1)                      # [amostras, modelos, respostas]
        final, names = self.answer(m, x)
        best = int(final[0].argmax()) if final.shape[1] > 1 else 0
        col = min(best, parts.shape[2] - 1)
        out = parts[:, :, col]
        w, s = np.zeros((len(chosen), src.out.shape[1])), np.zeros((len(chosen), src.out.shape[1]))
        plain = False
        for r, i in enumerate(chosen):
            e = nets[i][min(col, nets.shape[1] - 1)] if boost else nets[i]
            e_steps = steps(e)[1]
            if not hasattr(e_steps, "tree_") or used is not None or steps(e)[0]:
                plain = True
                break
            w[r] = self.cut(e_steps.feature_importances_)
            s[r] = self.cut(tree_path(e_steps.tree_, full[0], col))
            if boost:
                s[r] *= m.learning_rate
        kind = "Árvores" if not plain else "Modelos"
        names_of = ([str(n) for n in getattr(m, "named_estimators_", {})] or None)
        if names_of is None or len(names_of) != len(chosen):
            names_of = [f"nº {i + 1}" for i in chosen]
        if one_each and len(nets) == k and not type(m).__name__.startswith("OneVsOne"):
            names_of = self.named(classes, k)
        info = settings(m) + (f". {len(chosen)} de {len(nets)} na tela" if len(chosen) < len(nets) else "")
        layer = self.add(Layer("modelo.arvores", kind, out, [src.id], [] if plain else [Link(src.id, w, s)], names_of,
                               "árvore" if not plain else "modelo", info,
                               {"importância": np.asarray(m.feature_importances_)} if hasattr(m, "feature_importances_") else {},
                               len(nets)))
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        if one_each and type(m).__name__.startswith("OneVsOne"):
            up = np.zeros((k, len(chosen)))
            for p, c in enumerate(chosen):
                up[pairs[c][0], p], up[pairs[c][1], p] = -1, 1
            layer.names = [f"{self.named(classes, k)[i]} ou {self.named(classes, k)[j]}" for i, j in np.asarray(pairs)[chosen]]
            link = Link(layer.id, up, up * (2 * out[0] - 1))
        elif one_each:
            link = Link(layer.id, np.eye(k)[:, chosen], np.eye(k)[:, chosen] * out[0])
        elif boost or parts.shape[2] == 1 and final.shape[1] == 1:
            rate = np.ones(len(chosen)) if boost else share[chosen]
            up = np.repeat(rate[None], final.shape[1], 0)
            each = parts[0].T
            if boost and final.shape[1] == 2 and len(each) == 1:
                up[0], each = -up[0], np.concatenate([each, each])
            elif len(each) != len(up):
                each = np.repeat(each, len(up), 0)
            link = Link(layer.id, up, up * each)
        else:
            up = np.repeat(share[chosen][None], final.shape[1], 0)
            link = Link(layer.id, up, up * parts[0].T)
        self.output(m, x, [link])
        return True

    # ---------- grupos ----------
    def centers(self, m, x):
        src, c = self.last, centers(m)
        near = np.stack([np.linalg.norm(dense(x) - p, axis=1) for p in dense(c)], 1)
        p, away = self.distances(c)
        classes = getattr(m, "classes_", None)
        names = self.named(classes, len(c)) if classes is not None else [f"centro {i}" for i in range(len(c))]
        layer = self.add(Layer("modelo.centros", "Centros", 1 / (1 + near), [src.id], [Link(src.id, p, away)], names,
                               "centro", settings(m), {"centros": dense(c)}))
        count = self.answer(m, x)[0].shape[1]
        if count == len(c):
            self.output(m, x, [Link(layer.id, np.eye(count), np.eye(count) * layer.out[0])])
        else:
            self.output(m, x)
        return True

    # ---------- outros ----------
    def kernel(self, m, x, points, k, alpha, type):
        src, w = self.last, dense(alpha)
        w = w.reshape(1, -1) if w.ndim == 1 else w.T
        keep = self.most(np.abs(w * k[0]).sum(0))
        p, away = self.distances(points[keep])
        layer = self.add(Layer("modelo.exemplos", type, k[:, keep], [src.id], [Link(src.id, p, away)],
                               [f"nº {i}" for i in keep], "exemplo", settings(m), {"pesos": w}, k.shape[1]))
        self.output(m, x, [Link(layer.id, w[:, keep], (w * k[0])[:, keep])])
        return True

    def bayes(self, m, x):
        src, x0 = self.last, self.last.out[0]
        if hasattr(m, "theta_"):
            t, v = self.cut(m.theta_), self.cut(m.var_)
            w, s = t, -0.5 * (np.log(2 * np.pi * v) + (x0 - t) ** 2 / v)
        else:
            w = self.cut(m.feature_log_prob_)
            s = w * x0
        joint = getattr(m, "predict_joint_log_proba", m.predict_log_proba)(x)
        names = self.named(m.classes_, len(m.classes_))
        layer = self.add(Layer("modelo.decisao", "Verossimilhança", dense(joint), [src.id], [Link(src.id, w, s)], names,
                               "classe", settings(m), learned(m)))
        n = len(names)
        self.output(m, x, [Link(layer.id, np.eye(n), np.eye(n) * layer.out[0])])
        return True

    def mlp(self, m, x):
        act = {"relu": lambda a: np.maximum(a, 0), "tanh": np.tanh, "identity": lambda a: a,
               "logistic": lambda a: 1 / (1 + np.exp(-a))}[m.activation]
        for i, (w, b) in enumerate(zip(m.coefs_, m.intercepts_)):
            w = dense(w).T
            if i == 0:
                shown, src = self.cut(w), self.last
                raw = dense(x @ w.T) + b
            else:
                shown, src = w, self.last
                raw = src.out @ w.T + b
            link, info = Link(src.id, shown, shown * src.out[0]), {"coefs": w, "intercepts": b}
            if i == len(m.coefs_) - 1:
                out = self.answer(m, x)[0]
                if out.shape[1] == len(w):
                    self.output(m, x, [link]).weights = info
                else:
                    layer = self.add(Layer("modelo.decisao", "Decisão", raw, [src.id], [link], unit="decisão", weights=info))
                    self.output(m, x, [Link(layer.id, np.array([[-1.0], [1.0]]), np.array([[-1.0], [1.0]]) * raw[0])])
            else:
                self.add(Layer(f"modelo.camada_{i + 1}", "Camada", act(raw), [src.id], [link], weights=info,
                               info=f"{len(w)} neurônios, {m.activation}"))
        return True

    def unknown(self, m, x):
        """Mede o quanto a resposta muda quando cada entrada troca pela média."""
        src = self.last
        out, names = self.answer(m, x)
        layer = self.add(Layer("output", "Saída", out, [src.id], names=names, unit="resposta",
                               info=settings(m), weights=learned(m)))
        n = numeric(x)
        if n is None or hasattr(n, "toarray") or n.shape[1] > EFFECT_INPUTS or len(n) < 2:
            return
        try:
            e = effects(lambda v: self.answer(m, like(v, x))[0], n[:EFFECT_ROWS], n.mean(0))
        except Exception:
            return
        layer.links.append(Link(src.id, np.abs(e).mean(0), e[0]))


def like(v, x):
    """Os números com o mesmo tipo de tabela da entrada."""
    if hasattr(x, "columns"):
        return type(x)(v, columns=x.columns)
    return v.reshape(len(v), *np.shape(x)[1:]) if np.ndim(x) != 2 else v


def effects(score, rows, base):
    """[amostras, respostas, entradas]: resposta menos a resposta com a entrada na média."""
    n, f = rows.shape
    many = np.repeat(rows[:, None], f, 1)
    many[:, np.arange(f), np.arange(f)] = base
    now, changed = score(rows), score(many.reshape(-1, f))
    return (now[:, None] - changed.reshape(n, f, -1)).transpose(0, 2, 1)


def scores_linear(m, x, w, b, reader):
    if reader.keep is None:
        return reader.last.out @ w.T + b
    out = getattr(m, "decision_function", m.predict)(x)  # nem todas as entradas aparecem
    return dense(out).reshape(len(out), -1)


def centers(m):
    for name in ("cluster_centers_", "centroids_", "means_"):
        c = getattr(m, name, None)
        if c is not None and np.ndim(c) == 2:
            return c
    return None


def node_values(t):
    """[nós, respostas]: a parte de cada classe, ou o valor."""
    v = t.value.reshape(t.node_count, -1)
    if np.max(t.max_n_classes) > 1:
        v = v / np.maximum(v.sum(1, keepdims=True), 1e-300)
    return v


def split_gain(t):
    """O quanto cada pergunta diminui a mistura, de 0 a 1."""
    l, r, n = t.children_left, t.children_right, t.weighted_n_node_samples
    out = np.zeros(t.node_count)
    s = l != -1
    out[s] = (n[s] * t.impurity[s] - n[l[s]] * t.impurity[l[s]] - n[r[s]] * t.impurity[r[s]]) / n[0]
    top = out.max()
    return out / top if top > 0 else out


def tree_path(t, x, col):
    """Quanto cada entrada mudou a resposta, no caminho desta amostra."""
    out, i = np.zeros(t.n_features), 0
    value = node_values(t)[:, col]
    while t.children_left[i] != -1:
        f = t.feature[i]
        go = t.children_left[i] if np.float32(x[f]) <= t.threshold[i] else t.children_right[i]
        out[f] += value[go] - value[i]
        i = go
    return out


def used_rounds(m):
    """As rodadas que a previsão do XGBoost usa. A parada antecipada descarta as últimas."""
    best = getattr(m, "best_iteration", None)
    return m.get_booster().num_boosted_rounds() if best is None else int(best) + 1


def contributions(m, x):
    """(parcelas [respostas, entradas], valor inicial, texto) de um modelo de árvores de outra biblioteca."""
    root = "xgboost" if hasattr(m, "get_booster") else type(m).__module__.split(".")[0]
    one = x[:1] if not hasattr(x, "iloc") else x.iloc[:1]
    if root == "xgboost":
        import xgboost
        b = m.get_booster()
        if getattr(m, "booster", None) == "gblinear":
            return None
        c = b.predict(xgboost.DMatrix(one, enable_categorical=True), pred_contribs=True,
                      iteration_range=(0, used_rounds(m)))
        c = c.reshape(-1, c.shape[-1])
        count = used_rounds(m)
    elif root == "lightgbm":
        c = np.asarray(dense(m.predict(one, pred_contrib=True)))
        b = getattr(m, "booster_", m)
        c = c.reshape(-1, b.num_feature() + 1)
        count = b.current_iteration()
    elif root == "catboost":
        import catboost
        cats = m.get_cat_feature_indices()
        c = np.asarray(m.get_feature_importance(catboost.Pool(one, cat_features=cats), type="ShapValues"))
        c = c.reshape(-1, c.shape[-1])
        count = m.tree_count_
    else:
        return None
    return c[:, :-1].astype(float), c[:, -1].astype(float), f"{settings(m)}. {count} rodadas de árvores"


def settings(m):
    """Os parâmetros que a pessoa mudou."""
    try:
        now = m.get_params(deep=False)
        import inspect
        base = {k: p.default for k, p in inspect.signature(type(m).__init__).parameters.items()}
        shown = [f"{k}={short(v)}" for k, v in now.items() if isinstance(v, (str, int, float, bool, tuple)) and v != base.get(k)]
        return ", ".join(shown)[:200]
    except Exception:
        return ""


LEARNED = ("coef_", "intercept_", "components_", "explained_variance_ratio_", "mean_", "scale_", "theta_", "var_",
           "feature_log_prob_", "class_log_prior_", "feature_importances_", "scalings_", "idf_")


def learned(m):
    """{nome: valores} do que o modelo aprendeu."""
    out = {}
    for name in LEARNED:
        try:
            v = getattr(m, name, None)
            if v is not None and np.size(v) and np.asarray(dense(v)).dtype.kind == "f":
                out[name] = dense(v)
        except Exception:
            continue
    return out
