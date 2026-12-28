"""O painel "Mapa": as regiões de decisão, os acertos e o peso de cada entrada, para qualquer modelo clássico."""

import numpy as np

from . import classic_layers as layers
from .classic_layers import dense, numeric

GRID = (56, 42)       # colunas e linhas do mapa
POINTS = 400
SCORED = 5000         # exemplos usados nas notas
IMPORTANCE_ROWS, IMPORTANCE_INPUTS = 200, 40
WHY_INPUTS = 200


def pick(n, limit):
    return np.arange(n) if n <= limit else np.sort(np.random.default_rng(0).permutation(n)[:limit])


class Panel:
    """Calculado depois de cada treino. A amostra atual entra em cada quadro."""

    def __init__(self, watcher, x, y, test):
        from .classic import count, rows
        self.watcher, self.model = watcher, watcher.model
        self.before, self.final = layers.steps(self.model)
        self.classes = layers.known_classes(self.final)
        self.labels = watcher.labels
        self.notes, self.base = {}, {}
        n = count(x)
        keep = pick(n, SCORED)
        self.x, self.y = rows(x, keep), None if y is None else np.asarray(rows(y, keep))
        self.train_index = keep
        self.test = None
        if test is not None:
            keep = pick(count(test[0]), SCORED)
            self.test = rows(test[0], keep), None if test[1] is None else np.asarray(rows(test[1], keep))
        self.table = None if self.before or not layers.Table.fits(self.x) else layers.Table(self.x)
        self.space = None
        for part in (self._score, self._importance, self._map):
            try:
                part()
            except Exception:  # o painel fica sem esta parte
                continue

    # ---------- notas ----------
    def _score(self):
        m = self.model
        sets = [("treino", self.x, self.y)] + ([("teste", *self.test)] if self.test else [])
        if not hasattr(m, "predict") and not callable(m):
            self._groups(getattr(m, "labels_", None))
            return
        shown = None
        for name, x, y in sets:
            if y is None or y.ndim > 1:
                continue
            guess = np.asarray(m.predict(x) if hasattr(m, "predict") else m(x))
            if guess.ndim > 1:
                guess = guess.reshape(len(guess), -1)
                if guess.shape[1] != 1:
                    continue
                guess = guess[:, 0]
            if self.classes is not None:
                self.notes[f"acertos no {name}"] = float(np.mean(guess == y))
                shown = name, self._confusion(y, guess)
                if name == "teste":
                    self.notes["F1 no teste"] = shown[1]["f1"]
            elif y.dtype.kind in "biuf" and guess.dtype.kind in "biuf":
                y, guess = y.astype(float), guess.astype(float)
                spread = float(((y - y.mean()) ** 2).sum())
                self.notes[f"erro médio no {name}"] = float(np.abs(y - guess).mean())
                if spread:
                    self.notes[f"R² no {name}"] = 1 - float(((y - guess) ** 2).sum()) / spread
                k = pick(len(y), POINTS)
                shown = name, {"pairs": [[num(a), num(b)] for a, b in zip(y[k], guess[k])]}
        if shown:
            self.base["score"] = {"set": shown[0], **shown[1], "notes": [[k, v] for k, v in self.notes.items()]}
        elif self.classes is None and hasattr(self.final, "predict"):
            self._groups(getattr(self.final, "labels_", None))

    def _confusion(self, y, guess):
        known = list(self.classes)
        at = {k: i for i, k in enumerate(np.asarray(known).tolist())}
        table = np.zeros((len(known), len(known)), int)
        for a, b in zip(y.tolist(), guess.tolist()):
            if a in at and b in at:
                table[at[a], at[b]] += 1
        right = np.diag(table)
        f1 = 2 * right / np.maximum(table.sum(0) + table.sum(1), 1)
        used = table.sum(1) > 0
        out = {"f1": float(f1[used].mean()) if used.any() else 0.0}
        if len(known) <= 30:
            out |= {"table": table.tolist(), "labels": self._names()}
        return out

    def _groups(self, found):
        """Grupos: a silhueta diz se eles estão bem separados."""
        inertia = getattr(self.final, "inertia_", None)
        if inertia is not None:
            self.notes["inércia"] = float(inertia)
        if found is None and hasattr(self.model, "predict"):
            found = self.model.predict(self.x)
        elif found is not None:
            found = np.asarray(found)[self.train_index]
        z = self._last(self.x)
        if found is None or z is None:
            return
        if layers.is_outlier(self.final):
            self.notes["diferentes"] = float(np.mean(np.asarray(found) == -1))
            self.base["score"] = {"set": "treino", "notes": [[k, v] for k, v in self.notes.items()]}
            return
        self.found = np.asarray(found)
        inside = self.found != -1
        if 1 < len(np.unique(self.found[inside])) < inside.sum():
            from sklearn.metrics import silhouette_score
            self.notes["silhueta"] = float(silhouette_score(z[inside], self.found[inside], sample_size=min(1000, int(inside.sum())), random_state=0))
        self.notes["grupos"] = float(len(np.unique(self.found[inside])))
        self.base["score"] = {"set": "treino", "notes": [[k, v] for k, v in self.notes.items()]}

    def _names(self):
        if self.labels and self.classes is not None and len(self.labels) == len(self.classes):
            return self.labels
        return [str(c) for c in self.classes] if self.classes is not None else None

    # ---------- importância ----------
    def _raw(self, x):
        """(números, nomes, refazer): onde medir o efeito de cada entrada."""
        if self.table:
            return self.table.encode(x), [str(c) for c in x.columns], self.model, lambda v: self.table.decode(v, x)
        n = numeric(x)
        if n is not None and not hasattr(n, "toarray") and np.ndim(x) == 2:
            names = [str(c) for c in x.columns] if hasattr(x, "columns") else self.watcher.inputs
            names = names if names and len(names) == n.shape[1] else [f"entrada {i}" for i in range(n.shape[1])]
            return n, names, self.model, lambda v: layers.like(v, x)
        if not self.before:
            return None
        z = layers.prepare(self.model, x)
        try:
            names = [str(f).split("__")[-1] for f in self.before[-1][1].get_feature_names_out()]
        except Exception:
            names = [f"entrada {i}" for i in range(z.shape[1])]
        return z, names, self.final, lambda v: v

    def _importance(self):
        """Quanto a nota cai quando uma entrada é embaralhada. Vale para qualquer modelo."""
        if not hasattr(self.model, "predict") and not callable(self.model):
            return
        x, y = self.test if self.test else (self.x, self.y)
        from .classic import count, rows
        x = rows(x, pick(count(x), IMPORTANCE_ROWS))
        raw = self._raw(x)
        if raw is None:
            return
        z, names, m, back = raw
        order = np.arange(z.shape[1])
        if z.shape[1] > IMPORTANCE_INPUTS:  # só as que mais variam
            spread = np.asarray(abs(z).mean(0)).reshape(-1) if hasattr(z, "toarray") else np.nanstd(z, 0)
            order = np.argsort(-spread)[:IMPORTANCE_INPUTS]
        now, rng, out = layers.scores(m, back(z)), np.random.default_rng(0), []
        full = dense(z) if hasattr(z, "toarray") else z
        for i in order:
            mixed = full.copy()
            mixed[:, i] = mixed[rng.permutation(len(mixed)), i]
            out.append([names[i], float(np.abs(layers.scores(m, back(mixed)) - now).mean())])
        out.sort(key=lambda p: -p[1])
        self.base["importance"] = [p for p in out[:12] if np.isfinite(p[1])]

    def _why(self, x):
        """O efeito de cada entrada na resposta desta amostra."""
        raw = self._raw(x[:1] if not hasattr(x, "iloc") else x.iloc[:1])
        if raw is None or self.watcher is None or not hasattr(self.model, "predict") and not callable(self.model):
            return None
        z, names, m, back = raw
        z = dense(z)
        if self.space is None and z.shape[1] > WHY_INPUTS and not (z != 0).sum() <= WHY_INPUTS:
            return None
        text = bool(self.before) and m is self.final and numeric(x) is None
        base = np.zeros(z.shape[1]) if text else self._mean(z.shape[1])
        if base is None:
            return None
        order = np.flatnonzero(z[0] != base)
        if not 0 < len(order) <= WHY_INPUTS:
            return None
        many = np.repeat(z, len(order), 0)
        many[np.arange(len(order)), order] = base[order]
        now, changed = layers.scores(m, back(z)), layers.scores(m, back(many))
        k = int(now[0].argmax()) if now.shape[1] > 1 else 0
        effect = now[0, k] - changed[:, k]
        names_out = self._names()
        two = now.shape[1] == 1 and names_out and len(names_out) == 2
        target = names_out[k] if names_out and now.shape[1] == len(names_out) else None
        if two:  # uma só decisão: positiva é a segunda classe
            target, effect = names_out[int(now[0, 0] > 0)], effect if now[0, 0] > 0 else -effect
        top = [i for i in np.argsort(-np.abs(effect))[:10] if effect[i] != 0]
        return {"target": target, "base": "sem a palavra" if text else "com o valor mais comum" if self.table else "na média",
                "list": [[names[order[i]], None if text else self._value(order[i], z[0, order[i]]), float(effect[i])] for i in top]}

    def _value(self, i, v):
        v = self.table.text(i, v) if self.table else "vazio" if v != v else v
        return v if isinstance(v, str) else num(v)

    def _mean(self, width):
        if self.table:
            return self.table.usual
        if getattr(self, "_means", None) is None:
            n = numeric(self.x)
            n = n if n is not None and np.ndim(self.x) == 2 else self._last(self.x)
            self._means = None if n is None else np.asarray(n.mean(0) if hasattr(n, "toarray") else np.nanmean(n, 0)).reshape(-1)
        return self._means if self._means is not None and len(self._means) == width else None

    # ---------- mapa ----------
    def _last(self, x):
        """Os números que chegam ao modelo final."""
        if self.table:  # o mapa usa as colunas de números
            z = self.table.encode(x)[:, self.table.numbers]
            return np.where(np.isnan(z), self.table.usual[self.table.numbers], z) if z.shape[1] else None
        z = numeric(layers.prepare(self.model, x))
        if z is None or z.shape[1] > 20000:
            return None
        z = dense(z) if z.shape[0] * z.shape[1] <= 2e7 else None
        if z is not None and np.isnan(z).any():  # um valor vazio fica no meio do mapa
            if getattr(self, "_middle", None) is None:
                self._middle = np.array([layers.middle(c) for c in z.T])
            z = np.where(np.isnan(z), self._middle, z)
        return z

    def _back(self, z, source):
        """Pontos do mapa como o modelo recebe. As categorias ficam no valor mais comum."""
        if not self.table:
            return layers.like(z, source) if hasattr(source, "columns") else z
        full = np.repeat(self.table.usual[None], len(z), 0)
        full[:, self.table.numbers] = z
        return self.table.decode(full, source)

    def _map(self):
        m = self.final
        z = self._last(self.x)
        if z is None or not len(z):
            return
        embedded = getattr(m, "embedding_", None)
        if embedded is not None and np.ndim(embedded) == 2 and embedded.shape[1] >= 2 and not hasattr(m, "predict"):
            flat = dense(embedded)[self.train_index][:, :2]  # t-SNE, UMAP: o próprio resultado
            self.space = None
            self.base["map"] = {"axes": ["eixo 1", "eixo 2"], "cut": None, **self._points(flat, None)}
            return
        kept = pick(len(z), POINTS)
        mean, std = z.mean(0), z.std(0)
        std = np.where(std > 1e-12, std, 1)
        names = None
        if self.before:
            try:
                names = [str(f).split("__")[-1] for f in self.before[-1][1].get_feature_names_out()]
            except Exception:
                pass
        elif hasattr(self.x, "columns"):
            names = [str(self.x.columns[i]) for i in (self.table.numbers if self.table else range(z.shape[1]))]
        names = names or self.watcher.inputs
        names = names if names and len(names) == z.shape[1] else [f"entrada {i}" for i in range(z.shape[1])]
        cut = None
        if z.shape[1] == 1:
            return self._curve(z[:, 0], names[0])
        if z.shape[1] == 2:
            axes, shift, scale = np.eye(2), np.zeros(2), np.ones(2)
        else:
            c = (z[kept] - mean) / std
            _, s, v = np.linalg.svd(c, full_matrices=False)
            axes, shift, scale = v[:2], mean, std
            cut = float((s[:2] ** 2).sum() / max((s ** 2).sum(), 1e-300))
            if len(axes) < 2:
                return
            names = [f"eixo principal {i + 1}" for i in range(2)]
        self.space = axes, shift, scale
        flat = self._project(z)
        test = None
        if self.test:
            other = self._last(self.test[0])
            test = None if other is None else self._project(other)
        self.base["map"] = {"axes": names[:2], "cut": cut, "fixed": bool(self.table),
                            **self._points(flat, test)}
        lo, hi = np.asarray(self.base["map"]["box"])
        if not hasattr(m, "predict") and not callable(m):
            return
        gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], GRID[0]), np.linspace(hi[1], lo[1], GRID[1]))
        grid = np.stack([gx.ravel(), gy.ravel()], 1) @ axes * scale + shift
        source = layers.prepare(self.model, self.x) if self.before else self.x
        back = self._back(grid, source)
        classes = self.classes
        out = np.asarray(m.predict(back) if hasattr(m, "predict") else m(back))
        out = out.reshape(len(out), -1)[:, 0]
        if classes is not None or self._kinds is not None:
            at = {k: i for i, k in enumerate(np.asarray(classes if classes is not None else self._kinds).tolist())}
            cells = [at.get(v, -1) for v in out.tolist()]
            sure = None
            if classes is not None:
                try:
                    p = layers.scores(m, back)
                    if hasattr(m, "predict_proba"):
                        sure = p.max(1)
                    else:  # a distância até a fronteira
                        edge = np.abs(p[:, 0]) if p.shape[1] == 1 else np.diff(np.sort(p, 1)[:, -2:], axis=1)[:, 0]
                        sure = .5 + .5 * np.minimum(1, edge / (np.percentile(edge, 80) or 1))
                except Exception:
                    sure = None
            self.base["map"] |= {"cells": cells, "sure": None if sure is None else [round(float(v), 2) for v in sure]}
        else:
            self.base["map"]["heat"] = [num(v) for v in out.astype(float)]
        self.base["map"]["grid"] = list(GRID)

    _kinds = None

    def _points(self, flat, test):
        """Os exemplos no plano, com a classe, o grupo ou o valor."""
        y, names = self.y, self._names()
        if self.classes is not None and y is not None and y.ndim == 1:
            kinds = np.asarray(self.classes)
        elif getattr(self, "found", None) is not None:
            y = self.found
            kinds = self._kinds = np.unique(y)
            names = ["fora" if k == -1 else f"grupo {k}" for k in kinds]
        elif hasattr(self.final, "predict") and (y is None or layers.is_outlier(self.final)):
            y = np.asarray(self.model.predict(self.x))
            kinds = self._kinds = np.unique(y)
            if len(kinds) > 30:
                kinds = self._kinds = None
            else:
                names = [{1: "normal", -1: "diferente"}.get(int(k), str(k)) if set(kinds.tolist()) <= {-1, 1} else f"grupo {k}" for k in kinds]
        else:
            kinds = None

        def place(p, v, keep):
            if kinds is not None and v is not None:
                at = {k: i for i, k in enumerate(kinds.tolist())}
                tag = [at.get(k, -1) for k in np.asarray(v)[keep].tolist()]
            else:
                tag = [num(k) for k in np.asarray(v, float)[keep]] if v is not None and np.ndim(v) == 1 and np.asarray(v).dtype.kind in "biuf" else None
            return {"x": [num(a) for a in p[keep, 0]], "y": [num(a) for a in p[keep, 1]], "tag": tag}
        kept = pick(len(flat), POINTS)
        self.shown = {int(self.train_index[k]): i for i, k in enumerate(kept)}
        both = flat if test is None else np.concatenate([flat, test])
        lo, hi = np.percentile(both, 0.5, axis=0), np.percentile(both, 99.5, axis=0)
        pad = np.where(hi > lo, (hi - lo) * .12, 1)
        out = {"points": place(flat, y, kept), "names": names if kinds is not None else None,
               "box": [[float(v) for v in lo - pad], [float(v) for v in hi + pad]]}
        if test is not None:
            out["test"] = place(test, self.test[1], pick(len(test), POINTS // 2))
        ring = getattr(self.final, "support_", None)  # vetores de suporte
        if ring is not None and hasattr(self.final, "support_vectors_"):
            out["ring"] = [self.shown[int(i)] for i in ring if int(i) in self.shown]
        c = layers.centers(self.final)
        if c is not None and self.space:
            out["centers"] = [[num(a) for a in p] for p in self._project(dense(c))]
        return out

    def _curve(self, z, name):
        """Uma só entrada: a resposta como uma curva."""
        m, y = self.final, self.y
        if not hasattr(m, "predict") or y is None or y.ndim > 1:
            return
        lo, hi = float(z.min()), float(z.max())
        pad = (hi - lo) * .06 or 1
        at = np.linspace(lo - pad, hi + pad, 200)
        source = layers.prepare(self.model, self.x) if self.before else self.x
        value = self._back(at[:, None], source)
        kept = pick(len(z), POINTS)
        if self.classes is not None:
            out = layers.scores(m, value)
            line = out[:, -1]
            points = (np.asarray(y)[kept] == self.classes[-1]).astype(float) * (1 if line.min() >= 0 and line.max() <= 1 else line.max())
            label = f"chance de {self._names()[-1]}" if line.min() >= 0 and line.max() <= 1 else "decisão"
        else:
            line, points, label = np.asarray(m.predict(value), float).reshape(-1), np.asarray(y, float)[kept], "resposta"
        self.line = True
        self.base["curve"] = {"axes": [name, label], "x": [num(v) for v in at], "y": [num(v) for v in line],
                              "points": [[num(a), num(b)] for a, b in zip(z[kept], points)]}

    def _project(self, z):
        axes, shift, scale = self.space
        return (dense(z) - shift) / scale @ axes.T

    def payload(self, batch, mode):
        """O painel, com a primeira amostra do quadro."""
        out = {**self.base, "sample": None, "near": None}
        one = batch[:1] if not hasattr(batch, "iloc") else batch.iloc[:1]
        try:
            z = self._last(one)
            if z is not None and self.space is not None and "map" in out:
                out["sample"] = [num(v) for v in self._project(z)[0]]
                if hasattr(self.final, "kneighbors") and getattr(self.final, "_fit_X", None) is not None:
                    idx = self.final.kneighbors(z, self.final.n_neighbors)[1][0]
                    out["near"] = [[num(v) for v in p] for p in self._project(dense(self.final._fit_X[idx]))]
            elif z is not None and "curve" in out:
                out["sample"] = [num(z[0, 0]), None]
        except Exception:
            pass
        try:
            out["why"] = self._why(one) if mode == "infer" else None
        except Exception:
            out["why"] = None
        return out


def num(v):
    v = float(v)
    return float(f"{v:.5g}") if np.isfinite(v) else None
