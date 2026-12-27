"""Parâmetros de um treino que a tela pode mudar. O programa e o site usam as mesmas regras."""

import math

KINDS = {"int": int, "float": float, "bool": bool, "choice": str}
MAX_KNOBS, MAX_ROUNDS = 40, 50


class Param:
    """Valor padrão e limites de um parâmetro. Crie com `neural.param`.

    group: título da parte da tela em que ele fica.
    when:  {outro parâmetro: [valores]}. A tela só mostra este quando o outro tem um desses valores.
    """

    def __init__(self, value, min=None, max=None, *, choices=None, label=None, live=False,
                 group=None, when=None):
        self.value, self.min, self.max = value, min, max
        self.choices, self.label, self.live = choices, label, live
        self.group, self.when = group, when


def describe(params):
    """{nome: valor ou Param} -> lista de botões da tela."""
    if len(params) > MAX_KNOBS:
        raise ValueError(f"Use no máximo {MAX_KNOBS} parâmetros.")
    out = []
    for name, p in params.items():
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"{name!r}: use um nome que seja válido em Python, como `epocas`.")
        p = p if isinstance(p, Param) else Param(p)
        kind = ("choice" if p.choices else "bool" if isinstance(p.value, bool)
                else "int" if isinstance(p.value, int) else "float" if isinstance(p.value, float)
                else None)
        if kind is None:
            raise ValueError(f"{name}: use um número, True, False ou choices=[...].")
        knob = {"name": name, "label": str(p.label or name), "kind": kind, "min": p.min,
                "max": p.max, "choices": [str(c) for c in p.choices] if p.choices else None,
                "live": bool(p.live), "group": str(p.group) if p.group else None, "when": None}
        if p.when:
            (other, values), = p.when.items()
            if other not in params:
                raise ValueError(f"{name}: `when` usa um parâmetro que não existe: {other}.")
            chosen = isinstance(params[other], Param) and params[other].choices
            knob["when"] = [other, [str(v) for v in values] if chosen else list(values)]
        knob["default"] = convert(knob, p.value)
        out.append(knob)
    return out


def choices(params):
    """{nome: {texto da opção: valor original}}, para `choices=[32, 64]` voltar como número."""
    return {name: {str(c): c for c in p.choices} for name, p in params.items()
            if isinstance(p, Param) and p.choices}


def convert(knob, value):
    """Valor recebido da tela no tipo certo. ValueError se ele não serve."""
    label, kind = knob["label"], knob["kind"]
    if kind == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{label}: use ligado ou desligado.")
        return value
    if kind == "choice":
        if str(value) not in knob["choices"]:
            raise ValueError(f"{label}: escolha uma das opções.")
        return str(value)
    if isinstance(value, bool):
        raise ValueError(f"{label}: use um número.")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label}: use um número.") from None
    if not math.isfinite(value):
        raise ValueError(f"{label}: use um número.")
    if kind == "int":
        if value != int(value):
            raise ValueError(f"{label}: use um número inteiro.")
        value = int(value)
    for side, wrong, text in (("min", lambda a: value < a, "mínimo"),
                              ("max", lambda a: value > a, "máximo")):
        if knob[side] is not None and wrong(knob[side]):
            raise ValueError(f"{label}: o {text} é {knob[side]:g}.")
    return value


def merge(knobs, base, given, live=False):
    """`base` com os valores de `given`. `live`: só aceita o que muda durante o treino."""
    if knobs is None:
        raise ValueError("Este treino não aceita mudanças pela tela. Use neural.studio no programa.")
    if not isinstance(given, dict):
        raise ValueError("parâmetros inválidos")
    known = {k["name"]: k for k in knobs}
    out = {k["name"]: base.get(k["name"], k["default"]) for k in knobs}
    for name, value in given.items():
        if name not in known:
            raise ValueError(f"Parâmetro desconhecido: {str(name)[:40]}.")
        if live and not known[name]["live"]:
            raise ValueError(f"{known[name]['label']}: só muda em um treino novo.")
        out[name] = convert(known[name], value)
    return out


# ---------- o site confere o que recebe ----------
def _number(v):
    return None if v is None else float(v)


def _when(rule):
    name, values = rule
    return [str(name)[:60], [v if isinstance(v, (bool, int, float)) else str(v)[:60]
                             for v in values[:50]]]


def load_knobs(items):
    if items is None:
        return None
    out = []
    for k in items[:MAX_KNOBS]:
        kind = k["kind"] if k["kind"] in KINDS else "float"
        knob = {"name": str(k["name"])[:60], "label": str(k["label"])[:60], "kind": kind,
                "min": _number(k.get("min")), "max": _number(k.get("max")),
                "choices": [str(c)[:60] for c in k["choices"][:50]] if kind == "choice" else None,
                "live": bool(k.get("live")),
                "group": str(k["group"])[:60] if k.get("group") else None,
                "when": _when(k["when"]) if k.get("when") else None}
        out.append({**knob, "default": convert(knob, k["default"])})
    return out


def load_values(values):
    return {str(k)[:60]: v if v is None or isinstance(v, (bool, int, float)) else str(v)[:60]
            for k, v in list((values or {}).items())[:MAX_KNOBS]}


def load_progress(p):
    if not p:
        return None
    return {"phase": str(p.get("phase"))[:20], **{
        k: None if p.get(k) is None else int(p[k])
        for k in ("epoch", "epochs", "batch", "batches", "eta")},
        **({"unit": str(p["unit"])[:20]} if p.get("unit") else {})}


def load_rounds(rounds):
    return [{"n": int(r["n"]), "state": str(r["state"])[:20], "params": load_values(r["params"]),
             "results": load_values(r.get("results")), "seconds": _number(r.get("seconds")),
             "size": int(r["size"]) if r.get("size") else None}
            for r in (rounds or [])[-MAX_ROUNDS:]]
