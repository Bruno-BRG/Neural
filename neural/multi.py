"""Várias redes pequenas que respondem juntas, no lugar de uma rede grande."""

import torch
from torch import nn

FUSIONS = ("mean", "weights", "product", "features")
PROBABILITIES = (nn.Sigmoid, nn.Softmax)


class Team(nn.Module):
    """Todas as redes recebem a mesma entrada, e a fusão junta as respostas. Crie com `neural.team`.

    outputs:     resposta de cada rede no último forward, para uma loss por rede. Vazio com
                 "features", porque nesse caso as redes não respondem sozinhas.
    probability: as respostas são probabilidades (as redes terminam em Sigmoid ou Softmax).
    """

    def __init__(self, nets, fusion="mean", head=None, views=None):
        super().__init__()
        if not nets:
            raise ValueError("Informe pelo menos uma rede.")
        if fusion not in FUSIONS:
            raise ValueError(f"fusion: use {', '.join(FUSIONS)}.")
        if (fusion == "features") != (head is not None):
            raise ValueError('head: use com fusion="features", e só com ela.')
        if set(views or {}) - set(nets):
            raise ValueError("views: use os nomes das redes.")
        self.redes = nn.ModuleDict(nets)
        self.fusion, self.head, self.views = fusion, head, dict(views or {})
        if fusion == "weights":
            self.peso = nn.Parameter(torch.zeros(len(nets)))  # começam iguais
        self.probability = all(isinstance(list(n.modules())[-1], PROBABILITIES)
                               for n in ([head] if head is not None else nets.values()))
        self.outputs = {}

    def forward(self, x):
        outs = {name: net(self.views[name](x) if name in self.views else x)
                for name, net in self.redes.items()}
        self.outputs = {} if self.fusion == "features" else outs
        return self._join(list(outs.values()))

    def __getstate__(self):  # as respostas guardadas não fazem parte do modelo
        return {**super().__getstate__(), "outputs": {}}

    def _join(self, outs):
        if self.fusion == "features":
            return self.head(torch.cat([o.flatten(1) for o in outs], 1))
        if len(outs) == 1:
            return outs[0]
        if self.fusion == "weights":
            part = self.peso.softmax(0)
            return self._sum([o * part[i] for i, o in enumerate(outs)])
        if self.fusion == "mean":
            return self._sum(outs) / len(outs)
        # Produto: uma rede com muita certeza pesa mais que uma rede em dúvida.
        if not self.probability:
            return self._sum(outs)
        if outs[0].shape[-1] == 1:
            return self._sum([o.clamp(1e-6, 1 - 1e-6).logit() for o in outs]).sigmoid()
        return self._sum([o.clamp_min(1e-6).log() for o in outs]).softmax(-1)

    @staticmethod
    def _sum(outs):
        total = outs[0]
        for o in outs[1:]:
            total = total + o
        return total
