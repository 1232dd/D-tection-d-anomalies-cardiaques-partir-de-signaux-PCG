"""Tête adversaire de source conditionnée par le label (entraînement seulement).

Principe (inversion de gradient, Ganin & Lempitsky 2015) : une petite tête tente de
retrouver la sous-base d'origine à partir de l'embedding moyen du TCN. Le gradient
de sa perte est multiplié par -λ avant d'entrer dans le TCN : le réseau apprend
donc à rendre la sous-base difficile à retrouver.

Conditionnement par le label : la tête reçoit aussi la classe (normal/anormal).
Source et label sont liés dans PhysioNet 2016 (9 % d'anormaux dans e, 71 % dans a).
Sans conditionnement, effacer l'information de source effacerait aussi une partie
de l'information de classe. Avec le label en entrée, la tête ne peut exploiter que
l'information de source **qui reste une fois la classe connue**, c'est-à-dire
l'empreinte d'acquisition.

La tête est un module séparé : elle n'appartient pas au state_dict du TCN et
n'est ni exportée ni exécutée à l'inférence.
"""

from __future__ import annotations

import torch
from torch import nn


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        return -ctx.lam * grad, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    """Identité en avant, gradient multiplié par -lam en arrière."""
    return _GradReverse.apply(x, lam)


class SourceAdversary(nn.Module):
    """MLP : [embedding (C), one-hot du label (2)] -> logits des sous-bases."""

    def __init__(self, emb_dim: int, n_sources: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(emb_dim + 2, hidden), nn.ReLU(), nn.Linear(hidden, n_sources))

    def forward(self, emb: torch.Tensor, labels: torch.Tensor, lam: float) -> torch.Tensor:
        onehot = nn.functional.one_hot(labels.long(), 2).to(emb.dtype)
        return self.net(torch.cat([grad_reverse(emb, lam), onehot], dim=1))


def dann_schedule(progress: float) -> float:
    """Rampe classique de DANN : 0 au début, tend vers 1 (progress ∈ [0, 1])."""
    import math
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0
