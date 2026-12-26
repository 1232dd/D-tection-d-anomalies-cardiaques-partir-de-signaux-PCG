"""CNN 2D léger sur image MFCC (modèle de comparaison).

Entrée : (B, 1, 13, T), soit 13 coefficients MFCC × T trames (T = 250 pour 5 s).

    normalisation : soustraction de la moyenne temporelle de chaque coefficient
                    (CMN, « cepstral mean normalization »), puis BatchNorm par coefficient
    stem          : Conv 3×3, 1 -> c, pas (1, 2)
    blocs DS      : [DWConv 3×3 -> BN -> ReLU6 -> PWConv 1×1 -> BN -> ReLU6] × 4
                    pas (2,2), (2,2), (1,2), (1,1)  (blocs MobileNet V1, vus en cours)
    tête          : moyenne globale -> Dropout -> Linear -> logit « anormal »

Pourquoi la CMN :
- un microphone ou un stéthoscope applique une réponse en fréquence (un filtre) au
  signal. Dans le domaine log-Mel, un filtre devient une **addition** constante dans
  le temps, et la DCT la transforme en un décalage constant de chaque coefficient
  cepstral. Soustraire la moyenne temporelle de chaque coefficient retire donc,
  en grande partie, l'empreinte du capteur et le gain (c0) ;
- c'est directement lié au biais de source observé dans les données. L'efficacité réelle
  sera mesurée (LOSO, AUC par source), pas supposée ;
- la CMN est calculée sur le segment lui-même : aucune statistique d'un autre
  ensemble n'est utilisée (pas de fuite).

Opérateurs utilisés : Conv2D, DepthwiseConv2D, BatchNorm (fusionnable), ReLU6,
Mean, FullyConnected. Ils sont tous pris en charge par TFLite Micro en INT8.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from pcg_edge.features.mfcc import N_MFCC


@dataclass
class CNN2DConfig:
    n_mfcc: int = N_MFCC
    stem: int = 16
    widths: tuple[int, ...] = (24, 32, 48, 48)
    strides: tuple[tuple[int, int], ...] = ((2, 2), (2, 2), (1, 2), (1, 1))
    dropout: float = 0.1
    cmn: bool = True


class DSConv2d(nn.Module):
    """Convolution séparable en profondeur (MobileNet V1) : DW 3×3 puis PW 1×1."""

    def __init__(self, cin: int, cout: int, stride: tuple[int, int]):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.ReLU6()

    def forward(self, x):
        return self.act(self.bn2(self.pw(self.act(self.bn1(self.dw(x))))))


class MFCCCNN(nn.Module):
    def __init__(self, cfg: CNN2DConfig):
        super().__init__()
        self.cfg = cfg
        self.in_norm = nn.BatchNorm1d(cfg.n_mfcc)  # échelle propre à chaque coefficient (apprise sur train)
        self.stem = nn.Sequential(nn.Conv2d(1, cfg.stem, 3, stride=(1, 2), padding=1, bias=False),
                                  nn.BatchNorm2d(cfg.stem), nn.ReLU6())
        blocks, c = [], cfg.stem
        for w, s in zip(cfg.widths, cfg.strides):
            blocks.append(DSConv2d(c, w, s))
            c = w
        self.blocks = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(c, 1)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 1, F, T) -> CMN par coefficient -> BatchNorm par coefficient."""
        if self.cfg.cmn:
            x = x - x.mean(dim=-1, keepdim=True)
        return self.in_norm(x[:, 0]).unsqueeze(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(self.normalize(x)))
        return self.fc(self.dropout(h.mean(dim=(2, 3)))).squeeze(-1)


def scaled_config(scale: float, **kw) -> CNN2DConfig:
    """Multiplie toutes les largeurs par `scale` (arrondi au multiple de 4), pour ajuster le budget."""
    base = CNN2DConfig(**kw)
    r = lambda c: max(4, int(round(c * scale / 4)) * 4)
    return CNN2DConfig(**{**kw, "stem": r(base.stem), "widths": tuple(r(w) for w in base.widths)})


def macs(model: nn.Module, input_shape: tuple[int, ...]) -> int:
    """MACs d'une inférence (Conv1d/2d et Linear), mesurés par crochets."""
    total = 0

    def hook(m, inp, out):
        nonlocal total
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            k = 1
            for v in m.kernel_size:
                k *= v
            total += out[0].numel() * (m.in_channels // m.groups) * k
        elif isinstance(m, nn.Linear):
            total += m.in_features * m.out_features

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear))]
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_shape))
    model.train(was)
    for h in hs:
        h.remove()
    return total
