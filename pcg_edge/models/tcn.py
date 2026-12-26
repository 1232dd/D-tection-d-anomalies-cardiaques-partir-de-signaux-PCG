"""TCN causal compact pour PCG brut, exécutable hors ligne ou en flux (piste A).

Architecture (dimensions par défaut) :

    PCG 1 kHz (B, 1, T)
      -> front-end : Conv1d causale 1->C1, noyau 33, pas 4      (banc de filtres appris)   250 Hz
      -> étage 1   : blocs résiduels dilatés (d = 1, 2), C1 canaux
      -> réduction : DWConv causale noyau 4 pas 4 + PWConv C1->C2                           62,5 Hz
      -> étage 2   : blocs résiduels dilatés (d = 1, 2, 4, …, 32), C2 canaux
      -> moyenne temporelle -> Linear C2->1 -> logit « anormal »

Toutes les convolutions temporelles sont **causales** : la sortie à l'instant t ne
dépend que des entrées <= t. Conséquence : le réseau peut traiter un flux continu
par morceaux, en gardant pour chaque couche un tampon des (k-1)·d dernières
entrées. Le résultat est **identique** au calcul sur l'enregistrement entier
(vérifié par tests/test_models.py), sans jamais recalculer un échantillon.

Types de blocs (comparés à budget de paramètres égal) :
    "ds"      : convolution séparable (MobileNet V1) + résiduel
    "ir"      : résiduel inversé à expansion (MobileNet V2), goulot linéaire
    "ir_hs"   : idem avec HardSwish (MobileNet V3, **sans** Squeeze-and-Excitation : le SE
                fait une moyenne sur toute la séquence, ce qui est non causal et
                incompatible avec le flux)
    "shuffle" : convolutions 1x1 groupées + mélange de canaux (ShuffleNet)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

State = dict  # état du flux : {module: tampon, "sum": ..., "n": ...}


class CausalConv1d(nn.Module):
    """Conv1d avec remplissage à gauche (causal) ou centré (non causal, pour l'ablation).

    En flux (`stream`), le remplissage à gauche est remplacé par les (k-1)·d
    dernières entrées du morceau précédent. Pour une convolution à pas s, la
    longueur de chaque morceau doit être un multiple de s (alignement des sorties).
    """

    def __init__(self, cin: int, cout: int, k: int, stride: int = 1, dilation: int = 1,
                 groups: int = 1, causal: bool = True):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, stride=stride, dilation=dilation, groups=groups, bias=False)
        self.pad = (k - 1) * dilation
        self.causal = causal

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left = self.pad if self.causal else self.pad // 2
        return self.conv(F.pad(x, (left, self.pad - left)))

    def stream(self, x: torch.Tensor, state: State) -> torch.Tensor:
        if not self.causal:
            raise RuntimeError("Le mode flux exige des convolutions causales")
        buf = state.get(self)
        if buf is None:
            buf = x.new_zeros(x.shape[0], x.shape[1], self.pad)
        xx = torch.cat([buf, x], dim=-1)
        state[self] = xx[..., xx.shape[-1] - self.pad:]
        return self.conv(xx)


def _act(name: str) -> nn.Module:
    return {"relu6": nn.ReLU6, "hswish": nn.Hardswish, "relu": nn.ReLU}[name]()


def _conv(conv: CausalConv1d, x: torch.Tensor, state: State | None) -> torch.Tensor:
    """Applique une convolution causale hors ligne (state=None) ou en flux."""
    return conv(x) if state is None else conv.stream(x, state)


class DSBlock(nn.Module):
    """MobileNet V1 : DWConv dilatée -> BN -> act -> PWConv -> BN, + résiduel, puis act."""

    def __init__(self, c: int, k: int, d: int, act: str, causal: bool, **_):
        super().__init__()
        self.dw = CausalConv1d(c, c, k, dilation=d, groups=c, causal=causal)
        self.bn1, self.a1 = nn.BatchNorm1d(c), _act(act)
        self.pw = nn.Conv1d(c, c, 1, bias=False)
        self.bn2, self.a2 = nn.BatchNorm1d(c), _act(act)

    def forward(self, x, state: State | None = None):
        y = self.a1(self.bn1(_conv(self.dw, x, state)))
        return self.a2(x + self.bn2(self.pw(y)))


class IRBlock(nn.Module):
    """MobileNet V2/V3 : PW expansion -> act -> DWConv dilatée -> act -> PW projection, + résiduel (linéaire)."""

    def __init__(self, c: int, k: int, d: int, act: str, causal: bool, expansion: int = 2, **_):
        super().__init__()
        h = c * expansion
        self.exp = nn.Conv1d(c, h, 1, bias=False)
        self.bn0, self.a0 = nn.BatchNorm1d(h), _act(act)
        self.dw = CausalConv1d(h, h, k, dilation=d, groups=h, causal=causal)
        self.bn1, self.a1 = nn.BatchNorm1d(h), _act(act)
        self.proj = nn.Conv1d(h, c, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(c)

    def forward(self, x, state: State | None = None):
        y = self.a0(self.bn0(self.exp(x)))
        y = self.a1(self.bn1(_conv(self.dw, y, state)))
        return x + self.bn2(self.proj(y))


class ShuffleBlock(nn.Module):
    """ShuffleNet : PW groupée -> act -> mélange des canaux -> DWConv dilatée -> PW groupée, + résiduel, act."""

    def __init__(self, c: int, k: int, d: int, act: str, causal: bool, groups: int = 4, **_):
        super().__init__()
        self.g = groups
        self.pw1 = nn.Conv1d(c, c, 1, groups=groups, bias=False)
        self.bn0, self.a0 = nn.BatchNorm1d(c), _act(act)
        self.dw = CausalConv1d(c, c, k, dilation=d, groups=c, causal=causal)
        self.bn1 = nn.BatchNorm1d(c)
        self.pw2 = nn.Conv1d(c, c, 1, groups=groups, bias=False)
        self.bn2, self.a2 = nn.BatchNorm1d(c), _act(act)

    def forward(self, x, state: State | None = None):
        y = self.a0(self.bn0(self.pw1(x)))
        b, c, t = y.shape
        y = y.view(b, self.g, c // self.g, t).transpose(1, 2).reshape(b, c, t)  # mélange des canaux
        y = self.bn1(_conv(self.dw, y, state))
        return self.a2(x + self.bn2(self.pw2(y)))


BLOCKS = {"ds": (DSBlock, "relu6"), "ir": (IRBlock, "relu6"), "ir_hs": (IRBlock, "hswish"), "shuffle": (ShuffleBlock, "relu6")}


@dataclass
class TCNConfig:
    block: str = "ds"
    c1: int = 16
    c2: int = 32
    front_k: int = 33
    front_stride: int = 4
    down: int = 4
    k: int = 5
    dil1: tuple[int, ...] = (1, 2)
    dil2: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
    expansion: int = 2
    groups: int = 4
    causal: bool = True
    dropout: float = 0.1
    act: str | None = None  # None : activation par défaut du type de bloc
    extra: dict = field(default_factory=dict)

    @property
    def total_stride(self) -> int:
        return self.front_stride * self.down

    def receptive_field(self) -> int:
        """Champ réceptif en échantillons d'entrée (1 kHz)."""
        s1 = self.front_stride
        rf = self.front_k + s1 * sum((self.k - 1) * d for d in self.dil1)
        rf += s1 * (self.down - 1)
        rf += s1 * self.down * sum((self.k - 1) * d for d in self.dil2)
        return rf


class PCGTCN(nn.Module):
    def __init__(self, cfg: TCNConfig):
        super().__init__()
        self.cfg = cfg
        block_cls, default_act = BLOCKS[cfg.block]
        act = cfg.act or default_act
        kw = dict(act=act, causal=cfg.causal, expansion=cfg.expansion, groups=cfg.groups)
        self.front = CausalConv1d(1, cfg.c1, cfg.front_k, stride=cfg.front_stride, causal=cfg.causal)
        self.front_bn, self.front_act = nn.BatchNorm1d(cfg.c1), _act(act)
        self.stage1 = nn.ModuleList(block_cls(cfg.c1, cfg.k, d, **kw) for d in cfg.dil1)
        self.down_dw = CausalConv1d(cfg.c1, cfg.c1, cfg.down, stride=cfg.down, groups=cfg.c1, causal=cfg.causal)
        self.down_bn1 = nn.BatchNorm1d(cfg.c1)
        self.down_pw = nn.Conv1d(cfg.c1, cfg.c2, 1, bias=False)
        self.down_bn2, self.down_act = nn.BatchNorm1d(cfg.c2), _act(act)
        self.stage2 = nn.ModuleList(block_cls(cfg.c2, cfg.k, d, **kw) for d in cfg.dil2)
        self.dropout = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(cfg.c2, 1)

    def features(self, x: torch.Tensor, state: State | None = None) -> torch.Tensor:
        """(B, 1, T) -> (B, C2, T/16) : représentation temporelle avant la moyenne."""
        h = self.front_act(self.front_bn(_conv(self.front, x, state)))
        for b in self.stage1:
            h = b(h, state)
        h = self.down_bn1(_conv(self.down_dw, h, state))
        h = self.down_act(self.down_bn2(self.down_pw(h)))
        for b in self.stage2:
            h = b(h, state)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logit « anormal » par séquence (moyenne temporelle de toutes les sorties)."""
        return self.fc(self.dropout(self.features(x).mean(dim=-1))).squeeze(-1)

    @torch.no_grad()
    def stream(self, chunk: torch.Tensor, state: State) -> torch.Tensor:
        """Traite un morceau du flux et renvoie le logit de la moyenne courante.

        `chunk` : (B, 1, L) avec L multiple de `total_stride` (16 échantillons = 16 ms).
        Le modèle doit être en mode eval (BatchNorm figée). La mémoire utilisée ne
        dépend pas de la durée de l'enregistrement : tampons des couches + somme courante.
        """
        if self.training:
            raise RuntimeError("Le mode flux exige model.eval()")
        if chunk.shape[-1] % self.cfg.total_stride:
            raise ValueError(f"Longueur de morceau {chunk.shape[-1]} non multiple de {self.cfg.total_stride}")
        h = self.features(chunk, state)
        state["sum"] = state.get("sum", 0) + h.sum(dim=-1)
        state["n"] = state.get("n", 0) + h.shape[-1]
        return self.fc(state["sum"] / state["n"]).squeeze(-1)


def count_params(model: nn.Module) -> dict[str, int]:
    return {"total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def count_params_folded(model: nn.Module) -> int:
    """Paramètres après fusion des BatchNorm dans les convolutions (ce qui est déployé).

    La fusion remplace chaque BN (2 paramètres appris par canal) par un biais
    ajouté à la convolution précédente (1 paramètre par canal).
    """
    n_bn = sum(m.num_features for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)))
    return count_params(model)["total"] - n_bn


def macs_per_second(model: PCGTCN, fs: int = 1000) -> int:
    """MACs pour 1 s de signal (multiplications-accumulations des Conv1d et Linear).

    BatchNorm (fusionnée au déploiement) et activations sont négligées.
    Mesure par crochets sur une entrée d'une seconde.
    """
    total = 0

    def hook(m, inp, out):
        nonlocal total
        if isinstance(m, nn.Conv1d):
            total += out.shape[-1] * m.out_channels * (m.in_channels // m.groups) * m.kernel_size[0]
        elif isinstance(m, nn.Linear):
            total += m.in_features * m.out_features

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Linear))]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 1, fs))
    model.train(was_training)
    for h in hs:
        h.remove()
    return total


def stream_state_size(model: PCGTCN) -> int:
    """Nombre de valeurs stockées dans les tampons du flux (mémoire d'état, hors activations)."""
    return sum(m.conv.in_channels * m.pad for m in model.modules() if isinstance(m, CausalConv1d)) + model.cfg.c2


def fit_width(block: str, target_params: int, **kw) -> TCNConfig:
    """Choisit C2 (et C1 = C2/2) pour approcher un budget de paramètres (après fusion BN).

    Permet de comparer les types de blocs « à budget égal ».
    """
    best, best_gap = None, None
    for c2 in range(8, 129, 4):
        c1 = max(4, (c2 // 2) // 4 * 4)
        cfg = TCNConfig(block=block, c1=c1, c2=c2, **kw)
        gap = abs(count_params_folded(PCGTCN(cfg)) - target_params)
        if best_gap is None or gap < best_gap:
            best, best_gap = cfg, gap
    return best


def config_to_dict(cfg: TCNConfig) -> dict:
    return asdict(cfg)
