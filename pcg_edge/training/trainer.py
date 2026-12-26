"""Entraînement et inférence des réseaux sur PCG (phase 5).

Choix :
- **Entrée** : signal prétraité (passe-bande causal 25–400 Hz, 1 kHz) puis AGC causal.
  Tout est calculé une fois et mis en cache (results/cache/), car c'est identique
  pour tous les modèles.
- **Segments d'entraînement de 5 s** tirés au hasard à chaque époque. 5 s tient dans
  l'enregistrement le plus court (5,3 s) et dépasse le champ réceptif (4,1 s).
  Le hasard du tirage joue le rôle d'augmentation par décalage temporel.
- **Déséquilibre des classes** : échantillonnage équilibré (autant de segments
  anormaux que normaux en espérance), plutôt qu'une pondération de la perte.
  Le seuil final est de toute façon choisi sur la validation.
- **Augmentation** : inversion de polarité (p = 0,5). Le signe du PCG dépend du
  montage du capteur, pas de la pathologie.
- **Arrêt anticipé** sur l'AUC de validation (au niveau de l'enregistrement,
  indépendante du seuil). Le meilleur état est restauré.
- **Inférence « flux »** : le réseau est appliqué à l'enregistrement entier,
  puis la moyenne temporelle est prise. C'est exactement le résultat du mode
  flux de PCGTCN.stream (test unitaire), sans recalcul.
- **Inférence « fenêtres »** (comparaison H1) : fenêtres de 5 s avec un pas de 1 s,
  chaque fenêtre traitée indépendamment, moyenne des logits. C'est le schéma
  des travaux comparables (Ibrahim et al. : 3 s / 1 s).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from pcg_edge.data.audio import load_wav
from pcg_edge.models.tcn import PCGTCN, TCNConfig
from pcg_edge.preprocessing.signal import FS_OUT, causal_agc, preprocess


@dataclass
class TrainConfig:
    crop_s: float = 5.0
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 1e-2
    max_epochs: int = 60
    patience: int = 10
    polarity_flip: bool = True
    input_rate: float = FS_OUT  # échantillons (ou trames) par seconde de l'entrée du réseau
    win_s: float = 5.0   # inférence par fenêtres (comparaison H1)
    hop_s: float = 1.0
    threads: int = 1
    device: str = "auto"  # "auto" : GPU Apple (MPS) si disponible pour l'entraînement ; l'évaluation reste sur CPU


def build_signal_cache(records: pd.DataFrame, path: Path) -> dict[str, np.ndarray]:
    """Prétraite tous les enregistrements (filtre, décimation, AGC) et met le résultat en cache."""
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    sig = {}
    for r in records.itertuples():
        x, fs = load_wav(r.path)
        sig[r.record] = causal_agc(preprocess(x, fs))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **sig)
    return sig


def build_mfcc_cache(records: pd.DataFrame, path: Path) -> dict[str, np.ndarray]:
    """MFCC (13, n_trames) de chaque enregistrement, calculés sur le signal prétraité (sans AGC :
    la CMN du modèle retire déjà le gain), mis en cache."""
    from pcg_edge.features.mfcc import mfcc
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    feats = {}
    for r in records.itertuples():
        x, fs = load_wav(r.path)
        feats[r.record] = mfcc(preprocess(x, fs))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **feats)
    return feats


def _crop(s: np.ndarray, start: int, length: int) -> np.ndarray:
    """Extrait [start, start+length) sur le dernier axe (le temps), avec complément par des zéros."""
    seg = s[..., start:start + length]
    if seg.shape[-1] < length:
        seg = np.pad(seg, [(0, 0)] * (seg.ndim - 1) + [(0, length - seg.shape[-1])])
    return seg


def _sample_batch(signals: list[np.ndarray], labels: np.ndarray, n: int, crop: int, rng: np.random.Generator,
                  flip: bool, return_index: bool = False):
    """Tire n segments, classes équilibrées : on choisit d'abord la classe (1/2), puis un enregistrement.

    Fonctionne pour des signaux 1D (T,) comme pour des représentations 2D (F, T) :
    le temps est toujours le dernier axe. Sortie : (n, 1, [F,] crop).
    Avec return_index=True, renvoie aussi l'indice de l'enregistrement de chaque segment.
    """
    idx_by_class = [np.flatnonzero(labels == c) for c in (0, 1)]
    cls = rng.integers(0, 2, n)
    xs, ys = np.empty((n, 1, *signals[0].shape[:-1], crop), np.float32), cls.astype(np.float32)
    chosen = np.empty(n, dtype=np.int64)
    for i, c in enumerate(cls):
        chosen[i] = rng.choice(idx_by_class[c])
        s = signals[chosen[i]]
        t = s.shape[-1]
        seg = _crop(s, rng.integers(0, t - crop + 1) if t > crop else 0, crop)
        xs[i, 0] = -seg if flip and rng.random() < 0.5 else seg
    if return_index:
        return torch.from_numpy(xs), torch.from_numpy(ys), chosen
    return torch.from_numpy(xs), torch.from_numpy(ys)


def windows(s: np.ndarray, win: int, hop: int) -> np.ndarray:
    """Fenêtres (n, [F,] win) sur le dernier axe ; un signal plus court donne une fenêtre complétée."""
    t = s.shape[-1]
    if t < win:
        return _crop(s, 0, win)[None]
    return np.stack([s[..., j:j + win] for j in range(0, t - win + 1, hop)])


@torch.no_grad()
def score_full(model: PCGTCN, signals: list[np.ndarray]) -> np.ndarray:
    """Logit par enregistrement entier (équivalent exact du mode flux)."""
    model.eval()
    return np.array([model(torch.from_numpy(s)[None, None]).item() for s in signals])


@torch.no_grad()
def score_windows(model: PCGTCN, signals: list[np.ndarray], win: int, hop: int, device: str = "cpu",
                  batch: int = 512) -> np.ndarray:
    """Moyenne des logits de fenêtres indépendantes (win, hop) : schéma « par fenêtres ».

    Toutes les fenêtres ont la même taille : elles sont regroupées par lots
    (éventuellement sur GPU) pour accélérer le calcul. Le résultat est identique
    à un traitement fenêtre par fenêtre (BatchNorm figée en mode eval).
    """
    model = copy.deepcopy(model).to(device).eval()
    frames = [windows(s, win, hop) for s in signals]
    owner = np.concatenate([np.full(len(f), i) for i, f in enumerate(frames)])
    allf = torch.from_numpy(np.concatenate(frames))[:, None]
    logits = torch.cat([model(allf[i:i + batch].to(device)).cpu() for i in range(0, len(allf), batch)]).numpy()
    return np.bincount(owner, weights=logits, minlength=len(signals)) / np.bincount(owner, minlength=len(signals))


def train_device(tcfg: "TrainConfig") -> str:
    if tcfg.device != "auto":
        return tcfg.device
    return "mps" if torch.backends.mps.is_available() else "cpu"


def build_model(mcfg) -> nn.Module:
    """Construit le réseau correspondant à une configuration (TCN brut ou CNN 2D sur MFCC)."""
    from pcg_edge.models.cnn2d import CNN2DConfig, MFCCCNN
    if isinstance(mcfg, CNN2DConfig):
        return MFCCCNN(mcfg)
    return PCGTCN(mcfg)


def _logit_and_embedding(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Même calcul que PCGTCN.forward, en exposant aussi l'embedding moyen temporel."""
    emb = model.features(x).mean(dim=-1)
    return model.fc(model.dropout(emb)).squeeze(-1), emb


def train_model(mcfg, tcfg: TrainConfig, tr_sig: list[np.ndarray], tr_y: np.ndarray,
                va_sig: list[np.ndarray], va_y: np.ndarray, seed: int, *,
                tr_src: np.ndarray | None = None, adv_lambda: float = 0.0,
                teacher: nn.Module | None = None, kd_temperature: float = 4.0, kd_alpha: float = 0.5,
                init_state: dict | None = None, prepare=None) -> tuple[nn.Module, pd.DataFrame]:
    """Entraîne un réseau avec arrêt anticipé ; renvoie le meilleur modèle et l'historique.

    Options (toutes désactivées par défaut, ce qui redonne exactement l'entraînement d'origine) :
    - tr_src, adv_lambda > 0 : adversaire de source conditionné par le label (TCN uniquement),
      avec la rampe de DANN sur λ ;
    - teacher : distillation (perte = α·BCE(label) + (1−α)·T²·BCE(élève/T, σ(enseignant/T))) ;
    - init_state : poids de départ (réglage fin) ;
    - prepare(model) : appelé après construction et chargement (ex. pose des masques de pruning).
    """
    from pcg_edge.models.adversary import SourceAdversary, dann_schedule

    torch.manual_seed(seed)
    torch.set_num_threads(tcfg.threads)
    dev = torch.device("mps" if tcfg.device == "auto" and torch.backends.mps.is_available() else
                       ("cpu" if tcfg.device == "auto" else tcfg.device))
    rng = np.random.default_rng(seed)

    def fresh_model() -> nn.Module:
        m = build_model(mcfg)
        if init_state is not None:
            m.load_state_dict(init_state)
        if prepare is not None:
            prepare(m)
        return m

    model = fresh_model().to(dev)
    use_adv = adv_lambda > 0 and tr_src is not None
    params = list(model.parameters())
    if use_adv:
        src_codes, src_index = np.unique(tr_src, return_inverse=True)
        adversary = SourceAdversary(mcfg.c2, len(src_codes)).to(dev)
        params += list(adversary.parameters())
        ce = nn.CrossEntropyLoss()
    if teacher is not None:
        teacher = copy.deepcopy(teacher).to(dev).eval()
    opt = torch.optim.AdamW(params, lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tcfg.max_epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    crop = int(round(tcfg.crop_s * tcfg.input_rate))
    steps = max(1, len(tr_sig) // tcfg.batch_size)  # une « époque » ≈ un segment par enregistrement d'entraînement
    total_steps = steps * tcfg.max_epochs

    best_auc, best_state, history, wait = -1.0, None, [], 0
    for epoch in range(tcfg.max_epochs):
        t0 = time.perf_counter()
        model.train()
        losses, adv_losses = [], []
        for step in range(steps):
            x, y, idx = _sample_batch(tr_sig, tr_y, tcfg.batch_size, crop, rng, tcfg.polarity_flip,
                                      return_index=True)
            x, y = x.to(dev), y.to(dev)
            if use_adv:
                logit, emb = _logit_and_embedding(model, x)
            else:
                logit = model(x)
            loss = loss_fn(logit, y)
            if teacher is not None:
                with torch.no_grad():
                    soft = torch.sigmoid(teacher(x) / kd_temperature)
                kd = loss_fn(logit / kd_temperature, soft) * kd_temperature ** 2
                loss = kd_alpha * loss + (1 - kd_alpha) * kd
            if use_adv:
                lam = adv_lambda * dann_schedule((epoch * steps + step) / total_steps)
                s = torch.from_numpy(src_index[idx]).to(dev)
                adv_loss = ce(adversary(emb, y, lam), s)
                loss = loss + adv_loss
                adv_losses.append(adv_loss.item())
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        if prepare is None:
            cpu_model = copy.deepcopy(model).cpu()  # inférence enregistrement par enregistrement : plus rapide sur CPU
        else:  # les tenseurs masqués du pruning ne se copient pas avec deepcopy : on reconstruit
            cpu_model = build_model(mcfg)
            prepare(cpu_model)
            cpu_model.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
        auc = roc_auc_score(va_y, score_full(cpu_model, va_sig))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_auc": auc,
                        "adv_loss": float(np.mean(adv_losses)) if adv_losses else np.nan,
                        "lr": sched.get_last_lr()[0], "time_s": time.perf_counter() - t0})
        if auc > best_auc:
            best_auc, best_state, wait = auc, copy.deepcopy(cpu_model.state_dict()), 0
        else:
            wait += 1
            if wait >= tcfg.patience:
                break
    model = build_model(mcfg)
    if prepare is not None:
        prepare(model)
    model.load_state_dict(best_state)
    model.eval()
    return model, pd.DataFrame(history)
