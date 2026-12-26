# Détection d'anomalies cardiaques à partir de signaux PCG

Projet de classification binaire d'enregistrements phonocardiographiques (PCG)
du PhysioNet/CinC Challenge 2016 : normal (0) ou anormal (1). Les étiquettes
brutes de PhysioNet sont -1 (normal) et +1 (anormal); le code les convertit
explicitement vers 0 et 1.

## Approche retenue

1. Vérifier les fichiers, les étiquettes et la distribution des classes.
2. Construire une baseline MFCC (moyenne et écart-type par enregistrement)
   avec une régression logistique équilibrée.
3. Réaliser une ablation des caractéristiques : MFCC seuls, ajout des
   caractéristiques temporelles/amplitude (RMS et taux de passages par zéro),
   ajout des caractéristiques spectrales (centroïde, entropie et énergie dans
   quatre bandes), puis ajout des deux familles.
4. Comparer les représentations en flottant; les résultats INT8 sont rapportés
   à titre secondaire avant de retenir un protocole de validation indépendant.
5. N'ajouter un réseau convolutif que si les résultats et le temps disponible
   le justifient.

La MAcc, moyenne de la sensibilité et de la spécificité, est la métrique
principale; F1 et la matrice de confusion sont également rapportés. La taille
du modèle et la latence sont mesurées avec les mêmes données et le même
protocole avant et après compression. Le temps mesuré sur l'ordinateur est un
repère de comparaison, pas une mesure d'inférence embarquée.

Ce choix privilégie une première expérience légère et reproductible sur un jeu
de taille modeste; la comparaison avec un réseau convolutif reste une extension,
pas un prérequis.

## Données inspectées

L'archive téléchargée contient 3 240 enregistrements étiquetés dans les
répertoires `training-a` à `training-f`. Les répertoires A à E regroupent 3 126
enregistrements, conformément au chiffre du sujet; F en ajoute 114 dans
l'archive officielle actuelle. Les fichiers PCG `.wav` sont mono, en PCM 16
bits, à 2 000 Hz; leurs durées vont d'environ 5,3 à 122 secondes.

Les `REFERENCE.csv` examinés ne contiennent que les classes normale et
anormale. La classe « unsure » n'y figure pas; elle ne sera donc pas inventée
comme étiquette d'entraînement. Les fichiers `.dat` présents avec certains
enregistrements contiennent un canal ECG distinct; le projet utilise le PCG
contenu dans le `.wav`.

## Protocole d'évaluation

Chaque sous-base (A à F) est laissée de côté une fois à tour de rôle; le modèle
est entraîné sur les autres sources, puis testé uniquement sur la source tenue
à l'écart. Cela mesure aussi la difficulté du changement de source. Les
identifiants de patient n'étant pas fournis dans les références, ce protocole
ne permet pas de revendiquer une séparation vérifiée par patient. Les résultats
restent une validation interne au jeu d'entraînement, pas une évaluation sur le
jeu de test privé du challenge.

Pour la sélection des caractéristiques, `--nested-selection` réserve chaque
sous-base à un pli externe. Les autres sources servent à comparer les quatre
représentations par validation leave-one-source-out interne; la représentation
ayant la meilleure MAcc interne est ensuite réentraînée sur ces sources et
évaluée sur la source externe tenue à l'écart.

## Télécharger les données

Depuis la racine du projet, dans PowerShell :

```powershell
New-Item -ItemType Directory -Force data\raw | Out-Null
curl.exe -L --fail --output data\raw\challenge-2016-training.zip https://physionet.org/files/challenge-2016/1.0.0/training.zip
Expand-Archive -LiteralPath data\raw\challenge-2016-training.zip -DestinationPath data\raw
```

Les données ne sont pas incluses dans ce dépôt. Elles sont téléchargées depuis
PhysioNet et ignorées par Git.

## Installation et démarrage

Créer l'environnement virtuel et installer les dépendances :

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Auditer les données puis entraîner et évaluer les modèles :

```powershell
.\.venv\Scripts\python.exe -m pcg_project.dataset --data-root data/raw
.\.venv\Scripts\python.exe -m pcg_project.train --data-root data/raw --output-dir results
```

Le programme calcule et met en cache les caractéristiques; les exécutions
suivantes réutilisent `results/features.npz`. Par défaut, les quatre variantes
de l'ablation sont évaluées et sauvegardées séparément dans `mfcc/`,
`mfcc_plus_temporal/`, `mfcc_plus_spectral/` et `mfcc_plus_signal/` sous le
dossier de sortie. Chaque dossier contient le rapport `evaluation.json` et les
paramètres des modèles flottant et INT8.

Pour reproduire l'ablation sur les sous-bases A à E en excluant F :

```powershell
.\.venv\Scripts\python.exe -m pcg_project.train --data-root data/raw --exclude-sources training-f --output-dir results/feature-ablation-a-e
```

Chaque rapport contient désormais les matrices de confusion globales et par
sous-base. Les lignes sont les vraies classes (`true_normal`,
`true_abnormal`) et les colonnes les classes prédites (`predicted_normal`,
`predicted_abnormal`). Les rapports des quatre variantes sont écrits dans des
sous-dossiers de `results/feature-ablation-a-e/`.

Pour estimer les performances après sélection des caractéristiques, en
séparant cette sélection de chaque pli de test externe :

```powershell
.\.venv\Scripts\python.exe -m pcg_project.train --data-root data/raw --exclude-sources training-f --feature-set all --nested-selection --output-dir results/nested-feature-selection-a-e
```

Ce mode écrit `evaluation.json` à la racine du dossier de sortie, avec la
variante choisie et les scores internes de chaque pli, ainsi que les métriques
flottantes et INT8 calculées sur les prédictions externes.

Pour comparer un SVM linéaire à la régression logistique dans le même protocole
imbriqué, et choisir `C` conjointement aux caractéristiques dans les plis
internes :

```powershell
.\.venv\Scripts\python.exe -m pcg_project.train --data-root data/raw --exclude-sources training-f --feature-set all --nested-selection --model linear-svm --svm-c-values 0.1 1 10 --output-dir results/nested-linear-svm-c-grid-a-e
```

Chaque pli externe reste réservé à l’évaluation. La sélection maximise la MAcc
interne parmi les couples caractéristiques/`C`; sans `--svm-c-values`, le SVM
conserve `C=1`. Le seuil par défaut est le score zéro, et les résultats INT8
sont calculés avec la même quantification linéaire. La régression logistique
reste le modèle par défaut (`--model logistic`).

Pour mesurer la taille et la latence du SVM `C=1` sur les deux représentations
retenues dans cette comparaison, sans sélectionner les caractéristiques dans
ce benchmark :

```powershell
.\.venv\Scripts\python.exe -m pcg_project.train --data-root data/raw --exclude-sources training-f --feature-set mfcc-plus-spectral --model linear-svm --output-dir results/svm-host-benchmark-a-e
.\.venv\Scripts\python.exe -m pcg_project.train --data-root data/raw --exclude-sources training-f --feature-set mfcc-plus-signal --model linear-svm --output-dir results/svm-host-benchmark-a-e
```

Chaque commande écrit le modèle flottant, son prototype INT8 et
`evaluation.json` dans un sous-dossier de sortie. Le champ `deployment_proxy`
contient l’état numérique, la taille des fichiers et les latences batch et
unitaire sur l’ordinateur. Ces mesures portent sur des caractéristiques déjà
extraites; les métriques leave-one-source-out de cette exécution à représentation
fixée ne remplacent pas l’évaluation imbriquée.

Pour comparer la pondération actuelle par enregistrement à une pondération
égale des groupes source/classe dans le même protocole imbriqué :

```powershell
.\.venv\Scripts\python.exe -m pcg_project.train --data-root data/raw --exclude-sources training-f --feature-set all --nested-selection --source-weighting source-class --output-dir results/nested-source-balanced-a-e
```

Cette option pondère également la standardisation et le classifieur linéaire.
La sélection des caractéristiques et la MAcc restent calculées sur les
prédictions regroupées par enregistrement, afin d'isoler l'effet des poids
d'entraînement.

Un essai facultatif calibre aussi les seuils dans les plis internes :

```powershell
.\.venv\Scripts\python.exe -m pcg_project.train --data-root data/raw --exclude-sources training-f --feature-set all --nested-selection --tune-threshold --output-dir results/nested-threshold-a-e
```

Ce réglage reste expérimental : sur A–E, les seuils internes n'ont pas amélioré
la MAcc externe. Le mode imbriqué sans `--tune-threshold` conserve le seuil
de score zéro par défaut.

Pour auditer à nouveau les étiquettes et les fichiers :

```powershell
.\.venv\Scripts\python.exe -m pcg_project.dataset --data-root data/raw
```

## Réseaux compacts, adversaire de source et compression

Cette partie prolonge la baseline linéaire avec un protocole commun à tous les
modèles et un modèle conçu pour l'embarqué. Elle est décrite dans le papier
(`paper/main.pdf`).

- **Protocole commun** : validation croisée groupée (5 plis × 3 graines) et
  sous-base tenue à l'écart (A–F × 3 graines), soit 33 plis ; seuil choisi sur la
  validation de chaque pli ; AUC calculée dans chaque modèle (par pli, ou par
  sous-base) puis moyennée.
- **Baselines** : les modèles linéaires ci-dessus, rejoués dans ces découpages,
  et deux baselines « source seule » (identité de la sous-base ; indices
  d'acquisition : décalage DC, crête, durée, RMS).
- **Modèle proposé** : TCN causal de 9 425 paramètres exécutable en flux
  (`pcg_edge/models/tcn.py`), entraîné avec un adversaire de source conditionné
  par le label (`pcg_edge/models/adversary.py`), supprimé à l'export.
- **Comparaison** : CNN 2D sur MFCC (`pcg_edge/models/cnn2d.py`).
- **Compression** (`scripts/compress.py`) : INT8 statique onnxruntime (le même
  modèle est évalué et mesuré), pruning structuré des convolutions 1×1,
  distillation vers un TCN de ~4 k paramètres, et leur combinaison, chacun
  évalué dans les deux protocoles avec des écarts appariés.

### Installation (macOS / Linux)

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Les données sont lues dans le dossier indiqué par `configs/default.yaml`
(`paths.data_dir`, par défaut `../Projet/data`, qui contient `training-a` à
`training-f` et `annotations/`).

### Reproduire

Toutes les commandes se lancent depuis la racine, avec `PYTHONPATH=.` :

```bash
export PYTHONPATH=.
bash scripts/run_all.sh            # tout : découpages, modèles, compression, figures
```

Ou étape par étape :

```bash
.venv/bin/python scripts/make_splits.py && .venv/bin/python scripts/extend_loso_seeds.py --seeds 1 2
.venv/bin/python scripts/linear_on_splits.py                         # results/linear/
.venv/bin/python scripts/train_net.py --model tcn --name adv_all --adv-lambda 0.3
.venv/bin/python scripts/compress.py --run tcn/adv_all --adv-lambda 0.3   # results/compression/
.venv/bin/python scripts/deploy_benchmark.py                          # mesures de déploiement
.venv/bin/python scripts/make_figures.py                              # figures et tableaux du rapport
```

Démonstration sur un enregistrement (modèle INT8 exporté, pipeline complet) :

```bash
.venv/bin/python scripts/infer.py ../Projet/data/training-a/a0001.wav
```

## Structure

- `pcg_project/` : baseline linéaire (audit, caractéristiques, modèles, INT8, validation par sous-base).
- `pcg_edge/` : prétraitement, découpages, MFCC, réseaux (TCN, CNN), adversaire, entraînement, évaluation.
- `scripts/` : expériences, compression, déploiement, figures (`run_all.sh` enchaîne tout).
- `configs/default.yaml` : chemins et paramètres des découpages.
- `paper/main.pdf` : rapport (article au format IEEE).
- `tests/` (unittest) et `tests_nets/` (pytest) : tests.
- `results/` : résultats et modèles (non versionnés).

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pytest tests_nets -q
```

Sous Windows (PowerShell) : `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.
