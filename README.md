# Détection d'anomalies cardiaques à partir de signaux PCG

Projet de classification binaire d'enregistrements phonocardiographiques (PCG)
du PhysioNet/CinC Challenge 2016 : normal (0) ou anormal (1). Les étiquettes
brutes de PhysioNet sont -1 (normal) et +1 (anormal); le code les convertit
explicitement vers 0 et 1.

## Approche retenue

1. Vérifier les fichiers, les étiquettes et la distribution des classes.
2. Construire une baseline MFCC (moyenne et écart-type par enregistrement)
   avec une régression logistique équilibrée.
3. Quantifier les poids de la couche logistique en INT8 et quantifier
   dynamiquement les caractéristiques pour l'inférence entière.
4. N'ajouter un réseau convolutif que si les résultats et le temps disponible
   le justifient.

La MAcc, moyenne de la sensibilité et de la spécificité, est la métrique
principale; F1 et la matrice de confusion seront aussi rapportés. La taille du
modèle et la latence seront mesurées avec les mêmes données et le même protocole
avant et après compression. Le temps mesuré sur l'ordinateur est un repère de
comparaison, pas une mesure d'inférence embarquée.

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
suivantes réutilisent `results/features.npz`. Il écrit l'évaluation dans
`results/evaluation.json` et les paramètres des deux modèles dans
`results/model_float.npz` et `results/model_int8.npz`.

Pour auditer à nouveau les étiquettes et les fichiers :

```powershell
.\.venv\Scripts\python.exe -m pcg_project.dataset --data-root data/raw
```

## Structure prévue

- `data/raw/` : données originales (non versionnées).
- `data/processed/` : données dérivées (non versionnées).
- `pcg_project/` : code du projet.
- `tests/` : tests.
- `results/` : résultats et mesures (non versionnés).

## Tests

Depuis la racine du projet :

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
