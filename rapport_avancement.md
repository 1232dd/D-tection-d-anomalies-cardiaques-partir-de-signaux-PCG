# Rapport d’avancement

## Détection d’anomalies cardiaques à partir de signaux PCG

**Projet de semestre — Master 2 Ingénierie en Intelligence Artificielle**\
**État du projet :** ablation, sélection imbriquée, comparaison de deux classifieurs linéaires et réglage imbriqué de `C` réalisés; validation externe à poursuivre.

## 1. Résumé

Ce projet étudie la classification d’enregistrements phonocardiographiques
(PCG) en deux catégories : normale et anormale. L’objectif général est de
concevoir un système de dépistage léger, puis d’évaluer le compromis entre
performances de classification et compression du modèle.

À ce stade, le jeu d’entraînement PhysioNet/CinC Challenge 2016 a été téléchargé
et inspecté. Une ablation compare une baseline de 26 caractéristiques MFCC,
l’ajout de statistiques temporelles/amplitude, l’ajout de statistiques
spectrales et l’ajout des deux familles. La classification est réalisée par
régression logistique équilibrée; l’évaluation est effectuée source par source.

Sur A–E, l’ablation exploratoire donne une MAcc flottante de **0,566** avec les
caractéristiques spectrales seules. La sélection imbriquée obtient **0,559**.
Un essai de seuils optimisés dans les plis internes fait tomber la MAcc externe
à **0,360**; ce réglage n’est donc pas retenu. La spécificité reste faible et
les résultats demeurent internes au jeu d’entraînement. Une pondération égale
par source et par classe fait aussi baisser la MAcc imbriquée (**0,366** contre
**0,559**); la pondération par enregistrement reste la référence.
Avec `C=1`, un SVM linéaire obtient une MAcc imbriquée de **0,622**
(spécificité : 0,455), contre **0,559** pour la régression logistique. Une
sélection de `C` parmi 0,1, 1 et 10 dans les plis internes donne une MAcc de
**0,617** (INT8 : **0,615**). Cette comparaison reste interne aux données
d’entraînement.

## 2. Contexte et objectif

Un signal PCG enregistre les sons produits par l’activité mécanique du cœur.
L’objectif du projet est de déterminer si un enregistrement est normal ou
anormal, puis d’étudier si un modèle compact peut conserver ses performances
lorsqu’il est compressé.

La question de travail retenue à ce stade est la suivante :

> **Quelles familles de caractéristiques simples ajoutées aux MFCC contribuent
> à la classification des enregistrements PCG normaux et anormaux avec une
> régression logistique légère ?**

Cette question est provisoire. L’effet de la quantification INT8 demeure un
objectif secondaire du projet, à mesurer sur la représentation retenue.

## 3. Données

Les enregistrements proviennent du jeu d’entraînement PhysioNet/CinC Challenge
2016. L’archive utilisée est accessible sur
[PhysioNet](https://physionet.org/files/challenge-2016/1.0.0/training.zip).

L’archive examinée contient **3 240 enregistrements étiquetés** répartis dans
six sous-bases, de `training-a` à `training-f`. Les sous-bases A à E regroupent
3 126 enregistrements; la sous-base F en ajoute 114. Les références brutes
utilisent `-1` pour la classe normale et `+1` pour la classe anormale. Elles
sont converties respectivement en `0` et `1` pour l’expérimentation.

Les fichiers audio utilisés sont des fichiers WAV mono, PCM 16 bits, échantillonnés
à 2 000 Hz. Le jeu analysé comprend **2 575 enregistrements normaux** et **665
enregistrements anormaux**. Les références examinées ne comportent pas de classe
« unsure »; aucune étiquette de cette classe n’a donc été ajoutée.

| Sous-base | Enregistrements | Normaux | Anormaux |
|---|---:|---:|---:|
| A | 409 | 117 | 292 |
| B | 490 | 386 | 104 |
| C | 31 | 7 | 24 |
| D | 55 | 27 | 28 |
| E | 2 141 | 1 958 | 183 |
| F | 114 | 80 | 34 |
| **Total** | **3 240** | **2 575** | **665** |

La baseline initiale a été évaluée sur A–F. Pour la comparaison des
représentations, le périmètre A–E est utilisé comme analyse principale et F est
exclu; les résultats A–E et A–F sont rapportés séparément.

## 4. Méthode mise en œuvre

### 4.1 Vérification et chargement des références

Le module `pcg_project/dataset.py` lit les fichiers `REFERENCE.csv`, convertit
les étiquettes et vérifie que chaque référence correspond à un fichier WAV
présent. Les fichiers `.dat` séparés, qui peuvent contenir un signal ECG, ne
sont pas utilisés pour cette baseline.

### 4.2 Prétraitement et caractéristiques

Le module `pcg_project/features.py` ouvre chaque fichier WAV et vérifie son
format. Le signal est converti en valeurs numériques normalisées, puis sa
moyenne est retirée. Il est ensuite découpé en fenêtres de **50 ms**, espacées
de **25 ms**. Pour chaque fenêtre, le programme calcule un spectre, applique une
banque de filtres Mel couvrant 20 à 800 Hz, puis calcule 13 coefficients
cepstraux MFCC.

Enfin, les moyennes et écarts-types des 13 coefficients sont calculés sur
l’enregistrement entier. Cette représentation MFCC comprend **26
caractéristiques**.

Une deuxième représentation ajoute **16 caractéristiques** calculées par
fenêtre : moyenne et écart-type du RMS, du taux de passages par zéro, du
centroïde spectral, de l’entropie spectrale et des proportions d’énergie dans
quatre bandes (20–100, 100–250, 250–400 et 400–800 Hz). Le vecteur combiné
comprend donc **42 caractéristiques**. Aucune de ces représentations ne détecte
explicitement les événements S1/S2 ni ne segmente les cycles cardiaques.

Pour l’ablation, les deux premières statistiques (RMS et taux de passages par
zéro, chacune résumée par moyenne et écart-type) forment le groupe temporel/
amplitude de **4 caractéristiques**. Le centroïde, l’entropie et les quatre
proportions d’énergie forment le groupe spectral de **12 caractéristiques**.
Ces groupes sont ajoutés séparément aux MFCC, puis ensemble.

### 4.3 Classifieur de référence

Le classifieur est une régression logistique avec pondération équilibrée des
classes. La standardisation des caractéristiques et le classifieur sont
entraînés ensemble dans chaque pli d’évaluation. La graine aléatoire est fixée
à 42.

### 4.4 Protocole d’évaluation

Une évaluation de type **leave-one-source-out** est réalisée. Sur A–F, le
protocole comporte six plis; sur A–E, il en comporte cinq. À chaque pli, une
sous-base est tenue à l’écart, le modèle est entraîné sur les autres, puis
évalué sur la sous-base exclue.

Pour estimer les performances après sélection, une validation imbriquée est
également réalisée sur A–E. Dans chaque pli externe, les quatre représentations
sont comparées par leave-one-source-out sur les seules sources d’entraînement;
la MAcc la plus élevée détermine la représentation retenue. Le modèle est alors
réentraîné sur toutes ces sources et évalué une fois sur la source externe
tenue à l’écart. L’INT8 est évalué après ce choix et ne participe pas à la
sélection.

Un mode expérimental supplémentaire calibre un seuil flottant et INT8 par pli,
en maximisant la MAcc interne (puis la spécificité en cas d’égalité). Cette
option n’est pas activée dans l’évaluation imbriquée de référence; en cas
d’égalité persistante, le seuil le plus proche de zéro est retenu.

Les métriques globales rapportées sont calculées en regroupant les prédictions
hors-source des plis correspondants. La MAcc utilisée est la moyenne de la
sensibilité et de la spécificité :

**MAcc = (sensibilité + spécificité) / 2.**

Ce protocole mesure la difficulté du transfert entre sous-bases. Il ne constitue
pas une évaluation sur le jeu de test privé du challenge. Les identifiants
nécessaires pour vérifier une séparation par patient entre sous-bases ne sont
pas disponibles dans les fichiers de références utilisés.

### 4.5 Essai de quantification

Les poids du classifieur logistique sont convertis en entiers signés INT8. À
l’inférence, les caractéristiques standardisées sont également quantifiées
pour chaque enregistrement; le produit est accumulé en entiers 32 bits, puis
mis à l’échelle pour calculer la sortie.

Il s’agit d’un prototype logiciel de quantification du classifieur, pas encore
d’un modèle compilé pour microcontrôleur ni d’une mesure sur une cible
embarquée.

## 5. Résultats

### 5.1 Résultats globaux

| Variante | Sensibilité | Spécificité | MAcc | F1 |
|---|---:|---:|---:|---:|
| Régression logistique, flottant | 0,681 | 0,261 | **0,471** | 0,300 |
| Régression logistique, INT8 | 0,675 | 0,260 | **0,468** | 0,297 |

La MAcc diminue d’environ **0,0032** après quantification. Dans cette
expérience, la quantification change donc peu les performances de classification.

La matrice de confusion globale du modèle flottant sur A–F est :

| Classe réelle | Prédit normal | Prédit anormal |
|---|---:|---:|
| Normale | 671 | 1 904 |
| Anormale | 212 | 453 |

Le grand nombre de faux positifs (1 904 enregistrements normaux classés comme
anormaux) explique en grande partie la faible spécificité.

### 5.2 Comparaison des périmètres A–E et A–F

Le périmètre A–E correspond aux 3 126 enregistrements généralement décrits pour
les cinq sous-bases historiques du challenge. La sous-base F, présente dans
l’archive officielle téléchargée, est donc examinée séparément comme analyse
complémentaire. Les deux évaluations réentraînent et retestent les modèles avec
leur propre protocole leave-one-source-out; les scores ne sont pas calculés en
retirant simplement F des prédictions A–F.

| Périmètre et variante | Enregistrements | Vrais négatifs | Faux positifs | Faux négatifs | Vrais positifs | MAcc |
|---|---:|---:|---:|---:|---:|---:|
| A–E, flottant | 3 126 | 592 | 1 903 | 194 | 437 | 0,465 |
| A–E, INT8 | 3 126 | 589 | 1 906 | 194 | 437 | 0,464 |
| A–F, flottant | 3 240 | 671 | 1 904 | 212 | 453 | 0,471 |
| A–F, INT8 | 3 240 | 670 | 1 905 | 216 | 449 | 0,468 |

### 5.3 Ablation des familles de caractéristiques sur A–E

Les quatre représentations ont été évaluées sur les mêmes 3 126 enregistrements
et les mêmes cinq plis leave-one-source-out. La régression logistique équilibrée
est conservée afin d’isoler l’effet des familles de caractéristiques.

| Représentation | Caractéristiques | Sensibilité flottante | Spécificité flottante | MAcc flottante | MAcc INT8 | F1 flottant |
|---|---:|---:|---:|---:|---:|---:|
| MFCC seuls | 26 | 0,693 | 0,237 | **0,465** | 0,464 | 0,294 |
| MFCC + temporelles/amplitude | 30 | 0,723 | 0,172 | **0,447** | 0,446 | 0,289 |
| MFCC + spectrales | 38 | 0,803 | 0,329 | **0,566** | 0,561 | 0,361 |
| MFCC + les deux familles | 42 | 0,794 | 0,334 | **0,564** | 0,568 | 0,359 |

Le groupe spectral apporte l’essentiel du gain observé : sa MAcc flottante
augmente de **0,101** par rapport aux MFCC seuls. Le groupe temporel/amplitude,
ajouté seul, ne donne pas de gain sur cette expérience (MAcc **0,447**). Ajouter
les deux familles donne une MAcc de **0,564**, proche mais légèrement inférieure
à la variante spectrale seule (**0,566**). L’INT8 est une mesure secondaire :
son effet varie légèrement selon la représentation.

Les matrices de confusion flottantes illustrent également les compromis :

| Représentation | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| MFCC seuls | 592 | 1 903 | 194 | 437 |
| MFCC + temporelles/amplitude | 429 | 2 066 | 175 | 456 |
| MFCC + spectrales | 821 | 1 674 | 124 | 507 |
| MFCC + les deux familles | 834 | 1 661 | 130 | 501 |

La variante spectrale seule obtient ainsi le meilleur score flottant dans cette
comparaison, tandis que la variante complète reconnaît 13 enregistrements
normaux de plus. La spécificité reste faible : même la variante complète classe
encore **1 661 enregistrements normaux** comme anormaux. Comme le choix des
caractéristiques et leur comparaison utilisent les mêmes plis, ces scores ne
constituent pas une estimation finale indépendante.

### 5.4 Validation imbriquée de la sélection sur A–E

La sélection est répétée séparément dans chacun des cinq plis externes. Le
tableau indique la représentation retenue à partir des seules sources
d’entraînement et sa MAcc interne. Les scores détaillés de toutes les
représentations pour chaque pli sont enregistrés dans le rapport machine.

| Source externe tenue à l’écart | Représentation retenue | MAcc interne |
|---|---|---:|
| A | MFCC + les deux familles | 0,441 |
| B | MFCC + spectrales | 0,443 |
| C | MFCC + spectrales | 0,581 |
| D | MFCC + spectrales | 0,613 |
| E | MFCC + spectrales | 0,646 |

La variante spectrale est retenue dans quatre plis sur cinq; dans le pli A, la
combinaison complète est préférée. Les prédictions externes regroupées donnent :

| Variante évaluée | Sensibilité | Spécificité | MAcc | F1 |
|---|---:|---:|---:|---:|
| Sélection imbriquée, flottant | 0,789 | 0,329 | **0,559** | 0,355 |
| Sélection imbriquée, INT8 | 0,789 | 0,322 | **0,556** | 0,353 |

Pour la version flottante, la matrice de confusion est TN = 820, FP = 1 675,
FN = 133 et TP = 498. La MAcc de **0,559** est une estimation de la procédure
de sélection imbriquée, et non d’une représentation unique. Elle est légèrement
inférieure au meilleur score exploratoire (**0,566**), obtenu lors de la
comparaison sur les mêmes plis que ceux ayant guidé le choix. Cette validation
imbriquée réduit ce biais de sélection, mais ne remplace pas un test externe;
la faible spécificité et les différences entre sources restent présentes.

### 5.5 Essai de calibration du seuil

Les seuils ont été choisis uniquement à partir des prédictions internes de
chaque pli externe, en maximisant la MAcc et en privilégiant la spécificité
lorsque plusieurs seuils donnaient la même MAcc. Pourtant, ce réglage se
transfère mal à la source externe :

| Variante | Sensibilité | Spécificité | MAcc | F1 |
|---|---:|---:|---:|---:|
| Seuil par défaut, flottant | 0,789 | 0,329 | **0,559** | 0,355 |
| Seuil calibré, flottant | 0,483 | 0,237 | **0,360** | 0,215 |
| Seuil par défaut, INT8 | 0,789 | 0,322 | **0,556** | 0,353 |
| Seuil calibré, INT8 | 0,322 | 0,393 | **0,357** | 0,173 |

Pour la variante flottante calibrée, la matrice de confusion est TN = 592,
FP = 1 903, FN = 326 et TP = 305. Le seuil ne réduit donc pas les faux positifs
flottants et manque davantage d’enregistrements anormaux. Les seuils flottants
retenus varient fortement d’un pli à l’autre (environ **−3,00 à 5,10**), ce qui
illustre leur instabilité entre sources. Cet essai n’est pas retenu : le mode
imbriqué de référence conserve le seuil logistique par défaut.

L’analyse par source montre le compromis qui provoque cette baisse :

| Source externe | Sensibilité, défaut → calibré | Spécificité, défaut → calibré | MAcc, défaut → calibré |
|---|---:|---:|---:|
| A | 0,860 → 0,010 | 0,231 → 0,991 | 0,545 → 0,501 |
| B | 0,625 → 0,962 | 0,573 → 0,021 | 0,599 → 0,491 |
| C | 0,708 → 0,708 | 0,143 → 0,143 | 0,426 → 0,426 |
| D | 0,964 → 0,964 | 0,074 → 0,111 | 0,519 → 0,538 |
| E | 0,754 → 0,863 | 0,291 → 0,237 | 0,522 → 0,550 |

Le seuil calibré inverse presque le comportement sur A et B : il manque presque
tous les cas anormaux de A, mais classe presque tous les cas normaux de B comme
anormaux. A contient **292 des 631** enregistrements anormaux (46,3 %), tandis
que E représente **68,5 % des enregistrements** et **78,5 % des enregistrements
normaux**. Le score global est donc très sensible à la composition des sources;
un seuil appris sur les sources d’entraînement ne se transfère pas de façon
stable à une source différente.

### 5.6 Comparaison de la pondération par source

Une seconde expérience imbriquée conserve les mêmes plis externes et internes,
la graine 42, les quatre représentations candidates et le seuil logistique par
défaut. Seule la pondération des modèles d’entraînement change. La référence
donne le même poids de base à chaque enregistrement et applique
`class_weight="balanced"`. L’essai alternatif donne un poids total égal à
chaque groupe source/classe; ces poids sont utilisés pour la standardisation
et pour la régression logistique. Leur moyenne est normalisée à 1 pour garder
une échelle comparable de régularisation.

La sélection des caractéristiques et les métriques finales restent fondées
sur la MAcc regroupée par enregistrement. Cette expérience isole donc le
changement de pondération pendant l’apprentissage; elle ne remplace pas la
métrique par une moyenne des sources.

| Pondération | Sensibilité | Spécificité | MAcc flottante | MAcc moyenne par source | MAcc INT8 |
|---|---:|---:|---:|---:|---:|
| Par enregistrement, référence | 0,789 | 0,329 | **0,559** | **0,522** | 0,556 |
| Égale par source/classe | 0,396 | 0,336 | **0,366** | **0,386** | 0,365 |

La pondération source/classe ne réduit que légèrement le déséquilibre entre
sensibilité et spécificité, mais dégrade la MAcc globale de **0,193** et la
MAcc moyenne par source de **0,136**. La MAcc par source passe de 0,545 à 0,572
sur A, mais baisse sur B (0,599 à 0,552), C (0,426 à 0,229), D (0,519 à 0,343)
et E (0,522 à 0,233). La sous-base E contient 2 141 enregistrements, contre
31 pour C et 55 pour D; donner le même poids aux sources amplifie donc fortement
les petites sous-bases. La représentation MFCC seule est retenue dans quatre
plis avec cette pondération, au lieu de la variante spectrale dans quatre plis
avec la référence.

### 5.7 Comparaison avec un SVM linéaire

Le SVM linéaire (`LinearSVC`, graine 42) est comparé à la régression logistique
équilibrée dans les mêmes cinq plis externes A–E. Une expérience utilise `C=1`
fixe; une seconde sélectionne conjointement la représentation et `C` parmi
`{0,1; 1; 10}` à partir des prédictions leave-one-source-out internes au pli
externe. Le pli externe n’intervient donc pas dans ce choix. Le seuil de score
zéro est conservé. Les poids du SVM sont également quantifiés par le prototype
INT8 linéaire.

| Classifieur | Précision | Sensibilité | Spécificité | MAcc regroupée | MAcc moyenne par source |
|---|---|---:|---:|---:|---:|
| Régression logistique | Flottante | 0,789 | 0,329 | 0,559 | 0,522 |
| SVM linéaire (`C=1`) | Flottante | 0,789 | 0,455 | **0,622** | **0,553** |
| SVM linéaire (`C` réglé) | Flottante | 0,777 | 0,458 | 0,617 | 0,550 |
| Régression logistique | INT8 | 0,789 | 0,322 | 0,556 | 0,522 |
| SVM linéaire (`C=1`) | INT8 | 0,792 | 0,448 | **0,620** | **0,559** |
| SVM linéaire (`C` réglé) | INT8 | 0,778 | 0,452 | 0,615 | 0,535 |

Avec `C=1`, le SVM conserve la sensibilité de la baseline flottante et augmente
la spécificité de **0,329 à 0,455**. Sa MAcc par source s’améliore sur B, C et
E, reste proche sur D, et baisse sur A. Le réglage imbriqué choisit `C=1` pour
A et E, et `C=10` pour B, C et D; les représentations sont sélectionnées en
même temps.

La sélection de `C` n’améliore pas la MAcc regroupée des plis externes par
rapport à `C=1` : elle passe de **0,622 à 0,617** en flottant, et de **0,620 à
0,615** en INT8. Le choix de `C` varie entre les plis, sans gain global sur ces
cinq sources; `C=1` reste donc la référence la plus simple pour la suite. La
taille et la latence du SVM n’ont pas encore été mesurées sur une cible
embarquée. Ces résultats ne constituent pas une validation externe au jeu
d’entraînement.

Les résultats du réglage sont disponibles dans
`results/nested-linear-svm-c-grid-a-e/evaluation.json`; le SVM avec `C=1` est
dans `results/nested-linear-svm-a-e/evaluation.json`. La référence logistique
est dans `results/nested-feature-selection-a-e/evaluation.json`.

### 5.8 Résultats par sous-base

Les MAcc suivantes sont calculées à partir des prédictions obtenues lorsque
chaque sous-base est tenue à l’écart sur le périmètre A–F. TN désigne les
enregistrements normaux correctement reconnus, FP les normaux classés anormaux,
FN les anormaux classés normaux et TP les anormaux correctement reconnus. Le
tableau donne ces comptes pour le modèle flottant.

| Sous-base tenue à l’écart | Enregistrements | TN | FP | FN | TP | MAcc flottant | MAcc INT8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 409 | 50 | 67 | 101 | 191 | 0,541 | 0,537 |
| B | 490 | 281 | 105 | 66 | 38 | 0,547 | 0,548 |
| C | 31 | 0 | 7 | 7 | 17 | 0,354 | 0,354 |
| D | 55 | 1 | 26 | 1 | 27 | 0,501 | 0,501 |
| E | 2 141 | 339 | 1 619 | 36 | 147 | 0,488 | 0,482 |
| F | 114 | 0 | 80 | 1 | 33 | 0,485 | 0,485 |

Les résultats ne sont pas homogènes. Pour C, la spécificité est nulle avec les
deux variantes; pour F, elle est également nulle. Cela signifie qu’aucun
enregistrement normal de ces sous-bases n’a été correctement reconnu dans ces
prédictions. Pour D, la spécificité du modèle flottant est d’environ 0,037.
Ces résultats doivent être interprétés avec prudence, notamment parce que C et
D contiennent peu d’enregistrements.

### 5.9 Taille et temps d’inférence

Les mesures de taille et de latence ont été relevées pendant l’ablation A–E.
L’état numérique inclut les paramètres du classifieur et les coefficients de
standardisation; la taille des fichiers `.npz` inclut aussi les métadonnées du
format de sauvegarde.

| Représentation | État numérique flottant / INT8 (octets) | Fichiers `.npz` flottant / INT8 (octets) | Latence flottante / INT8 (µs/enregistrement) |
|---|---:|---:|---:|
| MFCC seuls, 26 caractéristiques | 316 / 242 | 1 124 / 1 248 | 0,214 / 0,200 |
| MFCC + temporelles, 30 caractéristiques | 364 / 278 | 1 175 / 1 286 | 0,250 / 0,234 |
| MFCC + spectrales, 38 caractéristiques | 460 / 350 | 1 274 / 1 360 | 0,251 / 0,272 |
| MFCC + les deux familles, 42 caractéristiques | 508 / 386 | 1 322 / 1 396 | 0,279 / 0,275 |

La conversion des poids de 32 à 8 bits réduit de 75 % la taille de cette
composante, mais pas celle de l’état complet dans la même proportion. Dans les
quatre cas, le fichier INT8 est même plus volumineux à cause des frais du format
de sauvegarde. Les latences sont mesurées sur le processeur de l’ordinateur, sur
des caractéristiques déjà calculées; ces valeurs très faibles sont indicatives
et ne représentent ni l’extraction MFCC ni une exécution embarquée.

Le SVM de référence (`C=1`) a aussi été entraîné sur A–E pour les deux
représentations retenues dans la comparaison. Les latences batch sont
amorties sur 3 126 enregistrements; les latences unitaires sont mesurées sur
1 000 appels d’un enregistrement après échauffement.

| Représentation SVM | État numérique flottant / INT8 (octets) | Fichiers `.npz` flottant / INT8 (octets) | Latence batch flottant / INT8 (µs/enregistrement) | Latence unitaire flottant / INT8 (µs) |
|---|---:|---:|---:|---:|
| MFCC + spectrales, 38 caractéristiques | 460 / 350 | 1 275 / 1 357 | 0,30 / 0,25 | 416 / 35,6 |
| MFCC + les deux familles, 42 caractéristiques | 508 / 386 | 1 324 / 1 396 | 0,48 / 0,28 | 416 / 35,6 |

L’état numérique INT8 est environ 24 % plus petit, mais les fichiers `.npz`
INT8 sont plus grands à cause des métadonnées. Sur cet ordinateur, l’inférence
unitaire INT8 est plus rapide dans cette mesure; ce résultat dépend du processeur
et de l’implémentation Python. Il ne prédit pas les performances d’une cible
embarquée. Les résultats machine sont dans
`results/svm-host-benchmark-a-e/mfcc_plus_spectral/evaluation.json` et
`results/svm-host-benchmark-a-e/mfcc_plus_signal/evaluation.json`.

## 6. Interprétation et limites

L’ablation suggère que les statistiques spectrales portent l’essentiel de
l’amélioration sur A–E; la sélection imbriquée confirme leur choix dans quatre
plis sur cinq. La MAcc imbriquée de la régression logistique est de **0,559**,
mais sa spécificité (0,329) reste bien inférieure à sa sensibilité (0,789). Le SVM
linéaire avec `C=1` atteint une MAcc de **0,622** et une spécificité de
**0,455**. La sélection imbriquée de `C` parmi trois valeurs donne **0,617** :
elle ne confirme donc pas d’amélioration par rapport à `C=1` sur A–E. La
variation entre sous-bases et l’absence de test externe limitent encore la
conclusion.

Les principales limites actuelles sont les suivantes :

- une représentation résumée par des moyennes et écarts-types, qui perd
  l’organisation temporelle fine du signal;
- aucune segmentation explicite des cycles cardiaques;
- un déséquilibre important entre les classes et entre les sous-bases;
- une pondération égale par source/classe qui dégrade les MAcc globale et
  moyenne par source sur l’expérience A–E;
- le réglage de `C` limité à trois valeurs et à cinq sous-bases internes;
- une évaluation interne aux données d’entraînement, sans test privé;
- une séparation par source qui ne garantit pas, à elle seule, une séparation
  par patient;
- un seuil de décision calibré sur des sources d’entraînement qui se transfère
  mal à certaines sources tenues à l’écart;
- une quantification exploratoire qui n’est pas encore un déploiement embarqué;
- une taille de modèle si faible que les frais du format de sauvegarde dominent
  le gain sur les poids.

Les résultats ne doivent pas être interprétés comme une validation médicale ni
comme une comparaison directe avec les scores officiels du challenge, dont le
protocole de test est différent.

## 7. Travail réalisé

Les éléments suivants ont été mis en place :

- téléchargement et inspection de l’archive d’entraînement;
- chargeur des références et vérifications des fichiers WAV;
- extraction et mise en cache des MFCC et de caractéristiques temporelles et
  spectrales simples;
- ablation des familles temporelles/amplitude et spectrales sur A–E;
- sélection imbriquée des caractéristiques et évaluation externe par source;
- comparaison imbriquée des pondérations par enregistrement et par source/classe;
- comparaison imbriquée de la régression logistique et d’un SVM linéaire;
- sélection imbriquée du paramètre `C` du SVM parmi 0,1, 1 et 10;
- baseline de régression logistique équilibrée;
- évaluation leave-one-source-out et calcul des métriques;
- matrices de confusion globales et par sous-base;
- comparaison des périmètres A–E et A–F;
- essai de quantification INT8;
- tests automatisés couvrant le chargeur, les caractéristiques, le modèle et
  les métriques;
- dépôt du code et de la documentation sur GitHub.

Les données d’entraînement et les résultats générés ne sont pas inclus dans le
dépôt Git. Le README contient les instructions d’installation et d’exécution.

## 8. Prochaines étapes

1. Évaluer le modèle sur un jeu externe indépendant, si celui-ci est
   disponible, sans réutiliser ses étiquettes pour choisir les caractéristiques,
   le seuil ou les hyperparamètres.
2. Si une cible embarquée est définie, mesurer le pipeline complet sur cette
   cible, y compris l’extraction des caractéristiques.
3. Mettre à jour l’article scientifique avec les méthodes et résultats
   réellement obtenus.

## 9. Reproductibilité

Après installation de Python et des dépendances indiquées dans
`requirements.txt`, les commandes suivantes permettent d’auditer le jeu,
d’exécuter l’évaluation et de lancer les tests :

```powershell
.\.venv\Scripts\python.exe -m pcg_project.dataset --data-root data/raw
.\.venv\Scripts\python.exe -m pcg_project.train `
  --data-root data/raw `
  --feature-set all `
  --nested-selection `
  --output-dir results/nested-feature-selection-a-e
.\.venv\Scripts\python.exe -m pcg_project.train `
  --data-root data/raw `
  --exclude-sources training-f `
  --feature-set all `
  --nested-selection `
  --model linear-svm `
  --svm-c-values 0.1 1 10 `
  --output-dir results/nested-linear-svm-c-grid-a-e
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
