"""Table des enregistrements PhysioNet/CinC 2016 : labels, qualité et groupes de sujets.

Une ligne par enregistrement, avec les colonnes :
    record   identifiant du challenge (ex. "a0001")
    source   sous-base ("a".."f")
    label    1 = anormal (classe positive), 0 = normal
    sqi      1 = qualité suffisante, 0 = « unsure »
    path     chemin du fichier WAV
    group    identifiant de groupe pour un découpage sans fuite (voir `assign_group`)
    group_rule  règle qui a produit le groupe (traçabilité)

Les labels viennent des fichiers REFERENCE-SQI.csv de chaque sous-base
(colonnes : nom, label -1/1, qualité 0/1). Les métadonnées servant aux groupes
viennent de annotations/Online_Appendix_training_set.csv.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pandas as pd

APPENDIX = Path("annotations") / "Online_Appendix_training_set.csv"


def read_reference(data_dir: Path, source: str) -> pd.DataFrame:
    """Lit training-<source>/REFERENCE-SQI.csv et convertit les labels.

    Convention du challenge : 1 = anormal, -1 = normal. On la convertit en
    1 / 0 pour que la classe positive (anormal) vaille 1.
    """
    path = data_dir / f"training-{source}" / "REFERENCE-SQI.csv"
    df = pd.read_csv(path, header=None, names=["record", "label_pn", "sqi"])
    if not set(df["label_pn"]).issubset({-1, 1}) or not set(df["sqi"]).issubset({0, 1}):
        raise ValueError(f"Valeurs inattendues dans {path}")
    df["label"] = (df["label_pn"] == 1).astype(int)
    df["source"] = source
    df["path"] = [str(data_dir / f"training-{source}" / f"{r}.wav") for r in df["record"]]
    return df.drop(columns="label_pn")


def read_appendix(data_dir: Path) -> pd.DataFrame:
    """Lit l'annexe officielle (métadonnées sujet), indexée par nom d'enregistrement."""
    with open(data_dir / APPENDIX, encoding="latin-1") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    df = pd.DataFrame(body, columns=header).set_index("Challenge record name")
    return df.apply(lambda col: col.str.strip())


def assign_group(source: str, record: str, label: int, meta: pd.Series | None) -> tuple[str, str]:
    """Retourne (groupe, règle) pour un enregistrement.

    Objectif : tous les enregistrements d'une même personne (ou d'un même
    enregistrement long découpé) doivent partager un groupe. Règles par source
    :

    - b : colonne « Subject ID » (identifiant patient explicite).
    - e : (label, « # Raw record »). Plusieurs fichiers e sont des segments d'un
      même enregistrement brut. Les numéros bruts des normaux et des anormaux se
      recouvrent, d'où l'ajout du label dans la clé.
    - a : préfixe « C<n> » du nom d'origine (ex. C45S1 -> C45). Ce n'est pas un
      identifiant patient mais une session qui regroupe plusieurs patients :
      regroupement conservateur (sur-groupement, sans risque de fuite si un
      patient reste dans une seule session).
    - d : sujets MARS500 (normaux, équipage de 6 personnes) -> un seul groupe ;
      autres sujets -> nom d'origine sans chiffres finaux (C014PRAU2 -> C014PRAU).
    - c, f : environ un enregistrement par patient -> un groupe par enregistrement.
    - enregistrement absent de l'annexe (87 normaux de e) -> groupe individuel.
    """
    if meta is None:
        return f"{source}:{record}", "absent_annexe"
    if source == "b":
        return f"b:{meta['Subject ID']}", "subject_id"
    if source == "e":
        return f"e:{label}:{meta['# Raw record']}", "raw_record"
    if source == "a":
        m = re.match(r"(C\d+)", meta["Original record name"])
        if m:
            return f"a:{m.group(1)}", "session_prefix"
    if source == "d":
        if "MARS500" in meta["Diagnosis"]:
            return "d:MARS500", "mars500"
        stem = re.sub(r"\d+$", "", meta["Original record name"])
        return f"d:{stem}", "name_stem"
    return f"{source}:{record}", "one_per_record"


def build_records(data_dir: Path, sources: list[str]) -> pd.DataFrame:
    """Construit la table complète des enregistrements et vérifie sa cohérence."""
    ref = pd.concat([read_reference(data_dir, s) for s in sources], ignore_index=True)
    app = read_appendix(data_dir)

    groups, rules = [], []
    for row in ref.itertuples():
        meta = app.loc[row.record] if row.record in app.index else None
        if meta is not None and int(meta["Class (-1=normal 1=abnormal)"]) != (1 if row.label else -1):
            raise ValueError(f"Label incohérent entre REFERENCE et annexe pour {row.record}")
        g, r = assign_group(row.source, row.record, row.label, meta)
        groups.append(g)
        rules.append(r)
    ref["group"] = groups
    ref["group_rule"] = rules

    if ref["record"].duplicated().any():
        raise ValueError("Identifiants d'enregistrement dupliqués")
    return ref[["record", "source", "label", "sqi", "path", "group", "group_rule"]]
