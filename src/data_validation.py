"""Validation du CSV brut contre contracts/schema.json (Membre 1)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "contracts" / "schema.json"


def load_schema(path: Path | str = SCHEMA_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _check_column(name: str, spec: dict, s: pd.Series, errors: list[str]) -> None:
    kind = spec["type"]
    if kind == "categorical":
        bad = sorted(map(str, set(s.dropna().unique()) - set(spec["allowed"])))
        if bad:
            errors.append(f"{name}: catégories non autorisées {bad[:5]}")
    elif kind in ("integer", "number"):
        num = pd.to_numeric(s, errors="coerce")
        n_bad = int(num.isna().sum())
        if n_bad:
            errors.append(f"{name}: {n_bad} valeur(s) non numérique(s)")
            return
        if kind == "integer" and not (num == num.round()).all():
            errors.append(f"{name}: valeurs non entières")
        if (num < spec["min"]).any() or (num > spec["max"]).any():
            errors.append(
                f"{name}: {int(((num < spec['min']) | (num > spec['max'])).sum())} "
                f"valeur(s) hors plage [{spec['min']}, {spec['max']}]"
            )


def validate_dataframe(df: pd.DataFrame, schema: dict) -> dict:
    """Retourne un rapport {status, errors, warnings, ...}. Ne lève pas d'exception."""
    errors: list[str] = []
    warnings: list[str] = []
    cols, target, rules = schema["columns"], schema["target"], schema["dataset_rules"]
    tname = target["name"]
    report: dict = {"n_rows": int(len(df)), "n_columns": int(df.shape[1])}

    # 1. Colonnes
    expected = set(cols) | {tname}
    missing = sorted(expected - set(df.columns))
    extra = sorted(set(df.columns) - expected)
    if missing:
        errors.append(f"colonnes manquantes: {missing}")
    if extra:
        errors.append(f"colonnes inattendues: {extra}")
    if missing:  # impossible de continuer proprement
        return {**report, "status": "failed", "errors": errors, "warnings": warnings}

    # 2. Taille
    if len(df) < rules["min_rows"]:
        errors.append(f"trop peu de lignes: {len(df)} < {rules['min_rows']}")

    # 3. Valeurs manquantes (TotalCharges vide traité à part)
    for c in df.columns:
        if c == "TotalCharges":
            continue
        n = int(df[c].isna().sum())
        if n:
            errors.append(f"{c}: {n} valeur(s) manquante(s)")

    # 4. Identifiant
    idc = schema["id_column"]
    if df[idc].isna().any() or (df[idc].astype(str).str.strip() == "").any():
        errors.append(f"{idc}: identifiant vide")
    n_dup_id = int(df[idc].duplicated().sum())
    if n_dup_id:
        errors.append(f"{idc}: {n_dup_id} identifiant(s) dupliqué(s)")

    # 5. Types, catégories, plages
    for name, spec in cols.items():
        if spec["type"] in ("categorical", "integer", "number"):
            _check_column(name, spec, df[name], errors)

    # 6. TotalCharges : numérique ou blanc, blancs seulement si tenure == 0
    tc = df["TotalCharges"].astype("string").str.strip()
    blank = tc.isna() | (tc == "")
    num = pd.to_numeric(tc.where(~blank), errors="coerce")
    n_nonnum = int((num.isna() & ~blank).sum())
    if n_nonnum:
        errors.append(f"TotalCharges: {n_nonnum} valeur(s) non numérique(s)")
    spec = cols["TotalCharges"]
    if ((num < spec["min"]) | (num > spec["max"])).any():
        errors.append("TotalCharges: valeur(s) hors plage")
    ratio = float(blank.mean())
    report["total_charges_blank"] = int(blank.sum())
    if ratio > rules["max_blank_total_charges_ratio"]:
        errors.append(f"TotalCharges: {ratio:.2%} de valeurs vides (max {rules['max_blank_total_charges_ratio']:.2%})")
    tenure = pd.to_numeric(df["tenure"], errors="coerce")
    if (blank & (tenure != 0)).any():
        errors.append("TotalCharges vide alors que tenure != 0 (incohérent)")

    # 7. Cible
    bad_t = sorted(map(str, set(df[tname].dropna().unique()) - set(target["allowed"])))
    if bad_t:
        errors.append(f"{tname}: labels non autorisés {bad_t[:5]}")
    else:
        rate = float((df[tname] == target["positive_class"]).mean())
        report["churn_rate"] = round(rate, 4)
        if not (rules["churn_rate_min"] <= rate <= rules["churn_rate_max"]):
            errors.append(f"taux de churn {rate:.2%} hors de [{rules['churn_rate_min']:.0%}, {rules['churn_rate_max']:.0%}]")

    # 8. Cohérence métier
    if ((df["PhoneService"] == "No") & (df["MultipleLines"] != "No phone service")).any():
        errors.append("PhoneService=No mais MultipleLines != 'No phone service'")
    addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    no_net = df["InternetService"] == "No"
    if (no_net & (df[addons] != "No internet service").any(axis=1)).any():
        errors.append("InternetService=No mais une option internet est active")

    # 9. Doublons de contenu (avertissement seulement : deux clients peuvent être identiques)
    n_dup = int(df.drop(columns=[idc]).duplicated().sum())
    if n_dup:
        warnings.append(f"{n_dup} ligne(s) identiques hors {idc} (conservées)")
    report["duplicate_rows_ignoring_id"] = n_dup

    return {**report, "status": "failed" if errors else "passed", "errors": errors, "warnings": warnings}
