from pathlib import Path
import argparse

import pandas as pd

from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset


def detect_drift(reference_path, current_path, output_dir):

    # 1. Chargement des datasets
    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)

    print("Reference dataset:", reference.shape)
    print("Current dataset:", current.shape)

    # 2. Exclusion des identifiants et de la cible
    excluded = {"customerid", "churn", "target"}

    reference = reference.drop(
        columns=[
            c for c in reference.columns
            if c.lower().replace("_", "") in excluded
        ]
    )

    current = current.drop(
        columns=[
            c for c in current.columns
            if c.lower().replace("_", "") in excluded
        ]
    )

    # 3. Vérification des colonnes
    if set(reference.columns) != set(current.columns):
        raise ValueError("Dataset schemas are different")

    current = current[reference.columns]

    if reference.empty or current.empty:
        raise ValueError("Empty dataset")

    # 4. Identification des types de features
    numerical_columns = [
        col for col in reference.columns
        if pd.api.types.is_numeric_dtype(reference[col])
        and not pd.api.types.is_bool_dtype(reference[col])
        and reference[col].nunique() > 2
    ]

    categorical_columns = [
        col for col in reference.columns
        if col not in numerical_columns
    ]

    print("Numerical features:", numerical_columns)
    print("Categorical features:", categorical_columns)
    print("Total features:", len(reference.columns))

    # 5. Définition du schéma Evidently
    schema = DataDefinition(
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns
    )

    reference_dataset = Dataset.from_pandas(
        reference,
        data_definition=schema
    )

    current_dataset = Dataset.from_pandas(
        current,
        data_definition=schema
    )

    # 6. Création du rapport Data Drift
    report = Report([
        DataDriftPreset(drift_share=0.3)
    ])

    result = report.run(
        current_data=current_dataset,
        reference_data=reference_dataset
    )

    # 7. Exportation des résultats
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    result.save_html(str(output / "drift_report.html"))

    (output / "drift_report.json").write_text(
        result.json(),
        encoding="utf-8"
    )

    print("Data Drift analysis completed successfully.")
    print("HTML report:", output / "drift_report.html")
    print("JSON report:", output / "drift_report.json")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--reference", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    detect_drift(
        args.reference,
        args.current,
        args.output
    )