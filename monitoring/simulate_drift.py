from pathlib import Path
import argparse

import pandas as pd

def simulate_drift(input_path, output_path):

    # Chargement des nouvelles données
    original = pd.read_csv(input_path)

    print("Original dataset:", original.shape)

    # Vérification de la variable
    if "InternetService" not in original.columns:
        raise ValueError("InternetService column not found")

    print("\nOriginal distribution:")
    print(
        original["InternetService"]
        .value_counts(normalize=True)
    )

    # Simulation : nouvelle population sans Internet
    shifted = original[
        original["InternetService"]
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("no")
    ].copy()

    if len(shifted) < 100:
        raise ValueError(
            "Not enough records for this drift scenario"
        )

    # Exclure les identifiants et la cible
    excluded = {"customerid", "churn", "target"}

    shifted = shifted.drop(
        columns=[
            c for c in shifted.columns
            if c.lower().replace("_", "") in excluded
        ]
    )

    print("\nSimulated distribution:")
    print(
        shifted["InternetService"]
        .value_counts(normalize=True)
    )

    # Sauvegarder le dataset simulé séparément
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    shifted.to_csv(output, index=False)

    print("\nShifted dataset:", shifted.shape)
    print("Saved to:", output)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    simulate_drift(args.input, args.output)