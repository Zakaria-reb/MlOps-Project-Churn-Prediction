
"""Stage DVC `preprocess` : nettoyage + split train / test / lot réservé CT."""
from __future__ import annotations

import sys

from scripts.ml.common import load_params, resolve
from src.preprocess import (
    TARGET_COL,
    load_and_clean,
    split_three_way,
)


def main() -> int:
    params = load_params()
    data, split = params["data"], params["split"]

    # Charger les données nettoyées avec les identifiants conservés.
    raw = resolve(data["validated_path"])
    df = load_and_clean(raw, keep_customer_id=True)

    train, test, ct = split_three_way(
        df,
        test_size=split["test_size"],
        ct_reserve_size=split["ct_reserve_size"],
        random_state=split["seed"],
    )

    out = resolve(data["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)

    for name, part in (
        ("train", train),
        ("test", test),
        ("ct_reserve", ct),
    ):
        # L'identifiant est conservé pour l'audit, jamais comme variable ML.
        part.to_csv(out / f"{name}.csv", index=False)
        rate = part[TARGET_COL].mean() if len(part) else float("nan")
        print(f"{name:<10} {len(part):>5} lignes | churn {rate:.2%}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
