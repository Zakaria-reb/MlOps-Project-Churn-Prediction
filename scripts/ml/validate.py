"""Stage DVC `validate` : valide le CSV brut ; code de sortie 1 s'il est invalide."""
from __future__ import annotations

import argparse
import json
import shutil
import sys

import pandas as pd

from scripts.ml.common import load_params, resolve, sha256_file
from src.data_validation import load_schema, validate_dataframe


def main(argv: list[str] | None = None) -> int:
    data = load_params()["data"]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=data["raw_path"])
    ap.add_argument("--output", default=data["validated_path"])
    ap.add_argument("--report", default=data["validation_report"])
    args = ap.parse_args(argv)

    src, out, rep = resolve(args.input), resolve(args.output), resolve(args.report)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        print(f"ERREUR: fichier introuvable: {src}", file=sys.stderr)
        return 1

    report = validate_dataframe(pd.read_csv(src), load_schema())
    report["input_sha256"] = sha256_file(src)
    rep.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for w in report["warnings"]:
        print(f"AVERTISSEMENT: {w}")
    if report["status"] != "passed":
        out.unlink(missing_ok=True)  # jamais de sortie "validée" périmée
        for e in report["errors"]:
            print(f"ERREUR: {e}", file=sys.stderr)
        print(f"Validation ÉCHOUÉE ({len(report['errors'])} erreur(s)).", file=sys.stderr)
        return 1

    shutil.copyfile(src, out)
    print(f"Validation OK: {report['n_rows']} lignes, churn={report['churn_rate']:.2%} -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
