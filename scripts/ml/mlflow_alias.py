"""Gestion des alias du Model Registry (usage M2/M4 pour la promotion et le rollback)."""
from __future__ import annotations

import argparse
import sys

import mlflow
from mlflow import MlflowClient

from scripts.ml.common import load_params, tracking_uri


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("show", help="affiche les versions et alias")
    s = sub.add_parser("set", help="positionne un alias sur une version")
    s.add_argument("alias", choices=["candidate", "champion"])
    s.add_argument("--version", required=True)
    s.add_argument("--confirm-validated", action="store_true",
                   help="requis pour `champion` : CI/CD + staging validés")
    args = ap.parse_args(argv)

    params = load_params()
    mlflow.set_tracking_uri(tracking_uri(params))
    client, name = MlflowClient(), params["mlflow"]["registered_model"]

    if args.cmd == "show":
        aliases = client.get_registered_model(name).aliases
        for mv in sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version)):
            tags = [a for a, v in aliases.items() if v == mv.version]
            print(f"v{mv.version}  alias={tags or '-'}  f1-run={mv.run_id[:8]}  git={mv.tags.get('git_sha', '?')[:7]}")
        return 0

    if args.alias == "champion" and not args.confirm_validated:
        print("REFUS: `champion` exige --confirm-validated (validation CI/CD et staging préalables).", file=sys.stderr)
        return 1
    client.get_model_version(name, args.version)  # lève si la version n'existe pas
    client.set_registered_model_alias(name, args.alias, args.version)
    print(f"Alias '{args.alias}' -> {name} v{args.version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
