import json
import math
import sys
from pathlib import Path

METRICS = Path("metrics/metrics.json")
MANIFEST = Path("contracts/model_manifest.json")

THRESHOLDS = {
    "f1": 0.60,
    "recall": 0.75,
    "roc_auc": 0.80,
}


def main():
    if not METRICS.exists() or not MANIFEST.exists():
        print("[FAIL] Metrics ou manifest introuvable.")
        return 1

    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    checks = []

    for name, minimum in THRESHOLDS.items():
        value = metrics.get(name)
        valid = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= minimum
        )
        checks.append((
            f"{name}: {value} (minimum: {minimum})",
            valid
        ))

    for name in THRESHOLDS:
        metric_value = metrics.get(name)
        manifest_value = manifest.get("metrics", {}).get(name)
        valid = (
            isinstance(metric_value, (int, float))
            and isinstance(manifest_value, (int, float))
            and math.isclose(metric_value, manifest_value, abs_tol=1e-6)
        )
        checks.append((f"Coh?rence {name} metrics/manifest", valid))

    checks.append((
        "Version DVC coh?rente",
        metrics.get("dataset_version") ==
        manifest.get("dvc", {}).get("dataset_version")
    ))

    checks.append((
        "SHA Git coh?rent",
        metrics.get("git_sha") == manifest.get("git_sha")
    ))

    checks.append((
        "Code propre lors de l'?valuation",
        metrics.get("git_dirty_code") is False
    ))

    for label, passed in checks:
        print(f"[{'PASS' if passed else 'FAIL'}] {label}")

    failures = sum(not passed for _, passed in checks)
    print(f"\nQuality Gate: {len(checks) - failures}/{len(checks)} contr?les r?ussis.")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
