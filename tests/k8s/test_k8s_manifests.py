"""Tests statiques des manifestes Kubernetes, Dockerfiles et contrôles MLSecOps d'infrastructure."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
K8S_DIR = ROOT / "k8s"
BASE_DIR = K8S_DIR / "base"


def _load_yaml_docs(path: Path) -> list[dict]:
    docs = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
    return [doc for doc in docs if doc is not None]


def test_all_k8s_yaml_files_are_valid():
    yaml_files = sorted(K8S_DIR.rglob("*.yaml"))
    assert yaml_files, "Aucun manifeste YAML trouvé dans k8s/"
    for file_path in yaml_files:
        docs = _load_yaml_docs(file_path)
        assert docs, f"Manifeste vide: {file_path}"
        for doc in docs:
            assert "kind" in doc and "apiVersion" in doc, f"Clés K8s manquantes dans {file_path}"


def test_base_deployments_hardened_and_probed():
    for filename in ("deployment-api.yaml", "deployment-streamlit.yaml"):
        docs = _load_yaml_docs(BASE_DIR / filename)
        assert len(docs) == 1
        pod_spec = docs[0]["spec"]["template"]["spec"]

        assert pod_spec.get("automountServiceAccountToken") is False
        assert pod_spec["securityContext"]["runAsNonRoot"] is True
        assert pod_spec["securityContext"]["runAsUser"] == 10001

        for container in pod_spec["containers"]:
            sec = container["securityContext"]
            assert sec["allowPrivilegeEscalation"] is False
            assert sec["readOnlyRootFilesystem"] is True
            assert "ALL" in sec["capabilities"]["drop"]

            for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
                assert probe in container, f"{probe} manquant dans {filename}"

            assert "cpu" in container["resources"]["requests"]
            assert "memory" in container["resources"]["requests"]
            assert "cpu" in container["resources"]["limits"]
            assert "memory" in container["resources"]["limits"]

            for env_var in container.get("env", []):
                if env_var.get("name") == "CHURN_API_KEY":
                    assert "value" not in env_var, "CHURN_API_KEY ne doit jamais être en clair"
                    assert "secretKeyRef" in env_var["valueFrom"]


def test_rbac_and_network_policies_present():
    rbac_docs = _load_yaml_docs(BASE_DIR / "rbac.yaml")
    rbac_kinds = {doc["kind"] for doc in rbac_docs}
    assert {"ServiceAccount", "Role", "RoleBinding"} <= rbac_kinds

    netpol_docs = _load_yaml_docs(BASE_DIR / "networkpolicy.yaml")
    names = {doc["metadata"]["name"]: doc for doc in netpol_docs}
    assert "churn-api-netpol" in names
    assert "churn-streamlit-netpol" in names
    api_pol = names["churn-api-netpol"]["spec"]
    assert set(api_pol["policyTypes"]) == {"Ingress", "Egress"}


def test_overlays_and_labs_structure():
    for env in ("staging", "production"):
        env_dir = K8S_DIR / env
        for expected in ("kustomization.yaml", "namespace.yaml", "patch-deployment.yaml", "patch-hpa.yaml"):
            assert (env_dir / expected).is_file(), f"{expected} manquant dans {env}"

    labs_docs = [doc for p in (K8S_DIR / "labs").glob("*.yaml") for doc in _load_yaml_docs(p)]
    lab_kinds = {doc["kind"] for doc in labs_docs}
    assert {"StatefulSet", "DaemonSet", "Job", "CronJob", "ResourceQuota", "LimitRange", "Service"} <= lab_kinds


def test_dockerfiles_run_as_non_root():
    for name in ("Dockerfile", "Dockerfile.streamlit"):
        content = (ROOT / name).read_text(encoding="utf-8")
        assert "USER 10001:10001" in content, f"Utilisateur non-root absent de {name}"
