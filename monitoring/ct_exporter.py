import json
import os

from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


RUNS = Path(os.getenv("CT_RUNS_PATH", "/runs"))


def load_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def collect_metrics():

    metrics = {}

    completed = []

    for directory in sorted(RUNS.iterdir()):

        if not directory.is_dir():
            continue

        comparison = directory / "comparison.json"
        gate = directory / "quality_gate.json"

        if not comparison.is_file() or not gate.is_file():
            continue

        report = load_json(comparison)
        decision = load_json(gate)

        if report["run_id"] != decision["run_id"]:
            raise ValueError("Run ID mismatch")

        completed.append((report, decision))

    metrics["churn_ct_runs_count"] = len(completed)

    metrics["churn_ct_accepted_count"] = sum(
        gate["quality_gate"] == "PASSED"
        for _, gate in completed
    )

    metrics["churn_ct_rejected_count"] = sum(
        gate["quality_gate"] == "REJECTED"
        for _, gate in completed
    )

    metrics["churn_ct_report_available"] = int(
        bool(completed)
    )

    if completed:

        report, gate = completed[-1]

        metrics["churn_ct_quality_gate_passed"] = int(
            gate["quality_gate"] == "PASSED"
        )

        metrics["churn_ct_promotion_allowed"] = int(
            gate["promotion_allowed"]
        )

        for name in ["f1", "recall", "precision", "roc_auc"]:

            metrics[f"churn_ct_reference_{name}"] = (
                report["reference_metrics"][name]
            )

            metrics[f"churn_ct_challenger_{name}"] = (
                report["challenger_metrics"][name]
            )

            metrics[f"churn_ct_delta_{name}"] = (
                report["delta_metrics"][name]
            )

        metrics["churn_ct_training_samples"] = (
            report["n_challenger_train"]
        )

        metrics["churn_ct_validation_samples"] = (
            report["n_ct_validation"]
        )

    scheduler_path = RUNS / "scheduler_status.json"

    metrics["churn_ct_scheduler_status_available"] = int(
        scheduler_path.is_file()
    )

    if scheduler_path.is_file():

        status = load_json(scheduler_path)

        metrics["churn_ct_scheduler_last_check_seconds"] = (
            status["last_check_timestamp_seconds"]
        )

        metrics["churn_ct_scheduler_last_check_ok"] = int(
            status["return_code"] == 0
        )

    return metrics


class MetricsHandler(BaseHTTPRequestHandler):

    def do_GET(self):

        if self.path != "/metrics":

            self.send_error(404)
            return

        try:

            metrics = collect_metrics()

            lines = []

            for name, value in metrics.items():

                lines.append(f"# TYPE {name} gauge")
                lines.append(f"{name} {value}")

            body = ("\n".join(lines) + "\n").encode("utf-8")

            self.send_response(200)

            self.send_header(
                "Content-Type",
                "text/plain; version=0.0.4"
            )

            self.send_header("Content-Length", str(len(body)))

            self.end_headers()

            self.wfile.write(body)

        except (OSError, ValueError, KeyError, TypeError):

            self.send_error(503, "CT reports unavailable")


if __name__ == "__main__":

    server = ThreadingHTTPServer(
        ("0.0.0.0", 9103),
        MetricsHandler
    )

    print("CT Exporter started on port 9103", flush=True)

    server.serve_forever()