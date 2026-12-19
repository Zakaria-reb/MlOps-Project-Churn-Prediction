import json
import math
import os

from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


REPORT_PATH = Path(
    os.getenv("DRIFT_REPORT_PATH", "/reports/drift_report.json")
)


def read_metrics(path):

    report = json.loads(path.read_text(encoding="utf-8"))

    metrics = report["metrics"]

    summary = next(
        metric for metric in metrics
        if metric["metric_name"].startswith("DriftedColumnsCount(")
    )

    columns = {
        metric["config"]["column"]
        for metric in metrics
        if metric["metric_name"].startswith("ValueDrift(")
    }

    total = len(columns)
    count = int(summary["value"]["count"])
    share = float(summary["value"]["share"])
    threshold = float(summary["config"]["drift_share"])

    # Validation des résultats
    if (
        total == 0
        or not 0 <= count <= total
        or not 0 <= share <= 1
        or not 0 < threshold <= 1
        or not math.isclose(share, count / total, abs_tol=1e-6)
    ):
        raise ValueError("Invalid drift report")

    return {
        "churn_drift_total_features": total,
        "churn_drift_detected_features": count,
        "churn_drift_share": share,
        "churn_drift_threshold": threshold,
        "churn_drift_detected": int(share >= threshold),
        "churn_drift_report_timestamp_seconds": path.stat().st_mtime
    }


class MetricsHandler(BaseHTTPRequestHandler):

    def do_GET(self):

        if self.path != "/metrics":
            self.send_error(404)
            return

        try:
            metrics = read_metrics(REPORT_PATH)

            lines = []

            for name, value in metrics.items():
                lines.append(f"# TYPE {name} gauge")
                lines.append(f"{name} {value}")

            payload = ("\n".join(lines) + "\n").encode("utf-8")

        except (OSError, ValueError, KeyError, TypeError, StopIteration):
            self.send_error(503, "Drift report unavailable or invalid")
            return

        self.send_response(200)
        self.send_header(
            "Content-Type",
            "text/plain; version=0.0.4; charset=utf-8"
        )
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":

    server = ThreadingHTTPServer(
        ("0.0.0.0", 9101),
        MetricsHandler
    )

    print("Drift Exporter running on port 9101", flush=True)

    server.serve_forever()