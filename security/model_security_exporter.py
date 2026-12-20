import os
import time

from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from verify_model import verify_model, ModelIntegrityError


MODEL_PATH = Path(
    os.getenv("MODEL_PATH", "/models/model.joblib")
)

MANIFEST_PATH = Path(
    os.getenv("MANIFEST_PATH", "/contracts/model_manifest.json")
)


def collect_metrics():

    try:
        verify_model(MODEL_PATH, MANIFEST_PATH)
        integrity_ok = 1

    except (ModelIntegrityError, OSError, ValueError):
        integrity_ok = 0

    return (
        "# HELP churn_model_integrity_ok Model integrity verification status\n"
        "# TYPE churn_model_integrity_ok gauge\n"
        f"churn_model_integrity_ok {integrity_ok}\n"

        "# HELP churn_model_integrity_check_timestamp_seconds Last verification timestamp\n"
        "# TYPE churn_model_integrity_check_timestamp_seconds gauge\n"
        f"churn_model_integrity_check_timestamp_seconds {time.time()}\n"
    )


class MetricsHandler(BaseHTTPRequestHandler):

    def do_GET(self):

        if self.path != "/metrics":
            self.send_error(404)
            return

        metrics = collect_metrics().encode("utf-8")

        self.send_response(200)

        self.send_header(
            "Content-Type",
            "text/plain; version=0.0.4; charset=utf-8"
        )

        self.send_header("Content-Length", str(len(metrics)))
        self.end_headers()

        self.wfile.write(metrics)


if __name__ == "__main__":

    server = ThreadingHTTPServer(
        ("0.0.0.0", 9102),
        MetricsHandler
    )

    print("Model Security Exporter started on port 9102", flush=True)

    server.serve_forever()