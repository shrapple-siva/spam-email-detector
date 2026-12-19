"""Local web UI and JSON API for the Naive Bayes Spam Email Detector."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spam_detector import MultinomialNaiveBayes
from train import train_and_save

DEFAULT_DATA = PROJECT_ROOT / "data" / "emails.csv"
DEFAULT_MODEL = PROJECT_ROOT / "artifacts" / "naive_bayes_model.json"
DEFAULT_METRICS = PROJECT_ROOT / "artifacts" / "metrics.json"
WEB_INDEX = PROJECT_ROOT / "web" / "index.html"

_STATE_LOCK = threading.Lock()


class DetectorState:
    """Thread-safe container for the active Naive Bayes model and metrics."""

    def __init__(self) -> None:
        self.model, self.metrics = self._load_or_train()

    def _load_or_train(self) -> tuple[MultinomialNaiveBayes, dict]:
        if not DEFAULT_MODEL.exists() or not DEFAULT_METRICS.exists():
            summary = train_and_save(DEFAULT_DATA, DEFAULT_MODEL, DEFAULT_METRICS)
            return MultinomialNaiveBayes.load(DEFAULT_MODEL), summary
        model = MultinomialNaiveBayes.load(DEFAULT_MODEL)
        metrics = json.loads(DEFAULT_METRICS.read_text(encoding="utf-8"))
        return model, metrics

    def retrain(self, alpha: float = 1.0, use_bigrams: bool = True) -> dict:
        with _STATE_LOCK:
            summary = train_and_save(
                data_path=DEFAULT_DATA,
                model_out=DEFAULT_MODEL,
                metrics_out=DEFAULT_METRICS,
                alpha=alpha,
                use_bigrams=use_bigrams,
            )
            self.model = MultinomialNaiveBayes.load(DEFAULT_MODEL)
            self.metrics = summary
            return summary

    def predict(self, subject: str, body: str, threshold: float) -> dict:
        with _STATE_LOCK:
            result = self.model.predict_email(subject=subject, body=body, spam_threshold=threshold)
        return {
            "label": result.label,
            "display_label": result.display_label,
            "is_spam": result.is_spam,
            "spam_probability": round(result.spam_probability, 6),
            "not_spam_probability": round(result.not_spam_probability, 6),
            "confidence": round(result.confidence, 6),
            "matched_tokens": result.matched_tokens,
            "total_tokens": result.total_tokens,
            "top_spam_tokens": [
                {"token": t.token, "count": t.count, "score": round(t.log_likelihood_ratio, 3)}
                for t in result.top_spam_tokens
            ],
            "top_not_spam_tokens": [
                {"token": t.token, "count": t.count, "score": round(t.log_likelihood_ratio, 3)}
                for t in result.top_not_spam_tokens
            ],
        }


def make_handler(state: DetectorState) -> type[BaseHTTPRequestHandler]:
    class SpamDetectorHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict) -> None:
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8", errors="replace"))

        def do_GET(self) -> None:
            try:
                if self.path == "/" or self.path == "/index.html":
                    html = WEB_INDEX.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(html)
                    return

                if self.path == "/api/status":
                    with _STATE_LOCK:
                        payload = state.metrics
                    self._send_json(HTTPStatus.OK, payload)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_POST(self) -> None:
            try:
                body = self._read_json_body()
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return

            try:
                if self.path == "/api/predict":
                    subject = str(body.get("subject") or "")
                    email_body = str(body.get("body") or "")
                    raw_threshold = body.get("threshold")
                    threshold = 0.5 if raw_threshold is None else float(raw_threshold)
                    if not subject.strip() and not email_body.strip():
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide a subject or body to analyze"})
                        return
                    if not 0.0 < threshold < 1.0:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Threshold must be between 0 and 1"})
                        return
                    self._send_json(HTTPStatus.OK, state.predict(subject, email_body, threshold))
                    return

                if self.path == "/api/retrain":
                    raw_alpha = body.get("alpha")
                    alpha = 1.0 if raw_alpha is None else float(raw_alpha)
                    use_bigrams = bool(body.get("use_bigrams", True))
                    if alpha <= 0:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "alpha must be > 0"})
                        return
                    summary = state.retrain(alpha=alpha, use_bigrams=use_bigrams)
                    self._send_json(HTTPStatus.OK, summary)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def log_message(self, format: str, *args) -> None:
            return

    return SpamDetectorHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Naive Bayes Spam Email Detector web server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    state = DetectorState()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Spam Email Detector running at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        server.server_close()


if __name__ == "__main__":
    main()
