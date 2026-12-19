"""Predict whether an email is SPAM or NOT SPAM using the trained Naive Bayes model."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spam_detector import MultinomialNaiveBayes, parse_eml_file

DEFAULT_MODEL = PROJECT_ROOT / "artifacts" / "naive_bayes_model.json"


def _print_result(subject: str, body: str, model: MultinomialNaiveBayes, threshold: float) -> None:
    result = model.predict_email(subject=subject, body=body, spam_threshold=threshold)
    print(f"\nPrediction  : {result.display_label}")
    print(f"Confidence  : {result.confidence:.2%}")
    print(f"P(Spam)     : {result.spam_probability:.4f} | P(Not Spam): {result.not_spam_probability:.4f}")
    if result.top_spam_tokens:
        tokens = ", ".join(f"{t.token} (+{t.log_likelihood_ratio:.2f})" for t in result.top_spam_tokens)
        print(f"Spam signals: {tokens}")
    if result.top_not_spam_tokens:
        tokens = ", ".join(f"{t.token} ({t.log_likelihood_ratio:.2f})" for t in result.top_not_spam_tokens)
        print(f"Safe signals: {tokens}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify an email as SPAM or NOT SPAM.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to trained model JSON")
    parser.add_argument("--subject", type=str, default="", help="Email subject line")
    parser.add_argument("--body", type=str, default="", help="Email body text")
    parser.add_argument("--text", type=str, default="", help="Raw email text (if not splitting subject/body)")
    parser.add_argument("--eml", type=Path, help="Path to a raw .eml email file")
    parser.add_argument("--threshold", type=float, default=0.5, help="Spam probability threshold (default: 0.5)")
    args = parser.parse_args()

    if not args.model.exists():
        print(f"Model file not found at {args.model}. Run `python train.py` first.", file=sys.stderr)
        sys.exit(1)

    model = MultinomialNaiveBayes.load(args.model)

    if args.eml:
        subject, body = parse_eml_file(args.eml)
        print(f"Parsed EML Subject: {subject or '(none)'}")
        _print_result(subject, body, model, args.threshold)
        return

    if args.subject or args.body or args.text:
        body = args.body or args.text
        _print_result(args.subject, body, model, args.threshold)
        return

    print("Interactive Spam Email Detector (press Ctrl+C to exit)")
    subject = input("Email Subject: ").strip()
    body = input("Email Body   : ").strip()
    _print_result(subject, body, model, args.threshold)


if __name__ == "__main__":
    main()
