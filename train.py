"""Train and evaluate the Multinomial Naive Bayes spam email detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spam_detector import (
    MultinomialNaiveBayes,
    evaluate_classifier,
    load_csv_dataset,
    stratified_split,
)
from spam_detector.preprocess import records_to_texts_and_labels


def train_and_save(
    data_path: Path,
    model_out: Path,
    metrics_out: Path,
    alpha: float = 1.0,
    test_ratio: float = 0.2,
    use_bigrams: bool = True,
    seed: int = 42,
) -> dict:
    """Evaluate Naive Bayes on a stratified split, then train final model on full dataset."""
    records = load_csv_dataset(data_path)
    train_records, test_records = stratified_split(records, test_ratio=test_ratio, seed=seed)

    eval_model = MultinomialNaiveBayes(alpha=alpha, use_bigrams=use_bigrams)
    train_texts, train_labels = records_to_texts_and_labels(train_records)
    eval_model.fit(train_texts, train_labels)
    metrics = evaluate_classifier(eval_model, test_records)

    final_model = MultinomialNaiveBayes(alpha=alpha, use_bigrams=use_bigrams)
    all_texts, all_labels = records_to_texts_and_labels(records)
    final_model.fit(all_texts, all_labels)
    final_model.save(model_out)

    summary = {
        "dataset": str(data_path),
        "total_emails": len(records),
        "train_split_size": len(train_records),
        "test_split_size": len(test_records),
        "alpha": alpha,
        "use_bigrams": use_bigrams,
        "vocabulary_size": len(final_model.vocab),
        "class_doc_counts": final_model.class_doc_counts,
        "evaluation": metrics.to_dict(),
    }
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Naive Bayes spam email detector.")
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "emails.csv",
        help="Path to labeled CSV dataset (default: data/emails.csv)",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "naive_bayes_model.json",
        help="Path to save the trained JSON model",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "metrics.json",
        help="Path to save evaluation metrics JSON",
    )
    parser.add_argument("--alpha", type=float, default=1.0, help="Laplace smoothing factor (default: 1.0)")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="Holdout test split ratio (default: 0.2)")
    parser.add_argument("--no-bigrams", action="store_true", help="Disable bigram features")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split")
    args = parser.parse_args()

    summary = train_and_save(
        data_path=args.data,
        model_out=args.model_out,
        metrics_out=args.metrics_out,
        alpha=args.alpha,
        test_ratio=args.test_ratio,
        use_bigrams=not args.no_bigrams,
        seed=args.seed,
    )
    ev = summary["evaluation"]
    print("=== Naive Bayes Spam Detector Training Complete ===")
    print(f"Dataset       : {summary['total_emails']} emails ({summary['class_doc_counts']})")
    print(f"Vocabulary    : {summary['vocabulary_size']} tokens (bigrams={summary['use_bigrams']}, alpha={summary['alpha']})")
    print(f"Holdout Split : {summary['train_split_size']} train / {summary['test_split_size']} test")
    print(
        f"Metrics       : Accuracy={ev['accuracy']:.2%} | Precision={ev['precision']:.2%} | "
        f"Recall={ev['recall']:.2%} | F1={ev['f1_score']:.2%}"
    )
    print(
        f"Confusion     : TP={ev['true_positives']} FP={ev['false_positives']} "
        f"TN={ev['true_negatives']} FN={ev['false_negatives']}"
    )
    print(f"Saved model   : {args.model_out}")


if __name__ == "__main__":
    main()
