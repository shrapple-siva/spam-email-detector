"""Dataset splitting and classification evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Sequence

from .model import MultinomialNaiveBayes
from .preprocess import EmailRecord, HAM_LABEL, SPAM_LABEL, records_to_texts_and_labels


@dataclass(frozen=True)
class EvaluationMetrics:
    """Binary classification metrics treating 'spam' as the positive class."""

    total_samples: int
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "total_samples": self.total_samples,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "true_negatives": self.true_negatives,
            "false_negatives": self.false_negatives,
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1_score": round(self.f1_score, 4),
        }


def stratified_split(
    records: Sequence[EmailRecord],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[EmailRecord], list[EmailRecord]]:
    """Split EmailRecords into train and test subsets while preserving class balance."""
    if not 0.05 <= test_ratio <= 0.5:
        raise ValueError("test_ratio must be between 0.05 and 0.5")

    rng = random.Random(seed)
    spam_items = [r for r in records if r.label == SPAM_LABEL]
    ham_items = [r for r in records if r.label == HAM_LABEL]
    rng.shuffle(spam_items)
    rng.shuffle(ham_items)

    spam_test_n = max(1, int(round(len(spam_items) * test_ratio)))
    ham_test_n = max(1, int(round(len(ham_items) * test_ratio)))

    test_set = spam_items[:spam_test_n] + ham_items[:ham_test_n]
    train_set = spam_items[spam_test_n:] + ham_items[ham_test_n:]
    rng.shuffle(train_set)
    rng.shuffle(test_set)
    return train_set, test_set


def evaluate_classifier(
    model: MultinomialNaiveBayes,
    test_records: Sequence[EmailRecord],
    spam_threshold: float = 0.5,
) -> EvaluationMetrics:
    """Evaluate a fitted Naive Bayes model on test EmailRecords."""
    texts, labels = records_to_texts_and_labels(test_records)
    predictions = model.predict_batch(texts, spam_threshold=spam_threshold)

    tp = fp = tn = fn = 0
    for truth, pred in zip(labels, predictions):
        if truth == SPAM_LABEL and pred.label == SPAM_LABEL:
            tp += 1
        elif truth == HAM_LABEL and pred.label == SPAM_LABEL:
            fp += 1
        elif truth == HAM_LABEL and pred.label == HAM_LABEL:
            tn += 1
        else:
            fn += 1

    total = len(labels)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return EvaluationMetrics(
        total_samples=total,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1,
    )
