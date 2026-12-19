"""Spam Email Detector built with Multinomial Naive Bayes."""

from .evaluate import EvaluationMetrics, evaluate_classifier, stratified_split
from .model import MultinomialNaiveBayes, PredictionResult
from .preprocess import EmailRecord, load_csv_dataset, parse_eml_bytes, parse_eml_file, tokenize

__all__ = [
    "EmailRecord",
    "EvaluationMetrics",
    "MultinomialNaiveBayes",
    "PredictionResult",
    "evaluate_classifier",
    "load_csv_dataset",
    "parse_eml_bytes",
    "parse_eml_file",
    "stratified_split",
    "tokenize",
]
