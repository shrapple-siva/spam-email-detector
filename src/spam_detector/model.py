"""Multinomial Naive Bayes classifier with Laplace smoothing and explainability."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable

from .preprocess import HAM_LABEL, SPAM_LABEL, combine_subject_body, normalize_label, tokenize


@dataclass(frozen=True)
class TokenContribution:
    """How strongly a single token pushed the score toward spam or not_spam."""

    token: str
    count: int
    log_likelihood_ratio: float  # positive => spam indicator, negative => not_spam indicator


@dataclass(frozen=True)
class PredictionResult:
    """Full Naive Bayes prediction result for an email."""

    label: str
    is_spam: bool
    spam_probability: float
    not_spam_probability: float
    confidence: float
    matched_tokens: int
    total_tokens: int
    top_spam_tokens: list[TokenContribution]
    top_not_spam_tokens: list[TokenContribution]

    @property
    def display_label(self) -> str:
        """Human-friendly classification label."""
        return "SPAM" if self.is_spam else "NOT SPAM"


class MultinomialNaiveBayes:
    """Multinomial Naive Bayes text classifier with Laplace smoothing."""

    def __init__(self, alpha: float = 1.0, use_bigrams: bool = True) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be > 0 for Laplace smoothing")
        self.alpha = float(alpha)
        self.use_bigrams = bool(use_bigrams)
        self.classes: tuple[str, str] = (SPAM_LABEL, HAM_LABEL)
        self.class_doc_counts: dict[str, int] = {}
        self.class_token_counts: dict[str, Counter[str]] = {}
        self.class_total_tokens: dict[str, int] = {}
        self.vocab: set[str] = set()
        self.class_log_priors: dict[str, float] = {}
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(self, texts: Iterable[str], labels: Iterable[str]) -> "MultinomialNaiveBayes":
        """Train Multinomial Naive Bayes from email texts and binary labels."""
        text_list = list(texts)
        label_list = [normalize_label(lbl) for lbl in labels]
        if not text_list or len(text_list) != len(label_list):
            raise ValueError("texts and labels must be non-empty and equal in length")

        doc_counts: dict[str, int] = {SPAM_LABEL: 0, HAM_LABEL: 0}
        token_counts: dict[str, Counter[str]] = {SPAM_LABEL: Counter(), HAM_LABEL: Counter()}
        total_tokens: dict[str, int] = {SPAM_LABEL: 0, HAM_LABEL: 0}
        vocab: set[str] = set()

        for text, label in zip(text_list, label_list):
            doc_counts[label] += 1
            tokens = tokenize(text, use_bigrams=self.use_bigrams)
            token_counts[label].update(tokens)
            total_tokens[label] += len(tokens)
            vocab.update(tokens)

        if doc_counts[SPAM_LABEL] == 0 or doc_counts[HAM_LABEL] == 0:
            raise ValueError("Training data must include both 'spam' and 'not_spam' examples")

        total_docs = len(text_list)
        self.class_doc_counts = doc_counts
        self.class_token_counts = token_counts
        self.class_total_tokens = total_tokens
        self.vocab = vocab
        self.class_log_priors = {
            cls: math.log(count / total_docs) for cls, count in doc_counts.items()
        }
        self._is_fitted = True
        return self

    def _token_log_likelihood(self, token: str, cls: str) -> float:
        """Compute Laplace-smoothed log P(token | cls)."""
        vocab_size = max(len(self.vocab), 1)
        count = self.class_token_counts[cls].get(token, 0)
        numerator = count + self.alpha
        denominator = self.class_total_tokens[cls] + self.alpha * vocab_size
        return math.log(numerator / denominator)

    def predict_email(
        self,
        subject: str = "",
        body: str = "",
        spam_threshold: float = 0.5,
    ) -> PredictionResult:
        """Classify an email from its subject and body."""
        return self.predict(
            combine_subject_body(subject=subject, body=body),
            spam_threshold=spam_threshold,
        )

    def predict(self, text: str, spam_threshold: float = 0.5) -> PredictionResult:
        """Compute posterior probabilities and return a PredictionResult."""
        if not self._is_fitted:
            raise RuntimeError("Model is not fitted yet. Call fit() or load() first.")
        if not 0.0 < spam_threshold < 1.0:
            raise ValueError("spam_threshold must be strictly between 0 and 1")

        tokens = tokenize(text, use_bigrams=self.use_bigrams)
        counts = Counter(tokens)

        log_scores = {
            SPAM_LABEL: self.class_log_priors[SPAM_LABEL],
            HAM_LABEL: self.class_log_priors[HAM_LABEL],
        }
        contributions: list[TokenContribution] = []

        for token, count in counts.items():
            if token not in self.vocab:
                continue
            ll_spam = self._token_log_likelihood(token, SPAM_LABEL)
            ll_ham = self._token_log_likelihood(token, HAM_LABEL)
            log_scores[SPAM_LABEL] += count * ll_spam
            log_scores[HAM_LABEL] += count * ll_ham
            contributions.append(
                TokenContribution(
                    token=token,
                    count=count,
                    log_likelihood_ratio=count * (ll_spam - ll_ham),
                )
            )

        # Log-sum-exp normalization for numerically stable posterior probabilities
        max_log = max(log_scores[SPAM_LABEL], log_scores[HAM_LABEL])
        exp_spam = math.exp(log_scores[SPAM_LABEL] - max_log)
        exp_ham = math.exp(log_scores[HAM_LABEL] - max_log)
        total_exp = exp_spam + exp_ham

        spam_prob = exp_spam / total_exp
        ham_prob = exp_ham / total_exp
        is_spam = spam_prob >= spam_threshold
        predicted_label = SPAM_LABEL if is_spam else HAM_LABEL
        confidence = spam_prob if is_spam else ham_prob

        spam_tokens = sorted(
            (c for c in contributions if c.log_likelihood_ratio > 0),
            key=lambda c: c.log_likelihood_ratio,
            reverse=True,
        )[:6]
        ham_tokens = sorted(
            (c for c in contributions if c.log_likelihood_ratio < 0),
            key=lambda c: c.log_likelihood_ratio,
        )[:6]

        return PredictionResult(
            label=predicted_label,
            is_spam=is_spam,
            spam_probability=spam_prob,
            not_spam_probability=ham_prob,
            confidence=confidence,
            matched_tokens=len(contributions),
            total_tokens=len(counts),
            top_spam_tokens=spam_tokens,
            top_not_spam_tokens=ham_tokens,
        )

    def predict_batch(self, texts: Iterable[str], spam_threshold: float = 0.5) -> list[PredictionResult]:
        """Classify multiple texts."""
        return [self.predict(text, spam_threshold=spam_threshold) for text in texts]

    def to_dict(self) -> dict:
        """Serialize trained model state to a JSON-compatible dictionary."""
        if not self._is_fitted:
            raise RuntimeError("Cannot serialize an unfitted model")
        return {
            "model_type": "MultinomialNaiveBayes",
            "alpha": self.alpha,
            "use_bigrams": self.use_bigrams,
            "class_doc_counts": self.class_doc_counts,
            "class_total_tokens": self.class_total_tokens,
            "vocab": sorted(self.vocab),
            "class_token_counts": {
                cls: dict(counter) for cls, counter in self.class_token_counts.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "MultinomialNaiveBayes":
        """Restore a trained MultinomialNaiveBayes instance from a dictionary."""
        model = cls(
            alpha=float(payload["alpha"]),
            use_bigrams=bool(payload["use_bigrams"]),
        )
        model.class_doc_counts = {k: int(v) for k, v in payload["class_doc_counts"].items()}
        model.class_total_tokens = {k: int(v) for k, v in payload["class_total_tokens"].items()}
        model.vocab = set(payload["vocab"])
        model.class_token_counts = {
            k: Counter({tok: int(cnt) for tok, cnt in counts.items()})
            for k, counts in payload["class_token_counts"].items()
        }
        total_docs = sum(model.class_doc_counts.values())
        model.class_log_priors = {
            k: math.log(v / total_docs) for k, v in model.class_doc_counts.items()
        }
        model._is_fitted = True
        return model

    def save(self, path: str | Path) -> Path:
        """Save trained model parameters to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> "MultinomialNaiveBayes":
        """Load a previously saved JSON model file."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)
