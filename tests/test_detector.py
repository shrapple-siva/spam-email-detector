"""Unit tests for the Multinomial Naive Bayes spam email detector."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spam_detector import (
    MultinomialNaiveBayes,
    evaluate_classifier,
    load_csv_dataset,
    parse_eml_bytes,
    stratified_split,
    tokenize,
)
from spam_detector.preprocess import HAM_LABEL, SPAM_LABEL, records_to_texts_and_labels


class TestSpamDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = load_csv_dataset(PROJECT_ROOT / "data" / "emails.csv")
        cls.train_records, cls.test_records = stratified_split(cls.records, test_ratio=0.2, seed=42)
        cls.model = MultinomialNaiveBayes(alpha=1.0, use_bigrams=True)
        train_texts, train_labels = records_to_texts_and_labels(cls.train_records)
        cls.model.fit(train_texts, train_labels)

    def test_tokenization_normalizes_urls_and_money(self) -> None:
        tokens = tokenize("Win $5000 now at https://scam.example.com/claim")
        self.assertIn("__money__", tokens)
        self.assertIn("__url__", tokens)
        self.assertIn("win", tokens)

    def test_predicts_spam_and_not_spam(self) -> None:
        spam_res = self.model.predict_email(
            subject="CONGRATULATIONS! Claim your $5000 free gift card",
            body="Click http://claim-free-prize.xyz immediately to verify your bank password.",
        )
        self.assertEqual(spam_res.label, SPAM_LABEL)
        self.assertTrue(spam_res.is_spam)
        self.assertGreater(spam_res.spam_probability, 0.8)

        ham_res = self.model.predict_email(
            subject="Sprint planning meeting agenda",
            body="Hi team, let's meet tomorrow at 2 PM to review pull request unit tests and deployment notes.",
        )
        self.assertEqual(ham_res.label, HAM_LABEL)
        self.assertFalse(ham_res.is_spam)
        self.assertGreater(ham_res.not_spam_probability, 0.8)

    def test_holdout_evaluation_accuracy_is_high(self) -> None:
        metrics = evaluate_classifier(self.model, self.test_records)
        self.assertEqual(metrics.total_samples, len(self.test_records))
        self.assertGreaterEqual(metrics.accuracy, 0.85)
        self.assertGreaterEqual(metrics.f1_score, 0.85)

    def test_save_and_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "nb_model.json"
            self.model.save(model_path)
            reloaded = MultinomialNaiveBayes.load(model_path)
            sample = "Urgent! Verify your PayPal password at http://fake-paypal.net"
            orig = self.model.predict(sample)
            restored = reloaded.predict(sample)
            self.assertEqual(orig.label, restored.label)
            self.assertAlmostEqual(orig.spam_probability, restored.spam_probability, places=9)

    def test_eml_parser_extracts_subject_and_body(self) -> None:
        raw_eml = (
            b"From: alert@example.com\r\n"
            b"Subject: Meeting Reminder\r\n"
            b"Content-Type: text/plain; charset=utf-8\r\n\r\n"
            b"Hi Sarvesh, see you in the ML lab at 3 PM.\r\n"
        )
        subject, body = parse_eml_bytes(raw_eml)
        self.assertEqual(subject, "Meeting Reminder")
        self.assertIn("ML lab at 3 PM", body)

    def test_pasted_full_email_extracts_subject_and_classifies(self) -> None:
        pasted_mail = (
            "From: Bank Alerts <security@fake-bank-verify.com>\n"
            "Subject: URGENT: Your bank account has been suspended\n\n"
            "Verify your password and PIN at http://secure-login-verify-bank.com immediately."
        )
        res = self.model.predict_email(subject="", body=pasted_mail)
        self.assertEqual(res.label, SPAM_LABEL)
        self.assertTrue(res.is_spam)
        self.assertGreater(res.spam_probability, 0.9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
