"""Text preprocessing, tokenization, CSV loading, and .eml parsing."""

from __future__ import annotations

import csv
import email
from dataclasses import dataclass
from email import policy
from pathlib import Path
import re
from typing import Iterable

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "their", "this", "to", "was", "were", "will", "with",
})

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", re.IGNORECASE)
_MONEY_RE = re.compile(r"[$€£₹]\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:usd|eur|inr|btc)\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^<>]{0,200})?>")
_WORD_RE = re.compile(r"[a-z0-9_]+")

SPAM_LABEL = "spam"
HAM_LABEL = "not_spam"


@dataclass(frozen=True)
class EmailRecord:
    """Normalized email sample with label, subject, and body."""

    label: str
    subject: str
    body: str

    @property
    def combined_text(self) -> str:
        """Combine subject and body, weighting subject tokens slightly."""
        subject = self.subject.strip()
        body = self.body.strip()
        if subject and body:
            return f"{subject} {subject} {body}"
        return subject or body


def normalize_label(raw_label: str) -> str:
    """Map common dataset labels ('ham', '0', 'not spam', '1', 'spam') to canonical labels."""
    cleaned = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in {"spam", "1", "true", "phishing"}:
        return SPAM_LABEL
    if cleaned in {"ham", "not_spam", "notspam", "legitimate", "0", "false"}:
        return HAM_LABEL
    raise ValueError(f"Unsupported email label: {raw_label!r}")


_SUBJECT_LINE_RE = re.compile(r"^\s*subject\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)


def combine_subject_body(subject: str = "", body: str = "") -> str:
    """Combine subject and body text consistently, extracting Subject: if pasted into body."""
    cleaned_subject = subject.strip()
    cleaned_body = body.strip()
    if not cleaned_subject and cleaned_body:
        match = _SUBJECT_LINE_RE.search(cleaned_body)
        if match:
            cleaned_subject = match.group(1).strip()
    return EmailRecord(label=HAM_LABEL, subject=cleaned_subject, body=cleaned_body).combined_text


def clean_text(text: str) -> str:
    """Normalize URLs, email addresses, money figures, HTML tags, and numbers."""
    text = _URL_RE.sub(" __url__ ", text)
    text = _EMAIL_RE.sub(" __email__ ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _MONEY_RE.sub(" __money__ ", text)
    text = text.lower()
    text = _NUMBER_RE.sub(" __num__ ", text)
    return text


def tokenize(text: str, use_bigrams: bool = True) -> list[str]:
    """Tokenize cleaned email text into unigrams and optional bigrams."""
    cleaned = clean_text(text)
    raw_tokens = _WORD_RE.findall(cleaned)
    unigrams = [
        tok for tok in raw_tokens
        if (len(tok) > 1 or tok.isdigit()) and tok not in STOPWORDS
    ]
    if not use_bigrams or len(unigrams) < 2:
        return unigrams

    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


def load_csv_dataset(csv_path: str | Path) -> list[EmailRecord]:
    """Load labeled emails from CSV supporting (label,subject,body) or (label,text)."""
    path = Path(csv_path)
    records: list[EmailRecord] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV file {path} has no header row")
        fields = {name.strip().lower(): name for name in reader.fieldnames}
        label_col = fields.get("label") or fields.get("category") or fields.get("class")
        if not label_col:
            raise ValueError(f"CSV file {path} must contain a 'label' column")

        subject_col = fields.get("subject")
        body_col = fields.get("body") or fields.get("text") or fields.get("message") or fields.get("email")
        if not body_col and not subject_col:
            raise ValueError(f"CSV file {path} must contain 'body'/'text' or 'subject' columns")

        for row in reader:
            raw_label = (row.get(label_col) or "").strip()
            if not raw_label:
                continue
            subject = (row.get(subject_col) or "").strip() if subject_col else ""
            body = (row.get(body_col) or "").strip() if body_col else ""
            if not subject and not body:
                continue
            records.append(EmailRecord(label=normalize_label(raw_label), subject=subject, body=body))

    if not records:
        raise ValueError(f"No valid email rows found in {path}")
    return records


def _extract_body_from_message(msg: email.message.EmailMessage) -> str:
    """Extract plain-text content (or fallback stripped HTML) from a MIME email."""
    plain_parts: list[str] = []
    html_parts: list[str] = []

    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_maintype() == "multipart":
                continue
            if part.get_content_disposition() == "attachment":
                continue
            content_type = part.get_content_type()
            try:
                payload = part.get_content()
            except Exception:
                raw = part.get_payload(decode=True) or b""
                payload = raw.decode(part.get_content_charset() or "utf-8", errors="replace")
            if not isinstance(payload, str):
                continue
            if content_type == "text/plain":
                plain_parts.append(payload)
            elif content_type == "text/html":
                html_parts.append(payload)
    else:
        try:
            payload = msg.get_content()
        except Exception:
            raw = msg.get_payload(decode=True) or b""
            payload = raw.decode(msg.get_content_charset() or "utf-8", errors="replace")
        if isinstance(payload, str):
            if msg.get_content_type() == "text/html":
                html_parts.append(payload)
            else:
                plain_parts.append(payload)

    if plain_parts:
        return "\n".join(plain_parts).strip()
    if html_parts:
        return _HTML_TAG_RE.sub(" ", "\n".join(html_parts)).strip()
    return ""


def parse_eml_bytes(raw_bytes: bytes) -> tuple[str, str]:
    """Parse raw .eml bytes into (subject, body)."""
    msg = email.message_from_bytes(raw_bytes, policy=policy.default)
    subject = str(msg.get("subject") or "").strip()
    body = _extract_body_from_message(msg)
    return subject, body


def parse_eml_file(eml_path: str | Path) -> tuple[str, str]:
    """Read an .eml file from disk and return (subject, body)."""
    return parse_eml_bytes(Path(eml_path).read_bytes())


def records_to_texts_and_labels(records: Iterable[EmailRecord]) -> tuple[list[str], list[str]]:
    """Convert EmailRecord iterable into parallel (texts, labels) lists."""
    texts: list[str] = []
    labels: list[str] = []
    for rec in records:
        texts.append(rec.combined_text)
        labels.append(rec.label)
    return texts, labels
