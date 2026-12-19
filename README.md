# Naive Bayes Spam Email Detector

A lightweight, zero-dependency Python project built as my **second internship project at The Entrepreneurship Network (TEN)** that trains a **Multinomial Naive Bayes** classifier from scratch to detect whether an email is **SPAM** or **NOT SPAM**.

## How Naive Bayes Works
Multinomial Naive Bayes applies **Bayes' Theorem** to compute the posterior probability of a class $c \in \{\text{spam}, \text{not\_spam}\}$ given the tokens $w_1, w_2, \dots, w_n$ in an email:

$$P(c \mid x) \propto P(c) \prod_{i=1}^{n} P(w_i \mid c)$$

- **Naive conditional independence assumption**: each token contributes independently given the class label.
- **Laplace smoothing ($\alpha = 1.0$)**: prevents zero probabilities for unseen tokens during inference:
  $$P(w_i \mid c) = \frac{\text{count}(w_i, c) + \alpha}{\text{total\_tokens}(c) + \alpha \cdot |V|}$$
- **Log-space computation + log-sum-exp normalization**: sums log probabilities instead of multiplying small floats to avoid numerical underflow and produce calibrated posterior probabilities.

## Features
- **Multinomial Naive Bayes from scratch**: implemented using only the Python standard library (zero external pip dependencies), with Laplace smoothing (`alpha`), log-space posteriors, and unigram + bigram features.
- **Instant Copy-Paste Detection**: pasting an email into the web UI automatically runs the trained model and classifies it as **SPAM** or **NOT SPAM** without extra clicks.
- **Email-aware Preprocessing**: extracts `Subject:` headers when pasted inline, weights subject tokens, normalizes URLs (`__url__`), email addresses (`__email__`), currency (`__money__`), HTML tags, and numbers (`__num__`), and supports `.eml` MIME files.
- **Token-level Explainability**: computes per-token log-likelihood ratios to highlight the strongest words pushing each email toward **SPAM** or **NOT SPAM**.
- **CLI + Local Web UI**: train, evaluate, predict from terminal or `.eml` files, or launch the interactive web dashboard (`app.py` + `web/index.html`) with live retraining via `/api/retrain`.

## Evaluation Results
Evaluated using a stratified 80/20 split on **150 balanced emails** (75 spam, 75 not spam; 120 train / 30 test; seed `42`; vocabulary size **3,980** unigram + bigram tokens):

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **96.67%** |
| **Precision** | **93.75%** |
| **Recall** | **100.00%** |
| **F1 Score** | **96.77%** |

Confusion matrix (30 test samples): `TP = 15`, `FP = 1`, `TN = 14`, `FN = 0`.

## Project Structure
```text
spam-email-detector/
├── artifacts/
│   ├── metrics.json             # Saved evaluation metrics
│   └── naive_bayes_model.json   # Serialized trained model
├── data/emails.csv              # Labeled dataset (150 balanced emails)
├── src/spam_detector/
│   ├── preprocess.py            # Text cleaning, tokenization, CSV & .eml loaders
│   ├── model.py                 # MultinomialNaiveBayes classifier + JSON persistence
│   └── evaluate.py              # Stratified split & Accuracy/Precision/Recall/F1
├── web/index.html               # Interactive web UI
├── train.py                     # Train & evaluate CLI
├── predict.py                   # Single-email / .eml prediction CLI
├── app.py                       # Local HTTP server & JSON API
├── requirements.txt             # Zero external dependencies (Python 3.10+ stdlib)
└── tests/test_detector.py       # Unit test suite
```

## Quick Start

### 1. Train & Evaluate the Model
```bash
python train.py
```

### 2. Predict via CLI
```bash
python predict.py --subject "You won a $5000 gift card!" --body "Click here to claim now"
python predict.py --eml path/to/email.eml
```

### 3. Launch the Web UI
```bash
python app.py
```
Then open `http://127.0.0.1:8000` in your browser.

### 4. Run Tests
```bash
python -m unittest discover -s tests -v
```
