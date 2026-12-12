"""Train an educational spam classifier with a custom Multinomial Naive Bayes estimator."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

STEMMER = PorterStemmer()
LABELS = ["ham", "spam"]


def normalize(message):
    text = unicodedata.normalize("NFKC", message).casefold()
    text = re.sub(r"\b(?:https?://|www\.)\S+", " urltoken ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " emailtoken ", text)
    text = re.sub(r"\d+", " numbertoken ", text)
    return " ".join(STEMMER.stem(token) for token in re.findall(r"[a-z]+", text))


class MultinomialBayes:
    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha

    def fit(self, matrix, labels):
        labels = np.asarray(labels)
        self.classes_, counts = np.unique(labels, return_counts=True)
        if len(self.classes_) < 2:
            raise ValueError("at least two classes are required")
        conditional_counts = np.vstack([
            np.asarray(matrix[labels == label].sum(axis=0)).ravel() for label in self.classes_
        ]) + self.alpha
        self.log_conditional_ = np.log(conditional_counts / conditional_counts.sum(axis=1, keepdims=True))
        self.log_prior_ = np.log(counts / counts.sum())
        return self

    def predict_proba(self, matrix):
        scores = matrix @ self.log_conditional_.T + self.log_prior_
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        return weights / weights.sum(axis=1, keepdims=True)

    def predict(self, matrix):
        return self.classes_[self.predict_proba(matrix).argmax(axis=1)]


def read_collection(archive):
    groups = defaultdict(list)
    with ZipFile(archive) as source:
        for record in source.read("SMSSpamCollection").decode("utf-8-sig").splitlines():
            label, message = record.split("\t", 1)
            if label not in LABELS:
                raise ValueError(f"Unrecognized class {label}")
            key = normalize(message)
            if key:
                groups[key].append(label)
    usable = [(message, values[0]) for message, values in groups.items() if len(set(values)) == 1]
    return usable, {
        "conflicting_groups_excluded": sum(len(set(values)) > 1 for values in groups.values()),
        "repeated_rows_collapsed": sum(len(values) - 1 for values in groups.values() if len(set(values)) == 1),
    }


def evaluate(archive):
    records, checks = read_collection(archive)
    texts, labels = map(list, zip(*records, strict=True))
    train, test, y_train, y_test = train_test_split(texts, labels, test_size=0.25, random_state=42, stratify=labels)
    if set(train) & set(test):
        raise ValueError("normalized messages overlap between splits")
    vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=2)
    x_train = vectorizer.fit_transform(train)
    x_test = vectorizer.transform(test)
    custom = MultinomialBayes().fit(x_train, y_train)
    baseline = MultinomialNB().fit(x_train, y_train)
    custom_probs = custom.predict_proba(x_test)
    if not np.allclose(custom_probs, baseline.predict_proba(x_test)):
        raise ValueError("custom and reference Multinomial NB posteriors differ")
    predicted = custom.predict(x_test)
    score = custom_probs[:, list(custom.classes_).index("spam")]
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, predicted, average="binary", pos_label="spam")
    errors_by_length = defaultdict(Counter)
    for message, actual, guess in zip(test, y_test, predicted, strict=True):
        length = len(message.split())
        band = "1–5" if length <= 5 else "6–15" if length <= 15 else "16+"
        errors_by_length[band]["samples"] += 1
        if actual != guess:
            errors_by_length[band]["false_negative" if actual == "spam" else "false_positive"] += 1
    return {
        "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
        **checks, "train_rows": len(train), "holdout_rows": len(test),
        "holdout_spam": y_test.count("spam"), "vocabulary": len(vectorizer.vocabulary_),
        "spam_precision": precision, "spam_recall": recall, "spam_f1": f1,
        "average_precision": average_precision_score(np.asarray(y_test) == "spam", score),
        "confusion_matrix_ham_spam": confusion_matrix(y_test, predicted, labels=LABELS).tolist(),
        "reference_posterior_matches": True,
        "errors_by_token_length": dict(errors_by_length),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.archive), indent=2))
