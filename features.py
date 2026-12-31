"""Shared text-processing and feature code.

Kept in its own module because joblib pickles custom classes/functions by
reference: training, evaluation and the Streamlit app must all import it.
"""
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

_MARKDOWN = re.compile(r"(\*\*|__|`|^\s*#{1,6}\s*|^\s*[-*\u2022]\s+|^\s*\d+[.)]\s+)", re.M)
_WORD = re.compile(r"\b\w+\b")
_BULLET = re.compile(r"\s*([-*\u2022]|\d+[.)])\s+")


def _unify_quotes(text: str) -> str:
    return (text.replace("\u2019", "'").replace("\u2018", "'")
                .replace("\u201c", '"').replace("\u201d", '"'))


def flatten_text(text: str) -> str:
    """Strip markdown markers and collapse all whitespace/newlines."""
    return re.sub(r"\s+", " ", _MARKDOWN.sub(" ", str(text))).strip()


def clean_text(text: str) -> str:
    return _MARKDOWN.sub(" ", _unify_quotes(text))


def clean_text_lower(text: str) -> str:
    return clean_text(text).lower()


class TextNormalizer(BaseEstimator, TransformerMixin):
    """First pipeline step. With flatten=True the model never sees line breaks
    or markdown, so formatting cannot become a shortcut."""

    def __init__(self, flatten=True):
        self.flatten = flatten

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if self.flatten:
            return [flatten_text(t) for t in X]
        return [str(t) for t in X]


class StyleFeatures(BaseEstimator, TransformerMixin):
    """Length, sentence 'burstiness', punctuation and formatting features."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([self._features(t) for t in X], dtype=float)

    @staticmethod
    def _features(t: str):
        n_chars = max(len(t), 1)
        words = _WORD.findall(t)
        n_words = max(len(words), 1)

        sentences = [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]
        lens = np.array([len(_WORD.findall(s)) for s in sentences]) if sentences else np.array([0])

        lines = [l for l in t.split("\n") if l.strip()]
        bullets = sum(bool(_BULLET.match(l)) for l in lines)
        lowered = [w.lower() for w in words]

        return [
            np.log1p(n_chars),
            np.log1p(n_words),
            lens.mean(),
            lens.std(),            # burstiness: humans vary sentence length more
            lens.max(),
            np.mean([len(w) for w in words]) if words else 0.0,
            len(set(lowered)) / n_words,
            t.count(",") / n_words,
            t.count(";") / n_words,
            t.count(":") / n_words,
            (t.count("\u2014") + t.count("\u2013")) / n_words,
            t.count("!") / n_words,
            t.count("?") / n_words,
            t.count("**") / n_words,
            t.count("\n") / n_words,
            bullets / max(len(lines), 1),
            np.log1p(len(lines)),
            sum(c.isupper() for c in t) / n_chars,
            sum(c.isdigit() for c in t) / n_chars,
            sum(ord(c) > 127 for c in t) / n_chars,
        ]
