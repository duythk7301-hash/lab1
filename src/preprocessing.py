"""Text cleaning utilities for the Spam Email Classification project."""

from __future__ import annotations

import html
import re
from typing import Any

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_HTML_RE = re.compile(r"<[^>]+>")
_NON_LETTER_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Keep a small number of negation words because they can change meaning.
_STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"no", "not", "nor", "never"}


def clean_text(value: Any) -> str:
    """Clean one email field: remove HTML, punctuation and stop words.

    URLs and email addresses are replaced by stable tokens so that the model
    can learn that their presence may be informative without memorizing them.
    """
    if value is None:
        return ""
    try:
        if value != value:  # handles float('nan') without importing pandas
            return ""
    except (TypeError, ValueError):
        pass

    text = html.unescape(str(value)).lower()
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" urltoken ", text)
    text = _EMAIL_RE.sub(" emailtoken ", text)
    text = _NON_LETTER_RE.sub(" ", text)
    tokens = [
        token for token in _MULTI_SPACE_RE.split(text.strip())
        if token and (token not in _STOP_WORDS or token in {"urltoken", "emailtoken"})
    ]
    return " ".join(tokens)
