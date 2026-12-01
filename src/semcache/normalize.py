"""Prompt normalisation: the canonical form used for exact matching.

Normalisation is deliberately conservative — it removes surface noise
(case, punctuation, extra whitespace, common contractions) but never
changes meaning. Semantic differences are the similarity module's job.
"""

from __future__ import annotations

import re

_CONTRACTIONS = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "cannot",
    "couldn't": "could not",
    "won't": "will not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "i'm": "i am",
    "you're": "you are",
    "it's": "it is",
    "that's": "that is",
    "what's": "what is",
    "how's": "how is",
    "let's": "let us",
}

_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize(prompt: str) -> str:
    """Return the canonical form of a prompt."""
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")
    text = prompt.strip().lower()
    for contraction, expanded in _CONTRACTIONS.items():
        text = re.sub(r"\b" + re.escape(contraction) + r"\b", expanded, text)
    words = _WORD_RE.findall(text)
    return " ".join(words)


def words(prompt: str) -> list[str]:
    """Word tokens of the normalised prompt."""
    return normalize(prompt).split()


def is_empty(prompt: str) -> bool:
    return normalize(prompt) == ""
