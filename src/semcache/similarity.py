"""Embedding-free semantic similarity.

No model, no download, no API key. Similarity combines four
deterministic signals over the normalised prompt:

* word unigram cosine (weight 0.25) — shared vocabulary;
* word bigram cosine (weight 0.10) — shared phrasing / word order;
* character 3-gram cosine (weight 0.25) — spelling variants, typos,
  morphological variants ("explaining" vs "explain");
* content-word Jaccard (weight 0.40) — shared topic words after
  stopword removal, synonym expansion and light stemming, so a
  reworded question about the same topic still matches.

A small bundled synonym map expands common paraphrase words before
scoring ("how can i" ~ "how do i", "explain" ~ "what is"), so genuine
rewordings match without an embedding model. A negation guard refuses
a match when exactly one side negates ("not", "no", "never",
"without", "don't" after expansion) — opposite questions must never
share an answer.
"""

from __future__ import annotations

import math
from collections import Counter

from .normalize import normalize, words

# Canonical word -> group of interchangeable words (paraphrase expansion).
SYNONYM_GROUPS = [
    {"explain", "describe", "tell", "define", "what"},
    {"how", "way", "method"},
    {"make", "create", "build", "write"},
    {"best", "top", "recommended"},
    {"quick", "fast", "easy"},
    {"begin", "start"},
    {"learn", "study", "understand"},
    {"use", "using", "utilise", "utilize"},
    {"fix", "solve", "repair"},
    {"show", "give"},
]

_CANONICAL: dict[str, str] = {}
for _group in SYNONYM_GROUPS:
    _head = sorted(_group)[0]
    for _word in _group:
        _CANONICAL[_word] = _head

NEGATIONS = {"not", "no", "never", "without", "none", "cannot", "cant"}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "been",
    "do", "does", "did", "can", "could", "will", "would", "should",
    "i", "me", "my", "you", "your", "we", "us", "it", "its", "in",
    "on", "at", "to", "for", "of", "and", "or", "with", "how",
    "when", "where", "why", "who", "please",
    "about", "that", "this", "there", "here", "by", "from", "as",
}


def stem(word: str) -> str:
    """Light stemmer: strip common suffixes so variants collide."""
    if len(word) <= 3:
        return word
    for suffix in ("ingly", "ing", "edly", "ed", "ly"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("es") and len(word) > 4:
        word = word[:-2]
    elif word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
        word = word[:-1]
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def expand_synonyms(token_list: list[str]) -> list[str]:
    """Replace each word by its synonym-group head where one exists."""
    return [_CANONICAL.get(w, w) for w in token_list]


def content_words(prompt: str) -> set[str]:
    """Stemmed, synonym-expanded topic words (stopwords removed).

    Stopwords are filtered on the *expanded* form, so a word that
    expands to a content word ("what" -> "define") is kept.
    """
    return {
        stem(w) for w in expand_synonyms(words(prompt))
        if w not in STOPWORDS
    }


def _words_match(a: str, b: str) -> bool:
    """Two stems match if equal, or if they share a 4+ letter prefix.

    Catches morphological variants the stemmer misses
    ("simpl" ~ "simp", "dict" ~ "dictionary" -> "dictionari").
    """
    if a == b:
        return True
    if len(a) >= 4 and len(b) >= 4:
        prefix = 0
        for x, y in zip(a, b):
            if x != y:
                break
            prefix += 1
        return prefix >= 4
    return False


def content_similarity(prompt_a: str, prompt_b: str) -> float:
    """Dice coefficient over content words, with fuzzy stem matching."""
    set_a, set_b = content_words(prompt_a), content_words(prompt_b)
    if not set_a or not set_b:
        return 0.0
    remaining = set(set_b)
    matched = 0
    for word_a in set_a:
        for word_b in list(remaining):
            if _words_match(word_a, word_b):
                matched += 1
                remaining.remove(word_b)
                break
    return 2 * matched / (len(set_a) + len(set_b))


def _ngrams(tokens: list[str], n: int) -> Counter:
    if n == 1:
        return Counter(tokens)
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _char_ngrams(text: str, n: int = 3) -> Counter:
    padded = " " + text + " "
    return Counter(padded[i:i + n] for i in range(len(padded) - n + 1))


def _cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b[k] for k in a.keys() & b.keys())
    if dot == 0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    return dot / (norm_a * norm_b)


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _has_negation(token_list: list[str]) -> bool:
    return bool(set(token_list) & NEGATIONS)


def similarity(prompt_a: str, prompt_b: str) -> float:
    """Similarity in [0, 1] between two prompts (1 = identical meaning)."""
    norm_a, norm_b = normalize(prompt_a), normalize(prompt_b)
    if norm_a == norm_b:
        return 1.0
    if not norm_a or not norm_b:
        return 0.0
    wa = expand_synonyms(words(prompt_a))
    wb = expand_synonyms(words(prompt_b))
    # Negation guard: opposite polarity never matches, however similar.
    if _has_negation(wa) != _has_negation(wb):
        return 0.0
    uni = _cosine(_ngrams(wa, 1), _ngrams(wb, 1))
    bi = _cosine(_ngrams(wa, 2), _ngrams(wb, 2))
    char = _cosine(_char_ngrams(norm_a), _char_ngrams(norm_b))
    content = content_similarity(prompt_a, prompt_b)
    score = 0.25 * uni + 0.10 * bi + 0.25 * char + 0.40 * content
    return round(min(1.0, max(0.0, score)), 6)


def is_match(prompt_a: str, prompt_b: str, threshold: float = 0.55) -> bool:
    """True when the two prompts are close enough to share an answer."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    return similarity(prompt_a, prompt_b) >= threshold
