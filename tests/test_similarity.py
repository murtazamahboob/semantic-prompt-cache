from semcache.similarity import content_words, is_match, similarity, stem


def test_identical_is_one():
    assert similarity("What is a Python list?", "what is a python list") == 1.0


def test_empty_is_zero():
    assert similarity("", "hello") == 0.0
    assert similarity("hello", "") == 0.0


def test_paraphrase_scores_high():
    score = similarity(
        "Explain photosynthesis in simple terms",
        "Explain photosynthesis simply",
    )
    assert score >= 0.55, score


def test_full_rewrite_is_a_documented_miss():
    # Honest limit of an embedding-free cache: a total rewrite that
    # shares only the topic word does not reach the threshold — it
    # scores well above unrelated prompts, but it is still a miss.
    score = similarity(
        "Explain photosynthesis in simple terms",
        "How does photosynthesis work? Tell me simply",
    )
    assert 0.40 < score < 0.55, score
    assert not is_match(
        "Explain photosynthesis in simple terms",
        "How does photosynthesis work? Tell me simply",
    )


def test_unrelated_scores_low():
    score = similarity("What is the capital of France?", "How do I boil an egg?")
    assert score < 0.35, score


def test_same_topic_different_question_is_not_a_match():
    # "What is a list?" and "How do I sort a list?" share words, not meaning.
    assert not is_match("What is a Python list?", "How do I sort a list in Python?")


def test_negation_guard_blocks_match():
    assert similarity(
        "How do I sort a list in Python?",
        "How do I not sort a list in Python?",
    ) == 0.0
    assert not is_match("Boil an egg", "Do not boil an egg")


def test_typo_still_matches():
    score = similarity("What is the capitol of France?", "What is the capital of France?")
    assert score >= 0.55, score


def test_stem_collapses_variants():
    assert stem("sorting") == stem("sorted")
    assert stem("lists") == stem("list")
    assert stem("quickly") == stem("quick")


def test_content_words_drop_stopwords():
    # Content words are stemmed: "photosynthesis" -> "photosynthesi".
    words = content_words("How do I explain photosynthesis?")
    assert "photosynthesi" in words
    assert "how" not in words
    assert "do" not in words


def test_is_match_threshold_validation():
    import pytest
    with pytest.raises(ValueError):
        is_match("a", "b", threshold=1.5)


def test_synonym_paraphrase_matches():
    assert is_match("Explain Python lists", "Describe Python lists for me")
