import importlib
from typing import Any

import pytest

from ukrscisumm.evaluation.entailment import (
    EntailmentSettings,
    LoadedClassifier,
    build_chunks,
    label_indices,
    rank_chunks,
    score_entailment,
    split_long_sentence,
    split_prediction,
    split_sentences,
)

from .conftest import build_tokenizer

SETTINGS = EntailmentSettings(
    max_length=32, chunk_tokens=16, max_sentence_tokens=12, top_chunks=2, batch_size=4
)
SOURCE = "Розроблено нову методику оцінювання ґрунтів. Метод дає точність 94,2 відсотка."


@pytest.fixture
def tiny_classifier() -> LoadedClassifier:
    """Return a tiny NLI classifier with seeded random weights on CPU."""
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    torch.manual_seed(2026)
    tokenizer: Any = build_tokenizer(32)
    config = transformers.XLMRobertaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=40,
        pad_token_id=tokenizer.pad_token_id,
        num_labels=3,
    )
    model = transformers.XLMRobertaForSequenceClassification(config).eval()
    return LoadedClassifier(tokenizer, model, 0, 2, "tiny")


def test_sentences_keep_abbreviations_and_drop_markup() -> None:
    text = "## Висновки\n- **Метод** показано на рис. 2. Точність зросла."
    assert split_sentences(text)[-2:] == ["Метод показано на рис. 2.", "Точність зросла."]


def test_long_sentence_is_cut_at_spaces_without_losing_words() -> None:
    words = [f"слово{index}" for index in range(10)]
    sentence = " ".join(words)
    offsets = []
    for word in words:
        start = sentence.index(word)
        offsets.append((start, start + len(word)))
    parts = split_long_sentence(sentence, offsets, 4)
    assert [len(part.split()) for part in parts] == [4, 4, 2]
    assert " ".join(parts) == sentence
    assert split_long_sentence(sentence, offsets, 10) == [sentence]


def test_long_sentence_without_spaces_is_cut_at_the_token_limit() -> None:
    offsets = [(index, index + 1) for index in range(10)]
    assert split_long_sentence("а" * 10, offsets, 4) == ["а" * 4, "а" * 4, "а" * 2]


def test_chunks_respect_the_budget_and_overlap() -> None:
    assert build_chunks(["a", "b", "c", "d"], [2, 2, 2, 2], 6, 1) == ["a b c", "c d"]
    assert build_chunks([], [], 6, 1) == []


def test_chunks_are_ranked_by_shared_lemmas() -> None:
    lemmas = [{"кіт"}, {"метод", "точність"}, {"метод"}]
    assert rank_chunks("Методи і точність", lemmas, 2) == [1, 2]


def test_missing_nli_label_is_refused() -> None:
    with pytest.raises(ValueError):
        label_indices({0: "LABEL_0", 1: "LABEL_1"})


def test_endless_repetition_is_scored(tiny_classifier: LoadedClassifier) -> None:
    prediction = "методику оцінювання ґрунтів та " * 200
    parts = split_prediction(tiny_classifier, prediction, SETTINGS)
    assert len(parts) > 1
    [row] = score_entailment(tiny_classifier, [SOURCE], [prediction], SETTINGS)
    assert row["prediction_sentences"] == len(parts)
    score = row["entailment_score"]
    assert score is not None and 0 <= score <= 1


def test_summary_without_sentences_has_no_score(tiny_classifier: LoadedClassifier) -> None:
    [row] = score_entailment(tiny_classifier, [SOURCE], [""], SETTINGS)
    assert row["entailment_score"] is None
    assert row["prediction_sentences"] == 0


def test_scores_do_not_depend_on_batch_size(tiny_classifier: LoadedClassifier) -> None:
    prediction = "Метод дає точність 94,2 відсотка. Кіт спить на теплій печі."
    [first] = score_entailment(tiny_classifier, [SOURCE], [prediction], SETTINGS)
    single = SETTINGS.model_copy(update={"batch_size": 1})
    [second] = score_entailment(tiny_classifier, [SOURCE], [prediction], single)
    assert first["entailment_score"] == pytest.approx(second["entailment_score"], abs=1e-5)
