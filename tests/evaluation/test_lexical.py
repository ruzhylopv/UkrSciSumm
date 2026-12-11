import pytest

from ukrscisumm.evaluation.config import ChrfSettings, RougeSettings
from ukrscisumm.evaluation.lexical import lemma_tokens, normalize_text, score_chrf, score_rouge

REFERENCE = "Розроблено нову методику оцінювання ґрунтів."
PREDICTION = "Розробили нові методики оцінювання ґрунту."


def test_normalization_unifies_apostrophes_and_whitespace() -> None:
    assert normalize_text("  м’який і\n\nмʼякий `x ") == "м'який і м'який 'x"


def test_cyrillic_survives_and_apostrophe_forms_share_a_lemma() -> None:
    lemmas = {lemma_tokens(word)[0] for word in ("м'якого", "м’якого", "мʼякого")}
    assert lemmas == {"м'який"}
    assert lemma_tokens("дисертації") == ["дисертація"]


def test_compounds_and_decimal_numbers_stay_single_tokens() -> None:
    assert lemma_tokens("науково-дослідний 94,2 %") == ["науково-дослідний", "94,2"]


def test_punctuation_and_markdown_disappear() -> None:
    assert lemma_tokens("**Метод** — #1!") == ["метод", "1"]


def test_pinned_example_reproduces_the_documented_rouge() -> None:
    [scores] = score_rouge([REFERENCE], [PREDICTION], RougeSettings())
    assert scores["rouge1_f1"] == pytest.approx(0.8)
    assert scores["rouge2_f1"] == pytest.approx(0.5)
    assert scores["rougeL_f1"] == pytest.approx(0.8)
    assert scores["rouge1_precision"] == pytest.approx(0.8)
    assert scores["rouge1_recall"] == pytest.approx(0.8)


def test_pinned_example_reproduces_the_documented_chrf() -> None:
    sentences, corpus, signature = score_chrf([REFERENCE], [PREDICTION], ChrfSettings())
    assert sentences == [pytest.approx(48.4098, abs=1e-4)]
    assert corpus == pytest.approx(48.4098, abs=1e-4)
    assert signature.startswith("nrefs:1|case:mixed|eff:yes|nc:6|nw:2|space:no|version:")


def test_identical_texts_score_one_and_hundred() -> None:
    [scores] = score_rouge([REFERENCE], [REFERENCE], RougeSettings())
    assert set(scores.values()) == {1.0}
    sentences, corpus, _ = score_chrf([REFERENCE], [REFERENCE], ChrfSettings())
    assert sentences == [100.0]
    assert corpus == 100.0


def test_disjoint_texts_score_zero_rouge() -> None:
    [scores] = score_rouge([REFERENCE], ["Кіт спить."], RougeSettings())
    assert set(scores.values()) == {0.0}


@pytest.mark.parametrize("prediction", ["", "**!!**"])
def test_empty_prediction_scores_zero_without_raising(prediction: str) -> None:
    [scores] = score_rouge([REFERENCE], [prediction], RougeSettings())
    assert set(scores.values()) == {0.0}
    assert all(isinstance(value, float) for value in scores.values())
    sentences, _, _ = score_chrf([REFERENCE], [""], ChrfSettings())
    assert sentences == [0.0]


def test_no_examples_give_empty_scores_and_zero_corpus() -> None:
    assert score_rouge([], [], RougeSettings()) == []
    sentences, corpus, _ = score_chrf([], [], ChrfSettings())
    assert (sentences, corpus) == ([], 0.0)
