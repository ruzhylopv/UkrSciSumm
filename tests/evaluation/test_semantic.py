from pathlib import Path
from typing import Any

import pytest

from ukrscisumm.evaluation.config import BertScoreSettings
from ukrscisumm.evaluation.semantic import (
    LoadedEncoder,
    check_encoder_cached,
    encode_texts,
    load_encoder,
    score_bertscore,
    split_windows,
    window_capacity,
)

SHORT = "Розроблено нову методику оцінювання ґрунтів ."
OTHER = "Метод дає точність 94,2 відсотка !"
LONG = " ".join(
    [
        "Розроблено нову методику оцінювання ґрунтів .",
        "Метод дає точність 94,2 відсотка !",
        "Результати підтверджено експериментами ?",
        "Кіт спить на теплій печі .",
        "Розробили нові методики оцінювання ґрунту .",
    ]
)


def test_identical_texts_score_one(tiny_encoder: LoadedEncoder) -> None:
    [scores] = score_bertscore(tiny_encoder, [SHORT], [SHORT])
    assert scores["bertscore_f1"] == pytest.approx(1.0, abs=1e-5)
    assert scores["bertscore_precision"] == pytest.approx(1.0, abs=1e-5)


def test_precision_of_a_pair_is_recall_of_the_swapped_pair(tiny_encoder: LoadedEncoder) -> None:
    [forward] = score_bertscore(tiny_encoder, [SHORT], [OTHER])
    [backward] = score_bertscore(tiny_encoder, [OTHER], [SHORT])
    assert forward["bertscore_precision"] == pytest.approx(backward["bertscore_recall"])
    assert forward["bertscore_f1"] == pytest.approx(backward["bertscore_f1"])
    assert forward["bertscore_f1"] < 1.0


def test_windows_end_after_the_last_sentence_end_or_at_capacity() -> None:
    tokens = ["a", "b", ".", "c", "d", "e", "f"]
    ids = list(range(len(tokens)))
    assert split_windows(ids, tokens, 4) == [[0, 1, 2], [3, 4, 5, 6]]
    assert split_windows(ids, ["x"] * 7, 3) == [[0, 1, 2], [3, 4, 5], [6]]
    assert split_windows([], [], 3) == [[]]


def test_long_text_is_covered_by_several_windows(tiny_encoder: LoadedEncoder) -> None:
    assert window_capacity(tiny_encoder) == 14
    content = len(tiny_encoder.tokenizer(LONG, add_special_tokens=False)["input_ids"])
    assert content > 14
    [(embeddings, weights, windows)] = encode_texts(tiny_encoder, [LONG])
    assert windows > 1
    assert int(weights.sum()) == content
    assert len(embeddings) == content + 2 * windows
    [scores] = score_bertscore(tiny_encoder, [LONG], [SHORT])
    assert scores["bertscore_prediction_windows"] == 1
    assert scores["bertscore_reference_windows"] == windows


def test_special_tokens_get_zero_weight(tiny_encoder: LoadedEncoder) -> None:
    [(_, weights, _)] = encode_texts(tiny_encoder, [SHORT])
    assert weights[0] == 0 and weights[-1] == 0
    assert set(weights[1:-1].tolist()) == {1.0}


def test_scores_do_not_depend_on_batch_size(tiny_encoder: LoadedEncoder) -> None:
    references = [SHORT, LONG, OTHER]
    predictions = [OTHER, SHORT, LONG]
    small = LoadedEncoder(tiny_encoder.tokenizer, tiny_encoder.model, 2, 1)
    large = LoadedEncoder(tiny_encoder.tokenizer, tiny_encoder.model, 2, 8)
    for first, second in zip(
        score_bertscore(small, references, predictions),
        score_bertscore(large, references, predictions),
        strict=True,
    ):
        assert first == pytest.approx(second, abs=1e-5)


def test_empty_prediction_scores_zero(tiny_encoder: LoadedEncoder) -> None:
    [scores] = score_bertscore(tiny_encoder, [SHORT], [""])
    assert scores["bertscore_f1"] == 0.0


def test_encoder_loads_from_a_local_directory(save_tiny_encoder: Path) -> None:
    settings = BertScoreSettings(model_id=str(save_tiny_encoder), num_layers=2, device="cpu")
    encoder = load_encoder(settings, local_files_only=True)
    [scores] = score_bertscore(encoder, [SHORT], [SHORT])
    assert scores["bertscore_f1"] == pytest.approx(1.0, abs=1e-5)
    check_encoder_cached(settings)


def test_layer_beyond_the_encoder_is_refused(save_tiny_encoder: Path) -> None:
    settings: Any = BertScoreSettings(model_id=str(save_tiny_encoder), num_layers=4, device="cpu")
    with pytest.raises(ValueError, match="has 3 layers"):
        load_encoder(settings, local_files_only=True)
    with pytest.raises(ValueError, match="has 3 layers"):
        check_encoder_cached(settings)
