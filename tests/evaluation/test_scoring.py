import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ukrscisumm.evaluation import scoring
from ukrscisumm.evaluation.config import ChrfSettings, EvaluationConfig
from ukrscisumm.evaluation.scoring import compare_evaluations, run_evaluation

LEXICAL = ["rouge", "chrf"]
WEAKER = {
    "e-1": "Розробили методику.",
    "e-2": "Метод точний.",
    "e-3": "Кіт спить на теплій печі.",
}


@pytest.fixture
def release(tmp_path: Path, write_release: Callable[..., Path]) -> Path:
    return write_release(tmp_path / "release")


def evaluate(release: Path, predictions: Path, **options: Any) -> dict[str, Any]:
    return run_evaluation(release, predictions, EvaluationConfig(), LEXICAL, **options)


def test_outputs_hold_scores_without_any_text(
    tmp_path: Path,
    release: Path,
    write_predictions: Callable[..., Path],
    examples: tuple,
) -> None:
    predictions = write_predictions(tmp_path / "base", WEAKER)
    record = evaluate(release, predictions)
    output = predictions / "evaluation"
    assert sorted(path.name for path in output.iterdir()) == [
        "evaluation.json",
        "metrics.json",
        "scores.jsonl",
    ]
    content = "".join(path.read_text(encoding="utf-8") for path in output.iterdir())
    for example in examples:
        for text in (example["source"], example["summary"], WEAKER[example["id"]]):
            assert text not in content
    summary = json.loads((output / "metrics.json").read_text())["tasks"]
    assert set(summary) == {"chapter_summary", "conclusions", "all"}
    assert summary["all"]["n"] == 3 and summary["all"]["groups"] == 2
    assert summary["conclusions"]["rouge1_f1"]["mean"] == 0.0
    assert "chrf_pp_corpus" in summary["chapter_summary"]
    assert record["model"]["training"] is None
    assert record["release"]["version"] == "v-test"
    assert record["chrf_signature"].startswith("nrefs:1")


def test_perfect_predictions_score_one(
    tmp_path: Path,
    release: Path,
    write_predictions: Callable[..., Path],
    reference_texts: dict[str, str],
) -> None:
    evaluate(release, write_predictions(tmp_path / "perfect", reference_texts))
    summary = json.loads((tmp_path / "perfect/evaluation/metrics.json").read_text())["tasks"]
    assert summary["all"]["rouge1_f1"] == {"mean": 1.0, "ci_low": 1.0, "ci_high": 1.0}
    assert summary["all"]["chrf_pp"]["mean"] == 100.0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"e-2": {"status": "failed"}}, "not completed"),
        ({"e-2": {"document_sha256": "0" * 64}}, "other source texts"),
        ({"e-2": {"prompt_version": "other"}}, "disagree on model or generation"),
        ({"e-2": {"max_new_tokens": 64}}, "disagree on model or generation"),
    ],
)
def test_inconsistent_predictions_are_refused(
    tmp_path: Path,
    release: Path,
    write_predictions: Callable[..., Path],
    changes: dict,
    message: str,
    reference_texts: dict[str, str],
) -> None:
    predictions = write_predictions(tmp_path / "run", reference_texts, changes=changes)
    with pytest.raises(ValueError, match=message):
        evaluate(release, predictions)
    assert not (predictions / "evaluation").exists()


def test_missing_and_extra_predictions_are_refused(
    tmp_path: Path,
    release: Path,
    write_predictions: Callable[..., Path],
    reference_texts: dict[str, str],
    examples: tuple,
) -> None:
    missing = write_predictions(tmp_path / "missing", reference_texts, examples=examples[:2])
    with pytest.raises(ValueError, match="without a prediction.*e-3"):
        evaluate(release, missing)
    extra_example = {**examples[0], "id": "e-9"}
    extra = write_predictions(
        tmp_path / "extra", reference_texts | {"e-9": "x"}, examples=(*examples, extra_example)
    )
    with pytest.raises(ValueError, match="outside the test split.*e-9"):
        evaluate(release, extra)
    with pytest.raises(FileNotFoundError, match="merge-summaries"):
        evaluate(release, tmp_path / "empty")


def adapter_runtime(adapter: Path) -> dict[str, Any]:
    return {
        "model_id": "lapa-llm/lapa-v0.1.3-instruct",
        "device": "cpu",
        "dtype": "float32",
        "revision": "base-commit",
        "adapter_path": str(adapter),
    }


def test_trained_model_must_come_from_the_same_release(
    tmp_path: Path,
    release: Path,
    write_predictions: Callable[..., Path],
    reference_texts: dict[str, str],
) -> None:
    adapter = tmp_path / "lora-run" / "adapter"
    adapter.mkdir(parents=True)
    predictions = write_predictions(
        tmp_path / "lora", reference_texts, runtime=adapter_runtime(adapter)
    )
    with pytest.raises(ValueError, match="without .*run.json"):
        evaluate(release, predictions)
    with pytest.raises(ValueError, match="declared training release .*'v-old', release is"):
        evaluate(release, predictions, training_release="v-old")
    declared = evaluate(release, predictions, training_release="v-test")["model"]["training"]
    assert declared == {
        "run_dir": None,
        "status": None,
        "dataset_version": "v-test",
        "is_declared": True,
    }
    run_file = adapter.parent / "run.json"
    run_file.write_text(json.dumps({"status": "completed", "data": {"dataset_version": "v-old"}}))
    with pytest.raises(ValueError, match="'v-old', release is 'v-test'"):
        evaluate(release, predictions, should_overwrite=True, training_release="v-test")
    run_file.write_text(json.dumps({"status": "completed", "data": {"dataset_version": "v-test"}}))
    record = evaluate(release, predictions, should_overwrite=True)
    assert record["model"]["training"]["dataset_version"] == "v-test"
    assert record["model"]["training"]["is_declared"] is False


def test_full_sft_directory_is_a_trained_model(
    tmp_path: Path,
    release: Path,
    write_predictions: Callable[..., Path],
    reference_texts: dict[str, str],
) -> None:
    model = tmp_path / "full-run" / "model"
    model.mkdir(parents=True)
    runtime = adapter_runtime(model) | {"model_id": str(model), "adapter_path": None}
    predictions = write_predictions(tmp_path / "full", reference_texts, runtime=runtime)
    with pytest.raises(ValueError, match="trained artifact without"):
        evaluate(release, predictions)


def test_existing_output_needs_overwrite_and_check_only_writes_nothing(
    tmp_path: Path, release: Path, write_predictions: Callable[..., Path]
) -> None:
    predictions = write_predictions(tmp_path / "base", WEAKER)
    report = evaluate(release, predictions, should_check_only=True)
    assert report["examples"] == 3 and report["encoder_revision"] is None
    assert not (predictions / "evaluation").exists()
    evaluate(release, predictions)
    with pytest.raises(FileExistsError, match="--overwrite"):
        evaluate(release, predictions)
    evaluate(release, predictions, should_overwrite=True)
    assert not (predictions / "evaluation.partial").exists()


def test_unknown_metric_is_refused(
    tmp_path: Path, release: Path, write_predictions: Callable[..., Path]
) -> None:
    predictions = write_predictions(tmp_path / "base", WEAKER)
    with pytest.raises(ValueError, match="Metrics must be"):
        run_evaluation(release, predictions, EvaluationConfig(), ["bleu"])


def test_bertscore_runs_through_the_encoder(
    tmp_path: Path,
    release: Path,
    write_predictions: Callable[..., Path],
    tiny_encoder: Any,
    monkeypatch: pytest.MonkeyPatch,
    reference_texts: dict[str, str],
) -> None:
    monkeypatch.setattr(scoring, "load_encoder", lambda settings, local_files_only: tiny_encoder)
    predictions = write_predictions(tmp_path / "base", reference_texts)
    record = run_evaluation(release, predictions, EvaluationConfig(), ["bertscore"])
    assert record["metrics"] == ["bertscore"]
    assert record["encoder"]["revision"] == "tiny"
    rows = [
        json.loads(line)
        for line in (predictions / "evaluation/scores.jsonl").read_text().splitlines()
    ]
    assert all(row["bertscore_f1"] == pytest.approx(1.0, abs=1e-5) for row in rows)
    assert "rouge1_f1" not in rows[0]


def test_comparison_reports_paired_differences(
    tmp_path: Path,
    release: Path,
    write_predictions: Callable[..., Path],
    reference_texts: dict[str, str],
    examples: tuple,
) -> None:
    base = write_predictions(tmp_path / "test-base", WEAKER)
    lora = write_predictions(tmp_path / "test-lora", reference_texts)
    evaluate(release, base)
    evaluate(release, lora)
    comparison = compare_evaluations(
        base / "evaluation", [lora / "evaluation"], tmp_path / "comparison"
    )
    difference = comparison["differences"]["test-lora"]["all"]["rouge1_f1"]
    assert difference["difference"] > 0
    assert difference["share_positive"] == 1.0
    assert comparison["baseline"]["label"] == "test-base"
    report = (tmp_path / "comparison" / "comparison.md").read_text(encoding="utf-8")
    assert "## conclusions" in report and "test-lora" in report
    for example in examples:
        assert example["summary"] not in report
    with pytest.raises(FileExistsError):
        compare_evaluations(base / "evaluation", [lora / "evaluation"], tmp_path / "comparison")


def test_comparison_refuses_another_test_split_or_configuration(
    tmp_path: Path,
    release: Path,
    write_release: Callable[..., Path],
    write_predictions: Callable[..., Path],
    reference_texts: dict[str, str],
    examples: tuple,
) -> None:
    base = write_predictions(tmp_path / "test-base", WEAKER)
    evaluate(release, base)
    other_examples = tuple({**example, "summary": "Інший підсумок."} for example in examples)
    other_release = write_release(tmp_path / "other", examples=other_examples)
    other = write_predictions(tmp_path / "test-other", reference_texts, examples=other_examples)
    evaluate(other_release, other)
    with pytest.raises(ValueError, match="release.test_hash"):
        compare_evaluations(base / "evaluation", [other / "evaluation"], tmp_path / "c1")
    beta = write_predictions(tmp_path / "test-beta", reference_texts)
    config = EvaluationConfig(chrf=ChrfSettings(beta=1))
    run_evaluation(release, beta, config, LEXICAL)
    with pytest.raises(ValueError, match="configuration.hash"):
        compare_evaluations(base / "evaluation", [beta / "evaluation"], tmp_path / "c2")


def test_device_and_batch_size_do_not_change_the_configuration_hash() -> None:
    first = EvaluationConfig()
    second = EvaluationConfig.model_validate({"bertscore": {"device": "cpu", "batch_size": 2}})
    third = EvaluationConfig.model_validate({"bertscore": {"num_layers": 9}})
    assert scoring.configuration_hash(first) == scoring.configuration_hash(second)
    assert scoring.configuration_hash(first) != scoring.configuration_hash(third)
