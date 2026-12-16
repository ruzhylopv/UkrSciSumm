import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ukrscisumm.cli import app
from ukrscisumm.evaluation.faithfulness import (
    FaithfulnessConfig,
    compare_faithfulness,
    faithfulness_configuration_hash,
    load_faithfulness_config,
    run_faithfulness,
)


def test_hash_ignores_device_and_batch_size_only() -> None:
    config = load_faithfulness_config()
    entailment = config.entailment
    runtime = entailment.model_copy(update={"device": "cuda", "batch_size": 32})
    scoring = entailment.model_copy(update={"threshold": 0.9})
    expected = faithfulness_configuration_hash(config)
    changed = config.model_copy(update={"entailment": runtime})
    assert faithfulness_configuration_hash(changed) == expected
    changed = config.model_copy(update={"entailment": scoring})
    assert faithfulness_configuration_hash(changed) != expected


def test_number_run_is_text_free_and_compares_with_a_copy(
    tmp_path: Path,
    write_release: Callable[..., Path],
    write_predictions: Callable[..., Path],
    reference_texts: dict[str, str],
) -> None:
    release = write_release(tmp_path / "release")
    predictions = write_predictions(tmp_path / "run-base", reference_texts)
    output = predictions / "faithfulness"
    arguments = ["evaluate-faithfulness", "--dataset", str(release)]
    arguments += ["--predictions", str(predictions), "--metrics", "numbers"]
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 0, result.output
    written = "".join(path.read_text(encoding="utf-8") for path in output.iterdir())
    assert not any(text in written for text in reference_texts.values())
    rows = [json.loads(line) for line in (output / "scores.jsonl").read_text().splitlines()]
    assert {row["id"]: row["numbers_unsupported"] for row in rows} == {
        "e-1": 0,
        "e-2": 1,
        "e-3": 0,
    }
    candidate = tmp_path / "run-copy" / "faithfulness"
    shutil.copytree(output, candidate)
    compare_faithfulness(output, [candidate], tmp_path / "comparison")
    assert (tmp_path / "comparison" / "comparison.md").is_file()


def test_missing_prediction_is_refused(
    tmp_path: Path,
    write_release: Callable[..., Path],
    write_predictions: Callable[..., Path],
    reference_texts: dict[str, str],
    examples: tuple[dict[str, str], ...],
) -> None:
    release = write_release(tmp_path / "release")
    predictions = write_predictions(tmp_path / "run", reference_texts, examples=examples[:2])
    with pytest.raises(ValueError):
        run_faithfulness(release, predictions, FaithfulnessConfig(), ["numbers"])
