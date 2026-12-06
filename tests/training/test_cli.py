import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from ukrscisumm.training import TrainingResult


@pytest.fixture
def script() -> dict[str, Any]:
    """Import the training command without starting training."""
    return runpy.run_path("scripts/train_sft.py")


def run_command(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Run a script in a subprocess and capture its output."""
    return subprocess.run([sys.executable, *arguments], capture_output=True, text=True, check=False)


@pytest.mark.parametrize("name", ["train_sft.py", "inspect_sft.py"])
def test_help_does_not_import_training_runtime(name: str) -> None:
    """Expose usage without importing model or dataset libraries."""
    result = run_command(f"scripts/{name}", "--help")
    assert result.returncode == 0
    assert "--config" in result.stdout


def test_training_rejects_missing_or_unsupported_dataset_paths(tmp_path: Path) -> None:
    """Fail before loading anything when a dataset path is absent or unsupported."""
    unsupported = tmp_path / "train.csv"
    unsupported.write_text("source,summary\n")
    for path, message in (
        (tmp_path / "missing.jsonl", "does not exist"),
        (unsupported, "Unsupported dataset file"),
    ):
        result = run_command(
            "scripts/train_sft.py",
            "--config",
            "config/full_sft.toml",
            "--train-data",
            str(path),
        )
        assert result.returncode == 2
        assert message in result.stderr


def test_cli_is_a_thin_wrapper_around_the_public_api(
    script: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Route overrides, datasets, and resume selection through create_sft_trainer."""
    train_path, eval_path = tmp_path / "train.jsonl", tmp_path / "eval.parquet"
    train_path.write_text("{}\n")
    eval_path.write_bytes(b"")
    loaded = {train_path: object(), eval_path: object()}
    trainer = MagicMock()
    trainer.train.return_value = TrainingResult(
        "full",
        tmp_path,
        tmp_path / "model",
        tmp_path / "run.json",
        tmp_path / "m.json",
        (),
        4,
        {},
    )
    factory = MagicMock(return_value=trainer)
    monkeypatch.setitem(script["main"].__globals__, "create_sft_trainer", factory)
    monkeypatch.setitem(script["main"].__globals__, "load_split", loaded.__getitem__)
    status = script["main"](
        [
            "--config",
            "config/full_sft.toml",
            "--train-data",
            str(train_path),
            "--eval-data",
            str(eval_path),
            "--dataset-version",
            "gold-v0",
            "--output-dir",
            str(tmp_path / "run"),
            "--max-steps",
            "4",
            "--resume-from-checkpoint",
            "latest",
        ]
    )
    assert status == 0
    config, train_dataset, eval_dataset, version = factory.call_args.args
    assert config.training.method == "full"
    assert config.training.output_dir == str(tmp_path / "run")
    assert config.training.max_steps == 4
    assert config.training.num_train_epochs is None
    assert train_dataset is loaded[train_path]
    assert eval_dataset is loaded[eval_path]
    assert version == "gold-v0"
    trainer.train.assert_called_once_with(resume_from_checkpoint=True)
    factory.side_effect = ValueError("2 train examples cannot be trained")
    assert script["main"](["--config", "config/lora.toml", "--train-data", str(train_path)]) == 1


def test_check_only_validates_inputs_without_creating_a_trainer(
    script: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the preflight on the loaded splits and stop before model or tokenizer loading."""
    train_path = tmp_path / "train.jsonl"
    train_path.write_text("{}\n")
    split = object()
    check = MagicMock(return_value={"method": "lora", "rows": {"train": 1}})
    factory = MagicMock()
    monkeypatch.setitem(script["main"].__globals__, "check_sft_inputs", check)
    monkeypatch.setitem(script["main"].__globals__, "create_sft_trainer", factory)
    monkeypatch.setitem(script["main"].__globals__, "load_split", lambda path: split)
    arguments = ["--config", "config/lora.toml", "--train-data", str(train_path), "--check-only"]
    assert script["main"]([*arguments, "--resume-from-checkpoint", "latest"]) == 0
    config, train_dataset, eval_dataset, resume = check.call_args.args
    assert (config.training.method, train_dataset, eval_dataset, resume) == (
        "lora",
        split,
        None,
        True,
    )
    factory.assert_not_called()
    check.side_effect = FileExistsError("run already contains checkpoints")
    assert script["main"](arguments) == 1
