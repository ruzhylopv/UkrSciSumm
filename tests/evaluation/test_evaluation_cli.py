import json
from collections.abc import Callable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ukrscisumm import cli

runner = CliRunner()


@pytest.mark.parametrize("command", ["dataset-release", "evaluate", "compare-evaluations"])
def test_commands_have_help(command: str) -> None:
    result = runner.invoke(cli.app, [command, "--help"])
    assert result.exit_code == 0
    assert "--" in result.output


def test_evaluate_and_compare_from_the_command_line(
    tmp_path: Path,
    write_release: Callable[..., Path],
    write_predictions: Callable[..., Path],
    reference_texts: dict[str, str],
) -> None:
    release = write_release(tmp_path / "release")
    base = write_predictions(tmp_path / "test-base", {key: "Текст." for key in reference_texts})
    lora = write_predictions(tmp_path / "test-lora", reference_texts)
    arguments = ["--dataset", str(release), "--metrics", "rouge,chrf"]
    checked = runner.invoke(
        cli.app, ["evaluate", *arguments, "--predictions", str(base), "--check-only"]
    )
    assert checked.exit_code == 0, checked.output
    assert json.loads(checked.output)["examples"] == 3
    assert not (base / "evaluation").exists()
    for run in (base, lora):
        result = runner.invoke(cli.app, ["evaluate", *arguments, "--predictions", str(run)])
        assert result.exit_code == 0, result.output
    compared = runner.invoke(
        cli.app,
        [
            "compare-evaluations",
            "--baseline",
            str(base / "evaluation"),
            "--candidate",
            str(lora / "evaluation"),
            "--output-dir",
            str(tmp_path / "comparison"),
        ],
    )
    assert compared.exit_code == 0, compared.output
    assert (tmp_path / "comparison" / "comparison.md").exists()
