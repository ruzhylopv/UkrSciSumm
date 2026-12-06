from pathlib import Path

import pytest
from typer.testing import CliRunner

from ukrscisumm import cli

STEPS = (
    "run_classify",
    "run_texts",
    "run_meta",
    "run_structure",
    "run_check",
    "run_catalog",
    "run_pairing",
    "run_align",
)


@pytest.fixture
def steps_called(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    called: list[str] = []
    for step in STEPS:

        def record_step(*arguments: object, name: str = step) -> None:
            called.append(name)

        monkeypatch.setattr(cli, step, record_step)
    return called


def test_silver_global_only_runs_catalog_pair_and_align(
    steps_called: list[str], tmp_path: Path
) -> None:
    result = CliRunner().invoke(cli.app, ["silver", "--global-only", "--root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert steps_called == ["run_catalog", "run_pairing", "run_align"]


def test_silver_runs_all_eight_steps_without_options(
    steps_called: list[str], tmp_path: Path
) -> None:
    result = CliRunner().invoke(cli.app, ["silver", "--root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert steps_called == list(STEPS)


def test_silver_refuses_a_batch_with_global_only(steps_called: list[str], tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli.app, ["silver", "--batch", "kpi-001", "--global-only", "--root", str(tmp_path)]
    )
    assert result.exit_code != 0
    assert steps_called == []
