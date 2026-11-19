import runpy
import subprocess
import sys
from typing import Any
from unittest.mock import MagicMock

import pytest

from ukrscisumm.llm import GenerationResult, Message, ModelLoadError, RuntimeInfo


@pytest.fixture
def script() -> dict[str, Any]:
    """Import the command without executing model inference."""
    return runpy.run_path("scripts/smoke_test_lapa.py")


def test_cli_requires_explicit_opt_in() -> None:
    """Reject an ordinary invocation before optional runtime imports or downloads."""
    result = subprocess.run(
        [sys.executable, "scripts/smoke_test_lapa.py"], capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "--run-model" in result.stderr
    assert "torch" not in result.stderr


def test_cli_help_is_lightweight() -> None:
    """Expose usage without loading an inference runtime."""
    result = subprocess.run(
        [sys.executable, "scripts/smoke_test_lapa.py", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--model-id" in result.stdout


def test_script_uses_common_api_and_configuration(
    script: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Route CLI overrides through the shared API and display only the completion."""
    backend = MagicMock()
    backend.load.return_value = RuntimeInfo("org/other-model", "cpu", "float32")
    backend.generate.return_value = GenerationResult(
        "Українська відповідь.", "org/other-model", 8, 3
    )
    factory = MagicMock(return_value=backend)
    monkeypatch.setitem(script["main"].__globals__, "create_llm", factory)
    status = script["main"](
        [
            "--run-model",
            "--model-id",
            "org/other-model",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--max-new-tokens",
            "16",
            "--adapter-path",
            "outputs/run/adapter",
            "--prompt",
            "Відповідай коротко.",
        ]
    )
    assert status == 0
    settings = factory.call_args.args[0]
    assert settings.adapter_path == "outputs/run/adapter"
    assert settings.model_id == "org/other-model"
    assert settings.device == "cpu"
    assert settings.dtype == "float32"
    assert settings.generation.max_new_tokens == 16
    backend.load.assert_called_once()
    assert backend.generate.call_args.args[0] == [
        Message("user", "Відповідай коротко.")
    ]
    assert "Українська відповідь." in capsys.readouterr().out


def test_script_accepts_automatic_token_budget(
    script: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Let the CLI select an automatic budget independently of its configured default."""
    backend = MagicMock()
    backend.generate.return_value = GenerationResult(
        "Відповідь.", "fake", max_new_tokens=28
    )
    factory = MagicMock(return_value=backend)
    monkeypatch.setitem(script["main"].__globals__, "create_llm", factory)
    assert script["main"](["--run-model", "--max-new-tokens", "auto"]) == 0
    assert factory.call_args.args[0].generation.max_new_tokens is None


@pytest.mark.parametrize(
    "text", ["", " \n", "Поясни одним реченням, що таке обробка природної мови."]
)
def test_script_rejects_empty_or_prompt_echo_completions(
    script: dict[str, Any], monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    """Make the opt-in smoke check fail on empty or unsliced completions."""
    backend = MagicMock()
    backend.generate.return_value = GenerationResult(text, "fake")
    monkeypatch.setitem(
        script["main"].__globals__, "create_llm", lambda config: backend
    )
    assert script["main"](["--run-model"]) == 1


def test_script_reports_load_errors(
    script: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Return an actionable failure status for inaccessible dependencies or hardware."""
    backend = MagicMock()
    backend.load.side_effect = ModelLoadError("CUDA unavailable")
    monkeypatch.setitem(
        script["main"].__globals__, "create_llm", lambda config: backend
    )
    assert script["main"](["--run-model"]) == 1
    assert "CUDA unavailable" in capsys.readouterr().out
    backend.generate.assert_not_called()


def test_script_rejects_invalid_overrides_before_loading(
    script: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate CLI generation settings before constructing or loading the runtime."""
    factory = MagicMock()
    monkeypatch.setitem(script["main"].__globals__, "create_llm", factory)
    assert script["main"](["--run-model", "--max-new-tokens", "0"]) == 1
    factory.assert_not_called()
