import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from ukrscisumm.llm import (
    GenerationConfig,
    GenerationResult,
    LLMBackend,
    Message,
    ModelConfig,
    Role,
    RuntimeInfo,
    create_llm,
    load_model_config,
    validate_messages,
)


@pytest.mark.parametrize("role", ["system", "user", "assistant"])
def test_message_preserves_text(role: Role) -> None:
    """Preserve valid structured text without trimming user input."""
    message = Message(role=role, content="  Український текст\n")
    assert message.content == "  Український текст\n"
    assert message.role == role


@pytest.mark.parametrize("content", ["", " \n", None, 12])
def test_message_rejects_missing_text(content: Any) -> None:
    """Reject empty and nontext content at the API boundary."""
    with pytest.raises(ValueError, match="content"):
        Message(role="user", content=content)


def test_message_rejects_unknown_role() -> None:
    """Reject unsupported roles before formatting a prompt."""
    role: Any = "tool"
    with pytest.raises(ValueError, match="role"):
        Message(role=role, content="text")


@pytest.mark.parametrize(
    "messages", [[], ["text"], [{"role": "user", "content": "text"}]]
)
def test_conversation_rejects_unstructured_or_empty_input(messages: list[Any]) -> None:
    """Require nonempty structured conversations."""
    with pytest.raises(ValueError, match="messages|Message"):
        validate_messages(messages)


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "32", "auto"])
def test_generation_rejects_invalid_token_limit(value: Any) -> None:
    """Reject token limits that cannot define a positive integer budget."""
    with pytest.raises(ValueError, match="max_new_tokens"):
        GenerationConfig(max_new_tokens=value)


def test_generation_accepts_automatic_token_budget() -> None:
    """Represent an automatic output budget with None in the shared API."""
    assert GenerationConfig(max_new_tokens=None).max_new_tokens is None


def test_configuration_loads_automatic_token_budget(tmp_path: Path) -> None:
    """Translate the TOML auto mode without changing omitted generation defaults."""
    path = tmp_path / "model.toml"
    path.write_text(
        'model_id = "org/model"\n[generation]\nmax_new_tokens = "auto"\n',
        encoding="utf-8",
    )
    assert load_model_config(path).generation.max_new_tokens is None
    path.write_text('model_id = "org/model"\n', encoding="utf-8")
    assert load_model_config(path).generation.max_new_tokens == 256


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "0"])
def test_generation_rejects_invalid_temperature(value: Any) -> None:
    """Reject nonfinite, negative, and nonnumeric temperatures."""
    with pytest.raises(ValueError, match="temperature"):
        GenerationConfig(temperature=value)


@pytest.mark.parametrize("options", [{"top_p": 0.9}, {"top_k": 10}])
def test_greedy_configuration_rejects_sampling_options(options: dict[str, Any]) -> None:
    """Prevent sampling options from being silently ignored in greedy decoding."""
    with pytest.raises(ValueError, match="temperature"):
        GenerationConfig(**options)


@pytest.mark.parametrize(
    "options",
    [
        {"top_p": 0},
        {"top_p": 1.1},
        {"top_p": float("nan")},
        {"top_k": 0},
        {"top_k": True},
    ],
)
def test_sampling_rejects_invalid_filters(options: dict[str, Any]) -> None:
    """Validate sampling filters when sampling is requested."""
    with pytest.raises(ValueError, match="top_p|top_k"):
        GenerationConfig(temperature=0.7, **options)


def test_configuration_loads_deployment_defaults() -> None:
    """Load the single declarative default without initializing a runtime."""
    settings = load_model_config(Path("config/lapa.toml"))
    assert settings.model_id == "lapa-llm/lapa-v0.1.3-instruct"
    assert settings.backend == "huggingface"
    assert settings.device == "cuda"
    assert settings.dtype == "bfloat16"
    assert settings.generation == GenerationConfig(max_new_tokens=256, temperature=0.0)


def test_configuration_accepts_other_models_and_runtime_settings(
    tmp_path: Path,
) -> None:
    """Allow model substitution and native precision through configuration alone."""
    path = tmp_path / "model.toml"
    path.write_text(
        'model_id = "org/other-model"\ndevice = "cpu"\ndtype = "auto"\n'
        'revision = "experiment-1"\nlocal_files_only = true\n'
        "[generation]\nmax_new_tokens = 12\ntemperature = 0.7\ntop_p = 0.9\n",
        encoding="utf-8",
    )
    settings = load_model_config(path)
    assert settings.model_id == "org/other-model"
    assert settings.revision == "experiment-1"
    assert settings.local_files_only is True
    assert settings.generation.max_new_tokens == 12
    assert settings.generation.top_p == 0.9


@pytest.mark.parametrize(
    "document",
    [
        "",
        'model_id = ""',
        'model_id = "model"\ndevice = "gpu"',
        'model_id = "model"\ndtype = "float16"',
        'model_id = "model"\ntrust_remote_code = true',
        'model_id = "model"\nlocal_files_only = "yes"',
        'model_id = "model"\nrevision = ""',
        'model_id = "model"\nattn_implementation = "unknown"',
        'model_id = "model"\ngeneration = 3',
        'model_id = "model"\n[generation]\nmax_tokens = 2',
    ],
)
def test_configuration_rejects_invalid_fields(tmp_path: Path, document: str) -> None:
    """Fail on missing fields, invalid settings, and unsupported options."""
    path = tmp_path / "invalid.toml"
    path.write_text(document, encoding="utf-8")
    with pytest.raises(ValueError):
        load_model_config(path)


def test_factory_rejects_unknown_backend() -> None:
    """Report unsupported backend selection explicitly."""
    with pytest.raises(ValueError, match="Unsupported backend"):
        create_llm(ModelConfig(model_id="org/model", backend="vllm"))


def test_factory_preserves_model_override() -> None:
    """Construct an unloaded backend for any configured checkpoint identifier."""
    backend = create_llm(ModelConfig(model_id="org/another-model", device="cpu"))
    with pytest.raises(RuntimeError, match="load"):
        backend.generate([Message("user", "Привіт")])


def test_import_and_construction_do_not_import_inference_dependencies() -> None:
    """Keep configuration and backend construction independent of optional runtimes."""
    source = """
import importlib.abc
import sys
class RejectRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'accelerate'}:
            raise AssertionError('Runtime imported before explicit load: ' + fullname)
sys.meta_path.insert(0, RejectRuntime())
from ukrscisumm.llm import create_llm, load_model_config
backend = create_llm(load_model_config('config/lapa.toml'))
"""
    result = subprocess.run(
        [sys.executable, "-c", source], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


class FakeBackend:
    """A runtime-free backend illustrating the application contract."""

    def load(self) -> RuntimeInfo:
        """Return an effective runtime description without model weights."""
        return RuntimeInfo(model_id="fake", device="cpu", dtype="float32")

    def generate(
        self, messages: Sequence[Message], config: GenerationConfig | None = None
    ) -> GenerationResult:
        """Answer a validated request through the common text contract."""
        validate_messages(messages)
        return GenerationResult(
            text="Обробка природної мови аналізує людську мову.", model_id="fake"
        )


def test_application_can_use_shared_contract_without_a_model() -> None:
    """Let application code consume a fake backend through the same typed interface."""
    backend: LLMBackend = FakeBackend()
    backend.load()
    result = backend.generate(
        [Message("user", "Що таке ОПМ?")], GenerationConfig(max_new_tokens=16)
    )
    assert result.text == "Обробка природної мови аналізує людську мову."
    assert result.input_tokens is None
    assert result.output_tokens is None


def test_model_config_accepts_optional_adapter_path(tmp_path: Path) -> None:
    """Keep base inference configuration unchanged and validate an adapter override."""
    path = tmp_path / "model.toml"
    path.write_text('model_id = "org/model"\nadapter_path = "outputs/run/adapter"\n')
    assert load_model_config(path).adapter_path == "outputs/run/adapter"
    assert load_model_config("config/lapa.toml").adapter_path is None
    with pytest.raises(ValueError, match="adapter_path"):
        ModelConfig("org/model", adapter_path=" ")
