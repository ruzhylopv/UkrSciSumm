import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ukrscisumm.training import (
    AdapterConfig,
    TrainingOptions,
    load_training_config,
)

PROMPT_VERSION = "example-uk-section-summary-v1"
MINIMAL = """
[model]
model_id = "org/model"

[training]
output_dir = "outputs/run"
prompt_version = "example-uk-section-summary-v1"
max_steps = 3
"""


def test_repository_configuration_loads_with_defaults() -> None:
    """Keep the documented Lapa configuration valid and free of dataset paths."""
    config = load_training_config("config/lora.toml")
    assert config.model.model_id == "lapa-llm/lapa-v0.1.3-instruct"
    assert config.model.dtype == "bfloat16"
    assert config.lora == AdapterConfig()
    assert config.lora.target_modules[-1] == "down_proj"
    assert config.training.seed == 2026
    assert config.training.prompt_version == PROMPT_VERSION
    assert set(config.to_dict()) == {"model", "lora", "training"}
    assert "device" not in config.to_dict()["model"]


@pytest.mark.parametrize(
    "text, message",
    [
        ("[model]\nmodel_id='org/model'\n", r"\[training\]"),
        (MINIMAL + "\n[data]\npath='train.jsonl'\n", "unknown"),
        (MINIMAL.replace("[model]", "[model]\ndevice='cuda'"), "device"),
        (MINIMAL.replace("[model]", "[model]\ndtype='float16'"), "dtype"),
        ('lora = "rank16"\n' + MINIMAL, "lora must be a table"),
    ],
)
def test_loader_rejects_misplaced_or_unsupported_settings(
    tmp_path: Path, text: str, message: str
) -> None:
    """Report missing tables, dataset paths, inference-only keys, and bad precision."""
    path = tmp_path / "lora.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_training_config(path)


@pytest.mark.parametrize(
    "component, values, message",
    [
        (AdapterConfig, {"r": 0}, "r must"),
        (AdapterConfig, {"lora_dropout": 1.0}, "lora_dropout"),
        (AdapterConfig, {"bias": "all"}, "vision"),
        (AdapterConfig, {"target_modules": ("all-linear",)}, "all-linear"),
        (TrainingOptions, {"max_steps": None}, "exactly one"),
        (TrainingOptions, {"learning_rate": 0}, "learning_rate"),
        (TrainingOptions, {"warmup_steps": 1.5}, "warmup_steps"),
        (TrainingOptions, {"bf16": "true"}, "bf16"),
        (TrainingOptions, {"prompt_version": "latest"}, "prompt_version"),
    ],
)
def test_invalid_lora_and_training_settings_are_rejected(
    component: type, values: dict[str, Any], message: str
) -> None:
    """Validate rank, dropout, bias, targets, budgets, precision, and prompt version."""
    defaults: dict[str, Any] = (
        {"output_dir": "outputs/test", "prompt_version": PROMPT_VERSION, "max_steps": 1}
        if component is TrainingOptions
        else {}
    )
    with pytest.raises(ValueError, match=message):
        component(**{**defaults, **values})


def test_importing_training_does_not_load_runtime_libraries() -> None:
    """Keep configuration and imports free of model, CUDA, and dataset runtimes."""
    code = (
        "import sys, ukrscisumm.training\n"
        "ukrscisumm.training.load_training_config('config/lora.toml')\n"
        "heavy = ('torch', 'transformers', 'peft', 'trl', 'datasets', 'accelerate')\n"
        "print([name for name in heavy if name in sys.modules])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
