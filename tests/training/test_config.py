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
learning_rate = 0.0002
max_steps = 3
"""


def test_repository_configurations_share_everything_but_the_method() -> None:
    """Keep both documented Lapa configurations valid, comparable, and free of data paths."""
    lora = load_training_config("config/lora.toml")
    full = load_training_config("config/full_sft.toml")
    assert lora.model.model_id == full.model.model_id == "lapa-llm/lapa-v0.1.3-instruct"
    assert (lora.model.dtype, full.model.dtype) == ("bfloat16", "float32")
    assert (lora.training.method, full.training.method) == ("lora", "full")
    assert lora.lora == AdapterConfig()
    assert lora.training.learning_rate > full.training.learning_rate
    for name in ("prompt_version", "seed", "bf16", "max_steps"):
        assert getattr(lora.training, name) == getattr(full.training, name)
    assert (lora.training.max_seq_length, full.training.max_seq_length) == (65536, 45056)
    assert (lora.training.activation_offloading, full.training.activation_offloading) == (
        False,
        True,
    )
    assert set(lora.to_dict()) == {"model", "lora", "training"}
    assert set(full.to_dict()) == {"model", "training"}
    assert "device" not in full.to_dict()["model"]


def test_method_defaults_to_lora_and_full_rejects_contradictions(
    tmp_path: Path,
) -> None:
    """Keep legacy LoRA files working and reject LoRA settings or BF16 weights for full."""
    path = tmp_path / "train.toml"
    path.write_text(MINIMAL, encoding="utf-8")
    assert load_training_config(path).training.method == "lora"
    full = MINIMAL.replace("max_steps", "method = 'full'\nmax_steps").replace(
        "[model]", "[model]\ndtype = 'float32'"
    )
    path.write_text(full, encoding="utf-8")
    assert load_training_config(path).training.method == "full"
    for text, message in (
        (full + "\n[lora]\nr = 8\n", r"\[lora\] applies only"),
        (full.replace("'float32'", "'bfloat16'"), "float32 master weights"),
        (MINIMAL.replace("max_steps", "method = 'dpo'\nmax_steps"), "lora or full"),
        (MINIMAL.replace("learning_rate = 0.0002\n", ""), "learning_rate"),
    ):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_training_config(path)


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
        {
            "output_dir": "outputs/test",
            "prompt_version": PROMPT_VERSION,
            "learning_rate": 1e-5,
            "max_steps": 1,
        }
        if component is TrainingOptions
        else {}
    )
    with pytest.raises(ValueError, match=message):
        component(**{**defaults, **values})


def test_importing_training_does_not_load_runtime_libraries() -> None:
    """Keep configuration and imports free of model, CUDA, and dataset runtimes."""
    code = (
        "import sys, ukrscisumm.training\n"
        "ukrscisumm.training.load_training_config('config/full_sft.toml')\n"
        "heavy = ('torch', 'transformers', 'peft', 'trl', 'datasets', 'accelerate')\n"
        "print([name for name in heavy if name in sys.modules])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
