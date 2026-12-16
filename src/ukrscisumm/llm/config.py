import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ukrscisumm.llm.api import GenerationConfig

type Precision = Literal["auto", "bfloat16", "float32"]
type AttentionImplementation = Literal["sdpa", "eager"]


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Declarative checkpoint and inference runtime settings.

    Attributes:
        model_id: A Hugging Face checkpoint identifier or local checkpoint path.
        backend: The implementation selected by the factory.
        device: auto, cpu, mps, cuda, or an explicit cuda device such as cuda:1.
        dtype: Native checkpoint precision with auto, or an explicit supported precision.
        revision: An optional Hugging Face commit, tag, or branch.
        attn_implementation: An optional Transformers attention implementation.
        local_files_only: Whether loading must use existing local artifacts exclusively.
        generation: Default settings used when a request omits generation configuration.
        max_auto_output_tokens: Explicit output safety cap required for automatic generation.
        adapter_path: Optional local directory or Hub identifier of a PEFT adapter for inference.
        base_url: OpenAI-compatible API root such as http://127.0.0.1:8000/v1, required by the
            openai backend.
        model: Served model name sent with each request, required by the openai backend.
    """

    model_id: str
    backend: str = "huggingface"
    device: str = "auto"
    dtype: Precision = "auto"
    revision: str | None = None
    attn_implementation: AttentionImplementation | None = None
    local_files_only: bool = False
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    max_auto_output_tokens: int | None = None
    adapter_path: str | None = None
    base_url: str | None = None
    model: str | None = None

    def __post_init__(self) -> None:
        served = ("base_url", "model") if self.backend == "openai" else ()
        for name in ("model_id", "backend", *served):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if self.adapter_path is not None and (
            not isinstance(self.adapter_path, str) or not self.adapter_path.strip()
        ):
            raise ValueError("adapter_path must be a nonempty string when provided")
        if not isinstance(self.device, str) or not re.fullmatch(
            r"auto|cpu|mps|cuda(?::[0-9]+)?", self.device
        ):
            raise ValueError("device must be auto, cpu, mps, cuda, or cuda:N")
        if self.dtype not in ("auto", "bfloat16", "float32"):
            raise ValueError("dtype must be auto, bfloat16, or float32")
        if self.revision is not None and (
            not isinstance(self.revision, str) or not self.revision.strip()
        ):
            raise ValueError("revision must be a nonempty string when provided")
        if self.attn_implementation not in (None, "sdpa", "eager"):
            raise ValueError("attn_implementation must be sdpa or eager when provided")
        if type(self.local_files_only) is not bool:
            raise ValueError("local_files_only must be a boolean")
        if not isinstance(self.generation, GenerationConfig):
            raise ValueError("generation must be a GenerationConfig")
        if self.max_auto_output_tokens is not None and (
            type(self.max_auto_output_tokens) is not int or self.max_auto_output_tokens <= 0
        ):
            raise ValueError("max_auto_output_tokens must be a positive integer")


def load_model_config(path: str | Path) -> ModelConfig:
    """Load a strict component TOML configuration without accessing any model artifacts.

    Args:
        path: The configuration file with root model settings and an optional generation table.

    Returns:
        Validated checkpoint, runtime, and generation settings.
    """
    with Path(path).open("rb") as stream:
        values = tomllib.load(stream)
    generation = values.pop("generation", {})
    if not isinstance(generation, dict):
        raise ValueError(f"Invalid model configuration {path}: generation must be a table")
    if generation.get("max_new_tokens") == "auto":
        generation["max_new_tokens"] = None
    try:
        return ModelConfig(**values, generation=GenerationConfig(**generation))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid model configuration {path}: {error}") from error
