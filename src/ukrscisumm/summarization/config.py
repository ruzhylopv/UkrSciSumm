import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ukrscisumm.llm import GenerationConfig

type Strategy = Literal["direct", "hierarchical", "auto"]


@dataclass(frozen=True, slots=True)
class SummarizationConfig:
    """Operational budgets for sequential scientific summarization.

    Attributes:
        strategy: Requested execution strategy.
        max_context_tokens: Operational total context cap, including output and safety reserve.
        max_input_tokens: Maximum formatted prompt size.
        safety_margin_tokens: Context reserved beyond the output budget.
        chunk_tokens: Target raw source tokens per chunk.
        overlap_tokens: Maximum raw overlap tokens between adjacent chunks.
        max_output_tokens: Final response token budget, including its JSON structure.
        map_output_tokens: Scientific extraction token budget per chunk.
        reduce_output_tokens: Intermediate reduction token budget.
        temperature: Shared decoding temperature; zero selects greedy decoding.
        max_reduce_levels: Maximum intermediate reduction rounds.
        structured_retries: Additional attempts after invalid structured output.
    """

    strategy: Strategy = "auto"
    max_context_tokens: int = 16384
    max_input_tokens: int = 12288
    safety_margin_tokens: int = 512
    chunk_tokens: int = 8192
    overlap_tokens: int = 256
    max_output_tokens: int = 1024
    map_output_tokens: int = 2048
    reduce_output_tokens: int = 1536
    temperature: float = 0.0
    max_reduce_levels: int = 5
    structured_retries: int = 1

    def __post_init__(self) -> None:
        if self.strategy not in ("direct", "hierarchical", "auto"):
            raise ValueError("strategy must be direct, hierarchical, or auto")
        positive = (
            "max_context_tokens",
            "max_input_tokens",
            "chunk_tokens",
            "max_output_tokens",
            "map_output_tokens",
            "reduce_output_tokens",
            "max_reduce_levels",
        )
        for name in positive:
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("safety_margin_tokens", "overlap_tokens", "structured_retries"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.overlap_tokens >= self.chunk_tokens:
            raise ValueError("overlap_tokens must be smaller than chunk_tokens")
        GenerationConfig(temperature=self.temperature)


def load_summarization_config(path: str | Path) -> SummarizationConfig:
    """Load strict root-level summarization options from TOML.

    Args:
        path: Component configuration file.

    Returns:
        Validated strategy and operational budgets.
    """
    with Path(path).open("rb") as stream:
        values = tomllib.load(stream)
    try:
        return SummarizationConfig(**values)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid summarization configuration {path}: {error}"
        ) from error
