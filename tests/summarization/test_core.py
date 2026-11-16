from collections.abc import Sequence
from pathlib import Path

import pytest

from ukrscisumm.llm import Message, PromptMeasurement
from ukrscisumm.summarization.budget import BudgetError, BudgetPlanner
from ukrscisumm.summarization.config import (
    SummarizationConfig,
    load_summarization_config,
)
from ukrscisumm.summarization.document import DocumentSection, load_section


class Counter:
    """An explicit test token model with ten tokens of chat overhead."""

    def count_tokens(self, text: str) -> int:
        """Return the synthetic token count used only in offline tests."""
        return len(text)

    def measure_prompt(self, messages: Sequence[Message]) -> PromptMeasurement:
        """Measure the test template without importing a runtime."""
        return PromptMeasurement(
            sum(len(message.content) for message in messages) + 10, 100, "fake"
        )


def test_budget_includes_template_output_and_safety_margin() -> None:
    """Apply both operational caps after reserving output and safety tokens."""
    config = SummarizationConfig(
        max_context_tokens=80, max_input_tokens=60, safety_margin_tokens=5
    )
    planner = BudgetPlanner(Counter(), config)
    budget = planner.measure((Message("user", "x" * 40),), 25)
    assert budget.prompt_tokens == 50
    assert budget.context_limit == 80
    assert budget.is_fitting
    assert not planner.measure((Message("user", "x" * 41),), 25).is_fitting
    with pytest.raises(BudgetError):
        planner.require((Message("user", "x" * 51),), 1)


def test_document_preserves_structure_and_source_offsets(tmp_path: Path) -> None:
    """Reuse the silver page join and global offsets without whitespace normalization."""
    path = tmp_path / "pages.jsonl"
    path.write_text(
        '{"page":1,"text":"Вступ\\n\\nМетод"}\n{"page":2,"text":"Результат 3 %"}\n'
    )
    section = load_section(path, 7, 26, "doc:2", heading_starts=(7,))
    assert section.text == "Метод\nРезультат 3 %"
    assert section.source_start == 7
    assert section.blocks[0].source_pages == (1, 2)
    assert section.lookup(section.blocks[0].id).text == section.text
    assert section.blocks[0].start == 0
    assert section.blocks[0].end == len(section.text)


def test_plain_text_does_not_invent_pdf_provenance() -> None:
    """Expose only local source spans for unannotated text."""
    document = DocumentSection("plain", "Метод\n\nРезультат")
    assert document.source_start is None
    assert all(not block.source_pages for block in document.blocks)
    assert (
        "".join(document.text[block.start : block.end] for block in document.blocks)
        == document.text
    )


@pytest.mark.parametrize("text", ["", " \n\t"])
def test_empty_document_is_rejected(text: str) -> None:
    """Reject empty scientific inputs before model execution."""
    with pytest.raises(ValueError):
        DocumentSection("empty", text)


@pytest.mark.parametrize(
    "options",
    [
        {"chunk_tokens": 0},
        {"overlap_tokens": 8192},
        {"strategy": "other"},
        {"structured_retries": -1},
    ],
)
def test_invalid_configuration_is_rejected(options: dict) -> None:
    """Reject invalid budgets, strategies and termination settings."""
    with pytest.raises(ValueError):
        SummarizationConfig(**options)


def test_toml_configuration_is_strict(tmp_path: Path) -> None:
    """Load component configuration and reject misspelled options."""
    path = tmp_path / "summarization.toml"
    path.write_text('strategy="hierarchical"\nmap_output_tokens=512\n')
    assert load_summarization_config(path).map_output_tokens == 512
    path.write_text("max_tokens=512\n")
    with pytest.raises(ValueError):
        load_summarization_config(path)


def test_missing_context_metadata_cannot_be_replaced_by_character_estimates() -> None:
    """Require a native model capacity rather than assuming an operational cap is safe."""

    class MissingContext(Counter):
        def measure_prompt(self, messages: Sequence[Message]) -> PromptMeasurement:
            """Expose the absence of model context metadata."""
            return PromptMeasurement(10, None, "fake")

    with pytest.raises(BudgetError, match="context"):
        BudgetPlanner(MissingContext(), SummarizationConfig()).require(
            (Message("user", "Текст"),), 100
        )


def test_impossible_output_reservation_is_rejected() -> None:
    """Reject a request even when its source is short if the reserves cannot fit."""
    planner = BudgetPlanner(Counter(), SummarizationConfig(safety_margin_tokens=20))
    with pytest.raises(BudgetError, match="output=100"):
        planner.require((Message("user", "Текст"),), 100)
