import gc
import json
import weakref
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest

import ukrscisumm.summarization.chunking as chunking
from ukrscisumm.llm import Message, PromptMeasurement
from ukrscisumm.summarization.budget import BudgetError
from ukrscisumm.summarization.chunking import split_section
from ukrscisumm.summarization.config import SummarizationConfig
from ukrscisumm.summarization.document import DocumentSection
from ukrscisumm.summarization.notes import (
    Evidence,
    ScientificNotes,
    combine_notes,
    parse_notes,
)


class Counter:
    """A character-token test model, never used as a real inference estimate."""

    def count_tokens(self, text: str) -> int:
        """Count synthetic test tokens."""
        return len(text)

    def encode_text(self, text: str) -> list[int]:
        """Encode the synthetic character-token vocabulary."""
        return list(map(ord, text))

    def decode_tokens(self, tokens: Sequence[int]) -> str:
        """Decode the synthetic vocabulary without changing the source."""
        return "".join(map(chr, tokens))

    def measure_prompt(self, messages: Sequence[Message]) -> PromptMeasurement:
        """Return the synthetic native prompt measurement."""
        return PromptMeasurement(
            sum(len(message.content) for message in messages), 10000, "fake"
        )


class ByteCounter(Counter):
    """A strict UTF-8 byte vocabulary exposing partial-character decode failures."""

    def count_tokens(self, text: str) -> int:
        """Count the fixture's byte tokens rather than characters."""
        return len(text.encode())

    def encode_text(self, text: str) -> list[int]:
        """Encode the fixture's native byte vocabulary."""
        return list(text.encode())

    def decode_tokens(self, tokens: Sequence[int]) -> str:
        """Reject token slices that cut a UTF-8 code point."""
        return bytes(tokens).decode()


def test_undecodable_optional_overlap_is_omitted() -> None:
    """Keep lossless source chunks when only optional neighboring context cannot decode."""
    section = DocumentSection("s", "я" * 6)
    chunks = split_section(
        section,
        ByteCounter(),
        SummarizationConfig(chunk_tokens=5, overlap_tokens=1),
        lambda chunk: True,
    )
    assert "".join(chunk.text for chunk in chunks) == section.text
    assert all(chunk.overlap_tokens == 0 for chunk in chunks)


def test_undecodable_source_split_reports_a_budget_error() -> None:
    """Report mandatory source decoding failure through the summarization error boundary."""
    with pytest.raises(BudgetError, match="lossless|decod") as error:
        split_section(
            DocumentSection("s", "я" * 6),
            ByteCounter(),
            SummarizationConfig(chunk_tokens=3, overlap_tokens=0),
            lambda chunk: True,
        )
    assert isinstance(error.value.__cause__, UnicodeError)


@pytest.mark.parametrize("overlap", [0, 3])
def test_library_caches_do_not_keep_the_backend_alive(overlap: int) -> None:
    """Release native counters so library caches cannot retain a loaded model."""
    counter = Counter()
    reference = weakref.ref(counter)
    split_section(
        DocumentSection("s", "Метод.\n\nРезультат.\n\nВисновок."),
        counter,
        SummarizationConfig(chunk_tokens=12, overlap_tokens=overlap),
        lambda chunk: True,
    )
    del counter
    gc.collect()
    assert reference() is None


def test_chunking_needs_only_the_public_chunker_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep lossless chunking working when only the public library entry point is exposed."""
    recursive_chunker = chunking.RecursiveChunker
    monkeypatch.setattr(
        chunking,
        "RecursiveChunker",
        lambda **options: SimpleNamespace(chunk=recursive_chunker(**options).chunk),
    )
    text = "Метод.\n\nРезультат.\n\nВисновок."
    chunks = split_section(
        DocumentSection("s", text),
        Counter(),
        SummarizationConfig(chunk_tokens=12, overlap_tokens=0),
        lambda chunk: True,
    )
    assert "".join(chunk.text for chunk in chunks) == text
    assert all(chunk.token_count <= 12 for chunk in chunks)


@pytest.mark.parametrize("overlap", [0, 2])
def test_repeated_chunking_keeps_each_documents_positions(overlap: int) -> None:
    """Keep cached tokenization separate from each document's text and provenance."""
    counter = Counter()
    documents = (
        DocumentSection("a", "аааа\n\nбббб\n\nвввв", 0, (0, 10, 20)),
        DocumentSection("b", "1111\n\n2222\n\n3333", 100, (0, 110, 120)),
        DocumentSection("c", "аааа\n\nбббб\n\nвввв", 200, (0, 210, 220)),
    )
    for document in documents:
        chunks = split_section(
            document,
            counter,
            SummarizationConfig(chunk_tokens=10, overlap_tokens=overlap),
            lambda chunk: len(chunk.text) <= 8,
        )
        covered = 0
        for chunk in chunks:
            assert chunk.start <= covered < chunk.end
            assert chunk.text == document.text[chunk.start : chunk.end]
            assert chunk.token_count <= 8
            assert chunk.overlap_tokens <= overlap
            assert chunk.source_ids == tuple(
                block.id for block in document.blocks_for(chunk.start, chunk.end)
            )
            assert chunk.source_pages == document.pages_for(chunk.start, chunk.end)
            covered = chunk.end
        assert covered == len(document.text)


@pytest.mark.parametrize(
    "category",
    [
        "objectives",
        "methods",
        "claims",
        "results",
        "quantitative_evidence",
        "limitations",
    ],
)
def test_every_nested_evidence_reference_is_validated(category: str) -> None:
    """Reject an unknown nested reference even when other evidence references are valid."""
    payload = {
        "summary": "Похибка 3 %.",
        **{
            name: []
            for name in (
                "objectives",
                "methods",
                "claims",
                "results",
                "quantitative_evidence",
                "limitations",
            )
        },
        category: [
            {"text": "Відомий факт.", "source_ids": ["s:known"]},
            {"text": "Непідтверджений факт.", "source_ids": ["s:known", "s:unknown"]},
        ],
    }
    with pytest.raises(ValueError, match="unknown source"):
        parse_notes(json.dumps(payload), ("s:known", "s:omitted"))


def test_notes_reference_only_retained_evidence() -> None:
    """Derive aggregate provenance from retained claims without adding omitted inputs."""
    payload = {
        "summary": "Похибка 3 %.",
        "objectives": [],
        "methods": [],
        "claims": [{"text": "Запропоновано метод.", "source_ids": ["s:method"]}],
        "results": [],
        "quantitative_evidence": [{"text": "Похибка 3 %.", "source_ids": ["s:result"]}],
        "limitations": [],
    }
    parsed = parse_notes(json.dumps(payload), ("s:method", "s:result", "s:omitted"))
    assert parsed.source_ids == ("s:method", "s:result")
    assert parsed.claims[0].source_ids == ("s:method",)
    assert parsed.quantitative_evidence[0].source_ids == ("s:result",)


def test_chunking_preserves_every_character_and_paragraph_boundaries() -> None:
    """Cover the complete source without loss or normalization."""
    section = DocumentSection("s", "Метод А.\n\nМетод Б.\n\nРезультат 3 %.")
    config = SummarizationConfig(chunk_tokens=20, overlap_tokens=0)
    chunks = split_section(section, Counter(), config, lambda chunk: True)
    assert "".join(chunk.text for chunk in chunks) == section.text
    assert all(chunk.token_count <= 20 for chunk in chunks)
    assert chunks[0].end in {block.end for block in section.blocks}


def test_oversized_scientific_sentence_uses_bounded_fallback() -> None:
    """Split an otherwise indivisible source without dropping formulas or characters."""
    section = DocumentSection("s", "αβγ=3" * 30)
    chunks = split_section(
        section,
        Counter(),
        SummarizationConfig(chunk_tokens=31, overlap_tokens=0),
        lambda chunk: len(chunk.text) <= 27,
    )
    assert "".join(chunk.text for chunk in chunks) == section.text
    assert all(len(chunk.text) <= 27 for chunk in chunks)
    assert any(chunk.split_kind == "recursive" for chunk in chunks)


def test_indivisible_source_keeps_bounded_neighbor_context() -> None:
    """Retain token-bounded overlap when no paragraph or sentence boundary is available."""
    section = DocumentSection("s", "αβγδ=" * 100)
    chunks = split_section(
        section,
        Counter(),
        SummarizationConfig(chunk_tokens=50, overlap_tokens=10),
        lambda chunk: True,
    )
    assert all(0 < chunk.overlap_tokens <= 10 for chunk in chunks[1:])
    assert all(left.end < right.end for left, right in zip(chunks, chunks[1:]))
    assert {
        position for chunk in chunks for position in range(chunk.start, chunk.end)
    } == set(range(len(section.text)))


def test_overlap_reuses_source_ids_and_keeps_offsets() -> None:
    """Preserve overlap as shared evidence rather than new source findings."""
    section = DocumentSection("s", "ааа\n\nббб\n\nввв\n\nггг\n\nддд")
    chunks = split_section(
        section,
        Counter(),
        SummarizationConfig(chunk_tokens=12, overlap_tokens=5),
        lambda chunk: True,
    )
    covered = set()
    for chunk in chunks:
        assert section.text[chunk.start : chunk.end] == chunk.text
        assert chunk.overlap_tokens <= 5
        covered.update(range(chunk.start, chunk.end))
    assert covered == set(range(len(section.text)))
    assert len(chunks) < len(section.text)
    assert any(chunk.overlap_tokens > 0 for chunk in chunks[1:])
    assert set(chunks[0].source_ids) & set(chunks[1].source_ids)


@pytest.mark.parametrize("text", [("АБВ" * 20 + "\n\n") * 800, "я" * 50000])
def test_chunk_search_does_not_repeatedly_tokenize_the_remaining_document(
    text: str,
) -> None:
    """Bound counting work for paragraphs and an oversized unbroken source."""

    class CountingSpy(Counter):
        def __init__(self) -> None:
            self.characters_counted = 0

        def count_tokens(self, text: str) -> int:
            """Track synthetic tokenizer work without making performance claims for a GPU."""
            self.characters_counted += len(text)
            return len(text)

    counter = CountingSpy()
    chunks = split_section(
        DocumentSection("s", text),
        counter,
        SummarizationConfig(chunk_tokens=256, overlap_tokens=0),
        lambda chunk: True,
    )
    assert "".join(chunk.text for chunk in chunks) == text
    assert counter.characters_counted < 30 * len(text)


def test_notes_require_known_evidence_and_exact_schema() -> None:
    """Validate generated notes without treating valid citations as factual proof."""
    payload: dict[str, Any] = dict(
        summary="Похибка становить 3 %.",
        objectives=[],
        methods=[],
        claims=[dict(text="Похибка 3 %.", source_ids=["s:b0"])],
        results=[],
        quantitative_evidence=[],
        limitations=[],
    )
    notes = parse_notes(json.dumps(payload), ("s:b0",))
    assert notes.claims[0].source_ids == ("s:b0",)
    payload["claims"][0]["source_ids"] = ["invented"]
    with pytest.raises(ValueError, match="source"):
        parse_notes(json.dumps(payload), ("s:b0",))
    payload["extra"] = "unsupported"
    with pytest.raises(ValueError):
        parse_notes(json.dumps(payload), ("s:b0",))


@pytest.mark.parametrize(
    "text", ["", "not json", "{}", "[]", '{"summary":"x","summary":"y"}']
)
def test_invalid_notes_are_rejected(text: str) -> None:
    """Fail explicitly on malformed or incomplete intermediate output."""
    with pytest.raises(ValueError):
        parse_notes(text, ("s:b0",))


def test_chunk_pages_follow_original_page_starts() -> None:
    """Use source offsets rather than estimating pages from chunk length."""
    section = DocumentSection(
        "s", "аааа\n\nбббб\n\nвввв", source_start=100, page_starts=(0, 110, 120)
    )
    chunks = split_section(
        section,
        Counter(),
        SummarizationConfig(chunk_tokens=10, overlap_tokens=0),
        lambda chunk: True,
    )
    assert chunks[0].source_pages == (1,)
    assert chunks[1].source_pages == (1, 2)


def test_supplied_subsection_boundaries_are_preferred() -> None:
    """Keep a following subsection together when the current chunk would cut into it."""
    first = "1.1 Метод\n\nОпис методу.\n\n"
    section = DocumentSection(
        "s",
        first + "1.2 Дослід\n\nУмови досліду.\n\nРезультат.",
        heading_starts=(0, len(first)),
    )
    chunks = split_section(
        section,
        Counter(),
        SummarizationConfig(chunk_tokens=40, overlap_tokens=0),
        lambda chunk: True,
    )
    assert chunks[0].end == len(first)
    assert chunks[1].text.startswith("1.2 Дослід")


def test_chunker_rejects_changed_library_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject library output that cannot preserve exact source positions."""
    from chonkie import Chunk, RecursiveChunker

    monkeypatch.setattr(
        RecursiveChunker,
        "chunk",
        lambda self, text: [
            Chunk(text="змінено", start_index=0, end_index=len(text), token_count=7)
        ],
    )
    with pytest.raises(BudgetError, match="source|offset|lossless"):
        split_section(
            DocumentSection("s", "Оригінал."),
            Counter(),
            SummarizationConfig(overlap_tokens=0),
            lambda chunk: True,
        )


def test_chunker_rejects_a_library_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject incomplete interval coverage even when each substring is correct."""
    from chonkie import Chunk, RecursiveChunker

    monkeypatch.setattr(
        RecursiveChunker,
        "chunk",
        lambda self, text: [
            Chunk(
                text=text[1:],
                start_index=1,
                end_index=len(text),
                token_count=len(text) - 1,
            )
        ],
    )
    with pytest.raises(BudgetError, match="coverage|offset"):
        split_section(
            DocumentSection("s", "Оригінал."),
            Counter(),
            SummarizationConfig(overlap_tokens=0),
            lambda chunk: True,
        )


def test_impossible_map_budget_fails_without_looping() -> None:
    """Bound library refinement when even the smallest candidate cannot fit."""
    with pytest.raises(BudgetError, match="Cannot fit"):
        split_section(
            DocumentSection("s", "Текст."),
            Counter(),
            SummarizationConfig(chunk_tokens=20, overlap_tokens=0),
            lambda chunk: False,
        )


@pytest.mark.parametrize("overlap", [0, 3])
def test_pdf_text_keeps_unicode_whitespace_and_unmarked_equations(overlap: int) -> None:
    """Preserve extracted symbols and positions without assuming TeX delimiters."""
    text = "  1. Метод\r\n\r\nE = mc²\n\nде m — маса, кг.\t \n\nПохибка ε ≤ 3 %.\n"
    section = DocumentSection("s", text, source_start=100, page_starts=(0, 121))
    chunks = split_section(
        section,
        Counter(),
        SummarizationConfig(chunk_tokens=24, overlap_tokens=overlap),
        lambda chunk: len(chunk.text) <= 24,
    )
    covered = 0
    for chunk in chunks:
        assert chunk.start <= covered < chunk.end
        assert chunk.text == text[chunk.start : chunk.end]
        assert chunk.source_pages == section.pages_for(chunk.start, chunk.end)
        assert chunk.source_ids == tuple(
            block.id for block in section.blocks_for(chunk.start, chunk.end)
        )
        covered = chunk.end
    assert covered == len(text)


@pytest.mark.parametrize(
    "changed", ["missing", "extra", "no_sources", "empty_summary", "empty_evidence"]
)
def test_notes_schema_rejects_malformed_fields(changed: str) -> None:
    """Check required fields, unsupported keys and unusable scientific observations."""
    payload: dict[str, Any] = dict(
        summary="Виклад.",
        objectives=[],
        methods=[],
        claims=[dict(text="Факт.", source_ids=["s:b0"])],
        results=[],
        quantitative_evidence=[],
        limitations=[],
    )
    if changed == "missing":
        del payload["methods"]
    elif changed == "extra":
        payload["invented"] = []
    elif changed == "no_sources":
        payload["claims"][0]["source_ids"] = []
    elif changed == "empty_summary":
        payload["summary"] = " "
    else:
        payload["claims"][0]["text"] = ""
    with pytest.raises(ValueError):
        parse_notes(json.dumps(payload), ("s:b0",))


def test_exact_deduplication_retains_distinct_quantitative_findings() -> None:
    """Merge identical observations' locators without merging different numbers or limits."""
    first = ScientificNotes("Виклад.", results=(Evidence("Похибка 3 %.", ("a",)),))
    second = ScientificNotes(
        "Виклад.",
        results=(Evidence("Похибка 3 %.", ("b",)), Evidence("Похибка 4 %.", ("c",))),
        limitations=(Evidence("Результат лише для вибірки А.", ("a",)),),
    )
    combined = combine_notes((first, second))
    assert combined["results"] == [
        {"text": "Похибка 3 %.", "source_ids": ("a", "b")},
        {"text": "Похибка 4 %.", "source_ids": ("c",)},
    ]
    assert combined["limitations"]
