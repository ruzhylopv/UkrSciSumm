import json
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import pytest

from ukrscisumm.llm import (
    GenerationConfig,
    GenerationResult,
    Message,
    PromptMeasurement,
    RuntimeInfo,
)
from ukrscisumm.summarization import (
    DocumentSection,
    SummarizationConfig,
    SummarizationError,
    create_summarizer,
)

CATEGORIES = (
    "objectives",
    "methods",
    "claims",
    "results",
    "quantitative_evidence",
    "limitations",
)


class FakeLLM:
    """A deterministic test backend, without model-quality claims."""

    def __init__(self, mode: str = "normal") -> None:
        self.mode = mode
        self.requests: list[tuple[Sequence[Message], GenerationConfig]] = []
        self.load_calls = 0

    def load(self) -> RuntimeInfo:
        """Record any unexpected initialization by orchestration."""
        self.load_calls += 1
        return RuntimeInfo("fake", "cpu", "float32", "test-revision")

    def count_tokens(self, text: str) -> int:
        """Count synthetic character tokens only for test planning."""
        return len(text)

    def encode_text(self, text: str) -> list[int]:
        """Encode synthetic test tokens without external artifacts."""
        return list(map(ord, text))

    def decode_tokens(self, tokens: Sequence[int]) -> str:
        """Decode synthetic test tokens without normalization."""
        return "".join(map(chr, tokens))

    def measure_prompt(self, messages: Sequence[Message]) -> PromptMeasurement:
        """Include a fixed native chat overhead in the test counter."""
        return PromptMeasurement(
            sum(len(message.content) for message in messages) + 17,
            8192,
            "fake",
            "test-revision",
        )

    def generate(
        self, messages: Sequence[Message], config: GenerationConfig | None = None
    ) -> GenerationResult:
        """Return controlled schema fixtures for each stage."""
        if config is None:
            raise ValueError("Tests require explicit generation settings")
        self.requests.append((messages, config))
        request = json.loads(messages[-1].content)
        data, stage = request["data"], request["stage"]
        if self.mode == "invalid" or self.mode == "retry" and len(self.requests) == 1:
            return GenerationResult("broken", "fake")
        if stage in ("direct", "map"):
            sources = [fragment["source_id"] for fragment in data["fragments"]]
        else:
            sources = list(
                dict.fromkeys(
                    source
                    for name in CATEGORIES
                    for item in data[name]
                    for source in item["source_ids"]
                )
            )
        result: dict[str, Any] = {
            "summary": "Похибка становить 3 %.",
            **{name: [] for name in CATEGORIES},
        }
        result["claims"] = [
            {"text": "Похибка 3 % за наведених умов.", "source_ids": sources}
        ]
        if self.mode in ("verbose", "stalled", "subset", "unknown_source"):
            result["summary"] = "Науковий опис. " * (20 if stage == "map" else 12)
            result["claims"][0]["text"] = sources[0] + " Метод і результат. " * (
                35 if stage == "map" else 18
            )
        if stage == "reduce" and self.mode in ("subset", "unknown_source"):
            retained = sources[:1] if self.mode == "subset" else ["invented-source"]
            result["claims"][0]["source_ids"] = retained
            result["quantitative_evidence"] = [
                {"text": "Похибка 3 %.", "source_ids": retained}
            ]
        if self.mode == "stalled" and stage == "reduce":
            result = {
                "summary": " ".join(data["summaries"]),
                **{name: data[name] for name in CATEGORIES},
            }
        return GenerationResult(json.dumps(result, ensure_ascii=False), "fake")


def settings(**overrides: Any) -> SummarizationConfig:
    """Build small explicit test budgets rather than using real model limits."""
    return replace(
        SummarizationConfig(
            max_context_tokens=4096,
            max_input_tokens=3500,
            safety_margin_tokens=32,
            chunk_tokens=400,
            overlap_tokens=20,
            max_output_tokens=256,
            map_output_tokens=512,
            reduce_output_tokens=256,
        ),
        **overrides,
    )


def test_direct_and_auto_use_one_generation_without_loading() -> None:
    """Keep direct inference a single request through the existing LLM contract."""
    for strategy in ("direct", "auto"):
        llm = FakeLLM()
        summarizer = create_summarizer(llm, config=settings(strategy=strategy))
        result = summarizer.summarize(
            DocumentSection("section", "Похибка методу становить 3 %.")
        )
        assert result.strategy == "direct"
        assert result.text == "Похибка становить 3 %."
        assert len(llm.requests) == 1
        assert llm.load_calls == 0
        assert result.input_tokens is None and result.output_tokens is None
        assert result.source_references
        assert result.document.lookup(result.source_references[0]).text.endswith("3 %.")
        assert result.to_dict()["prompt_version"] == result.prompt_version


def test_auto_routes_large_sections_to_hierarchical() -> None:
    """Map large source sections and synthesize through the same output contract."""
    llm = FakeLLM()
    document = DocumentSection(
        "section", ("Експериментальний результат 3 %. " * 8 + "\n\n") * 20
    )
    result = create_summarizer(llm, config=settings()).summarize(document)
    assert result.strategy == "hierarchical"
    assert len(result.chunks) > 1
    assert all(step.budget.is_fitting for step in result.steps)
    assert result.llm_calls == len(llm.requests)
    assert {step.request_id for step in result.steps if step.stage == "map"} == {
        chunk.id for chunk in result.chunks
    }
    assert all(
        set(step.notes.source_ids) <= set(block.id for block in document.blocks)
        for step in result.steps
        if step.notes
    )


def test_forced_direct_fails_instead_of_switching() -> None:
    """Reject oversized direct baselines without making model calls."""
    llm = FakeLLM()
    with pytest.raises(SummarizationError, match="fit"):
        create_summarizer(llm, config=settings(strategy="direct")).summarize("А" * 6000)
    assert not llm.requests


def test_forced_hierarchical_preserves_shared_objective() -> None:
    """Run map and synthesis even when a direct request could fit."""
    llm = FakeLLM()
    result = create_summarizer(llm, config=settings(strategy="hierarchical")).summarize(
        "Результат 3 %."
    )
    assert [step.stage for step in result.steps] == ["map", "final"]
    assert llm.requests[0][0][0] == llm.requests[-1][0][0]


@pytest.mark.parametrize("mode", ["verbose", "subset"])
def test_multiple_reduction_levels_and_evidence_lineage(mode: str) -> None:
    """Reduce oversized intermediate notes until the final measured request fits."""
    llm = FakeLLM(mode)
    document = DocumentSection(
        "section",
        "\n\n".join(f"Метод {index}. " + "Умова досліду. " * 20 for index in range(50)),
    )
    result = create_summarizer(llm, config=settings(strategy="hierarchical")).summarize(
        document
    )
    assert result.reduction_levels >= 2
    assert all(step.budget.is_fitting for step in result.steps)
    original = {block.id for block in document.blocks}
    retained = set(result.source_references)
    if mode == "verbose":
        assert retained == original
    else:
        assert retained < original
        assert any(
            step.stage == "reduce"
            and step.notes is not None
            and set(step.notes.source_ids) < set(step.source_ids)
            for step in result.steps
        )
    for step in result.steps:
        assert step.notes is not None
        assert set(step.notes.source_ids) <= set(step.source_ids)
        if step.stage in ("reduce", "final"):
            previous_level = step.level - 1 if step.stage == "reduce" else step.level
            previous_stage = "map" if previous_level == 0 else "reduce"
            previous = {
                source
                for earlier in result.steps
                if earlier.notes is not None
                and earlier.level == previous_level
                and earlier.stage == previous_stage
                for source in earlier.notes.source_ids
            }
            assert set(step.source_ids) <= previous
    for source in result.source_references:
        assert result.document.lookup(source).text


def test_reduce_rejects_unknown_source_references() -> None:
    """Reject fabricated reducer evidence through the public summarizer API."""
    document = DocumentSection(
        "section",
        "\n\n".join(f"Метод {index}. " + "Умова досліду. " * 20 for index in range(20)),
    )
    with pytest.raises(SummarizationError, match="unknown source") as error:
        create_summarizer(
            FakeLLM("unknown_source"),
            config=settings(strategy="hierarchical", structured_retries=0),
        ).summarize(document)
    rejected = error.value.steps[-1]
    assert rejected.stage == "reduce"
    assert rejected.notes is None
    assert "invented-source" not in rejected.source_ids


def test_structured_retries_are_bounded_and_counted() -> None:
    """Record invalid attempts and validate corrected requests with their full overhead."""
    llm = FakeLLM("retry")
    result = create_summarizer(llm, config=settings()).summarize("Результат 3 %.")
    assert result.llm_calls == 2
    assert result.steps[0].validation_error
    assert result.steps[1].budget.prompt_tokens > result.steps[0].budget.prompt_tokens
    llm = FakeLLM("invalid")
    with pytest.raises(SummarizationError) as caught:
        create_summarizer(llm, config=settings()).summarize("Результат 3 %.")
    assert len(llm.requests) == 2
    assert len(caught.value.steps) == 2


def test_wrong_tokenizer_model_fails_without_structured_retry() -> None:
    """Treat mismatched inference metadata as configuration failure rather than invalid JSON."""

    class WrongModel(FakeLLM):
        def generate(
            self, messages: Sequence[Message], config: GenerationConfig | None = None
        ) -> GenerationResult:
            """Return a conflicting model identity from a controlled backend."""
            return replace(super().generate(messages, config), model_id="other-model")

    llm = WrongModel()
    with pytest.raises(SummarizationError, match="identifiers differ"):
        create_summarizer(llm, config=settings()).summarize("Результат 3 %.")
    assert len(llm.requests) == 1


def test_reduction_depth_limit_is_enforced() -> None:
    """Bound recursive compression even when each round makes some progress."""
    llm = FakeLLM("verbose")
    document = DocumentSection(
        "s", "\n\n".join(f"Метод {index}. " + "Умова. " * 40 for index in range(50))
    )
    with pytest.raises(SummarizationError, match="after 1 reduction levels") as caught:
        create_summarizer(
            llm, config=settings(strategy="hierarchical", max_reduce_levels=1)
        ).summarize(document)
    assert caught.value.steps
    assert max(step.level for step in caught.value.steps) == 1


def test_noncompressing_reducer_terminates() -> None:
    """Fail explicitly when intermediate outputs cannot converge toward a fitting request."""
    llm = FakeLLM("stalled")
    document = DocumentSection(
        "s", "\n\n".join(f"Метод {index}. " + "Умова. " * 40 for index in range(20))
    )
    with pytest.raises(SummarizationError, match="no progress"):
        create_summarizer(llm, config=settings(strategy="hierarchical")).summarize(
            document
        )
    assert len(llm.requests) < 100


def test_result_serialization_omits_source_text() -> None:
    """Record source hashes and spans without duplicating dissertation text in run metadata."""
    document = DocumentSection("s", "Унікальний вихідний текст дисертації.")
    result = create_summarizer(FakeLLM(), config=settings()).summarize(document)
    encoded = json.dumps(result.to_dict(), ensure_ascii=False)
    assert document.text not in encoded
    assert result.to_dict()["document_sha256"]
