import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from hashlib import sha256

from ukrscisumm.llm import GenerationConfig, LLMBackend, Message, TokenCounter
from ukrscisumm.summarization.api import (
    GenerationStep,
    SummarizationError,
    SummarizationResult,
)
from ukrscisumm.summarization.budget import BudgetError, BudgetPlanner, TokenBudget
from ukrscisumm.summarization.chunking import Chunk, split_section
from ukrscisumm.summarization.config import SummarizationConfig
from ukrscisumm.summarization.document import DocumentSection
from ukrscisumm.summarization.notes import ScientificNotes, parse_notes
from ukrscisumm.summarization.prompts import (
    PROMPT_VERSION,
    build_messages,
    map_messages,
    notes_messages,
    retry_feedback,
    source_fragments,
)

logger = logging.getLogger(__name__)


@dataclass
class _Execution:
    planner: BudgetPlanner
    steps: list[GenerationStep] = field(default_factory=list)


def _sources(notes: Sequence[ScientificNotes]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(source for note in notes for source in note.source_ids))


class ScientificSummarizer:
    """Sequential scientific summarization through an already prepared inference backend.

    Args:
        llm: Backend whose model lifecycle remains controlled by the caller.
        counter: Model-compatible native prompt and text counter.
        config: Requested strategy and operational limits.
    """

    def __init__(
        self, llm: LLMBackend, counter: TokenCounter, config: SummarizationConfig
    ) -> None:
        self._llm = llm
        self._counter = counter
        self._config = config

    def _generate(
        self,
        messages: Sequence[Message],
        stage: str,
        level: int,
        output_tokens: int,
        source_ids: tuple[str, ...],
        initial_budget: TokenBudget,
        request_id: str,
    ) -> tuple[ScientificNotes, tuple[GenerationStep, ...]]:
        attempts: list[GenerationStep] = []
        base_messages = tuple(messages)
        planner = BudgetPlanner(self._counter, self._config)
        generation = GenerationConfig(
            max_new_tokens=output_tokens, temperature=self._config.temperature
        )
        budget = initial_budget
        for attempt in range(1, self._config.structured_retries + 2):
            logger.info(
                "Summarization stage=%s level=%d attempt=%d prompt_tokens=%d output_budget=%d",
                stage,
                level,
                attempt,
                budget.prompt_tokens,
                output_tokens,
            )
            try:
                response = self._llm.generate(messages, generation)
            except Exception as error:
                attempts.append(
                    GenerationStep(
                        stage,
                        request_id,
                        level,
                        attempt,
                        source_ids,
                        budget,
                        generation,
                        None,
                        None,
                        str(error),
                    )
                )
                raise SummarizationError(
                    f"{stage} generation failed: {error}", tuple(attempts)
                ) from error
            can_retry = False
            try:
                if response.model_id != budget.model_id:
                    raise ValueError(
                        "Tokenizer and generation model identifiers differ"
                    )
                if (
                    response.input_tokens is not None
                    and response.input_tokens != budget.prompt_tokens
                ):
                    raise ValueError(
                        "Native prompt measurement differs from backend-reported input tokens"
                    )
                if (
                    response.output_tokens is not None
                    and response.output_tokens > output_tokens
                ):
                    raise ValueError(
                        "Backend exceeded the reserved output token budget"
                    )
                can_retry = True
                notes = parse_notes(response.text, source_ids)
            except ValueError as error:
                attempts.append(
                    GenerationStep(
                        stage,
                        request_id,
                        level,
                        attempt,
                        source_ids,
                        budget,
                        generation,
                        response,
                        None,
                        str(error),
                    )
                )
                if not can_retry or attempt > self._config.structured_retries:
                    raise SummarizationError(
                        f"{stage} output validation failed after {attempt} attempts: {error}",
                        tuple(attempts),
                    ) from error
                payload = json.loads(base_messages[-1].content)
                payload["validation_feedback"] = retry_feedback(str(error))
                messages = (
                    *base_messages[:-1],
                    Message("user", json.dumps(payload, ensure_ascii=False)),
                )
                try:
                    budget = planner.require(messages, output_tokens)
                except BudgetError as budget_error:
                    raise SummarizationError(
                        f"Retry cannot fit: {budget_error}", tuple(attempts)
                    ) from budget_error
            else:
                attempts.append(
                    GenerationStep(
                        stage,
                        request_id,
                        level,
                        attempt,
                        source_ids,
                        budget,
                        generation,
                        response,
                        notes,
                    )
                )
                return notes, tuple(attempts)
        raise RuntimeError("Unreachable structured generation state")

    def _invoke(
        self,
        execution: _Execution,
        stage: str,
        level: int,
        messages: Sequence[Message],
        output: int,
        sources: tuple[str, ...],
        request_id: str,
    ) -> ScientificNotes:
        budget = execution.planner.require(messages, output)
        try:
            notes, attempts = self._generate(
                messages, stage, level, output, sources, budget, request_id
            )
        except SummarizationError as error:
            raise SummarizationError(
                str(error), (*execution.steps, *error.steps)
            ) from error
        execution.steps.extend(attempts)
        return notes

    def _can_fit_map(
        self, document: DocumentSection, planner: BudgetPlanner, chunk: Chunk
    ) -> bool:
        return planner.measure(
            map_messages(document, chunk), self._config.map_output_tokens
        ).is_fitting

    def _hierarchical(
        self,
        document: DocumentSection,
        execution: _Execution,
    ) -> tuple[ScientificNotes, tuple[Chunk, ...]]:
        planner = execution.planner
        chunks = split_section(
            document,
            self._counter,
            self._config,
            partial(self._can_fit_map, document, planner),
        )
        logger.info("Summarization strategy=hierarchical chunks=%d", len(chunks))
        current = tuple(
            self._invoke(
                execution,
                "map",
                0,
                map_messages(document, chunk),
                self._config.map_output_tokens,
                chunk.source_ids,
                chunk.id,
            )
            for chunk in chunks
        )
        for level in range(self._config.max_reduce_levels + 1):
            final_messages = notes_messages("final", current)
            before = planner.measure(final_messages, self._config.max_output_tokens)
            if before.is_fitting:
                return (
                    self._invoke(
                        execution,
                        "final",
                        level,
                        final_messages,
                        self._config.max_output_tokens,
                        _sources(current),
                        f"{document.id}:final",
                    ),
                    chunks,
                )
            if level == self._config.max_reduce_levels:
                raise BudgetError(
                    f"Final synthesis still does not fit after {level} reduction levels: "
                    f"prompt={before.prompt_tokens}, context={before.context_limit}"
                )
            groups: list[tuple[ScientificNotes, ...]] = []
            group: tuple[ScientificNotes, ...] = ()
            for note in current:
                candidate = (*group, note)
                if not planner.measure(
                    notes_messages("reduce", candidate),
                    self._config.reduce_output_tokens,
                ).is_fitting:
                    if not group:
                        raise BudgetError(
                            f"Intermediate note cannot fit a reduce request at level {level + 1}"
                        )
                    groups.append(group)
                    group = (note,)
                    planner.require(
                        notes_messages("reduce", group),
                        self._config.reduce_output_tokens,
                    )
                else:
                    group = candidate
            if group:
                groups.append(group)
            reduced = tuple(
                self._invoke(
                    execution,
                    "reduce",
                    level + 1,
                    notes_messages("reduce", group),
                    self._config.reduce_output_tokens,
                    _sources(group),
                    f"{document.id}:reduce:{level + 1}:{index}",
                )
                for index, group in enumerate(groups, 1)
            )
            after = planner.measure(
                notes_messages("final", reduced), self._config.max_output_tokens
            )
            if after.prompt_tokens >= before.prompt_tokens:
                raise BudgetError(
                    f"Reduction made no progress at level {level + 1}: "
                    f"prompt tokens {before.prompt_tokens} -> {after.prompt_tokens}"
                )
            current = reduced
        raise RuntimeError("Unreachable reduction state")

    def summarize(self, document: DocumentSection | str) -> SummarizationResult:
        """Summarize one section with measured direct or bounded hierarchical inference.

        Select direct only if its complete request fits. Hierarchical calls extract
        source-linked notes and reduce fitting groups until final synthesis fits.
        Every request and retry uses the same planner; no model initialization occurs.

        Args:
            document: An extracted section, or plain text with only local source locators.

        Returns:
            Final notes, source lookup and complete per-invocation diagnostics.
        """
        section = (
            DocumentSection(
                f"section:{sha256(document.encode()).hexdigest()[:12]}", document
            )
            if isinstance(document, str)
            else document
        )
        planner = BudgetPlanner(self._counter, self._config)
        execution = _Execution(planner)
        try:
            strategy = self._config.strategy
            chunks: tuple[Chunk, ...] = ()
            if strategy != "hierarchical":
                messages = build_messages(
                    "direct",
                    {"document_id": section.id, "fragments": source_fragments(section)},
                )
                if planner.measure(messages, self._config.max_output_tokens).is_fitting:
                    strategy = "direct"
                    notes = self._invoke(
                        execution,
                        "direct",
                        0,
                        messages,
                        self._config.max_output_tokens,
                        tuple(block.id for block in section.blocks),
                        f"{section.id}:direct",
                    )
                elif strategy == "direct":
                    planner.require(messages, self._config.max_output_tokens)
                else:
                    strategy = "hierarchical"
            if strategy == "hierarchical":
                notes, chunks = self._hierarchical(section, execution)
        except BudgetError as error:
            raise SummarizationError(str(error), tuple(execution.steps)) from error
        return SummarizationResult(
            notes,
            strategy,
            section,
            self._config,
            chunks,
            tuple(execution.steps),
            PROMPT_VERSION,
        )


def create_summarizer(
    llm: LLMBackend,
    config: SummarizationConfig | None = None,
    counter: TokenCounter | None = None,
) -> ScientificSummarizer:
    """Construct a summarizer without loading a model or tokenizer.

    Args:
        llm: Existing inference backend.
        config: Explicit settings, or documented component defaults.
        counter: Matching token counter, or the backend's TokenCounter capability.

    Returns:
        A sequential summarizer ready for an explicitly prepared backend.
    """
    if counter is None:
        if not isinstance(llm, TokenCounter):
            raise ValueError("Summarization requires a model-compatible TokenCounter")
        counter = llm
    return ScientificSummarizer(
        llm, counter, config if config is not None else SummarizationConfig()
    )
