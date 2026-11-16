from dataclasses import asdict, dataclass
from hashlib import sha256

from ukrscisumm.llm import GenerationConfig, GenerationResult
from ukrscisumm.summarization.budget import TokenBudget
from ukrscisumm.summarization.chunking import Chunk
from ukrscisumm.summarization.config import SummarizationConfig
from ukrscisumm.summarization.document import DocumentSection
from ukrscisumm.summarization.notes import ScientificNotes


@dataclass(frozen=True, slots=True)
class GenerationStep:
    """One model invocation, including rejected structured-output attempts.

    Attributes:
        stage: direct, map, reduce, or final.
        request_id: Caller-assigned chunk or reduction-group identifier, shared by retries.
        level: Intermediate reduction depth; zero for original source requests.
        attempt: One-based attempt number for this logical request.
        source_ids: Source identifiers visible in the request.
        budget: Native prompt measurement and reserved operational budget.
        generation: Explicit generation parameters sent to the backend.
        response: Actual backend response, or None if the backend raised.
        notes: Validated scientific notes, or None for rejected output.
        validation_error: Failure description without logging source text.
    """

    stage: str
    request_id: str
    level: int
    attempt: int
    source_ids: tuple[str, ...]
    budget: TokenBudget
    generation: GenerationConfig
    response: GenerationResult | None
    notes: ScientificNotes | None
    validation_error: str | None = None


class SummarizationError(RuntimeError):
    """An execution failure retaining completed and rejected model invocations.

    Attributes:
        steps: Available invocation diagnostics before the failure.

    Args:
        message: Failure context without full source text.
        steps: Recorded invocations for this execution.
    """

    def __init__(self, message: str, steps: tuple[GenerationStep, ...] = ()) -> None:
        super().__init__(message)
        self.steps = steps


@dataclass(frozen=True, slots=True)
class SummarizationResult:
    """A scientific summary with retained evidence and execution diagnostics.

    Attributes:
        notes: Final narrative and source-linked scientific observations.
        strategy: Strategy actually executed.
        document: Original section for deterministic evidence lookup.
        config: Requested strategy and operational budgets.
        chunks: Map input intervals; empty for direct inference.
        steps: All model invocations, including retries and intermediate notes.
        prompt_version: Version of the shared scientific objective and templates.
    """

    notes: ScientificNotes
    strategy: str
    document: DocumentSection
    config: SummarizationConfig
    chunks: tuple[Chunk, ...]
    steps: tuple[GenerationStep, ...]
    prompt_version: str

    @property
    def text(self) -> str:
        """The final Ukrainian summary narrative."""
        return self.notes.summary

    @property
    def source_references(self) -> tuple[str, ...]:
        """Source blocks cited by the final scientific observations."""
        return self.notes.source_ids

    @property
    def model_id(self) -> str:
        """Checkpoint used for prompt measurement and generation."""
        return self.steps[0].budget.model_id

    @property
    def model_revision(self) -> str | None:
        """Resolved checkpoint revision when the backend supplies it."""
        return self.steps[0].budget.revision

    @property
    def llm_calls(self) -> int:
        """Number of model invocations, including rejected outputs."""
        return len(self.steps)

    @property
    def reduction_levels(self) -> int:
        """Number of intermediate reduction rounds executed."""
        return max(
            (step.level for step in self.steps if step.stage == "reduce"), default=0
        )

    def _usage(self, attribute: str) -> int | None:
        values = [
            getattr(step.response, attribute) if step.response else None
            for step in self.steps
        ]
        known = [value for value in values if value is not None]
        return sum(known) if len(known) == len(values) else None

    @property
    def input_tokens(self) -> int | None:
        """Total backend-reported input usage, or None if any invocation lacks usage."""
        return self._usage("input_tokens")

    @property
    def output_tokens(self) -> int | None:
        """Total backend-reported output usage, or None if any invocation lacks usage."""
        return self._usage("output_tokens")

    def to_dict(self) -> dict[str, object]:
        """Serialize reproducibility metadata without copying the full source text.

        Returns:
            JSON-ready summary, notes, source locators, budgets and invocation records.
        """
        return {
            "text": self.text,
            "strategy": self.strategy,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "prompt_version": self.prompt_version,
            "document_id": self.document.id,
            "document_sha256": sha256(self.document.text.encode()).hexdigest(),
            "source_start": self.document.source_start,
            "source_references": self.source_references,
            "sources": [asdict(block) for block in self.document.blocks],
            "configuration": asdict(self.config),
            "notes": asdict(self.notes),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "llm_calls": self.llm_calls,
            "reduction_levels": self.reduction_levels,
            "chunks": [
                {
                    "id": chunk.id,
                    "start": chunk.start,
                    "end": chunk.end,
                    "token_count": chunk.token_count,
                    "source_ids": chunk.source_ids,
                    "source_pages": chunk.source_pages,
                    "overlap_tokens": chunk.overlap_tokens,
                    "split_kind": chunk.split_kind,
                }
                for chunk in self.chunks
            ],
            "steps": [
                {
                    "stage": step.stage,
                    "request_id": step.request_id,
                    "level": step.level,
                    "attempt": step.attempt,
                    "source_ids": step.source_ids,
                    "budget": asdict(step.budget),
                    "generation": asdict(step.generation),
                    "input_tokens": (
                        step.response.input_tokens if step.response else None
                    ),
                    "output_tokens": (
                        step.response.output_tokens if step.response else None
                    ),
                    "validation_error": step.validation_error,
                    "notes": asdict(step.notes) if step.notes else None,
                }
                for step in self.steps
            ],
        }
