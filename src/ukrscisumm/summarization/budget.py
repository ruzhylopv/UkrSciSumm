from collections.abc import Sequence
from dataclasses import dataclass

from ukrscisumm.llm import Message, PromptMeasurement, TokenCounter
from ukrscisumm.summarization.config import SummarizationConfig


class BudgetError(ValueError):
    """A prepared request cannot satisfy the measured operational token budget."""


@dataclass(frozen=True, slots=True)
class TokenBudget:
    """Measured prompt budget for one generation request.

    Attributes:
        prompt_tokens: Native formatted prompt token count.
        output_tokens: Reserved generation tokens.
        safety_tokens: Additional reserved context capacity.
        context_limit: Minimum of model capacity and operational context cap.
        input_limit: Configured maximum formatted prompt length.
        model_id: Checkpoint used for measurement.
        revision: Available tokenizer/checkpoint revision.
    """

    prompt_tokens: int
    output_tokens: int
    safety_tokens: int
    context_limit: int
    input_limit: int
    model_id: str
    revision: str | None

    @property
    def is_fitting(self) -> bool:
        """Whether the complete request fits both operational constraints."""
        return (
            self.prompt_tokens <= self.input_limit
            and self.prompt_tokens + self.output_tokens + self.safety_tokens
            <= self.context_limit
        )


class BudgetPlanner:
    """A per-run planner caching native measurements of unchanged prompts.

    Args:
        counter: A model-compatible token counter with native chat formatting.
        config: Operational summarization budgets.
    """

    def __init__(self, counter: TokenCounter, config: SummarizationConfig) -> None:
        self._counter = counter
        self._config = config
        self._measurements: dict[tuple[Message, ...], PromptMeasurement] = {}

    def measure(self, messages: Sequence[Message], output_tokens: int) -> TokenBudget:
        """Measure a complete request including template, output and safety reserves.

        Args:
            messages: Prepared generation messages.
            output_tokens: Positive reserved generation budget.

        Returns:
            An exact budget assessment without modifying input text.
        """
        if type(output_tokens) is not int or output_tokens <= 0:
            raise BudgetError("output_tokens must be a positive integer")
        key = tuple(messages)
        if key not in self._measurements:
            self._measurements[key] = self._counter.measure_prompt(key)
        measurement = self._measurements[key]
        if type(measurement.context_limit) is not int or measurement.context_limit <= 0:
            raise BudgetError("Cannot determine the tokenizer/runtime context limit")
        if type(measurement.input_tokens) is not int or measurement.input_tokens < 0:
            raise BudgetError("Token counter returned an invalid prompt length")
        return TokenBudget(
            measurement.input_tokens,
            output_tokens,
            self._config.safety_margin_tokens,
            min(measurement.context_limit, self._config.max_context_tokens),
            self._config.max_input_tokens,
            measurement.model_id,
            measurement.revision,
        )

    def require(self, messages: Sequence[Message], output_tokens: int) -> TokenBudget:
        """Require a fitting request, reporting measured limits on failure.

        Args:
            messages: Prepared generation messages.
            output_tokens: Reserved generation budget.

        Returns:
            The fitting request budget.
        """
        budget = self.measure(messages, output_tokens)
        if not budget.is_fitting:
            raise BudgetError(
                f"Request does not fit: prompt={budget.prompt_tokens}, output={output_tokens}, "
                f"safety={budget.safety_tokens}, context={budget.context_limit}, "
                f"max_input={budget.input_limit}"
            )
        return budget
