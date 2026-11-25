import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

type Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class Message:
    """A text chat turn with an explicit role.

    Attributes:
        role: The author of the turn.
        content: Nonempty text preserved exactly as supplied.
    """

    role: Role
    content: str

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant"):
            raise ValueError("role must be system, user, or assistant")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("content must be a nonempty string")


def is_finite_number(value: object) -> bool:
    """Return whether a value is a finite real number and not a boolean.

    Args:
        value: Any configuration value.

    Returns:
        True for finite int or float values excluding bool.
    """
    return (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    """Generation settings shared by text inference backends.

    Attributes:
        max_new_tokens: A positive limit, or None for an automatic budget with a configured cap.
        temperature: Zero selects greedy decoding; a positive value enables sampling.
        top_p: Optional nucleus threshold in (0, 1], allowed only with sampling.
        top_k: Optional positive vocabulary cutoff, allowed only with sampling.
    """

    max_new_tokens: int | None = 256
    temperature: float = 0.0
    top_p: float | None = None
    top_k: int | None = None

    def __post_init__(self) -> None:
        if self.max_new_tokens is not None and (
            type(self.max_new_tokens) is not int or self.max_new_tokens <= 0
        ):
            raise ValueError("max_new_tokens must be a positive integer or None")
        if not is_finite_number(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if self.top_p is not None and (
            not is_finite_number(self.top_p) or not 0 < self.top_p <= 1
        ):
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k is not None and (type(self.top_k) is not int or self.top_k <= 0):
            raise ValueError("top_k must be a positive integer")
        if self.temperature == 0 and (self.top_p is not None or self.top_k is not None):
            raise ValueError("top_p and top_k require temperature > 0")


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """An assistant completion independent of its inference runtime.

    Attributes:
        text: Newly generated text excluding the input prompt.
        model_id: The checkpoint identifier used for inference.
        input_tokens: The prompt token count, or None when unavailable.
        output_tokens: The generated token count including stop tokens, or None when unavailable.
        max_new_tokens: The effective completion limit, or None when unavailable.
    """

    text: str
    model_id: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    max_new_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class RuntimeInfo:
    """Effective settings reported after explicit model initialization.

    Attributes:
        model_id: The loaded checkpoint identifier.
        device: The actual execution device.
        dtype: The actual model weight precision.
        revision: The resolved checkpoint revision, or None when unavailable.
        adapter_path: The attached inference adapter, or None for the base checkpoint.
    """

    model_id: str
    device: str
    dtype: str
    revision: str | None = None
    adapter_path: str | None = None


class ModelLoadError(RuntimeError):
    """An inference runtime or checkpoint could not be initialized."""


class GenerationError(RuntimeError):
    """A backend could not format or execute a generation request."""


@dataclass(frozen=True, slots=True)
class PromptMeasurement:
    """Native prompt size and available model context.

    Attributes:
        input_tokens: Tokens after native chat formatting, including the assistant prefix.
        context_limit: Decoder context capacity, or None if unavailable.
        model_id: The checkpoint used by the tokenizer.
        revision: The resolved checkpoint revision when available.
    """

    input_tokens: int
    context_limit: int | None
    model_id: str
    revision: str | None = None


@runtime_checkable
class TokenCounter(Protocol):
    """A model-compatible token counting capability independent of orchestration."""

    def measure_prompt(self, messages: Sequence[Message]) -> PromptMeasurement:
        """Measure the exact generation prompt without running a model.

        Args:
            messages: Ordered text chat turns.

        Returns:
            Native prompt size and available decoder context metadata.
        """
        ...

    def count_tokens(self, text: str) -> int:
        """Count text tokens without chat formatting or added special tokens.

        Args:
            text: Text to tokenize without normalization.

        Returns:
            The number of tokenizer tokens.
        """
        ...


@runtime_checkable
class TextTokenizer(TokenCounter, Protocol):
    """Native text token operations for token-based chunking without model weights."""

    def encode_text(self, text: str) -> list[int]:
        """Encode source text without adding special tokens.

        Args:
            text: Original text to tokenize.

        Returns:
            Native token identifiers.
        """
        ...

    def decode_tokens(self, tokens: Sequence[int]) -> str:
        """Decode source tokens with whitespace cleanup disabled.

        Args:
            tokens: Native token identifiers.

        Returns:
            Decoded text, which callers must check against the original source.
        """
        ...


def validate_messages(messages: Sequence[Message]) -> None:
    """Reject empty or unstructured text conversations.

    Args:
        messages: The ordered chat turns to validate.
    """
    if not messages:
        raise ValueError("messages must contain at least one Message")
    if any(not isinstance(message, Message) for message in messages):
        raise ValueError("messages must contain only Message objects")


class LLMBackend(Protocol):
    """A text inference runtime with explicit initialization."""

    def load(self) -> RuntimeInfo:
        """Initialize the model once and return the effective runtime settings.

        Returns:
            The loaded checkpoint, device, precision, and available revision.
        """
        ...

    def generate(
        self, messages: Sequence[Message], config: GenerationConfig | None = None
    ) -> GenerationResult:
        """Generate an assistant completion after load has succeeded.

        Args:
            messages: Nonempty ordered text chat turns.
            config: Request settings, or None to use the configured generation defaults.

        Returns:
            The assistant completion with available token counts.
        """
        ...
