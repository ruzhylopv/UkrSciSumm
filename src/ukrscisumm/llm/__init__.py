from ukrscisumm.llm.api import (
    GenerationConfig,
    GenerationError,
    GenerationResult,
    LLMBackend,
    Message,
    ModelLoadError,
    PromptMeasurement,
    Role,
    RuntimeInfo,
    TextTokenizer,
    TokenCounter,
    validate_messages,
)
from ukrscisumm.llm.config import ModelConfig, load_model_config

__all__ = [
    "GenerationConfig",
    "GenerationError",
    "GenerationResult",
    "LLMBackend",
    "Message",
    "ModelConfig",
    "ModelLoadError",
    "PromptMeasurement",
    "Role",
    "RuntimeInfo",
    "TextTokenizer",
    "TokenCounter",
    "create_llm",
    "load_model_config",
    "validate_messages",
]


def create_llm(config: ModelConfig) -> LLMBackend:
    """Construct an unloaded backend without importing its optional runtime dependencies.

    Args:
        config: Validated model and runtime settings.

    Returns:
        The selected backend, requiring an explicit load call before generation.
    """
    if config.backend == "huggingface":
        from ukrscisumm.llm.huggingface import HuggingFaceBackend

        return HuggingFaceBackend(config)
    if config.backend == "openai":
        from ukrscisumm.llm.openai_compatible import OpenAICompatibleBackend

        return OpenAICompatibleBackend(config)
    raise ValueError(f"Unsupported backend: {config.backend!r}; supported: huggingface, openai")
