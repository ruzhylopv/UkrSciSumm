from collections.abc import Sequence
from typing import Any

import requests

from ukrscisumm.fetch import PoliteSession
from ukrscisumm.llm.api import (
    GenerationConfig,
    GenerationError,
    GenerationResult,
    Message,
    ModelLoadError,
    RuntimeInfo,
    validate_messages,
)
from ukrscisumm.llm.config import ModelConfig
from ukrscisumm.settings import FetchSettings

SESSION_SETTINGS = FetchSettings(
    host="",
    user_agent="ukrscisumm-inference",
    pause_seconds=0.0,
    page_size=1,
    timeout_seconds=4 * 3600,
    retries=3,
    backoff_factor=2.0,
    workers=1,
)


class OpenAICompatibleBackend:
    """A client of an OpenAI-compatible chat completions server, such as vLLM serving Lapa.

    The server owns the weights, the chat template and decoding. The configured model_id,
    revision, dtype and adapter_path describe what the server was started with; they are
    reported in RuntimeInfo, not loaded. Workers each create their own backend and session, and
    can share one server, which batches their concurrent requests.

    Args:
        config: Validated settings with base_url and the served model name.
    """

    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        self._session = PoliteSession(SESSION_SETTINGS)
        self._runtime: RuntimeInfo | None = None

    def load(self) -> RuntimeInfo:
        """Check that the server lists the configured model and report the served runtime.

        ModelLoadError is raised when the server is unreachable or does not serve the model.

        Returns:
            The configured checkpoint, revision, precision and adapter, with the server URL as
            the device.
        """
        if self._runtime is not None:
            return self._runtime
        url = f"{self._config.base_url}/models"
        try:
            served = [entry["id"] for entry in self._session.get(url).json()["data"]]
        except (requests.RequestException, KeyError, TypeError, ValueError) as error:
            raise ModelLoadError(f"Could not list the models served at {url}: {error}") from error
        if self._config.model not in served:
            raise ModelLoadError(f"{url} serves {served}, not {self._config.model!r}")
        self._runtime = RuntimeInfo(
            model_id=self._config.model_id,
            device=f"openai:{self._config.base_url}",
            dtype=self._config.dtype,
            revision=self._config.revision,
            adapter_path=self._config.adapter_path,
        )
        return self._runtime

    def generate(
        self, messages: Sequence[Message], config: GenerationConfig | None = None
    ) -> GenerationResult:
        """Generate one chat completion on the server after load has succeeded.

        Zero temperature requests greedy decoding. With sampling, unset top_p and top_k are
        sent as 1.0 and 0 (no filtering), as in the Hugging Face backend, so checkpoint
        presets never apply silently. An automatic output budget is not supported.
        GenerationError retains HTTP and response format errors as its cause.

        Args:
            messages: Nonempty text chat turns using the model's supported role sequence.
            config: Request settings, or None to use the configured generation defaults.

        Returns:
            The assistant text with the server's prompt and completion token counts.
        """
        validate_messages(messages)
        if self._runtime is None:
            raise RuntimeError(f"Model {self._config.model!r} is not loaded; call load() first")
        generation = config if config is not None else self._config.generation
        if generation.max_new_tokens is None:
            raise GenerationError("The openai backend requires an explicit max_new_tokens")
        payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": [
                {"role": message.role, "content": message.content} for message in messages
            ],
            "max_tokens": generation.max_new_tokens,
            "temperature": generation.temperature,
        }
        if generation.temperature > 0:
            payload["top_p"] = generation.top_p if generation.top_p is not None else 1.0
            payload["top_k"] = generation.top_k if generation.top_k is not None else 0
        url = f"{self._config.base_url}/chat/completions"
        try:
            response = self._session.post(url, json=payload).json()
            text = response["choices"][0]["message"]["content"]
            usage = response["usage"]
            input_tokens, output_tokens = usage["prompt_tokens"], usage["completion_tokens"]
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as error:
            raise GenerationError(f"Chat completion failed at {url}: {error}") from error
        return GenerationResult(
            text=text,
            model_id=self._config.model_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            max_new_tokens=generation.max_new_tokens,
        )
