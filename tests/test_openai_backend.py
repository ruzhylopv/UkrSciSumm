from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from ukrscisumm.llm import (
    GenerationConfig,
    GenerationError,
    Message,
    ModelConfig,
    ModelLoadError,
    create_llm,
)
from ukrscisumm.llm.openai_compatible import OpenAICompatibleBackend

BASE_URL = "http://127.0.0.1:8000/v1"


def served_config(**overrides: Any) -> ModelConfig:
    """Return settings of a LoRA adapter served under the name adapter."""
    values: dict[str, Any] = {
        "model_id": "org/base",
        "backend": "openai",
        "revision": "base-sha",
        "dtype": "bfloat16",
        "adapter_path": "/cache/adapter",
        "base_url": BASE_URL,
        "model": "adapter",
        "generation": GenerationConfig(max_new_tokens=64),
    }
    return ModelConfig(**(values | overrides))


def fake_response(payload: dict[str, Any]) -> MagicMock:
    """Return a response whose JSON body is the payload."""
    response = MagicMock()
    response.json.return_value = payload
    return response


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace HTTP requests of every polite session, serving the adapter and a completion."""
    request = MagicMock()

    def respond(session: Any, method: str, url: str, **kwargs: Any) -> MagicMock:
        request(method, url, **kwargs)
        if url.endswith("/models"):
            return fake_response({"data": [{"id": "org/base"}, {"id": "adapter"}]})
        return fake_response(
            {
                "choices": [{"message": {"role": "assistant", "content": "Підсумок."}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 7},
            }
        )

    monkeypatch.setattr("ukrscisumm.fetch.PoliteSession.request", respond)
    return request


def test_factory_selects_the_served_backend_and_requires_its_settings() -> None:
    """Construct the client without network access and refuse it without a URL or model."""
    assert isinstance(create_llm(served_config()), OpenAICompatibleBackend)
    with pytest.raises(ValueError, match="base_url"):
        served_config(base_url=None)
    with pytest.raises(ValueError, match="model must"):
        served_config(model=" ")


def test_load_reports_the_configured_checkpoint_and_server(http: MagicMock) -> None:
    """Report what the server was started with once it lists the served model."""
    runtime = create_llm(served_config()).load()
    assert runtime.model_id == "org/base"
    assert runtime.revision == "base-sha"
    assert runtime.adapter_path == "/cache/adapter"
    assert runtime.device == f"openai:{BASE_URL}"
    assert http.call_args.args == ("GET", f"{BASE_URL}/models")


def test_load_fails_when_the_model_is_not_served(http: MagicMock) -> None:
    """Refuse a server that does not serve the configured name."""
    with pytest.raises(ModelLoadError, match="not 'other'"):
        create_llm(served_config(model="other")).load()


def test_load_fails_when_the_server_is_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wrap connection errors in ModelLoadError."""

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise requests.ConnectionError("refused")

    monkeypatch.setattr("ukrscisumm.fetch.PoliteSession.request", refuse)
    with pytest.raises(ModelLoadError, match="refused"):
        create_llm(served_config()).load()


def test_generate_requests_greedy_decoding_and_returns_server_usage(http: MagicMock) -> None:
    """Send the served name, the chat turns and the output limit without sampling controls."""
    llm = create_llm(served_config())
    llm.load()
    result = llm.generate([Message("system", "Ти науковий редактор."), Message("user", "Текст")])
    method, url = http.call_args.args
    assert (method, url) == ("POST", f"{BASE_URL}/chat/completions")
    assert http.call_args.kwargs["json"] == {
        "model": "adapter",
        "messages": [
            {"role": "system", "content": "Ти науковий редактор."},
            {"role": "user", "content": "Текст"},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
    }
    assert (result.text, result.model_id) == ("Підсумок.", "org/base")
    assert (result.input_tokens, result.output_tokens, result.max_new_tokens) == (120, 7, 64)


def test_sampling_disables_checkpoint_filters_unless_requested(http: MagicMock) -> None:
    """Send top_p 1.0 and top_k 0 for unset filters, and the requested values otherwise."""
    llm = create_llm(served_config())
    llm.load()
    llm.generate([Message("user", "Текст")], GenerationConfig(max_new_tokens=8, temperature=0.7))
    assert (http.call_args.kwargs["json"]["top_p"], http.call_args.kwargs["json"]["top_k"]) == (
        1.0,
        0,
    )
    llm.generate(
        [Message("user", "Текст")],
        GenerationConfig(max_new_tokens=8, temperature=0.7, top_p=0.9, top_k=40),
    )
    assert (http.call_args.kwargs["json"]["top_p"], http.call_args.kwargs["json"]["top_k"]) == (
        0.9,
        40,
    )


def test_generate_rejects_an_automatic_budget_and_wraps_http_errors(
    http: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail requests that cannot be served as GenerationError, so workers record them."""
    llm = create_llm(served_config())
    llm.load()
    with pytest.raises(GenerationError, match="explicit max_new_tokens"):
        llm.generate([Message("user", "Текст")], GenerationConfig(max_new_tokens=None))

    def reject(*args: Any, **kwargs: Any) -> None:
        raise requests.HTTPError("400 Client Error: context length exceeded")

    monkeypatch.setattr("ukrscisumm.fetch.PoliteSession.request", reject)
    with pytest.raises(GenerationError, match="context length"):
        llm.generate([Message("user", "Текст")])


def test_generate_requires_load(http: MagicMock) -> None:
    """Refuse generation before the server was checked."""
    with pytest.raises(RuntimeError, match="call load"):
        create_llm(served_config()).generate([Message("user", "Текст")])
