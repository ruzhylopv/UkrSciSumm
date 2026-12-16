import json
import runpy
from collections.abc import Callable
from http.client import HTTPResponse
from pathlib import Path
from socket import socketpair
from typing import Any
from unittest.mock import Mock
from urllib.parse import urlencode

import pytest

from ukrscisumm.fetch import PoliteSession
from ukrscisumm.llm import Message

PAGE = "<h1>Демо</h1>"
PASSWORD = "пароль & 1"
SUMMARIES_PATH = "/api/summaries"
SUMMARY = {"text": "Стислий виклад", "is_capped": False}

type RequestSender = Callable[..., tuple[HTTPResponse, str]]


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Import the Modal wrapper as modal serve does, without contacting Modal."""
    monkeypatch.syspath_prepend("scripts/modal")
    return runpy.run_path("scripts/modal/demo.py")


@pytest.fixture
def queued_texts() -> list[str]:
    """Collect the texts queued for summarization."""
    return []


@pytest.fixture
def cookie(script: dict[str, Any]) -> str:
    """Build the session cookie of a logged in browser."""
    return f"demo_session={script["create_session_token"](PASSWORD)}"


@pytest.fixture
def send_request(script: dict[str, Any], tmp_path: Path, queued_texts: list[str]) -> RequestSender:
    """Answer one request for a small site over a socket pair, without a network connection, with
    one finished, one running and otherwise failed summaries."""
    (tmp_path / "index.html").write_text(PAGE, encoding="utf-8")

    def start_summaries(text: str) -> dict[str, str]:
        queued_texts.append(text)
        return {"baseline": "finished", "lora": "running"}

    def fetch_summary(call_id: str) -> dict[str, Any] | None:
        return {"finished": SUMMARY, "running": None}[call_id]

    def answer(
        method: str,
        path: str = "/",
        cookie: str = "",
        body: str = "",
        is_inference_enabled: bool = True,
    ) -> tuple[HTTPResponse, str]:
        length = len(body.encode())
        head = f"{method} {path} HTTP/1.1\r\nCookie: {cookie}\r\nContent-Length: {length}"
        client, server = socketpair()
        with client, server:
            client.sendall(f"{head}\r\n\r\n{body}".encode())
            script["DemoRequestHandler"](
                server,
                ("demo", 0),
                None,
                directory=str(tmp_path),
                password=PASSWORD,
                is_inference_enabled=is_inference_enabled,
                start_summaries=start_summaries,
                fetch_summary=fetch_summary,
            )
            server.close()
            response = HTTPResponse(client, method=method)
            response.begin()
            return response, response.read().decode()

    return answer


@pytest.mark.parametrize(
    "path", ["/", "/index.html", "/missing.json", f"{SUMMARIES_PATH}/finished"]
)
@pytest.mark.parametrize("cookie", ["", "demo_session=", "demo_session=wrong"])
def test_demo_shows_login_page_instead_of_files(
    send_request: RequestSender, path: str, cookie: str
) -> None:
    """Answer every path with the login page, without triggering the browser's own prompt."""
    response, body = send_request("GET", path, cookie)
    assert response.status == 401
    assert response.getheader("WWW-Authenticate") is None
    assert body.count("<input") == 1
    assert 'type="password"' in body
    assert PAGE not in body
    assert not send_request("HEAD", path, cookie)[1]


@pytest.mark.parametrize("body", ["", "password=", urlencode({"password": "wrong"})])
def test_demo_refuses_wrong_password(send_request: RequestSender, body: str) -> None:
    """Show the login page again with a message and set no cookie."""
    response, page = send_request("POST", body=body)
    assert response.status == 401
    assert response.getheader("Set-Cookie") is None
    assert "Wrong password. Try again." in page


def test_demo_opens_site_after_login(send_request: RequestSender) -> None:
    """Set a session cookie for the right password, and serve the site unchanged with it."""
    response, _ = send_request("POST", body=urlencode({"password": PASSWORD}))
    assert response.status == 303
    assert response.getheader("Location") == "/"
    cookie, *attributes = str(response.getheader("Set-Cookie")).split("; ")
    assert {"HttpOnly", "Secure"} <= set(attributes)
    assert PASSWORD not in cookie
    response, body = send_request("GET", cookie=cookie)
    assert (response.status, body) == (200, PAGE)
    assert send_request("GET", "/missing.json", cookie)[0].status == 404


def test_demo_ignores_summaries_api_while_inference_is_disabled(
    send_request: RequestSender, cookie: str, queued_texts: list[str]
) -> None:
    """Queue no text and find no summary, even for a logged in browser."""
    response, _ = send_request("POST", SUMMARIES_PATH, cookie, "текст", is_inference_enabled=False)
    assert response.status == 401
    path = f"{SUMMARIES_PATH}/finished"
    assert send_request("GET", path, cookie, is_inference_enabled=False)[0].status == 404
    assert not queued_texts


def test_demo_queues_both_summaries_of_a_text(
    send_request: RequestSender, cookie: str, queued_texts: list[str]
) -> None:
    """Pass the submitted text on unchanged and answer with one identifier per model."""
    text = "Розділ 1 & <вступ>\n100% {текст}"
    response, body = send_request("POST", SUMMARIES_PATH, cookie, text)
    assert response.status == 202
    assert json.loads(body) == {"baseline": "finished", "lora": "running"}
    assert queued_texts == [text]


@pytest.mark.parametrize(("session", "text", "status"), [("", "текст", 401), (None, " \n", 400)])
def test_demo_refuses_to_queue(
    send_request: RequestSender,
    cookie: str,
    queued_texts: list[str],
    session: str | None,
    text: str,
    status: int,
) -> None:
    """Start no GPU work without a login or without a text."""
    response, _ = send_request("POST", SUMMARIES_PATH, cookie if session is None else session, text)
    assert response.status == status
    assert not queued_texts


def test_demo_refuses_too_long_text(
    script: dict[str, Any], send_request: RequestSender, cookie: str, queued_texts: list[str]
) -> None:
    """Answer an oversized text with an error before reading it."""
    headers = f"{cookie}\r\nContent-Length: {script["MAX_TEXT_BYTES"] + 1}"
    response, body = send_request("POST", SUMMARIES_PATH, headers)
    assert response.status == 413
    assert "too long" in json.loads(body)["error"]
    assert not queued_texts


@pytest.mark.parametrize(
    ("call_id", "status", "payload"),
    [
        ("finished", 200, SUMMARY),
        ("running", 202, {}),
        ("unknown", 500, {"error": "Generation failed. The Modal log has the reason."}),
    ],
)
def test_demo_reports_summary_state(
    send_request: RequestSender, cookie: str, call_id: str, status: int, payload: dict[str, Any]
) -> None:
    """Distinguish finished, running and failed summaries by the response status."""
    response, body = send_request("GET", f"{SUMMARIES_PATH}/{call_id}", cookie)
    assert response.status == status
    assert response.getheader("Cache-Control") == "no-store"
    assert json.loads(body) == payload


@pytest.mark.parametrize(
    ("has_adapter", "served_model"), [(False, "lapa-llm/lapa-v0.1.3-instruct"), (True, "adapter")]
)
def test_adapter_is_selected_per_request(
    script: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    has_adapter: bool,
    served_model: str,
) -> None:
    """Address the base model and the adapter on one server by the model of each request."""
    served = Mock(**{"json.return_value": {"data": [{"id": served_model}]}})
    completion = {
        "choices": [{"message": {"content": "Виклад"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
    }
    post = Mock(return_value=Mock(**{"json.return_value": completion}))
    monkeypatch.setattr(PoliteSession, "get", Mock(return_value=served))
    monkeypatch.setattr(PoliteSession, "post", post)
    monkeypatch.setattr("vllm_server.MODEL_CONFIG", "config/lapa.toml")
    result = script["connect_to_server"](has_adapter).generate([Message("user", "текст")])
    assert result.text == "Виклад"
    assert post.call_args.args == ("http://127.0.0.1:8000/v1/chat/completions",)
    assert post.call_args.kwargs["json"]["model"] == served_model
