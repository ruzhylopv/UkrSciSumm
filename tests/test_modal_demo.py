import runpy
from collections.abc import Callable
from http.client import HTTPResponse
from pathlib import Path
from socket import socketpair
from typing import Any
from urllib.parse import urlencode

import pytest

PAGE = "<h1>Демо</h1>"
PASSWORD = "пароль & 1"

type RequestSender = Callable[..., tuple[HTTPResponse, str]]


@pytest.fixture
def script() -> dict[str, Any]:
    """Import the Modal wrapper without contacting Modal."""
    return runpy.run_path("scripts/modal/demo.py")


@pytest.fixture
def send_request(script: dict[str, Any], tmp_path: Path) -> RequestSender:
    """Answer one request for a small site over a socket pair, without a network connection."""
    (tmp_path / "index.html").write_text(PAGE, encoding="utf-8")

    def answer(
        method: str, path: str = "/", cookie: str = "", body: str = ""
    ) -> tuple[HTTPResponse, str]:
        head = f"{method} {path} HTTP/1.1\r\nCookie: {cookie}\r\nContent-Length: {len(body)}"
        client, server = socketpair()
        with client, server:
            client.sendall(f"{head}\r\n\r\n{body}".encode())
            script["DemoRequestHandler"](
                server, ("demo", 0), None, directory=str(tmp_path), password=PASSWORD
            )
            server.close()
            response = HTTPResponse(client, method=method)
            response.begin()
            return response, response.read().decode()

    return answer


@pytest.mark.parametrize("path", ["/", "/index.html", "/missing.json"])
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
