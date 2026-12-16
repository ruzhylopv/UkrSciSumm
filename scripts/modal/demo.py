import hmac
import logging
import sys
from functools import partial
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from string import Template
from threading import Thread
from typing import Any, BinaryIO
from urllib.parse import parse_qs

import modal
from decouple import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger(__name__)

REPOSITORY = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root")
LOGIN_PAGE = Path(__file__).with_name("login.html")
REMOTE_SITE = "/site"
SERVER_PORT = 8000
IDLE_SECONDS = 300
URL_LABEL = "d"
SESSION_COOKIE = "demo_session"
MAX_FORM_BYTES = 4096

image = (
    modal.Image.debian_slim(python_version="3.14")
    .uv_pip_install("python-decouple>=3.8")
    .add_local_file(LOGIN_PAGE, f"/root/{LOGIN_PAGE.name}")
    .add_local_dir(REPOSITORY / ".artifacts" / "demo-site", REMOTE_SITE)
)
password_secret = modal.Secret.from_name("ukrscisumm-demo", required_keys=["DEMO_PASSWORD"])
app = modal.App("ukrscisumm-demo", image=image)


def create_session_token(password: str) -> str:
    """Derive the session cookie value, which stays valid until the password changes.

    Args:
        password: Shared demo password.

    Returns:
        A token that cannot be computed without the password.
    """
    return hmac.digest(password.encode(), SESSION_COOKIE.encode(), "sha256").hex()


class DemoRequestHandler(SimpleHTTPRequestHandler):
    """Serves static files like python -m http.server to browsers that have logged in, and the
    login page to all others.

    Args:
        password: Shared demo password.
    """

    def __init__(self, *args: Any, password: str, **kwargs: Any) -> None:
        self.password = password
        super().__init__(*args, **kwargs)

    def is_logged_in(self) -> bool:
        """Check the session cookie of the request.

        Returns:
            Whether the cookie holds the token of the current password.
        """
        session = SimpleCookie(self.headers.get("Cookie", "")).get(SESSION_COOKIE)
        return session is not None and hmac.compare_digest(
            session.value.encode(), create_session_token(self.password).encode()
        )

    def send_login_page(self, error: str = "") -> BytesIO:
        """Send the response headers of the login page.

        Args:
            error: Message shown under the password field.

        Returns:
            The page to send as the body.
        """
        page = Template(LOGIN_PAGE.read_text(encoding="utf-8")).substitute(error=error).encode()
        self.send_response(HTTPStatus.UNAUTHORIZED)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        return BytesIO(page)

    def send_head(self) -> BytesIO | BinaryIO | None:
        """Send the response headers of a GET or HEAD request for a file or the login page.

        Returns:
            The open file to send as the body, or None when there is no body.
        """
        return super().send_head() if self.is_logged_in() else self.send_login_page()

    def do_POST(self) -> None:
        """Log in with the submitted password and open the site, or show the login page again."""
        length = min(int(self.headers.get("Content-Length", 0)), MAX_FORM_BYTES)
        form = parse_qs(self.rfile.read(length).decode(errors="replace"))
        submitted = form.get("password", [""])[0]
        if not hmac.compare_digest(submitted.encode(), self.password.encode()):
            self.wfile.write(self.send_login_page("Wrong password. Try again.").read())
            return
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", "/")
        self.send_header(
            "Set-Cookie",
            f"{SESSION_COOKIE}={create_session_token(self.password)}; "
            "Path=/; HttpOnly; Secure; SameSite=Lax",
        )
        self.send_header("Content-Length", "0")
        self.end_headers()


@app.function(
    cpu=0.125,
    memory=256,
    max_containers=1,
    scaledown_window=IDLE_SECONDS,
    secrets=[password_secret],
)
@modal.concurrent(max_inputs=100)
@modal.web_server(SERVER_PORT, label=URL_LABEL)
def serve_demo() -> None:
    """Serve the built demo site behind the login page until Modal stops the container."""
    handler = partial(
        DemoRequestHandler, directory=REMOTE_SITE, password=str(config("DEMO_PASSWORD"))
    )
    server = ThreadingHTTPServer(("0.0.0.0", SERVER_PORT), handler)
    Thread(target=server.serve_forever, daemon=True).start()
    logger.info("Serving the demo on port %d", SERVER_PORT)
