import hmac
import json
import logging
import sys
from collections.abc import Callable
from functools import partial
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from string import Template
from threading import Thread
from typing import Any, BinaryIO, cast
from urllib.parse import parse_qs

import modal
from decouple import config
from vllm_server import (
    GPU,
    HF_HOME,
    connect_to_server,
    download_models,
    hf_cache,
    hf_secret,
    start_server,
    vllm_image,
    wait_for_server,
)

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
IS_INFERENCE_ENABLED = False
SUMMARIES_PATH = "/api/summaries"
MAX_TEXT_BYTES = 1_000_000
ADAPTER_REPO = "ukrscisumm/lapa-12b-ukrscisumm-lora"
ADAPTER_REVISION = "39f94f8368633021392703bc5bf09699c1f902bc"
ADAPTER_SUBFOLDER = "checkpoint-448"
PROMPT_VERSION = "example-uk-section-summary-v1"
MAX_NEW_TOKENS = 8192
MAX_CONCURRENT_SUMMARIES = 8
HOUR = 3600

image = (
    modal.Image.debian_slim(python_version="3.14")
    .uv_pip_install("python-decouple>=3.8")
    .add_local_file(LOGIN_PAGE, f"/root/{LOGIN_PAGE.name}")
    .add_local_dir(REPOSITORY / ".artifacts" / "demo-site", REMOTE_SITE)
    .add_local_python_source("vllm_server")
)
password_secret = modal.Secret.from_name("ukrscisumm-demo", required_keys=["DEMO_PASSWORD"])
app = modal.App("ukrscisumm-demo", image=image)
inference_app = modal.App("ukrscisumm-demo-inference")


@inference_app.cls(
    image=vllm_image,
    gpu=GPU,
    cpu=8,
    memory=65536,
    volumes={HF_HOME: hf_cache},
    secrets=[hf_secret],
    max_containers=1,
    scaledown_window=IDLE_SECONDS,
    timeout=HOUR,
)
@modal.concurrent(max_inputs=MAX_CONCURRENT_SUMMARIES)
class SummaryServer:
    """One GPU container whose vLLM server holds the base weights once and applies the LoRA
    adapter only to the requests that name it."""

    @modal.enter()
    def start(self) -> None:
        """Download missing model files, start vLLM and wait until it serves."""
        adapter_path = download_models(ADAPTER_REPO, ADAPTER_REVISION, ADAPTER_SUBFOLDER)
        self.server = start_server(adapter_path, MAX_CONCURRENT_SUMMARIES)
        wait_for_server(self.server)

    @modal.method()
    def summarize(self, text: str, has_adapter: bool) -> dict[str, Any]:
        """Summarize a text with the prompt and greedy decoding of the test predictions.

        Args:
            text: Source text.
            has_adapter: Whether to apply the LoRA adapter to this request.

        Returns:
            The summary under text, and under is_capped whether it stopped at the token limit.
        """
        from ukrscisumm.llm import GenerationConfig
        from ukrscisumm.summarization.prompts import section_summary_messages

        result = connect_to_server(has_adapter).generate(
            section_summary_messages(text, PROMPT_VERSION),
            GenerationConfig(max_new_tokens=MAX_NEW_TOKENS),
        )
        return {"text": result.text, "is_capped": result.output_tokens == MAX_NEW_TOKENS}

    @modal.exit()
    def stop(self) -> None:
        """Stop vLLM with the container."""
        self.server.terminate()
        self.server.wait()


if IS_INFERENCE_ENABLED:
    app.include(inference_app)


def start_summaries(text: str) -> dict[str, str]:
    """Queue the summaries of a text by the base model and by the base model with the adapter.

    Args:
        text: Source text.

    Returns:
        Modal function call identifiers under baseline and lora.
    """
    summarize = cast(modal.Cls, SummaryServer)().summarize
    return {
        name: summarize.spawn(text, has_adapter).object_id
        for name, has_adapter in (("baseline", False), ("lora", True))
    }


def fetch_summary(call_id: str) -> dict[str, Any] | None:
    """Read the result of a queued summary. An error of the GPU container is raised here.

    Args:
        call_id: Identifier returned by start_summaries.

    Returns:
        The result of SummaryServer.summarize, or None while it is queued or running.
    """
    try:
        return modal.FunctionCall.from_id(call_id).get(timeout=0)
    except TimeoutError:
        return None


def create_session_token(password: str) -> str:
    """Derive the session cookie value, which stays valid until the password changes.

    Args:
        password: Shared demo password.

    Returns:
        A token that cannot be computed without the password.
    """
    return hmac.digest(password.encode(), SESSION_COOKIE.encode(), "sha256").hex()


class DemoRequestHandler(SimpleHTTPRequestHandler):
    """Serves static files like python -m http.server and the summaries API to browsers that have
    logged in, and the login page to all others.

    Args:
        password: Shared demo password.
        is_inference_enabled: Whether to answer requests to the summaries API.
        start_summaries: Queues the summaries of a text and returns one identifier per model.
        fetch_summary: Returns the summary of an identifier, or None while it is not ready.
    """

    def __init__(
        self,
        *args: Any,
        password: str,
        is_inference_enabled: bool,
        start_summaries: Callable[[str], dict[str, str]],
        fetch_summary: Callable[[str], dict[str, Any] | None],
        **kwargs: Any,
    ) -> None:
        self.password = password
        self.is_inference_enabled = is_inference_enabled
        self.start_summaries = start_summaries
        self.fetch_summary = fetch_summary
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

    def send_content(self, status: HTTPStatus, content_type: str, content: bytes) -> BytesIO:
        """Send the response headers of generated content, which browsers must not cache.

        Args:
            status: Response status.
            content_type: Media type of the content.
            content: Response body.

        Returns:
            The content to send as the body.
        """
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        return BytesIO(content)

    def send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> BytesIO:
        """Send the response headers of a JSON object.

        Args:
            status: Response status.
            payload: Object to serialize.

        Returns:
            The serialized object to send as the body.
        """
        content = json.dumps(payload, ensure_ascii=False).encode()
        return self.send_content(status, "application/json", content)

    def send_login_page(self, error: str = "") -> BytesIO:
        """Send the response headers of the login page.

        Args:
            error: Message shown under the password field.

        Returns:
            The page to send as the body.
        """
        page = Template(LOGIN_PAGE.read_text(encoding="utf-8")).substitute(error=error).encode()
        return self.send_content(HTTPStatus.UNAUTHORIZED, "text/html; charset=utf-8", page)

    def send_summary(self, call_id: str) -> BytesIO:
        """Send the response headers of a queued summary: 200 when it is ready, 202 while it is
        not, and 500 when it failed.

        Args:
            call_id: Identifier returned when the summary was queued.

        Returns:
            The JSON object to send as the body.
        """
        try:
            summary = self.fetch_summary(call_id)
        except Exception:
            logger.exception("Summary %s failed", call_id)
            error = "Generation failed. The Modal log has the reason."
            return self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": error})
        if summary is None:
            return self.send_json(HTTPStatus.ACCEPTED, {})
        return self.send_json(HTTPStatus.OK, summary)

    def queue_summaries(self) -> BytesIO:
        """Queue the summaries of the text in the request body and send the response headers.

        Returns:
            The JSON object with one identifier per model, or an error, to send as the body.
        """
        length = int(self.headers.get("Content-Length", 0))
        if length > MAX_TEXT_BYTES:
            error = "The text is too long."
            return self.send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": error})
        text = self.rfile.read(length).decode(errors="replace")
        if not text.strip():
            return self.send_json(HTTPStatus.BAD_REQUEST, {"error": "The text is empty."})
        return self.send_json(HTTPStatus.ACCEPTED, self.start_summaries(text))

    def send_head(self) -> BytesIO | BinaryIO | None:
        """Send the response headers of a GET or HEAD request for a file, a summary or the login
        page.

        Returns:
            The open file to send as the body, or None when there is no body.
        """
        if not self.is_logged_in():
            return self.send_login_page()
        if self.is_inference_enabled and self.path.startswith(f"{SUMMARIES_PATH}/"):
            return self.send_summary(self.path.removeprefix(f"{SUMMARIES_PATH}/"))
        return super().send_head()

    def do_POST(self) -> None:
        """Queue the summaries of a submitted text, or log in with the submitted password and open
        the site, or show the login page again."""
        if self.is_inference_enabled and self.path == SUMMARIES_PATH:
            response = self.queue_summaries() if self.is_logged_in() else self.send_login_page()
            self.wfile.write(response.read())
            return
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
    cpu=1,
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
        DemoRequestHandler,
        directory=REMOTE_SITE,
        password=str(config("DEMO_PASSWORD")),
        is_inference_enabled=IS_INFERENCE_ENABLED,
        start_summaries=start_summaries,
        fetch_summary=fetch_summary,
    )
    server = ThreadingHTTPServer(("0.0.0.0", SERVER_PORT), handler)
    Thread(target=server.serve_forever, daemon=True).start()
    logger.info("Serving the demo on port %d", SERVER_PORT)
