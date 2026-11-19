import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
import requests
from requests.hooks import dispatch_hook
from urllib3 import HTTPSConnectionPool
from urllib3.exceptions import MaxRetryError, ReadTimeoutError

from ukrscisumm import repositories
from ukrscisumm.fetch import PoliteSession
from ukrscisumm.models import RepositoryProbe
from ukrscisumm.repositories import (
    ApiCheckFailed,
    candidate_api_roots,
    check_api_root,
    filter_repositories,
    probe_repository,
)
from ukrscisumm.settings import load_settings

API = "https://ir.example.org/server/api"


def dspace_responses(api: str) -> dict[str, Any]:
    """Build the JSON bodies a working DSpace 7 REST API returns, keyed by URL."""
    return {
        api: {"type": "root", "dspaceVersion": "DSpace 7.6"},
        f"{api}/core/collections": {"_embedded": {"collections": [{"uuid": "c"}]}},
        f"{api}/discover/search/objects": {
            "_embedded": {
                "searchResult": {
                    "_embedded": {
                        "objects": [{"_embedded": {"indexableObject": {"handle": "1/2"}}}]
                    }
                }
            }
        },
        f"{api}/pid/find": {"type": "item", "_links": {"bundles": {"href": f"{api}/b"}}},
        f"{api}/b": {"_embedded": {"bundles": []}},
    }


class StubSession(PoliteSession):
    """Polite session answering from canned JSON bodies, 404 for any other URL, and firing the
    response hooks like requests does.

    Attributes:
        bodies: JSON bodies keyed by URL without query.
        headers: Headers added to every response.
        failing_hosts: Exceptions raised by every request to a host, keyed by host.

    Args:
        bodies: JSON bodies keyed by URL without query.
        headers: Headers added to every response.
        failing_hosts: Exceptions raised by every request to a host, keyed by host.
    """

    def __init__(
        self,
        bodies: dict[str, Any],
        headers: dict[str, str] | None = None,
        failing_hosts: dict[str, Exception] | None = None,
    ) -> None:
        super().__init__(load_settings().fetch)
        self.bodies = bodies
        self.stub_headers = headers or {}
        self.failing_hosts = failing_hosts or {}
        self.requested: list[str] = []

    def request(self, method: Any, url: Any, *args: Any, **kwargs: Any) -> requests.Response:
        """Answer from the canned bodies, raising HTTPError for unknown URLs."""
        self.requested.append(url)
        if urlparse(url).netloc in self.failing_hosts:
            raise self.failing_hosts[urlparse(url).netloc]
        response = requests.Response()
        response.url = url
        response.status_code = 200 if url in self.bodies else 404
        response.headers.update(self.stub_headers)
        response._content = json.dumps(self.bodies.get(url, {})).encode()
        dispatch_hook("response", self.hooks, response)
        response.raise_for_status()
        return response


def test_candidate_api_roots_cover_server_and_origin_paths() -> None:
    assert candidate_api_roots("https://ela.kpi.ua/server") == [
        "https://ela.kpi.ua/server/api",
        "https://ela.kpi.ua/server/server/api",
        "https://ela.kpi.ua/api",
    ]
    assert candidate_api_roots("https://a.ua/server/api/")[0] == "https://a.ua/server/api"


def test_check_api_root_accepts_working_api() -> None:
    assert check_api_root(StubSession(dspace_responses(API)), API) == (API, "DSpace 7.6")


def test_check_api_root_rejects_api_without_items() -> None:
    bodies = dspace_responses(API)
    bodies[f"{API}/discover/search/objects"] = {"_embedded": {"searchResult": {"_embedded": {}}}}
    with pytest.raises(ApiCheckFailed, match="no item"):
        check_api_root(StubSession(bodies), API)


def test_check_api_root_rejects_non_dspace_json() -> None:
    with pytest.raises(ApiCheckFailed, match="not a DSpace REST root"):
        check_api_root(StubSession({API: {"type": "other"}}), API)


def test_filter_repositories_writes_api_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = dspace_responses(API) | dspace_responses("https://api.other.ua/server/api")
    bodies["https://other.ua/assets/config.json"] = {
        "rest": {"baseUrl": "https://api.other.ua/server"}
    }
    monkeypatch.setattr(repositories, "PoliteSession", lambda settings: StubSession(bodies))
    source, target = tmp_path / "repositories.txt", tmp_path / "dspace.txt"
    report = tmp_path / "probes.json"
    source.write_text(
        "# manifest\nhttps://ir.example.org/\nhttps://other.ua/\nhttps://dead.ua/\n"
        "https://ir.example.org/server\n"
    )
    settings = load_settings()
    probes = filter_repositories(source, target, report, settings.fetch, settings.probe)
    assert [probe.api_root for probe in probes] == [
        API,
        "https://api.other.ua/server/api",
        None,
        API,
    ]
    assert target.read_text() == f"{API}\nhttps://api.other.ua/server/api\n"
    assert [record["url"] for record in json.loads(report.read_text())] == [
        probe.url for probe in probes
    ]


def test_probe_repository_marks_cloudflare_even_when_passing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = StubSession(dspace_responses(API), headers={"server": "cloudflare", "cf-ray": "1"})
    monkeypatch.setattr(repositories, "PoliteSession", lambda settings: stub)
    probe = probe_repository("https://ir.example.org/", load_settings().fetch)
    assert probe.api_root == API
    assert probe.is_behind_cloudflare
    assert not probe.is_challenged


def test_probe_repository_marks_challenge_and_skips_unreachable_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    challenged = StubSession({}, headers={"server": "cloudflare", "cf-mitigated": "challenge"})
    monkeypatch.setattr(repositories, "PoliteSession", lambda settings: challenged)
    probe = probe_repository("https://ir.example.org/", load_settings().fetch)
    assert probe.api_root is None
    assert probe.is_behind_cloudflare and probe.is_challenged

    dead = StubSession({}, failing_hosts={"dead.ua": requests.ConnectionError("refused")})
    monkeypatch.setattr(repositories, "PoliteSession", lambda settings: dead)
    probe = probe_repository("https://dead.ua/", load_settings().fetch)
    assert not probe.is_behind_cloudflare
    assert dead.requested == ["https://dead.ua/api"]


def test_probe_repository_keeps_trying_host_after_read_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = HTTPSConnectionPool("slow.ua")
    timeout = MaxRetryError(pool, "/api", ReadTimeoutError(pool, "/api", "Read timed out."))
    slow = StubSession({}, failing_hosts={"slow.ua": requests.ConnectionError(timeout)})
    monkeypatch.setattr(repositories, "PoliteSession", lambda settings: slow)
    probe_repository("https://slow.ua/", load_settings().fetch)
    assert "https://slow.ua/server/api" in slow.requested


def test_filter_repositories_leaves_out_cloudflare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def probe_stub(url: str, settings: object) -> RepositoryProbe:
        return RepositoryProbe(
            url=url,
            api_root=f"{url}server/api",
            dspace_version="DSpace 7.6",
            is_behind_cloudflare="cf" in url,
            is_challenged=False,
            failures=[],
        )

    monkeypatch.setattr(repositories, "probe_repository", probe_stub)
    source, target = tmp_path / "repositories.txt", tmp_path / "dspace.txt"
    source.write_text("https://cf.ua/\nhttps://plain.ua/\n")
    settings = load_settings()
    probes = filter_repositories(
        source, target, tmp_path / "probes.json", settings.fetch, settings.probe
    )
    assert [probe.is_behind_cloudflare for probe in probes] == [True, False]
    assert target.read_text() == "https://plain.ua/server/api\n"
