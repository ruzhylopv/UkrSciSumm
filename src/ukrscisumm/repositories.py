import logging
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from urllib3.exceptions import ReadTimeoutError

from ukrscisumm.fetch import PoliteSession, read_handle_list
from ukrscisumm.models import RepositoryProbe
from ukrscisumm.settings import FetchSettings, ProbeSettings
from ukrscisumm.storage import save_json, write_text

logger = logging.getLogger(__name__)


class ApiCheckFailed(Exception):
    """A candidate API root that does not serve a usable DSpace 7+ REST API.

    Attributes:
        reason: Which check failed and why.

    Args:
        reason: Which check failed and why.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def candidate_api_roots(url: str) -> list[str]:
    """List the URLs where the DSpace REST API of a repository may live, most likely first: the
    URL itself when it already ends in /api, {url}/api for a server URL such as
    https://ela.kpi.ua/server, then {url}/server/api and the same two under the bare origin.

    Args:
        url: Repository URL as listed in the manifest.

    Returns:
        Distinct candidate API roots without a trailing slash.
    """
    base = url.rstrip("/")
    parsed = urlparse(base)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    candidates = [base] if parsed.path.endswith("/api") else []
    candidates += [f"{base}/api", f"{base}/server/api", f"{origin}/server/api", f"{origin}/api"]
    return list(dict.fromkeys(candidates))


def configured_api_roots(
    session: PoliteSession, url: str, unreachable_hosts: set[str]
) -> Iterator[str]:
    """Read the REST base URL from the DSpace Angular UI configuration (assets/config.json), which
    names the API host when it differs from the UI host, as for ir.dpu.edu.ua.

    Args:
        session: HTTP session.
        url: Repository URL as listed in the manifest.
        unreachable_hosts: Hosts not to contact, read when each configuration is requested.

    Yields:
        API roots named by the UI configuration of the URL and of its origin.
    """
    parsed = urlparse(url.rstrip("/"))
    origin = f"{parsed.scheme}://{parsed.netloc}"
    for ui_base in dict.fromkeys([url.rstrip("/"), origin]):
        if urlparse(ui_base).netloc in unreachable_hosts:
            continue
        try:
            rest = get_json(session, f"{ui_base}/assets/config.json").get("rest")
        except ApiCheckFailed as failure:
            logger.info("no UI configuration: %s", failure.reason)
            continue
        if isinstance(rest, dict) and rest.get("baseUrl"):
            yield f"{str(rest['baseUrl']).rstrip('/')}/api"


def get_json(
    session: PoliteSession, url: str, params: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Fetch a URL and decode its JSON object, turning HTTP, network and decoding errors and
    non-object bodies into ApiCheckFailed.

    Args:
        session: HTTP session.
        url: Request URL.
        params: Query parameters.

    Returns:
        The decoded JSON object.
    """
    try:
        body = session.get(url, params=params).json()
    except requests.RequestException as error:
        raise ApiCheckFailed(f"{url}: {error}") from error
    except ValueError as error:
        raise ApiCheckFailed(f"{url}: not JSON") from error
    if not isinstance(body, dict):
        raise ApiCheckFailed(f"{url}: not a JSON object")
    return body


def is_cloudflare_response(response: requests.Response) -> bool:
    """Tell whether a response passed through Cloudflare, by its Server or CF-Ray header.

    Args:
        response: Any HTTP response, successful or not.

    Returns:
        Whether Cloudflare served the response.
    """
    return (
        response.headers.get("server", "").lower() == "cloudflare" or "cf-ray" in response.headers
    )


def is_challenge_response(response: requests.Response) -> bool:
    """Tell whether Cloudflare answered with a bot challenge instead of the requested resource.

    Args:
        response: Any HTTP response, successful or not.

    Returns:
        Whether the response is a Cloudflare challenge.
    """
    return response.headers.get("cf-mitigated", "").lower() == "challenge"


def is_host_unreachable(error: BaseException | None) -> bool:
    """Tell whether a request failed because the host could not be reached at all: refused, DNS
    failure, TLS failure or connect timeout. A read timeout means the host is up but slow on that
    path, even when requests reports it as a ConnectionError once the retries are spent.

    Args:
        error: Exception that made a request fail, possibly None.

    Returns:
        Whether other paths on the same host are pointless to try.
    """
    if not isinstance(error, requests.ConnectionError):
        return False
    reason = getattr(error.args[0], "reason", None) if error.args else None
    return not isinstance(reason, ReadTimeoutError)


def check_api_root(session: PoliteSession, api_root: str) -> tuple[str, str]:
    """Check that an API root serves every DSpace 7+ REST endpoint the fetcher relies on, raising
    ApiCheckFailed at the first check that fails.

    The checks run in order: the root document is a HAL root with a DSpace version, core/
    collections lists at least one collection, discover/search/objects finds an item with a
    handle, pid/find resolves that handle to an item, and the item's bundles link lists bundles.

    Args:
        session: HTTP session.
        api_root: Candidate API root, such as https://ela.kpi.ua/server/api.

    Returns:
        The API root after redirects, without a trailing slash, and the reported DSpace version.
    """
    try:
        response = session.get(api_root)
        root = response.json()
    except requests.RequestException as error:
        raise ApiCheckFailed(f"{api_root}: {error}") from error
    except ValueError as error:
        raise ApiCheckFailed(f"{api_root}: root is not JSON") from error
    if not isinstance(root, dict) or root.get("type") != "root" or "dspaceVersion" not in root:
        raise ApiCheckFailed(f"{api_root}: not a DSpace REST root")
    resolved = response.url.rstrip("/")

    collections = get_json(session, f"{resolved}/core/collections", {"size": 1})
    if not collections.get("_embedded", {}).get("collections"):
        raise ApiCheckFailed(f"{resolved}: core/collections lists no collections")

    search = get_json(
        session, f"{resolved}/discover/search/objects", {"dsoType": "ITEM", "size": 1}
    )
    objects = search.get("_embedded", {}).get("searchResult", {}).get("_embedded", {})
    found = objects.get("objects") or [{}]
    handle = found[0].get("_embedded", {}).get("indexableObject", {}).get("handle")
    if not handle:
        raise ApiCheckFailed(f"{resolved}: discover/search/objects finds no item with a handle")

    item = get_json(session, f"{resolved}/pid/find", {"id": handle})
    bundles_href = item.get("_links", {}).get("bundles", {}).get("href")
    if item.get("type") != "item" or not bundles_href:
        raise ApiCheckFailed(f"{resolved}: pid/find does not resolve {handle} to an item")

    bundles = get_json(session, bundles_href)
    if "bundles" not in bundles.get("_embedded", {}):
        raise ApiCheckFailed(f"{resolved}: bundles of {handle} are not listed")
    logger.info("%s: %s, checks passed", resolved, root["dspaceVersion"])
    return resolved, str(root["dspaceVersion"])


def probe_repository(url: str, settings: FetchSettings) -> RepositoryProbe:
    """Find the DSpace 7+ REST API root of a repository and note whether it sits behind
    Cloudflare. The candidates derived from its URL are tried first, then the API roots named by
    its UI configuration; candidates on a host that proved unreachable are skipped.

    Args:
        url: Repository URL as listed in the manifest.
        settings: Fetcher options of the probing session.

    Returns:
        The probe outcome, with the first API root passing every check if there is one.
    """
    session = PoliteSession(settings)
    responses: list[requests.Response] = []
    session.hooks["response"].append(lambda response, *_, **__: responses.append(response))
    tried: set[str] = set()
    unreachable_hosts: set[str] = set()
    failures: list[str] = []
    api_root, dspace_version = None, None
    for candidate in chain(
        candidate_api_roots(url), configured_api_roots(session, url, unreachable_hosts)
    ):
        host = urlparse(candidate).netloc
        if candidate in tried or host in unreachable_hosts:
            continue
        tried.add(candidate)
        try:
            api_root, dspace_version = check_api_root(session, candidate)
            break
        except ApiCheckFailed as failure:
            logger.info("%s: %s", url, failure.reason)
            failures.append(failure.reason)
            if is_host_unreachable(failure.__cause__):
                unreachable_hosts.add(host)
    probe = RepositoryProbe(
        url=url,
        api_root=api_root,
        dspace_version=dspace_version,
        is_behind_cloudflare=any(is_cloudflare_response(response) for response in responses),
        is_challenged=any(is_challenge_response(response) for response in responses),
        failures=failures,
    )
    if not api_root:
        logger.warning("%s: no DSpace REST API found", url)
    if probe.is_behind_cloudflare:
        logger.info("%s: behind Cloudflare, challenged=%s", url, probe.is_challenged)
    return probe


def filter_repositories(
    source: Path,
    target: Path,
    report: Path,
    fetch_settings: FetchSettings,
    probe_settings: ProbeSettings,
) -> list[RepositoryProbe]:
    """Probe every repository of a manifest; write the API roots of those serving a DSpace 7+
    REST API with no sign of Cloudflare, one per line in manifest order, each root once, and the
    probe outcome of every repository, Cloudflare marks included, as a JSON report.

    Args:
        source: Manifest of repository URLs, «#» starts a comment.
        target: Output manifest of API roots not behind Cloudflare.
        report: Output JSON list of probe outcomes, one per repository in manifest order.
        fetch_settings: Fetcher options, of which the timeout and retries are overridden.
        probe_settings: Probing options.

    Returns:
        The probe outcomes in manifest order.
    """
    urls = read_handle_list(source)
    settings = fetch_settings.model_copy(
        update={
            "timeout_seconds": probe_settings.timeout_seconds,
            "retries": probe_settings.retries,
        }
    )
    with ThreadPoolExecutor(probe_settings.workers) as executor:
        probes = list(executor.map(lambda url: probe_repository(url, settings), urls))
    api_roots = list(
        dict.fromkeys(
            probe.api_root for probe in probes if probe.api_root and not probe.is_behind_cloudflare
        )
    )
    write_text(target, "".join(f"{api_root}\n" for api_root in api_roots))
    save_json(report, probes)
    logger.info(
        "%d of %d repositories serve a DSpace REST API without Cloudflare; "
        "%d behind Cloudflare, %d challenged",
        len(api_roots),
        len(urls),
        sum(probe.is_behind_cloudflare for probe in probes),
        sum(probe.is_challenged for probe in probes),
    )
    return probes
