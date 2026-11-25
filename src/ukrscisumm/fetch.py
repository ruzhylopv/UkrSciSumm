import datetime
import hashlib
import logging
import re
import time
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from ukrscisumm.models import FileReceipt, Receipt
from ukrscisumm.pipeline import Layers
from ukrscisumm.settings import FetchSettings
from ukrscisumm.storage import save_json, write_text

logger = logging.getLogger(__name__)

UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
OAI_NAMESPACES = {"o": "http://www.openarchives.org/OAI/2.0/"}
GENERIC_HOST_LABELS = {"www", "dspace", "repository", "ir", "eprints", "elib", "lib", "library"}
RETRY_STATUSES = (429, 500, 502, 503, 504)
CHUNK_BYTES = 1 << 16


class ListingMethod(StrEnum):
    """How the items of a collection are listed: REST discovery search or OAI-PMH."""

    REST = "rest"
    OAI = "oai"


class PoliteSession(requests.Session):
    """HTTP session for university repositories: pauses before every request, retries connection
    errors, 429 and 5xx with exponential backoff (honouring Retry-After), and raises on HTTP
    errors once the retries are spent.

    Attributes:
        settings: Fetcher options.

    Args:
        settings: Fetcher options.
    """

    def __init__(self, settings: FetchSettings) -> None:
        super().__init__()
        self.settings = settings
        self.headers["User-Agent"] = settings.user_agent
        retry = Retry(
            total=settings.retries,
            backoff_factor=settings.backoff_factor,
            status_forcelist=RETRY_STATUSES,
            allowed_methods=frozenset({"GET"}),
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry)
        self.mount("https://", adapter)
        self.mount("http://", adapter)

    def request(self, method: Any, url: Any, *args: Any, **kwargs: Any) -> requests.Response:
        """Send a request after the pause, with the default timeout, raising on HTTP errors.

        Args:
            method: HTTP method.
            url: Request URL.
            *args: Passed to requests.Session.request.
            **kwargs: Passed to requests.Session.request.

        Returns:
            The successful response.
        """
        time.sleep(self.settings.pause_seconds)
        kwargs.setdefault("timeout", self.settings.timeout_seconds)
        response = super().request(method, url, *args, **kwargs)
        response.raise_for_status()
        return response


def resolve_handle(session: PoliteSession, url: str) -> str:
    """Follow a global resolver link (https://hdl.handle.net/11300/12049) to the repository's
    own handle URL (https://dspace.onua.edu.ua/handle/11300/12049).

    Args:
        session: HTTP session.
        url: Handle URL or resolver link.

    Returns:
        The repository handle URL; repository URLs are returned as is. A ValueError is raised
        when the resolver redirects elsewhere.
    """
    if urlparse(url).netloc != "hdl.handle.net":
        return url
    location = session.get(url, allow_redirects=False).headers.get("location", "")
    if "/handle/" not in urlparse(location).path:
        raise ValueError(f"{url} redirects to {location!r}, not a handle URL")
    return location


def doc_id_of(handle_url: str) -> str:
    """Build the document id {repo}-{handle suffix}, skipping generic host labels:
    ekhnuir.karazin.ua/handle/123456789/13880 -> ekhnuir-13880,
    dspace.onua.edu.ua/handle/11300/12049 -> onua-12049.

    Args:
        handle_url: Repository handle URL.

    Returns:
        The document id.
    """
    parsed = urlparse(handle_url)
    labels = parsed.netloc.split(".")
    repository = next(
        (label for label in labels if label not in GENERIC_HOST_LABELS), parsed.netloc
    )
    return f"{repository}-{parsed.path.rstrip('/').rsplit('/', 1)[-1]}"


def safe_name(name: str) -> str:
    """Make a bitstream name safe as a file name.

    Args:
        name: Bitstream name.

    Returns:
        The name with path and reserved characters replaced by «_».
    """
    return re.sub(r'[\\/:*?"<>|]', "_", name).strip() or "file.bin"


def hal_list(session: PoliteSession, href: str, key: str) -> Iterator[dict[str, Any]]:
    """Iterate over every object of a paginated HAL list.

    Args:
        session: HTTP session.
        href: URL of the first page.
        key: Key of the objects under _embedded.

    Yields:
        Raw DSpace objects.
    """
    next_href: str | None = href
    while next_href:
        params = {"size": session.settings.page_size} if "size=" not in next_href else None
        page = session.get(next_href, params=params).json()
        yield from page.get("_embedded", {}).get(key, [])
        next_href = page.get("_links", {}).get("next", {}).get("href")


def download_bitstream(
    session: PoliteSession, bitstream: dict[str, Any], folder: Path
) -> FileReceipt:
    """Download a bitstream unchanged, hashing it on the way.

    Args:
        session: HTTP session.
        bitstream: Raw DSpace bitstream.
        folder: Target folder.

    Returns:
        Name, size, SHA-256 and whether the MD5 matches the repository checksum.
    """
    name = safe_name(bitstream["name"])
    path = folder / name
    sha256, md5 = hashlib.sha256(), hashlib.md5()
    response = session.get(bitstream["_links"]["content"]["href"], stream=True)
    with path.open("wb") as file:
        for chunk in response.iter_content(CHUNK_BYTES):
            file.write(chunk)
            sha256.update(chunk)
            md5.update(chunk)
    md5_expected = (bitstream.get("checkSum") or {}).get("value")
    return FileReceipt(
        name=name,
        bytes=path.stat().st_size,
        sha256=sha256.hexdigest(),
        md5_ok=md5_expected == md5.hexdigest() if md5_expected else None,
    )


def fetch_item(given_url: str, root: Path, session: PoliteSession) -> None:
    """Fetch one DSpace item into bronze/{doc_id}/ as is: item.json, collection.json,
    bitstreams.json, the original files and receipt.json. An item counts as fetched only once
    receipt.json is written, so a finished item is skipped and a half-done one refetched.

    Args:
        given_url: Repository handle URL or hdl.handle.net link.
        root: Data root.
        session: HTTP session.
    """
    handle_url = resolve_handle(session, given_url)
    parsed = urlparse(handle_url)
    match = re.search(r"/handle/(\d+/\d+)", parsed.path)
    if not match:
        raise ValueError(f"not a handle URL: {handle_url}")
    handle = match.group(1)
    api_base = f"{parsed.scheme}://{parsed.netloc}/server/api"
    doc_id = doc_id_of(handle_url)
    folder = Layers(root).bronze / doc_id
    if (folder / "receipt.json").exists():
        logger.info("%s: already fetched, skipping", doc_id)
        return
    folder.mkdir(parents=True, exist_ok=True)

    item = session.get(f"{api_base}/pid/find", params={"id": handle}).json()
    save_json(folder / "item.json", item)
    links = item.get("_links", {})
    collection = (
        session.get(links["owningCollection"]["href"]).json() if "owningCollection" in links else {}
    )
    save_json(folder / "collection.json", collection)
    bundles = session.get(links["bundles"]["href"]).json()["_embedded"]["bundles"]
    bitstreams = [
        bitstream
        for bundle in bundles
        if bundle.get("name") == "ORIGINAL"
        for bitstream in hal_list(session, bundle["_links"]["bitstreams"]["href"], "bitstreams")
    ]
    save_json(folder / "bitstreams.json", bitstreams)
    files = [download_bitstream(session, bitstream, folder) for bitstream in bitstreams]
    fetched_at = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    receipt = Receipt(
        given_url=given_url,
        handle_url=handle_url,
        handle=handle,
        item_uuid=item.get("uuid"),
        api_base=api_base,
        fetched_at=fetched_at,
        files=files,
    )
    save_json(folder / "receipt.json", receipt)
    logger.info("%s: %d files, collection=%r", doc_id, len(files), collection.get("name", ""))


def resolve_scope(
    session: PoliteSession, reference: str, default_host: str
) -> tuple[str, dict[str, Any]]:
    """Resolve a collection or community given as a handle, handle URL, page URL or uuid.

    Args:
        session: HTTP session.
        reference: 123456789/10744, its handle URL, a .../collections/{uuid} or
            .../communities/{uuid} page URL, or a bare uuid.
        default_host: Repository of a bare handle or uuid.

    Returns:
        Repository host and the raw DSpace object. A ValueError is raised for anything else.
    """
    parsed = urlparse(reference)
    host = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme else default_host
    api = f"{host}/server/api"
    if match := re.search(r"/(collections|communities)/(" + UUID.pattern + ")", reference):
        return host, session.get(f"{api}/core/{match.group(1)}/{match.group(2)}").json()
    if match := re.search(r"(?:^|/handle/)(\d+/\d+)$", reference.rstrip("/")):
        return host, session.get(f"{api}/pid/find", params={"id": match.group(1)}).json()
    if UUID.fullmatch(reference):
        for kind in ("collections", "communities"):
            try:
                return host, session.get(f"{api}/core/{kind}/{reference}").json()
            except requests.HTTPError:
                logger.info("%s is not one of the %s", reference, kind)
    raise ValueError(f"not a collection or community: {reference}")


def collections_of(session: PoliteSession, scope: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a scope into collections: a collection is itself, a community is every collection
    inside it, recursively through subcommunities.

    Args:
        session: HTTP session.
        scope: Raw collection or community.

    Returns:
        Raw collections.
    """
    if scope["type"] == "collection":
        return [scope]
    if scope["type"] != "community":
        raise ValueError(f"{scope.get('handle')} is a {scope['type']}, not a collection")
    collections = list(hal_list(session, scope["_links"]["collections"]["href"], "collections"))
    for community in hal_list(session, scope["_links"]["subcommunities"]["href"], "subcommunities"):
        collections += collections_of(session, community)
    return collections


def items_rest(session: PoliteSession, host: str, collection: dict[str, Any]) -> Iterator[str]:
    """List the item handles of a collection with a discovery search scoped to it, page by page.

    Args:
        session: HTTP session.
        host: Repository host.
        collection: Raw collection.

    Yields:
        Item handles.
    """
    page, total = 0, 1
    while page < total:
        params = {
            "scope": collection["uuid"],
            "dsoType": "ITEM",
            "size": session.settings.page_size,
            "page": page,
        }
        response = session.get(f"{host}/server/api/discover/search/objects", params=params).json()
        result = response["_embedded"]["searchResult"]
        for found in result["_embedded"]["objects"]:
            yield found["_embedded"]["indexableObject"]["handle"]
        page, total = page + 1, result["page"]["totalPages"]


def items_oai(session: PoliteSession, host: str, collection: dict[str, Any]) -> Iterator[str]:
    """List the item handles of a collection through OAI-PMH: set col_{prefix}_{suffix}, pages
    chained by resumptionToken, deleted records skipped.

    Args:
        session: HTTP session.
        host: Repository host.
        collection: Raw collection.

    Yields:
        Item handles.
    """
    params: dict[str, str] | None = {
        "verb": "ListIdentifiers",
        "metadataPrefix": "oai_dc",
        "set": "col_" + collection["handle"].replace("/", "_"),
    }
    while params:
        response = session.get(f"{host}/server/oai/request", params=params)
        tree = ElementTree.fromstring(response.content)
        error = tree.find("o:error", OAI_NAMESPACES)
        if error is not None:
            if error.get("code") == "noRecordsMatch":
                return
            raise RuntimeError(f"OAI-PMH {error.get('code')}: {error.text}")
        for header in tree.iterfind(".//o:header", OAI_NAMESPACES):
            identifier = header.findtext("o:identifier", namespaces=OAI_NAMESPACES)
            if header.get("status") != "deleted" and identifier:
                yield identifier.rsplit(":", 1)[-1]
        token = tree.findtext(".//o:resumptionToken", namespaces=OAI_NAMESPACES)
        params = {"verb": "ListIdentifiers", "resumptionToken": token} if token else None


def list_items(
    session: PoliteSession, host: str, collection: dict[str, Any], method: ListingMethod
) -> list[str]:
    """List the item handles of a collection. REST is the reference, since the OAI index can lag
    (ekhnuir, 30.10.2026: 16 of the 30 items of 123456789/10744); OAI-PMH is used when asked or
    when REST fails.

    Args:
        session: HTTP session.
        host: Repository host.
        collection: Raw collection.
        method: Listing method.

    Returns:
        Item handles.
    """
    if method == ListingMethod.REST:
        try:
            return list(items_rest(session, host, collection))
        except (requests.RequestException, KeyError) as error:
            logger.warning(
                "REST search failed for %s (%r), falling back to OAI-PMH",
                collection["handle"],
                error,
            )
    return list(items_oai(session, host, collection))


def collect_scopes(
    session: PoliteSession, references: list[str], default_host: str, method: ListingMethod
) -> tuple[list[dict[str, Any]], list[tuple[dict[str, Any], list[str]]]]:
    """List the items of collections and communities, every item once, under the first collection
    it was found in (an item can sit in several).

    Args:
        session: HTTP session.
        references: Collections or communities, see resolve_scope.
        default_host: Repository of bare handles and uuids.
        method: Listing method.

    Returns:
        The resolved scopes, and (collection, item handle URLs) per collection.
    """
    seen: set[str] = set()
    groups, scopes = [], []
    for reference in references:
        host, scope = resolve_scope(session, reference, default_host)
        scopes.append(scope)
        collections = collections_of(session, scope)
        logger.info(
            "%s %s «%s»: %d collection(s)",
            scope["type"],
            scope["handle"],
            scope["name"],
            len(collections),
        )
        for collection in collections:
            urls = [
                f"{host}/handle/{handle}"
                for handle in list_items(session, host, collection, method)
            ]
            new = [url for url in urls if url not in seen]
            seen.update(new)
            groups.append((collection, new))
            logger.info(
                "  %s «%s»: %d items, %d not listed before",
                collection["handle"],
                collection["name"],
                len(urls),
                len(new),
            )
    return scopes, groups


def save_list(
    root: Path,
    references: list[str],
    scopes: list[dict[str, Any]],
    groups: list[tuple[dict[str, Any], list[str]]],
    method: ListingMethod,
) -> tuple[Path, Path | None]:
    """Save the listed items to {root}/handles/{date}_{scope}.txt. The scope is made of the
    resolved handles, so the same collection given as a handle, URL or uuid gets the same name;
    «#» lines say where the items come from, and the file works with --from-file.

    Args:
        root: Data root.
        references: Scopes as given.
        scopes: Resolved scopes.
        groups: (collection, item handle URLs) per collection.
        method: Listing method.

    Returns:
        The saved list and the previous list for the same scope, if any.
    """
    scope_name = "+".join(scope["handle"].replace("/", "_") for scope in scopes)
    folder = root / "handles"
    previous = sorted(folder.glob(f"*_{scope_name}.txt"))
    path = folder / f"{datetime.date.today().isoformat()}_{scope_name}.txt"
    now = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    lines = [
        f"# listed {now} via {method} from: " + " ".join(references),
        f"# {sum(len(urls) for _, urls in groups)} items in {len(groups)} collection(s)",
    ]
    for collection, urls in groups:
        name = f"{collection['handle']} {collection['uuid']} «{collection['name']}»"
        lines += ["", f"# collection {name}: {len(urls)}", *urls]
    write_text(path, "\n".join(lines) + "\n")
    previous = [other for other in previous if other != path]
    return path, previous[-1] if previous else None


def read_handle_list(path: Path) -> list[str]:
    """Read a list of handle URLs, one per line; «#» starts a comment line.

    Args:
        path: List file.

    Returns:
        Unique URLs in file order.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    return list(
        dict.fromkeys(line.strip() for line in lines if line.strip() and not line.startswith("#"))
    )


def fetch_items(urls: list[str], root: Path, session: PoliteSession) -> list[tuple[str, str]]:
    """Fetch items one by one, going on after a failure.

    Args:
        urls: Item handle URLs.
        root: Data root.
        session: HTTP session.

    Returns:
        (URL, error) per failed item; rerunning the same command retries them.
    """
    failed = []
    for k, url in enumerate(urls, 1):
        logger.info("[%d/%d] %s", k, len(urls), url)
        try:
            fetch_item(url, root, session)
        except (requests.RequestException, ValueError, KeyError, OSError) as error:
            failed.append((url, repr(error)))
            logger.error("FAILED %s: %s", url, error)
    if failed:
        logger.warning("%d failed (rerun the same command to retry them):", len(failed))
        for url, error in failed:
            logger.warning("  %s  %s", url, error)
    return failed


def list_collections(
    session: PoliteSession,
    references: list[str],
    default_host: str,
    method: ListingMethod,
    root: Path,
) -> list[str]:
    """List the items of collections or communities, save the list and report what is new or
    gone since the previous list for the same scope: new items are fresh defenses for the test
    set.

    Args:
        session: HTTP session.
        references: Collections or communities, see resolve_scope.
        default_host: Repository of bare handles and uuids.
        method: Listing method.
        root: Data root.

    Returns:
        Item handle URLs.
    """
    scopes, groups = collect_scopes(session, references, default_host, method)
    path, previous = save_list(root, references, scopes, groups, method)
    listed = [url for _, urls in groups for url in urls]
    logger.info("%d items listed -> %s", len(listed), path)
    if previous:
        old = set(read_handle_list(previous))
        new, gone = [url for url in listed if url not in old], sorted(old - set(listed))
        logger.info("since %s: %d new, %d gone", previous.name, len(new), len(gone))
        for url in new:
            logger.info("  + %s", url)
        for url in gone:
            logger.info("  - %s", url)
    return listed
