import datetime
import hashlib
import logging
import re
import time
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import polars as pl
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
GENERIC_HOST_LABELS = {
    "www",
    "api",
    "dspace",
    "repository",
    "ir",
    "eprints",
    "elib",
    "lib",
    "library",
}
RETRY_STATUSES = (429, 500, 502, 503, 504)
CHUNK_BYTES = 1 << 16
MAX_NAME_BYTES = 255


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
    """Build the document id {repo}-{handle suffix}, skipping host labels made only of generic
    parts: ekhnuir.karazin.ua/handle/123456789/13880 -> ekhnuir-13880,
    dspace.onua.edu.ua/handle/11300/12049 -> onua-12049, api-ir.dpu.edu.ua -> dpu-….

    Args:
        handle_url: Repository handle URL.

    Returns:
        The document id.
    """
    parsed = urlparse(handle_url)
    labels = parsed.netloc.split(".")
    repository = next(
        (label for label in labels if not set(label.split("-")) <= GENERIC_HOST_LABELS),
        parsed.netloc,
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


def stored_name(name: str) -> str:
    """Name a bronze file is stored under locally: the name itself, or for a name longer than the
    255 bytes ext4 allows, its start, a hash of the whole name and its extension.

    Args:
        name: File name as the receipt records it.

    Returns:
        A file name of at most 255 bytes, distinct for distinct names.
    """
    if len(name.encode()) <= MAX_NAME_BYTES:
        return name
    path = Path(name)
    tail = f"-{hashlib.sha256(name.encode()).hexdigest()[:12]}{path.suffix}"
    room = MAX_NAME_BYTES - len(tail.encode())
    return path.stem.encode()[:room].decode(errors="ignore") + tail


def is_pdf(name: str) -> bool:
    """Check whether a file is a PDF by its extension.

    Args:
        name: File name.

    Returns:
        Whether it ends in .pdf, ignoring case.
    """
    return Path(name).suffix.lower() == ".pdf"


def hal_list(
    session: PoliteSession, href: str, key: str, params: dict[str, str] | None = None
) -> Iterator[dict[str, Any]]:
    """Iterate over every object of a paginated HAL list. DSpace drops options such as embed
    from its next links, so the given query parameters are sent with every page.

    Args:
        session: HTTP session.
        href: URL of the first page.
        key: Key of the objects under _embedded.
        params: Query parameters sent with every page.

    Yields:
        Raw DSpace objects.
    """
    next_href: str | None = href
    while next_href:
        page_size = {"size": session.settings.page_size} if "size=" not in next_href else {}
        page = session.get(next_href, params=page_size | (params or {}) or None).json()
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
    path = folder / stored_name(name)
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


def fetch_record(
    session: PoliteSession,
    api_base: str,
    item: dict[str, Any],
    given_url: str,
    handle_url: str,
    folder: Path,
) -> Receipt:
    """Save a DSpace item into a bronze folder as is: item.json, collection.json,
    bitstreams.json with every original bitstream, the original PDFs and, last, receipt.json.
    Other files, such as videos and archives, are listed but not downloaded.

    Args:
        session: HTTP session.
        api_base: REST API root of the repository.
        item: Raw item.
        given_url: URL the item was asked for.
        handle_url: Handle URL of the item.
        folder: Bronze folder of the item.

    Returns:
        The receipt of the fetch.
    """
    folder.mkdir(parents=True, exist_ok=True)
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
    files = [
        download_bitstream(session, bitstream, folder)
        for bitstream in bitstreams
        if is_pdf(safe_name(bitstream["name"]))
    ]
    receipt = Receipt(
        given_url=given_url,
        handle_url=handle_url,
        handle=item.get("handle") or "",
        item_uuid=item.get("uuid"),
        api_base=api_base,
        fetched_at=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        files=files,
    )
    save_json(folder / "receipt.json", receipt)
    logger.info(
        "%s: %d files, %d bytes, collection=%r",
        folder.name,
        len(files),
        sum(file.bytes for file in files),
        collection.get("name", ""),
    )
    return receipt


def fetch_item(given_url: str, root: Path, session: PoliteSession) -> None:
    """Fetch one DSpace item given by its handle URL into bronze/{doc_id}/, see fetch_record. An
    item counts as fetched only once receipt.json is written, so a finished item is skipped and a
    half-done one refetched.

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
    api_base = f"{parsed.scheme}://{parsed.netloc}/server/api"
    folder = Layers(root).bronze / doc_id_of(handle_url)
    if (folder / "receipt.json").exists():
        logger.info("%s: already fetched, skipping", folder.name)
        return
    item = session.get(f"{api_base}/pid/find", params={"id": match.group(1)}).json()
    fetch_record(session, api_base, item, given_url, handle_url, folder)


def fetch_candidate(
    session: PoliteSession, api_root: str, uuid: str, handle: str, root: Path
) -> Receipt | None:
    """Fetch one harvested item by its REST API root and uuid into bronze/{doc_id}/, see
    fetch_record. The API root is used as is, since its host can differ from the UI host of the
    handle URLs; the document id comes from the API host.

    Args:
        session: HTTP session.
        api_root: REST API root of the repository.
        uuid: DSpace uuid of the item.
        handle: Handle of the item, {prefix}/{suffix}.
        root: Data root.

    Returns:
        The receipt, None when the item was already fetched.
    """
    parsed = urlparse(api_root)
    folder = Layers(root).bronze / doc_id_of(f"{parsed.scheme}://{parsed.netloc}/handle/{handle}")
    if (folder / "receipt.json").exists():
        return None
    item_url = f"{api_root}/core/items/{uuid}"
    item = session.get(item_url).json()
    return fetch_record(
        session, api_root, item, item_url, f"https://hdl.handle.net/{handle}", folder
    )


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


def fetch_repository_candidates(
    api_root: str, candidates: list[dict[str, str]], root: Path, settings: FetchSettings
) -> list[tuple[str, str]]:
    """Fetch the candidates of one repository one by one with its own polite session, going on
    after a failure and logging the bytes downloaded so far.

    Args:
        api_root: REST API root of the repository.
        candidates: Candidate rows with uuid and handle.
        root: Data root.
        settings: Fetcher options.

    Returns:
        (item URL, error) per failed item; rerunning retries them.
    """
    session = PoliteSession(settings)
    failed, total_bytes = [], 0
    for k, candidate in enumerate(candidates, 1):
        try:
            receipt = fetch_candidate(
                session, api_root, candidate["uuid"], candidate["handle"], root
            )
        except (requests.RequestException, ValueError, KeyError, OSError) as error:
            failed.append((f"{api_root}/core/items/{candidate['uuid']}", repr(error)))
            logger.error("FAILED %s %s: %s", api_root, candidate["uuid"], error)
            continue
        if receipt:
            total_bytes += sum(file.bytes for file in receipt.files)
            logger.info(
                "%s [%d/%d] %.2f GB so far", api_root, k, len(candidates), total_bytes / 1e9
            )
    logger.info("%s: %d candidates, %d failed", api_root, len(candidates), len(failed))
    return failed


def fetch_candidates(root: Path, settings: FetchSettings) -> list[tuple[str, str]]:
    """Bronze: fetch every candidate of bronze/_prefilter/catalog.parquet into bronze,
    repositories in parallel, each with its own polite session. Finished items are skipped, so
    the step can be stopped and rerun at any time.

    Args:
        root: Data root.
        settings: Fetcher options, workers sets how many repositories run at once.

    Returns:
        (item URL, error) per failed item; rerunning retries them.
    """
    catalog = pl.read_parquet(Layers(root).prefilter / "catalog.parquet")
    candidates = catalog.filter("is_candidate").select("api_root", "uuid", "handle")
    groups = {
        str(group["api_root"][0]): group.to_dicts()
        for group in candidates.partition_by("api_root", maintain_order=True)
    }
    logger.info("fetch: %d candidates in %d repositories", candidates.height, len(groups))
    with ThreadPoolExecutor(settings.workers) as executor:
        failures = executor.map(
            lambda api_root: fetch_repository_candidates(
                api_root, groups[api_root], root, settings
            ),
            groups,
        )
        failed = [failure for repository_failures in failures for failure in repository_failures]
    if failed:
        logger.warning("%d failed (rerun the same command to retry them)", len(failed))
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
