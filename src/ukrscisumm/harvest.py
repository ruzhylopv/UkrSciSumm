import datetime
import gzip
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from ukrscisumm.fetch import PoliteSession, hal_list
from ukrscisumm.models import HarvestReceipt
from ukrscisumm.pipeline import Layers
from ukrscisumm.settings import FetchSettings
from ukrscisumm.storage import save_json

logger = logging.getLogger(__name__)

PATH_SEPARATOR = " > "
SKIPPED_FIELDS = {"dc.description.provenance"}
SEARCH_SORT = "dc.date.accessioned,ASC"


def utc_now() -> str:
    """Return the current UTC time as ISO 8601 with seconds."""
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def repository_folder(layers: Layers, api_root: str) -> Path:
    """Return the metadata folder of a repository, named after the host of its API root.

    Args:
        layers: Data layers.
        api_root: REST API root of the repository.

    Returns:
        bronze/_metadata/{netloc}/.
    """
    return layers.metadata / urlparse(api_root).netloc


def harvest_collections(session: PoliteSession, api_root: str) -> dict[str, dict[str, str]]:
    """List every collection of a repository with its path through the community tree.

    Args:
        session: HTTP session.
        api_root: REST API root of the repository.

    Returns:
        Collection uuid -> {"handle", "name", "path"}, where path is «Community > Subcommunity >
        Collection».
    """
    embed = {"embed": "parentCommunity"}
    communities = {
        community["uuid"]: community
        for community in hal_list(session, f"{api_root}/core/communities", "communities", embed)
    }

    def path_of(dso: dict[str, Any]) -> list[str]:
        parent = (dso.get("_embedded") or {}).get("parentCommunity")
        if not parent:
            return [dso["name"]]
        return [*path_of(communities.get(parent["uuid"], parent)), dso["name"]]

    return {
        collection["uuid"]: {
            "handle": collection.get("handle") or "",
            "name": collection["name"],
            "path": PATH_SEPARATOR.join(path_of(collection)),
        }
        for collection in hal_list(session, f"{api_root}/core/collections", "collections", embed)
    }


def compact_item(found: dict[str, Any]) -> dict[str, Any]:
    """Reduce a discovery search hit to the item fields the harvest keeps.

    Args:
        found: Raw search result object with the item and its embedded owning collection.

    Returns:
        uuid, handle, collection (owning collection uuid or None), modified, and metadata as
        field -> list of values.
    """
    item = found["_embedded"]["indexableObject"]
    collection = (item.get("_embedded") or {}).get("owningCollection") or {}
    return {
        "uuid": item["uuid"],
        "handle": item.get("handle"),
        "collection": collection.get("uuid"),
        "modified": item.get("lastModified"),
        "metadata": {
            field: [value["value"] for value in values]
            for field, values in item.get("metadata", {}).items()
            if field not in SKIPPED_FIELDS
        },
    }


def read_partial_pages(path: Path) -> list[dict[str, Any]]:
    """Read the pages saved by an interrupted harvest, ignoring a truncated last line.

    Args:
        path: items.partial.jsonl, one {"page", "expected", "items"} line per page.

    Returns:
        The complete pages in file order, empty when the file does not exist.
    """
    if not path.exists():
        return []
    pages = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            pages.append(json.loads(line))
        except json.JSONDecodeError:
            logger.info("%s: skipping a truncated page line", path)
    return pages


def harvest_repository(
    api_root: str, layers: Layers, settings: FetchSettings, should_refresh: bool = False
) -> HarvestReceipt:
    """Harvest the metadata of every item of a repository into bronze/_metadata/{netloc}/:
    collections.json, items.jsonl.gz and, last, receipt.json. A finished repository is skipped
    unless refreshed.

    Items are listed with the discovery search sorted by accession date ascending, so items added
    during the harvest go to the end and earlier pages stay put. Every page is appended to
    items.partial.jsonl as soon as it arrives, so an interrupted harvest continues after its last
    complete page. At the end the pages are deduplicated by uuid into items.jsonl.gz.

    Args:
        api_root: REST API root of the repository.
        layers: Data layers.
        settings: Fetcher options.
        should_refresh: Whether to harvest a finished repository again.

    Returns:
        The receipt of the harvest.
    """
    folder = repository_folder(layers, api_root)
    receipt_path, partial_path = folder / "receipt.json", folder / "items.partial.jsonl"
    if receipt_path.exists() and not should_refresh:
        logger.info("%s: already harvested, skipping", api_root)
        return HarvestReceipt.model_validate_json(receipt_path.read_text(encoding="utf-8"))
    receipt_path.unlink(missing_ok=True)
    if should_refresh:
        partial_path.unlink(missing_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    session = PoliteSession(settings)
    collections = harvest_collections(session, api_root)
    save_json(folder / "collections.json", collections)

    pages = read_partial_pages(partial_path)
    page = pages[-1]["page"] + 1 if pages else 0
    expected = pages[-1]["expected"] if pages else 0
    total_pages = page + 1
    with partial_path.open("w", encoding="utf-8") as partial:
        partial.writelines(json.dumps(saved, ensure_ascii=False) + "\n" for saved in pages)
        partial.flush()
        while page < total_pages:
            params = {
                "dsoType": "ITEM",
                "size": settings.page_size,
                "page": page,
                "sort": SEARCH_SORT,
                "embed": "owningCollection",
            }
            response = session.get(f"{api_root}/discover/search/objects", params=params)
            result = response.json()["_embedded"]["searchResult"]
            expected, total_pages = result["page"]["totalElements"], result["page"]["totalPages"]
            found = (result.get("_embedded") or {}).get("objects", [])
            line = {"page": page, "expected": expected, "items": list(map(compact_item, found))}
            partial.write(json.dumps(line, ensure_ascii=False) + "\n")
            partial.flush()
            if page % 50 == 0:
                logger.info("%s: page %d of %d", api_root, page + 1, total_pages)
            page += 1

    items = {
        item["uuid"]: item for saved in read_partial_pages(partial_path) for item in saved["items"]
    }
    with gzip.open(folder / "items.jsonl.gz", "wt", encoding="utf-8") as file:
        file.writelines(json.dumps(item, ensure_ascii=False) + "\n" for item in items.values())
    receipt = HarvestReceipt(
        api_root=api_root,
        started_at=started_at,
        finished_at=utc_now(),
        expected=expected,
        items=len(items),
        collections=len(collections),
    )
    save_json(receipt_path, receipt)
    partial_path.unlink()
    logger.info(
        "%s: %d items of %d expected, %d collections",
        api_root,
        receipt.items,
        receipt.expected,
        receipt.collections,
    )
    return receipt


def harvest_repositories(
    api_roots: list[str], layers: Layers, settings: FetchSettings, should_refresh: bool = False
) -> list[HarvestReceipt]:
    """Harvest repositories in parallel, each with its own polite session, going on after a
    failure; rerunning the same command resumes the failed and interrupted ones.

    Args:
        api_roots: REST API roots of the repositories.
        layers: Data layers.
        settings: Fetcher options, workers sets how many repositories run at once.
        should_refresh: Whether to harvest finished repositories again.

    Returns:
        Receipts of the finished harvests.
    """

    def harvest(api_root: str) -> HarvestReceipt | None:
        try:
            return harvest_repository(api_root, layers, settings, should_refresh)
        except (requests.RequestException, KeyError, ValueError, OSError) as error:
            logger.error("FAILED %s: %r", api_root, error)
            return None

    with ThreadPoolExecutor(settings.workers) as executor:
        outcomes = list(executor.map(harvest, api_roots))
    receipts = [receipt for receipt in outcomes if receipt]
    logger.info(
        "harvest: %d of %d repositories harvested, %d items",
        len(receipts),
        len(api_roots),
        sum(receipt.items for receipt in receipts),
    )
    return receipts
