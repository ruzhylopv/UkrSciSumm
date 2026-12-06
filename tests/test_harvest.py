import gzip
import json
from pathlib import Path
from typing import Any

import pytest
import requests

from ukrscisumm import harvest
from ukrscisumm.fetch import PoliteSession
from ukrscisumm.harvest import harvest_repository, repository_folder
from ukrscisumm.pipeline import Layers
from ukrscisumm.settings import load_settings

API = "https://ir.example.org/server/api"
PAGE_SIZE = 2


def search_page(page: int, uuids: list[str], total: int) -> dict[str, Any]:
    """Build one discovery search page holding the given items."""
    objects = [
        {
            "_embedded": {
                "indexableObject": {
                    "uuid": uuid,
                    "handle": f"1/{uuid}",
                    "lastModified": "2026-01-01",
                    "metadata": {
                        "dc.title": [{"value": f"Title {uuid}", "language": "uk"}],
                        "dc.description.provenance": [{"value": "Made available"}],
                    },
                    "_embedded": {"owningCollection": {"uuid": "col"}},
                }
            }
        }
        for uuid in uuids
    ]
    return {
        "_embedded": {
            "searchResult": {
                "_embedded": {"objects": objects},
                "page": {
                    "number": page,
                    "totalElements": total,
                    "totalPages": -(-total // PAGE_SIZE),
                },
            }
        }
    }


class PagedSession(PoliteSession):
    """Polite session answering from canned JSON bodies keyed by URL and page, without pauses.

    Attributes:
        bodies: JSON bodies keyed by (URL without query, page number or None).
        requested: (URL, page) of every request in order.

    Args:
        bodies: JSON bodies keyed by (URL without query, page number or None).
    """

    def __init__(self, bodies: dict[tuple[str, int | None], Any]) -> None:
        settings = load_settings().fetch.model_copy(
            update={"pause_seconds": 0, "page_size": PAGE_SIZE}
        )
        super().__init__(settings)
        self.bodies = bodies
        self.requested: list[tuple[str, int | None]] = []

    def request(self, method: Any, url: Any, *args: Any, **kwargs: Any) -> requests.Response:
        """Answer from the canned bodies, raising HTTPError for unknown keys."""
        page = (kwargs.get("params") or {}).get("page")
        key = (url, page)
        self.requested.append(key)
        response = requests.Response()
        response.url = url
        response.status_code = 200 if key in self.bodies else 404
        response._content = json.dumps(self.bodies.get(key, {})).encode()
        response.raise_for_status()
        return response


def repository_bodies() -> dict[tuple[str, int | None], Any]:
    """Build a repository of five items over three pages, one collection in a subcommunity."""
    top = {"uuid": "top", "name": "Університет", "_embedded": {"parentCommunity": None}}
    sub = {
        "uuid": "sub",
        "name": "Дисертації та автореферати",
        "_embedded": {"parentCommunity": {"uuid": "top", "name": "Університет"}},
    }
    collection = {
        "uuid": "col",
        "handle": "1/100",
        "name": "Д 64.051.13",
        "_embedded": {"parentCommunity": {"uuid": "sub", "name": "Дисертації та автореферати"}},
    }
    return {
        (f"{API}/core/communities", None): {"_embedded": {"communities": [top, sub]}},
        (f"{API}/core/collections", None): {"_embedded": {"collections": [collection]}},
        (f"{API}/discover/search/objects", 0): search_page(0, ["a", "b"], 5),
        (f"{API}/discover/search/objects", 1): search_page(1, ["c", "b"], 5),
        (f"{API}/discover/search/objects", 2): search_page(2, ["e"], 5),
    }


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> PagedSession:
    """Serve repository_bodies to every session the harvest opens."""
    paged = PagedSession(repository_bodies())
    monkeypatch.setattr(harvest, "PoliteSession", lambda settings: paged)
    return paged


def read_items(folder: Path) -> list[dict[str, Any]]:
    """Read the harvested items of a metadata folder."""
    with gzip.open(folder / "items.jsonl.gz", "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def test_harvest_repository_writes_items_collections_and_receipt(
    tmp_path: Path, session: PagedSession
) -> None:
    layers = Layers(tmp_path)
    receipt = harvest_repository(API, layers, session.settings)
    folder = repository_folder(layers, API)
    assert folder == tmp_path / "bronze" / "_metadata" / "ir.example.org"
    items = read_items(folder)
    assert [item["uuid"] for item in items] == ["a", "b", "c", "e"]
    assert items[0]["metadata"] == {"dc.title": ["Title a"]}
    assert items[0]["collection"] == "col"
    collections = json.loads((folder / "collections.json").read_text())
    assert collections["col"]["path"] == ("Університет > Дисертації та автореферати > Д 64.051.13")
    assert (receipt.expected, receipt.items, receipt.collections) == (5, 4, 1)
    assert (folder / "receipt.json").exists()
    assert not (folder / "items.partial.jsonl").exists()


def test_harvest_repository_resumes_after_last_complete_page(
    tmp_path: Path, session: PagedSession
) -> None:
    layers = Layers(tmp_path)
    folder = repository_folder(layers, API)
    folder.mkdir(parents=True)
    saved = {"page": 0, "expected": 5, "items": [{"uuid": "a", "metadata": {}}]}
    (folder / "items.partial.jsonl").write_text(json.dumps(saved) + '\n{"page": 1, "exp')
    receipt = harvest_repository(API, layers, session.settings)
    pages = [page for url, page in session.requested if url.endswith("/objects")]
    assert pages == [1, 2]
    assert receipt.items == 4


def test_harvest_repository_skips_finished_unless_refreshed(
    tmp_path: Path, session: PagedSession
) -> None:
    layers = Layers(tmp_path)
    harvest_repository(API, layers, session.settings)
    session.requested.clear()
    harvest_repository(API, layers, session.settings)
    assert session.requested == []
    harvest_repository(API, layers, session.settings, should_refresh=True)
    assert [page for url, page in session.requested if url.endswith("/objects")] == [0, 1, 2]
