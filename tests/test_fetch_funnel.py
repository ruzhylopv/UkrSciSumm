import json
from pathlib import Path
from typing import Any

import polars as pl
import requests
from requests.adapters import HTTPAdapter

from ukrscisumm.fetch import (
    PoliteSession,
    doc_id_of,
    fetch_candidate,
    read_handle_list,
    safe_name,
    stored_name,
)
from ukrscisumm.funnel import repository_funnel
from ukrscisumm.models import Receipt
from ukrscisumm.settings import load_settings


def test_doc_id_skips_generic_host_labels() -> None:
    assert doc_id_of("https://ekhnuir.karazin.ua/handle/123456789/13880") == "ekhnuir-13880"
    assert doc_id_of("https://dspace.onua.edu.ua/handle/11300/12049/") == "onua-12049"
    assert doc_id_of("https://api-ir.dpu.edu.ua/handle/1/7") == "dpu-7"
    assert doc_id_of("https://dspace-api.znu.edu.ua/handle/1/8") == "znu-8"
    assert doc_id_of("https://elar-kingu.kyiv.ua/handle/1/9") == "elar-kingu-9"


class CannedSession(PoliteSession):
    """Polite session answering from canned bodies keyed by URL without query, without pauses.

    Attributes:
        bodies: Response bodies keyed by URL, JSON-encoded unless bytes.

    Args:
        bodies: Response bodies keyed by URL, JSON-encoded unless bytes.
    """

    def __init__(self, bodies: dict[str, Any]) -> None:
        super().__init__(load_settings().fetch.model_copy(update={"pause_seconds": 0}))
        self.bodies = bodies

    def request(self, method: Any, url: Any, *args: Any, **kwargs: Any) -> requests.Response:
        """Answer from the canned bodies, raising HTTPError for unknown URLs."""
        body = self.bodies.get(url, {})
        response = requests.Response()
        response.url = url
        response.status_code = 200 if url in self.bodies else 404
        response._content = body if isinstance(body, bytes) else json.dumps(body).encode()
        response._content_consumed = True
        response.raise_for_status()
        return response


def test_fetch_candidate_uses_api_root_and_uuid_and_downloads_only_pdfs(tmp_path: Path) -> None:
    api = "https://api-ir.dpu.edu.ua/server/api"
    item = {
        "uuid": "u1",
        "handle": "123/45",
        "_links": {
            "owningCollection": {"href": f"{api}/core/items/u1/owningCollection"},
            "bundles": {"href": f"{api}/core/items/u1/bundles"},
        },
    }
    bitstream = {
        "name": "dis.pdf",
        "checkSum": {"value": "5c5c0d6a7d9d5ac0b3b8b2e0b3cd2d22"},
        "_links": {"content": {"href": f"{api}/core/bitstreams/b1/content"}},
    }
    others = [
        {"name": name, "_links": {"content": {"href": f"{api}/core/bitstreams/{name}/content"}}}
        for name in ("defense.mp4", "data.zip")
    ]
    session = CannedSession(
        {
            f"{api}/core/items/u1": item,
            f"{api}/core/items/u1/owningCollection": {"name": "Дисертації"},
            f"{api}/core/items/u1/bundles": {
                "_embedded": {
                    "bundles": [
                        {"name": "ORIGINAL", "_links": {"bitstreams": {"href": f"{api}/bs"}}}
                    ]
                }
            },
            f"{api}/bs": {"_embedded": {"bitstreams": [bitstream, *others]}},
            f"{api}/core/bitstreams/b1/content": b"%PDF-1.4",
        }
    )
    receipt = fetch_candidate(session, api, "u1", "123/45", tmp_path)
    folder = tmp_path / "bronze" / "dpu-45"
    assert receipt is not None
    assert (receipt.api_base, receipt.handle, receipt.item_uuid) == (api, "123/45", "u1")
    assert receipt.handle_url == "https://hdl.handle.net/123/45"
    assert (folder / "dis.pdf").read_bytes() == b"%PDF-1.4"
    assert [file.name for file in receipt.files] == ["dis.pdf"]
    assert not (folder / "defense.mp4").exists() and not (folder / "data.zip").exists()
    assert len(json.loads((folder / "bitstreams.json").read_text())) == 3
    assert Receipt.model_validate_json((folder / "receipt.json").read_text()) == receipt
    assert fetch_candidate(session, api, "u1", "123/45", tmp_path) is None


def test_safe_name_replaces_reserved_characters() -> None:
    assert safe_name("a/b:c?.pdf") == "a_b_c_.pdf"
    assert safe_name("  ") == "file.bin"


def test_stored_name_shortens_only_names_longer_than_ext4_allows() -> None:
    long = (
        "Зінченко В. А. Стратегічне управління конкурентною боротьбою підприємств на зовнішніх "
        "ринках (на прикладі тракторосільгосп-машинобудування) дисертація.pdf"
    )
    other = long.replace("Зінченко", "Зінчук")
    assert len(long.encode()) > 255
    assert stored_name("Дисертація.pdf") == "Дисертація.pdf"
    assert len(stored_name(long).encode()) <= 255
    assert stored_name(long).startswith("Зінченко В. А.")
    assert stored_name(long).endswith(".pdf")
    assert stored_name(long) == stored_name(long)
    assert stored_name(long) != stored_name(other)


def test_read_handle_list_skips_comments_and_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "handles.txt"
    path.write_text(
        "# header\nhttps://a/handle/1/1\n\nhttps://a/handle/1/2\nhttps://a/handle/1/1\n"
    )
    assert read_handle_list(path) == ["https://a/handle/1/1", "https://a/handle/1/2"]


def test_polite_session_retries_transient_errors() -> None:
    session = PoliteSession(load_settings().fetch)
    adapter = session.get_adapter("https://example.org")
    assert isinstance(adapter, HTTPAdapter)
    retry = adapter.max_retries
    assert retry.total == load_settings().fetch.retries
    assert 503 in retry.status_forcelist
    assert session.headers["User-Agent"] == load_settings().fetch.user_agent


def catalog_row(repository: str, item: str, doc_id: str | None, **fields: Any) -> dict[str, Any]:
    return {
        "repository": repository,
        "item": item,
        "format": "pdf" if doc_id else "none",
        "doc_id": doc_id,
        "is_owner": True if doc_id else None,
        "role": None,
        "status": None,
        "flagged": None,
    } | fields


def test_funnel_counts_items_files_and_documents_per_repository() -> None:
    a, b = "a.example.org", "b.example.org"
    ok = {"status": "ok", "flagged": []}
    rows = [
        catalog_row(a, "a-1", "d-1", role="dissertation", **ok),
        catalog_row(a, "a-1", "d-2", role="autoreferat", **ok),
        catalog_row(a, "a-2", "d-3", role="autoreferat", status="quarantined", flagged=[]),
        catalog_row(a, "a-2", "d-4", role="review", status="skipped"),
        catalog_row(a, "a-3", None),
        catalog_row(b, "b-1", "d-3", role="autoreferat", is_owner=False),
    ]
    catalog = pl.DataFrame(rows, schema_overrides={"flagged": pl.List(pl.String)})
    harvested = pl.DataFrame(
        {"repository": [a], "harvested_items": [100], "candidates": [5]},
        schema={"repository": pl.String, "harvested_items": pl.UInt32, "candidates": pl.UInt32},
    )
    funnel = repository_funnel(catalog, harvested).to_dicts()
    first, second = funnel
    assert (first["harvested_items"], first["candidates"], first["bronze_items"]) == (100, 5, 3)
    assert (first["items_without_files"], first["files"], first["pdfs"]) == (1, 4, 4)
    assert (first["documents"], first["dissertation"], first["autoreferat"]) == (4, 1, 2)
    assert (first["review"], first["ok"], first["quarantined"], first["flagged"]) == (1, 2, 1, 0)
    assert (second["repository"], second["bronze_items"], second["documents"]) == (b, 1, 0)
