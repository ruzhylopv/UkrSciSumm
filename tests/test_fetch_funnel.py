import json
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter

from ukrscisumm.fetch import (
    PoliteSession,
    doc_id_of,
    fetch_candidate,
    read_handle_list,
    safe_name,
)
from ukrscisumm.funnel import build_funnel
from ukrscisumm.models import DocumentRoles, Receipt
from ukrscisumm.pipeline import Layers
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import save_json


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


def test_fetch_candidate_uses_api_root_and_uuid(tmp_path: Path) -> None:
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
            f"{api}/bs": {"_embedded": {"bitstreams": [bitstream]}},
            f"{api}/core/bitstreams/b1/content": b"%PDF-1.4",
        }
    )
    receipt = fetch_candidate(session, api, "u1", "123/45", tmp_path)
    folder = tmp_path / "bronze" / "dpu-45"
    assert receipt is not None
    assert (receipt.api_base, receipt.handle, receipt.item_uuid) == (api, "123/45", "u1")
    assert receipt.handle_url == "https://hdl.handle.net/123/45"
    assert (folder / "dis.pdf").read_bytes() == b"%PDF-1.4"
    assert Receipt.model_validate_json((folder / "receipt.json").read_text()) == receipt
    assert fetch_candidate(session, api, "u1", "123/45", tmp_path) is None


def test_safe_name_replaces_reserved_characters() -> None:
    assert safe_name("a/b:c?.pdf") == "a_b_c_.pdf"
    assert safe_name("  ") == "file.bin"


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


def test_funnel_counts_documents_lost_at_each_layer(layers: Layers) -> None:
    urls = [f"https://ir.example.org/handle/1/{n}" for n in (1, 2, 3)]
    for n in (1, 3):
        receipt = Receipt(
            given_url=urls[n - 1],
            handle_url=urls[n - 1],
            handle=f"1/{n}",
            item_uuid=None,
            api_base="https://ir.example.org/server/api",
            fetched_at="2026-11-17T00:00:00+00:00",
            files=[],
        )
        save_json(layers.bronze / f"example-{n}" / "receipt.json", receipt)
        documents = {"dissertation": f"d-00000000000{n}", "autoreferat": f"d-00000000001{n}"}
        roles = DocumentRoles(doc_id=f"example-{n}", counts={}, files=[], documents=documents)
        save_json(layers.silver / f"example-{n}" / "roles.json", roles)
        save_json(layers.documents / documents["dissertation"] / "text.json", {})
    save_json(layers.documents / "d-000000000011" / "text.json", {})
    save_json(layers.quarantine / "d-000000000013.json", {"stage": "text", "reason": "needs_ocr"})
    save_json(
        layers.stages / "roles.json",
        [{"doc_id": f"example-{n}", "status": "ok", "reason": None} for n in (1, 3)],
    )
    save_json(
        layers.stages / "structure.json",
        [{"doc_id": "example-1", "status": "error", "reason": "ValueError('x')"}],
    )
    report = build_funnel(layers.root, urls)
    assert report["counts"] == {
        "input": 3,
        "bronze": 2,
        "roles": 2,
        "text": 1,
        "structure": 0,
        "gate": 0,
    }
    assert report["lost"]["bronze"][0]["doc_id"] == "example-2"
    assert report["lost"]["text"][0]["reason"] == "autoreferat: needs_ocr"
    assert report["lost"]["structure"][0]["reason"] == "ValueError('x')"
    assert report["passed"] == []
