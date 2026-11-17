from pathlib import Path

from requests.adapters import HTTPAdapter

from ukrscisumm.fetch import PoliteSession, doc_id_of, read_handle_list, safe_name
from ukrscisumm.funnel import build_funnel
from ukrscisumm.models import Receipt
from ukrscisumm.pipeline import Layers
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import save_json


def test_doc_id_skips_generic_host_labels() -> None:
    assert doc_id_of("https://ekhnuir.karazin.ua/handle/123456789/13880") == "ekhnuir-13880"
    assert doc_id_of("https://dspace.onua.edu.ua/handle/11300/12049/") == "onua-12049"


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
    fetched_url, missing_url = (
        "https://ir.example.org/handle/1/1",
        "https://ir.example.org/handle/1/2",
    )
    receipt = Receipt(
        given_url=fetched_url,
        handle_url=fetched_url,
        handle="1/1",
        item_uuid=None,
        api_base="https://ir.example.org/server/api",
        fetched_at="2026-11-17T00:00:00+00:00",
        files=[],
    )
    save_json(layers.bronze / "example-1" / "receipt.json", receipt)
    for stage in ("roles", "text"):
        save_json(
            layers.stages / f"{stage}.json",
            [{"doc_id": "example-1", "status": "ok", "reason": None}],
        )
    save_json(
        layers.stages / "structure.json",
        [{"doc_id": "example-1", "status": "error", "reason": "ValueError('x')"}],
    )
    report = build_funnel(layers.root, [fetched_url, missing_url])
    assert report["counts"] == {
        "input": 2,
        "bronze": 1,
        "roles": 1,
        "text": 1,
        "structure": 0,
        "gate": 0,
    }
    assert report["lost"]["bronze"][0]["doc_id"] == "example-2"
    assert report["lost"]["structure"][0]["reason"] == "ValueError('x')"
    assert report["passed"] == []
