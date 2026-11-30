import hashlib
import shutil
from pathlib import Path

import pytest

from ukrscisumm import batches, classify
from ukrscisumm.batches import cut_batches, run_batch, run_batches
from ukrscisumm.classify import BronzeItem
from ukrscisumm.models import Receipt, RoleSignals
from ukrscisumm.pipeline import DocumentRejected, Layers, document_id, run_step, silver_docs
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json, save_json, write_text

ITEMS = {
    "repo-1": {"Дисертація Петренко.pdf": 50, "Автореферат Петренко.pdf": 10},
    "repo-2": {"Автореферат Іваненко.pdf": 10, "video.mp4": 900},
}


def sha_of(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def receipt(item: str, files: dict[str, int]) -> dict[str, object]:
    return {
        "given_url": f"https://example.org/handle/1/{item}",
        "handle_url": f"https://example.org/handle/1/{item}",
        "handle": f"1/{item}",
        "item_uuid": f"uuid-{item}",
        "api_base": "https://example.org/server/api",
        "fetched_at": "2026-11-20T10:00:00+00:00",
        "files": [
            {"name": name, "bytes": size, "sha256": sha_of(name), "md5_ok": True}
            for name, size in files.items()
        ],
    }


def bronze_item(item: str, files: dict[str, int]) -> BronzeItem:
    return BronzeItem(
        item=item,
        receipt=Receipt.model_validate(receipt(item, files)),
        descriptions={},
        role_guess=None,
    )


def test_cut_batches_splits_repositories_by_size_and_keeps_shared_pdfs_together() -> None:
    items = [
        bronze_item("kpi-10", {"a.pdf": 40}),
        bronze_item("kpi-2", {"b.pdf": 50}),
        bronze_item("kpi-3", {"c.pdf": 40, "shared.pdf": 10}),
        bronze_item("kpi-11", {"shared.pdf": 10, "video.mp4": 1000}),
        bronze_item("kpi-4", {"d.pdf": 150}),
        bronze_item("onua-1", {"e.pdf": 10}),
    ]
    assert cut_batches(items, 100) == {
        "kpi-001": ["kpi-2"],
        "kpi-002": ["kpi-3", "kpi-11"],
        "kpi-003": ["kpi-4"],
        "kpi-004": ["kpi-10"],
        "onua-001": ["onua-1"],
    }


def test_silver_docs_chooses_among_given_documents(layers: Layers) -> None:
    for doc_id, role in (("d-1", "dissertation"), ("d-2", "autoreferat"), ("d-3", "review")):
        save_json(layers.documents / doc_id / "document.json", {"role": role})
    assert silver_docs(layers) == ["d-1", "d-2"]
    assert silver_docs(layers, doc_ids={"d-2", "d-3", "d-missing"}) == ["d-2"]


def fake_signals(path: Path, description: str) -> RoleSignals:
    pages = 200 if "Дисертація" in path.name else 20
    return RoleSignals(file=path.name, description=description, pages=pages, title=None, error=None)


def snapshot(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


@pytest.mark.skipif(shutil.which("rclone") is None, reason="needs the rclone binary")
def test_batch_round_trips_through_the_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote_items, remote, local = tmp_path / "v1-bronze", tmp_path / "v2", Layers(tmp_path / "data")
    for item, files in ITEMS.items():
        save_json(remote_items / item / "receipt.json", receipt(item, files))
        save_json(remote_items / item / "item.json", {"metadata": {}})
        for name in files:
            write_text(remote_items / item / name, name)
    write_text(remote / "bronze" / "_metadata" / "example.org" / "collections.json", "[]")
    write_text(remote / "bronze" / "_prefilter" / "report.md", "")
    save_json(remote / "silver" / "documents" / "d-other" / "document.json", {"role": "other"})
    save_json(remote / "quarantine" / "d-other.json", {"stage": "text"})
    manifest = tmp_path / "repo-001.txt"
    write_text(manifest, "# Batch repo-001\nrepo-1\nrepo-2\n")
    monkeypatch.setattr(batches, "REMOTE", str(remote))
    monkeypatch.setattr(batches, "REMOTE_ITEMS", str(remote_items))
    monkeypatch.setattr(classify, "read_signals", fake_signals)
    monkeypatch.setattr(load_settings().pipeline, "workers", 1)
    rejected = {document_id(sha_of("Автореферат Іваненко.pdf"))}

    def fake_texts(
        root: Path, should_refresh: bool = False, doc_ids: set[str] | None = None
    ) -> None:
        def extract(doc_id: str) -> str:
            if doc_id in rejected:
                raise DocumentRejected("not_ukrainian", {})
            save_json(local.documents / doc_id / "extracted.json", {})
            return "extracted"

        run_step(
            local,
            "text",
            silver_docs(local, "text", doc_ids),
            extract,
            output=lambda doc_id: local.documents / doc_id / "extracted.json",
            should_refresh=should_refresh,
        )

    monkeypatch.setattr(batches, "run_texts", fake_texts)
    for name in ("run_meta", "run_structure", "run_check"):
        monkeypatch.setattr(batches, name, lambda *arguments: None)

    run_batch(local.root, manifest)
    quarantined = f"quarantine/{rejected.pop()}.json"
    pushed = snapshot(remote)
    assert {path for path in pushed if path.startswith("silver/documents/")} >= {
        f"silver/documents/{document_id(sha_of(name))}/document.json"
        for files in ITEMS.values()
        for name in files
        if name.endswith(".pdf")
    }
    assert quarantined in pushed
    assert {"silver/documents/d-other/document.json", "quarantine/d-other.json"} <= set(pushed)
    assert load_json(remote / "silver" / "_batches" / "repo-001.json")["statuses"] == {
        "incomplete": 2,
        "quarantined": 1,
    }
    assert not list(local.bronze.glob("repo-*/*.pdf"))
    assert load_json(local.pushed / "repo-001.json")["batch"] == "repo-001"
    assert not any(path.startswith("silver/_batches/_pushed") for path in pushed)
    assert (local.bronze / "repo-1" / "receipt.json").exists()
    assert not (local.bronze / "repo-2" / "video.mp4").exists()

    run_batch(local.root, manifest)
    assert snapshot(remote) == pushed

    run_batch(local.root, manifest, should_refresh=True)
    assert quarantined not in snapshot(remote)
    assert "quarantine/d-other.json" in snapshot(remote)


def test_run_batches_skips_pushed_batches_and_stops_at_the_first_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layers = Layers(tmp_path / "data")
    folder = tmp_path / "batches"
    for name in ("a-001", "b-001", "c-001", "d-001"):
        write_text(folder / f"{name}.txt", "item\n")
    save_json(layers.pushed / "a-001.json", {"batch": "a-001"})
    calls: list[tuple[str, bool]] = []

    def fake_run_batch(root: Path, manifest: Path, should_refresh: bool = False) -> None:
        calls.append((manifest.stem, should_refresh))
        if manifest.stem == "c-001" and not should_refresh:
            raise RuntimeError("rclone failed")
        save_json(layers.pushed / f"{manifest.stem}.json", {"batch": manifest.stem})

    monkeypatch.setattr(batches, "run_batch", fake_run_batch)
    with pytest.raises(RuntimeError):
        run_batches(layers.root, folder)
    assert calls == [("b-001", False), ("c-001", False)]

    calls.clear()
    with pytest.raises(RuntimeError):
        run_batches(layers.root, folder)
    assert calls == [("c-001", False)]

    calls.clear()
    run_batches(layers.root, folder, should_refresh=True)
    assert calls == [(name, True) for name in ("a-001", "b-001", "c-001", "d-001")]
