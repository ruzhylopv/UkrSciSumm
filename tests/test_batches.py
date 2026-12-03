import hashlib
import shutil
from pathlib import Path
from typing import Any

import pytest

from ukrscisumm import batches, classify
from ukrscisumm.batches import cut_batches, run_batch, run_batches
from ukrscisumm.classify import BronzeItem
from ukrscisumm.fetch import stored_name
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


def seed_drive(folder: Path) -> tuple[Path, Path]:
    remote_items, remote = folder / "v1-bronze", folder / "v2"
    for item, files in ITEMS.items():
        save_json(remote_items / item / "receipt.json", receipt(item, files))
        save_json(remote_items / item / "item.json", {"metadata": {}})
        for name in files:
            write_text(remote_items / item / name, name)
    write_text(remote / "bronze" / "_metadata" / "example.org" / "collections.json", "[]")
    write_text(remote / "bronze" / "_prefilter" / "report.md", "")
    save_json(remote / "silver" / "documents" / "d-other" / "document.json", {"role": "other"})
    save_json(remote / "quarantine" / "d-other.json", {"stage": "text"})
    return remote_items, remote


@pytest.fixture
def rejected(monkeypatch: pytest.MonkeyPatch) -> set[str]:
    rejected = {document_id(sha_of("Автореферат Іваненко.pdf"))}
    monkeypatch.setattr(classify, "read_signals", fake_signals)
    monkeypatch.setattr(load_settings().pipeline, "workers", 1)

    def fake_texts(
        root: Path, should_refresh: bool = False, doc_ids: set[str] | None = None
    ) -> None:
        layers = Layers(root)

        def extract(doc_id: str) -> str:
            if doc_id in rejected:
                raise DocumentRejected("not_ukrainian", {})
            save_json(layers.documents / doc_id / "extracted.json", {})
            return "extracted"

        run_step(
            layers,
            "text",
            silver_docs(layers, "text", doc_ids),
            extract,
            output=lambda doc_id: layers.documents / doc_id / "extracted.json",
            should_refresh=should_refresh,
        )

    monkeypatch.setattr(batches, "run_texts", fake_texts)
    for name in ("run_meta", "run_structure", "run_check"):
        monkeypatch.setattr(batches, name, lambda *arguments: None)
    return rejected


@pytest.mark.skipif(shutil.which("rclone") is None, reason="needs the rclone binary")
def test_batch_round_trips_through_the_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rejected: set[str]
) -> None:
    remote_items, remote = seed_drive(tmp_path)
    local = Layers(tmp_path / "data")
    manifest = tmp_path / "repo-001.txt"
    write_text(manifest, "# Batch repo-001\nrepo-1\nrepo-2\n")
    monkeypatch.setattr(batches, "REMOTE", str(remote))
    monkeypatch.setattr(batches, "REMOTE_ITEMS", str(remote_items))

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


@pytest.mark.skipif(shutil.which("rclone") is None, reason="needs the rclone binary")
@pytest.mark.usefixtures("rejected")
def test_run_batches_overlapping_transfers_match_one_batch_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "batches"
    write_text(folder / "repo-001.txt", "repo-1\n")
    write_text(folder / "repo-002.txt", "repo-2\n")
    results = {}
    for mode in ("one_by_one", "overlapping"):
        remote_items, remote = seed_drive(tmp_path / mode)
        local = Layers(tmp_path / mode / "data")
        monkeypatch.setattr(batches, "REMOTE", str(remote))
        monkeypatch.setattr(batches, "REMOTE_ITEMS", str(remote_items))
        if mode == "one_by_one":
            for manifest in sorted(folder.glob("*.txt")):
                run_batch(local.root, manifest)
        else:
            run_batches(local.root, folder)
        results[mode] = (
            snapshot(remote),
            snapshot(local.documents),
            sorted(path.name for path in local.pushed.iterdir()),
            sorted(path.relative_to(local.bronze).as_posix() for path in local.bronze.rglob("*")),
        )
    assert results["overlapping"] == results["one_by_one"]
    assert results["overlapping"][2] == ["repo-001.json", "repo-002.json"]


def fake_batch_steps(
    monkeypatch: pytest.MonkeyPatch, failing: dict[str, str]
) -> list[tuple[str, str, bool]]:
    calls: list[tuple[str, str, bool]] = []

    def fake_pull(layers: Layers, names: list[str]) -> list[BronzeItem]:
        calls.append(("pull", names[0], False))
        return [bronze_item(name, {}) for name in names]

    def fake_process(
        root: Path, name: str, names: list[str], items: list[BronzeItem], should_refresh: bool
    ) -> dict[str, Any]:
        calls.append(("process", name, should_refresh))
        if failing.get(name) == "process" and not should_refresh:
            raise RuntimeError("step failed")
        return {"batch": name}

    def fake_finish(layers: Layers, items: list[BronzeItem], summary: dict[str, Any]) -> None:
        calls.append(("finish", summary["batch"], False))
        if failing.get(summary["batch"]) == "finish":
            raise RuntimeError("rclone failed")
        save_json(layers.pushed / f"{summary['batch']}.json", summary)

    monkeypatch.setattr(batches, "pull_batch", fake_pull)
    monkeypatch.setattr(batches, "process_batch", fake_process)
    monkeypatch.setattr(batches, "finish_batch", fake_finish)
    return calls


def write_manifests(folder: Path) -> None:
    for name in ("a-001", "b-001", "c-001", "d-001"):
        write_text(folder / f"{name}.txt", f"{name}\n")


def test_run_batches_skips_pushed_batches_and_stops_at_the_first_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layers = Layers(tmp_path / "data")
    folder = tmp_path / "batches"
    write_manifests(folder)
    save_json(layers.pushed / "a-001.json", {"batch": "a-001"})
    calls = fake_batch_steps(monkeypatch, {"c-001": "process"})

    def processed() -> list[tuple[str, bool]]:
        return [(name, should_refresh) for step, name, should_refresh in calls if step == "process"]

    with pytest.raises(RuntimeError):
        run_batches(layers.root, folder)
    assert processed() == [("b-001", False), ("c-001", False)]
    assert sorted(path.stem for path in layers.pushed.iterdir()) == ["a-001", "b-001"]

    calls.clear()
    with pytest.raises(RuntimeError):
        run_batches(layers.root, folder)
    assert processed() == [("c-001", False)]

    calls.clear()
    run_batches(layers.root, folder, should_refresh=True)
    assert processed() == [(name, True) for name in ("a-001", "b-001", "c-001", "d-001")]
    assert calls[:3] == [
        ("pull", "a-001", False),
        ("pull", "b-001", False),
        ("process", "a-001", True),
    ]


def test_run_batches_stops_before_the_next_push_when_a_push_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layers = Layers(tmp_path / "data")
    folder = tmp_path / "batches"
    write_manifests(folder)
    calls = fake_batch_steps(monkeypatch, {"b-001": "finish"})
    with pytest.raises(RuntimeError):
        run_batches(layers.root, folder)
    finished = [name for step, name, _ in calls if step == "finish"]
    assert finished == ["a-001", "b-001"]
    assert ("process", "c-001", False) in calls
    assert ("process", "d-001", False) not in calls
    assert sorted(path.stem for path in layers.pushed.iterdir()) == ["a-001"]


def test_pull_batch_stores_a_long_named_pdf_under_its_stored_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layers = Layers(tmp_path / "data")
    long = "Дисертація " * 30 + ".pdf"
    files = {"short.pdf": 1, long: 1, "video.mp4": 1}
    save_json(layers.bronze / "hneu-1" / "receipt.json", receipt("hneu-1", files))
    calls: list[tuple[tuple[str, ...], list[str] | None]] = []

    def fake_rclone(*arguments: str, lines: list[str] | None = None) -> None:
        calls.append((arguments, lines))

    monkeypatch.setattr(batches, "REMOTE_ITEMS", "drive:v1/bronze")
    monkeypatch.setattr(batches, "rclone", fake_rclone)
    items = batches.pull_batch(layers, ["hneu-1"])
    copy, copyto = calls[-2:]
    assert copy[0][:2] == ("copy", "drive:v1/bronze") and copy[1] == ["hneu-1/short.pdf"]
    assert copyto[0][:3] == (
        "copyto",
        f"drive:v1/bronze/hneu-1/{long}",
        str(layers.bronze / "hneu-1" / stored_name(long)),
    )
    assert batches.pdf_documents(items) == {
        "hneu-1/short.pdf": document_id(sha_of("short.pdf")),
        f"hneu-1/{stored_name(long)}": document_id(sha_of(long)),
    }
