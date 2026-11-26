from pathlib import Path

from ukrscisumm.classify import NAME_PATTERNS, TEXT_PATTERNS, match_role, role_by_pages
from ukrscisumm.models import DocumentRecord
from ukrscisumm.pipeline import (
    DocumentRejected,
    DocumentSkipped,
    Layers,
    document_id,
    load_stage,
    run_step,
    silver_docs,
)
from ukrscisumm.storage import load_json, save_json
from ukrscisumm.texts import clean_pages, is_debris


def test_review_wins_over_dissertation_in_title() -> None:
    title = "ВІДГУК офіційного опонента на дисертацію"
    assert match_role(TEXT_PATTERNS, title) == "review"
    assert match_role(TEXT_PATTERNS, "АВТОРЕФЕРАТ дисертації на здобуття") == "autoreferat"
    assert match_role(NAME_PATTERNS, "dis_Bliznuk") == "dissertation"
    assert match_role(TEXT_PATTERNS, None) is None


def test_role_by_pages_uses_configured_ranges() -> None:
    assert role_by_pages(20) == "autoreferat"
    assert role_by_pages(101) == "dissertation"
    assert role_by_pages(100) is None
    assert role_by_pages(None) is None


def test_clean_pages_drops_headers_page_numbers_and_debris() -> None:
    parts = ("альфа", "бета", "гамма", "дельта", "епсилон")
    pages = [
        "\n".join(
            [
                "Розділ про метод",
                *(f"Абзац {word} частина {part}" for part in parts[:2]),
                "10   20   30",
                *(f"Абзац {word} частина {part}" for part in parts[2:]),
                str(n),
            ]
        )
        for n, word in enumerate(("перший", "другий", "третій", "четвертий"), 1)
    ]
    clean, paragraphs, removed = clean_pages(pages)
    assert clean[0] == "\n".join(f"Абзац перший частина {part}" for part in parts)
    assert removed["headers"] == 4
    assert removed["page_numbers"] == 4
    assert removed["debris"] == 4
    assert removed["header_lines"] == ["розділ про метод"]
    assert paragraphs == [[], [], [], []]


def test_is_debris_keeps_prose_tails() -> None:
    assert is_debris("0,5     1,0     1,5")
    assert not is_debris("с. 125]")
    assert not is_debris("Текст")


def test_run_step_records_and_quarantines(layers: Layers) -> None:
    ids = ["d-ok", "d-rejected", "d-broken", "d-review"]

    def process(doc_id: str) -> str:
        if doc_id == "d-rejected":
            raise DocumentRejected("too short", {"pages": 1})
        if doc_id == "d-broken":
            raise ValueError("parser failed")
        if doc_id == "d-review":
            raise DocumentSkipped("review")
        return "fine"

    run_step(layers, "text", ids, process)
    statuses = {outcome["doc_id"]: outcome["status"] for outcome in load_stage(layers, "text")}
    assert statuses == {
        "d-ok": "ok",
        "d-rejected": "quarantined",
        "d-broken": "error",
        "d-review": "skipped",
    }
    assert load_json(layers.quarantine / "d-rejected.json")["reason"] == "too short"
    diagnostics = load_json(layers.documents / "d-broken" / "diagnostics.json")
    assert "parser failed" in diagnostics["text"]["error"]


def test_document_id_depends_on_content_only() -> None:
    sha256 = "3fa91c02be41" + "0" * 52
    assert document_id(sha256) == "d-3fa91c02be41"


def test_run_step_skips_existing_outputs_unless_refreshed(layers: Layers) -> None:
    calls: list[str] = []

    def process(doc_id: str) -> str:
        calls.append(doc_id)
        save_json(layers.documents / doc_id / "document.json", {})
        return "written"

    def output(doc_id: str) -> Path:
        return layers.documents / doc_id / "document.json"

    run_step(layers, "classify", ["d-1", "d-2"], process, output)
    second = run_step(layers, "classify", ["d-1", "d-2"], process, output)
    assert calls == ["d-1", "d-2"]
    assert {outcome["status"] for outcome in second} == {"skipped_existing"}
    run_step(layers, "classify", ["d-1", "d-2"], process, output, should_refresh=True)
    assert calls == ["d-1", "d-2", "d-1", "d-2"]


def test_run_step_runs_documents_in_a_process_pool(layers: Layers) -> None:
    outcomes = run_step(layers, "upper", ["d-a", "d-b", "d-c"], str.upper, workers=2)
    assert [outcome["doc_id"] for outcome in outcomes] == ["d-a", "d-b", "d-c"]
    assert {outcome["status"] for outcome in outcomes} == {"ok"}


def test_silver_docs_lists_unquarantined_dissertations_and_autoreferats(
    layers: Layers, silver_corpus: dict[str, DocumentRecord]
) -> None:
    autoreferat = next(d for d, r in silver_corpus.items() if r.role == "autoreferat")
    save_json(layers.quarantine / f"{autoreferat}.json", {"stage": "text", "reason": "needs_ocr"})
    save_json(layers.documents / "_report" / "document.json", {"role": "dissertation"})
    expected = sorted(
        doc_id
        for doc_id, record in silver_corpus.items()
        if record.role in ("dissertation", "autoreferat") and doc_id != autoreferat
    )
    assert silver_docs(layers) == expected


def test_silver_docs_lists_documents_a_later_step_quarantined_for_the_earlier_steps(
    layers: Layers, silver_corpus: dict[str, DocumentRecord]
) -> None:
    dissertation = next(d for d, r in silver_corpus.items() if r.role == "dissertation")
    save_json(layers.quarantine / f"{dissertation}.json", {"stage": "check", "reason": "x"})
    assert dissertation not in silver_docs(layers)
    assert dissertation in silver_docs(layers, "text")
    assert dissertation in silver_docs(layers, "check")
    save_json(layers.quarantine / f"{dissertation}.json", {"stage": "text", "reason": "x"})
    assert dissertation in silver_docs(layers, "text")
    assert dissertation not in silver_docs(layers, "meta")
