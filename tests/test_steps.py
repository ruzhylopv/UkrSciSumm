from ukrscisumm.pipeline import DocumentRejected, Layers, load_stage, run_step
from ukrscisumm.roles import (
    NAME_PATTERNS,
    TEXT_PATTERNS,
    match_role,
    rejection_reason,
    role_by_pages,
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


def test_rejection_reason_requires_one_pair() -> None:
    assert rejection_reason({"dissertation": 1, "autoreferat": 1}) is None
    assert (
        rejection_reason({"dissertation": 1, "autoreferat": 0})
        == "dissertation without autoreferat"
    )
    assert rejection_reason({"dissertation": 2, "autoreferat": 1}) == (
        "ambiguous: 2 dissertation(s), 1 autoreferat(s)"
    )


def test_clean_pages_drops_headers_page_numbers_and_debris() -> None:
    parts = ("альфа", "бета", "гамма", "дельта", "епсилон")
    pages = [
        "\n".join(
            [
                "Розділ про метод",
                *(f"Абзац {word} частина {part}" for part in parts[:2]),
                "12   34",
                *(f"Абзац {word} частина {part}" for part in parts[2:]),
                str(n),
            ]
        )
        for n, word in enumerate(("перший", "другий", "третій", "четвертий"), 1)
    ]
    clean, removed = clean_pages(pages)
    assert clean[0] == "\n".join(f"Абзац перший частина {part}" for part in parts)
    assert removed["headers"] == 4
    assert removed["page_numbers"] == 4
    assert removed["debris"] == 4
    assert removed["header_lines"] == ["розділ про метод"]


def test_is_debris_keeps_prose_tails() -> None:
    assert is_debris("0,5     1,0     1,5")
    assert not is_debris("с. 125]")
    assert not is_debris("Текст")


def test_run_step_records_and_quarantines(layers: Layers) -> None:
    for doc_id in ("ok", "rejected", "broken"):
        save_json(layers.silver / doc_id / "roles.json", {})

    def process(doc_id: str) -> str:
        if doc_id == "rejected":
            raise DocumentRejected("too short", {"pages": 1})
        if doc_id == "broken":
            raise ValueError("parser failed")
        return "fine"

    run_step(layers, "text", ["ok", "rejected", "broken"], process)
    statuses = {outcome["doc_id"]: outcome["status"] for outcome in load_stage(layers, "text")}
    assert statuses == {"ok": "ok", "rejected": "quarantined", "broken": "error"}
    assert load_json(layers.quarantine / "rejected.json")["reason"] == "too short"
    assert not (layers.silver / "rejected").exists()
    diagnostics = load_json(layers.silver / "broken" / "diagnostics.json")
    assert "parser failed" in diagnostics["text"]["error"]
