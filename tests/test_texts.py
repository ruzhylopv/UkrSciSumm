from pathlib import Path

import pytest

from ukrscisumm import texts
from ukrscisumm.models import DocumentRecord
from ukrscisumm.pipeline import Layers, load_stage, silver_docs
from ukrscisumm.settings import StepSettings, load_settings
from ukrscisumm.storage import load_json, read_pages, save_json
from ukrscisumm.texts import clean_pages, is_debris, label_pages, run_texts

UKRAINIAN = [
    "Актуальність теми дослідження зумовлена потребою вдосконалити правове регулювання "
    "договірних відносин у сфері житла та захистити права фізичних осіб.",
    "Метою роботи є розроблення теоретичних положень і практичних рекомендацій щодо "
    "застосування цивільного договору як засобу реалізації права на житло.",
    "Наукова новизна одержаних результатів полягає в тому, що вперше комплексно досліджено "
    "договірні засади набуття права власності на житло в Україні.",
]
RUSSIAN = [
    "Актуальность темы исследования обусловлена необходимостью совершенствовать правовое "
    "регулирование договорных отношений в сфере жилья и защитить права граждан.",
    "Целью работы является разработка теоретических положений и практических рекомендаций "
    "по применению гражданского договора как средства реализации права на жильё.",
    "Научная новизна полученных результатов заключается в том, что впервые комплексно "
    "исследованы договорные основания приобретения права собственности на жильё.",
]
ENGLISH = [
    "The relevance of the research is determined by the need to improve the legal regulation "
    "of contractual relations in the housing sector and to protect the rights of persons.",
    "The aim of the work is to develop theoretical provisions and practical recommendations "
    "on the use of a civil contract as a means of exercising the right to housing.",
    "The scientific novelty lies in the fact that the contractual grounds for acquiring "
    "ownership of housing in Ukraine are studied comprehensively for the first time.",
]


def page(sentences: list[str], n: int) -> str:
    """Lay out a synthetic page; the marker keeps its lines from repeating as running headers."""
    return "\n".join(f"{sentence} ({'х' * n})" for sentence in sentences)


PDF_PAGES = {
    "dissertation.pdf": [page(UKRAINIAN, n) for n in range(1, 9)]
    + [page(RUSSIAN, 9), page(ENGLISH, 10)],
    "scan.pdf": ["Автореферат"] * 20,
    "russian.pdf": [page(RUSSIAN, n) for n in range(1, 11)],
}


def record(doc_id: str, owner: str, file: str, role: str) -> DocumentRecord:
    """Build the document.json of a synthetic document."""
    return DocumentRecord(
        doc_id=doc_id,
        sha256=doc_id[2:] + "0" * 52,
        owner=owner,
        also_in=[],
        owned_by="only",
        file=file,
        pages=len(PDF_PAGES[file]),
        error=None,
        title_page=None,
        role=role,
        decided_by="name",
        votes={},
        conflict=False,
    )


@pytest.fixture
def text_layers(layers: Layers, monkeypatch: pytest.MonkeyPatch) -> Layers:
    """Silver with a Ukrainian dissertation and a scanned autoreferat of one item and a Russian
    dissertation of another; pdftotext answers from PDF_PAGES and the step runs in-process."""
    for doc_record in (
        record("d-00000000000a", "onua-1", "dissertation.pdf", "dissertation"),
        record("d-00000000000b", "onua-1", "scan.pdf", "autoreferat"),
        record("d-00000000000c", "onua-2", "russian.pdf", "dissertation"),
    ):
        save_json(layers.documents / doc_record.doc_id / "document.json", doc_record)
    monkeypatch.setattr(texts, "pdftotext", lambda path: PDF_PAGES[Path(path).name])
    settings = load_settings().model_copy(update={"pipeline": StepSettings(workers=1)})
    monkeypatch.setattr(texts, "load_settings", lambda: settings)
    return layers


def test_texts_quarantine_one_document_and_keep_its_partner(text_layers: Layers) -> None:
    run_texts(text_layers.root)
    statuses = {o["doc_id"]: (o["status"], o["reason"]) for o in load_stage(text_layers, "text")}
    assert statuses == {
        "d-00000000000a": ("ok", None),
        "d-00000000000b": ("quarantined", "needs_ocr"),
        "d-00000000000c": ("quarantined", "not_ukrainian"),
    }
    assert silver_docs(text_layers) == ["d-00000000000a"]
    folder = text_layers.documents / "d-00000000000a"
    language = load_json(folder / "text.json")
    assert language["language"] == "uk"
    assert language["language_shares"] == {"uk": 0.8, "ru": 0.1, "en": 0.1}
    pages = read_pages(folder / "clean.jsonl")
    assert [clean["lang"] for clean in pages[-2:]] == ["ru", "en"]
    assert pages[0]["lang_uk"] > 0.9 and pages[-1]["lang_uk"] < 0.1
    rejected = load_json(text_layers.quarantine / "d-00000000000c.json")
    assert rejected["language"]["language_shares"] == {"ru": 1.0}
    assert not (text_layers.documents / "d-00000000000c" / "clean.jsonl").exists()


def test_texts_skip_finished_and_quarantined_documents_unless_refreshed(
    text_layers: Layers, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_texts(text_layers.root)
    run_texts(text_layers.root)
    assert {o["status"] for o in load_stage(text_layers, "text")} == {"skipped_existing"}
    monkeypatch.setitem(PDF_PAGES, "scan.pdf", [page(UKRAINIAN, n) for n in range(1, 21)])
    run_texts(text_layers.root, should_refresh=True)
    statuses = {o["doc_id"]: o["status"] for o in load_stage(text_layers, "text")}
    assert statuses["d-00000000000b"] == "ok"
    assert not (text_layers.quarantine / "d-00000000000b.json").exists()
    assert silver_docs(text_layers) == ["d-00000000000a", "d-00000000000b"]


def test_short_pages_get_no_language_label() -> None:
    assert label_pages(["Короткий текст", "\n".join(UKRAINIAN)]) == [
        {"lang": None, "lang_uk": None},
        {"lang": "uk", "lang_uk": pytest.approx(1.0, abs=0.01)},
    ]


def test_is_debris_keeps_table_rows_and_drops_axis_ticks() -> None:
    assert not is_debris("ЄС     2966     2817     2937")
    assert not is_debris("0,717 0,794 0,723")
    assert not is_debris("1200 877")
    assert is_debris("0   20   40   60   80   ВВ, %")
    assert is_debris("2010   2011   2012   2013")
    assert is_debris("125")
    assert is_debris("P    ,    (2.2)")


def test_clean_pages_records_paragraph_starts() -> None:
    lines = [
        "      Перший абзац починається з відступу і триває",
        "до кінця рядка, а потім переходить на наступний",
        "рядок без відступу.",
        "      Другий абзац теж має відступ на початку",
        "і продовжується тут.",
        "",
        "Третій абзац після порожнього рядка без відступу",
        "і його продовження.",
    ]
    clean, paragraphs, _ = clean_pages(["\n".join(lines)])
    assert clean[0].split("\n")[0] == "Перший абзац починається з відступу і триває"
    assert paragraphs == [[0, 3, 6]]
