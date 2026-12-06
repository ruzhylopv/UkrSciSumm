import pytest
from conftest import DISSERTATION_PAGES, synthetic_record

from ukrscisumm.autoreferat import parse_autoreferat
from ukrscisumm.check import check_document
from ukrscisumm.dissertation import parse_dissertation
from ukrscisumm.document import Document
from ukrscisumm.models import Autoreferat, Dissertation, DocumentCheck
from ukrscisumm.pipeline import DocumentRejected, Layers, load_diagnostics
from ukrscisumm.sections import to_int
from ukrscisumm.storage import load_json, save_json, write_pages
from ukrscisumm.structure import PARSER, recover_structure


def test_to_int_reads_roman_numerals() -> None:
    assert to_int("3") == 3
    assert to_int("IV") == 4
    assert to_int("ІХ") == 9


def test_parse_dissertation_recovers_sections(dissertation_document: Document) -> None:
    dissertation, warnings = parse_dissertation(dissertation_document)
    assert warnings == ["no appendices"]
    assert dissertation.toc is not None
    kinds = [entry.kind for entry in dissertation.toc.entries]
    assert kinds[:3] == ["introduction", "chapter", "section"]
    assert [chapter.n for chapter in dissertation.chapters] == [1, 2]
    first = dissertation.chapters[0]
    assert first.title == "ОГЛЯД ЛІТЕРАТУРИ"
    assert [heading.number for heading in first.headings] == ["1.1"]
    assert first.conclusions is not None and first.conclusions.text == "Перший розділ показав."
    assert dissertation.introduction is not None
    assert dissertation.introduction.text == "Актуальність теми дослідження."
    assert dissertation.conclusions is not None
    assert [item.text for item in dissertation.conclusions.items] == [
        "1. Перший висновок.",
        "2. Другий висновок.",
    ]
    assert dissertation.bibliography is not None and dissertation.appendices is None
    assert dissertation.annotation_uk is not None
    assert dissertation.annotation_uk.text == "Текст анотації українською мовою."


def test_spans_point_into_joined_text(dissertation_document: Document) -> None:
    dissertation, _ = parse_dissertation(dissertation_document)
    body = dissertation.chapters[1].body
    assert body is not None
    assert dissertation_document.text[body.start : body.end] == body.text
    assert body.pages == [6, 6]


def test_parse_autoreferat_finds_chapter_summaries_without_a_dissertation(
    autoreferat_document: Document,
) -> None:
    autoreferat, warnings = parse_autoreferat(autoreferat_document)
    assert warnings == []
    assert autoreferat.stated_chapters == 2
    assert sorted(autoreferat.chapter_summaries) == ["1", "2"]
    assert autoreferat.chapter_summaries["1"].text == "У першому розділі розглянуто літературу."
    assert {summary.found_by for summary in autoreferat.chapter_summaries.values()} == {"marker"}
    assert autoreferat.introduction_summary is not None
    assert autoreferat.publications is not None
    assert {key for key, value in autoreferat.annotations.items() if value} == {"uk", "en"}


def test_autoreferat_without_markers_has_no_summaries_and_a_warning(layers: Layers) -> None:
    write_pages(
        layers.documents / "d-x" / "clean.jsonl",
        ["ЗАГАЛЬНА ХАРАКТЕРИСТИКА РОБОТИ\nТекст.", "ОСНОВНИЙ ЗМІСТ РОБОТИ\nБез маркерів розділів."],
    )
    autoreferat, warnings = parse_autoreferat(Document(layers.documents / "d-x" / "clean.jsonl"))
    assert autoreferat.chapter_summaries == {}
    assert "no chapter summaries" in warnings


def test_recover_structure_writes_one_structure_file_per_role(
    layers: Layers, silver_document: dict[str, str]
) -> None:
    for doc_id in silver_document.values():
        recover_structure(layers, doc_id)
    dissertation = load_json(layers.documents / silver_document["dissertation"] / "structure.json")
    autoreferat = load_json(layers.documents / silver_document["autoreferat"] / "structure.json")
    assert (dissertation["role"], dissertation["parser"]) == ("dissertation", PARSER)
    assert len(Dissertation.model_validate(dissertation).chapters) == 2
    assert autoreferat["role"] == "autoreferat" and "chapters" not in autoreferat
    assert sorted(Autoreferat.model_validate(autoreferat).chapter_summaries) == ["1", "2"]
    diagnostics = load_diagnostics(layers, silver_document["dissertation"])["structure"]
    assert diagnostics["chapter_numbers"] == [1, 2]


def test_check_passes_identity_and_quality_of_both_roles(
    layers: Layers, silver_document: dict[str, str]
) -> None:
    for doc_id in silver_document.values():
        recover_structure(layers, doc_id)
        check_document(layers, doc_id)
        result = DocumentCheck.model_validate(load_json(layers.documents / doc_id / "check.json"))
        assert result.is_identity_ok and result.flagged == [], result


def test_check_rejects_a_short_document_without_structure_and_flags_misnumbered_summaries(
    layers: Layers, silver_document: dict[str, str]
) -> None:
    dissertation = silver_document["dissertation"]
    recover_structure(layers, dissertation)
    record = synthetic_record(dissertation, "dissertation", "test-1", pages=22)
    save_json(layers.documents / dissertation / "document.json", record)
    with pytest.raises(DocumentRejected) as rejection:
        check_document(layers, dissertation)
    assert rejection.value.reason == "not_a_dissertation"
    assert "pages" in rejection.value.details["failed"]

    autoreferat = silver_document["autoreferat"]
    recover_structure(layers, autoreferat)
    path = layers.documents / autoreferat / "structure.json"
    structure = load_json(path)
    structure["chapter_summaries"] = {"2": structure["chapter_summaries"]["2"]}
    save_json(path, structure)
    check_document(layers, autoreferat)
    result = DocumentCheck.model_validate(load_json(layers.documents / autoreferat / "check.json"))
    assert result.is_identity_ok
    assert result.flagged == ["summaries", "stated_chapters"]


def test_check_fails_without_structure_output(
    layers: Layers, silver_document: dict[str, str]
) -> None:
    with pytest.raises(FileNotFoundError):
        check_document(layers, silver_document["dissertation"])


def test_autoreferat_finds_chapter_summaries_marked_with_a_trailing_ordinal(
    layers: Layers,
) -> None:
    write_pages(
        layers.documents / "d-trailing" / "clean.jsonl",
        [
            "ЗАГАЛЬНА ХАРАКТЕРИСТИКА РОБОТИ\nДисертація складається з двох розділів.",
            "ОСНОВНИЙ ЗМІСТ РОБОТИ\nУ Вступі обґрунтовано актуальність теми.\n"
            "Розділ перший «Правосуб’єктність дитини» складається з 2-х підрозділів.\n"
            "Підрозділ 1.1. «Поняття дитини» присвячено терміну.\n"
            "Розділ другий «Управління майном» складається з 2-х підрозділів.\n"
            "У підрозділі 2.1. розглянуто історію, як зазначено в розділі першому.",
        ],
    )
    autoreferat, warnings = parse_autoreferat(
        Document(layers.documents / "d-trailing" / "clean.jsonl")
    )
    assert "no chapter summaries" not in warnings
    assert sorted(autoreferat.chapter_summaries) == ["1", "2"]
    assert autoreferat.chapter_summaries["1"].text.startswith("Розділ перший")
    assert autoreferat.chapter_summaries["1"].text.endswith("присвячено терміну.")
    assert autoreferat.chapter_summaries["2"].text.startswith("Розділ другий")
    assert autoreferat.introduction_summary is not None
    assert autoreferat.introduction_summary.text == "У Вступі обґрунтовано актуальність теми."


def test_autoreferat_with_broken_headings_passes_identity_by_the_manuscript_sentence(
    layers: Layers,
) -> None:
    pages = [
        "ЗАВАЛЬНЮК Ігор Вікторович\nАвтореферат дисертації",
        "Дисертацією є рукопис. ЗАГАЛЬНА ХАРАКТЕРИСТИКА РОБОТИ\nРобота виконана в університеті.",
        "Текст без розділів і заголовків.",
    ]
    doc_id = "d-narrow"
    write_pages(layers.documents / doc_id / "clean.jsonl", pages)
    save_json(
        layers.documents / doc_id / "document.json",
        synthetic_record(doc_id, "autoreferat", "test-2", pages=14),
    )
    recover_structure(layers, doc_id)
    check_document(layers, doc_id)
    result = DocumentCheck.model_validate(load_json(layers.documents / doc_id / "check.json"))
    assert result.is_identity_ok and result.flagged == ["summaries"]

    pages[1] = "Тези доповіді на конференції.\nТекст без розділів."
    write_pages(layers.documents / doc_id / "clean.jsonl", pages)
    recover_structure(layers, doc_id)
    with pytest.raises(DocumentRejected) as rejection:
        check_document(layers, doc_id)
    assert rejection.value.reason == "not_an_autoreferat"


@pytest.mark.parametrize(
    "heading",
    ["Перелік використаних джерел", "ПЕРЕЛІК ПОСИЛАНЬ", "Список використаних джерел"],
)
def test_conclusions_end_at_any_bibliography_heading(layers: Layers, heading: str) -> None:
    pages = [*DISSERTATION_PAGES[:-1], f"{heading}\n1. Джерело."]
    path = layers.documents / "d-bib" / "clean.jsonl"
    write_pages(path, pages)
    dissertation, _ = parse_dissertation(Document(path))
    assert dissertation.bibliography is not None
    assert dissertation.conclusions is not None
    assert [item.text for item in dissertation.conclusions.items] == [
        "1. Перший висновок.",
        "2. Другий висновок.",
    ]
