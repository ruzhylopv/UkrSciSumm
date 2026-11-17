from ukrscisumm.autoreferat import parse_autoreferat
from ukrscisumm.dissertation import parse_dissertation
from ukrscisumm.document import Document
from ukrscisumm.gate import check_document
from ukrscisumm.models import Dissertation
from ukrscisumm.pipeline import Layers
from ukrscisumm.sections import to_int
from ukrscisumm.storage import load_json
from ukrscisumm.structure import recover_structure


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


def test_parse_autoreferat_finds_chapter_summaries(
    dissertation_document: Document, autoreferat_document: Document
) -> None:
    dissertation, _ = parse_dissertation(dissertation_document)
    autoreferat, warnings = parse_autoreferat(autoreferat_document, dissertation.chapters)
    assert warnings == []
    assert autoreferat.stated_chapters == 2
    assert sorted(autoreferat.chapter_summaries) == ["1", "2"]
    assert autoreferat.chapter_summaries["1"].text == "У першому розділі розглянуто літературу."
    assert autoreferat.introduction_summary is not None
    assert autoreferat.publications is not None
    assert {key for key, value in autoreferat.annotations.items() if value} == {"uk", "en"}


def test_structure_output_passes_the_gate(layers: Layers, silver_document: str) -> None:
    recover_structure(layers, silver_document)
    saved = load_json(layers.silver / silver_document / "dissertation.json")
    assert saved["parser"] == "structure/1"
    assert len(Dissertation.model_validate(saved).chapters) == 2
    result = check_document(layers, silver_document)
    assert result.passed, result.checks
    assert result.chapter_mismatch is None


def test_gate_fails_without_structure_output(layers: Layers, silver_document: str) -> None:
    result = check_document(layers, silver_document)
    assert result.failed == ["structure"]
