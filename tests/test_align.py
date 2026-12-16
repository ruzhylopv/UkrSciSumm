from pathlib import Path

import polars as pl
import pytest

from ukrscisumm import align
from ukrscisumm.align import (
    EXAMPLE_SCHEMA,
    align_pair,
    align_single,
    annotation_body,
    candidate_examples,
    debris_counts,
    measure_example,
    read_view,
    run_align,
    serialize_span,
)
from ukrscisumm.document import Document
from ukrscisumm.export import extractive_fragments, extractive_overlap, run_export, text_analytics
from ukrscisumm.licenses import run_licenses
from ukrscisumm.matching import run_pairing
from ukrscisumm.models import Autoreferat, Dissertation, Span
from ukrscisumm.pipeline import Layers
from ukrscisumm.storage import load_json, read_pages, write_pages
from ukrscisumm.structure import recover_structure
from ukrscisumm.text import build_vocabulary, reflow_lines


def test_reflow_joins_a_split_word_that_occurs_unbroken_and_keeps_a_compound_hyphen() -> None:
    vocabulary = build_vocabulary(["Одне дослідження і нормативно-правових не", "дослідження є"])
    lines = [
        ("Методи дослі-", True),
        ("дження показали, що нормативно-", False),
        ("правових актів багато.", False),
        ("Другий абзац продовжується", True),
        ("тут.", False),
    ]
    assert reflow_lines(lines, vocabulary) == (
        "Методи дослідження показали, що нормативно-правових актів багато.\n\n"
        "Другий абзац продовжується тут."
    )


def test_vocabulary_leaves_out_the_fragments_of_a_split_word() -> None:
    vocabulary = build_vocabulary(["Методи дослі-", "дження показали результат"])
    assert "дослі" not in vocabulary and "дження" not in vocabulary
    assert "показали" in vocabulary


def test_a_blank_line_is_a_paragraph_break() -> None:
    assert reflow_lines([("Перший.", True), ("", False), ("Другий.", False)], set()) == (
        "Перший.\n\nДругий."
    )


def parsed(layers: Layers, silver_document: dict[str, str]) -> tuple[Dissertation, Autoreferat]:
    for doc_id in silver_document.values():
        recover_structure(layers, doc_id)
    dissertation = Dissertation.model_validate(
        load_json(layers.documents / silver_document["dissertation"] / "structure.json")
    )
    autoreferat = Autoreferat.model_validate(
        load_json(layers.documents / silver_document["autoreferat"] / "structure.json")
    )
    return dissertation, autoreferat


def test_serialized_span_maps_back_to_the_clean_offsets(
    layers: Layers, silver_document: dict[str, str]
) -> None:
    dissertation, _ = parsed(layers, silver_document)
    view = read_view(layers, silver_document["dissertation"])
    body = dissertation.chapters[1].body
    assert body is not None
    assert view.document.text[body.start : body.end] == body.text
    assert serialize_span(view, body.start, body.end) == "2.1. Методи\n\nТекст про методи."


def test_the_synthetic_pair_aligns_both_chapters_and_the_conclusions(
    layers: Layers, silver_document: dict[str, str]
) -> None:
    parsed(layers, silver_document)
    pair = {
        "pair_id": "p-1",
        "dissertation": silver_document["dissertation"],
        "autoreferat": silver_document["autoreferat"],
    }
    examples, record, dropped = align_pair(layers, pair)
    chapters = [e for e in examples if e["task"] == "chapter_summary"]
    assert [(e["chapter"], e["method"]) for e in chapters] == [(1, "marker"), (2, "marker")]
    assert chapters[0]["target_text"] == "У першому розділі розглянуто літературу."
    assert "Текст першого підрозділу." in chapters[0]["source_text"]
    assert "Перший розділ показав." in chapters[0]["source_text"]
    conclusions = [e for e in examples if e["task"] == "conclusions"]
    assert [e["point"] for e in conclusions] == [None, 1, 2]
    assert any(e["task"] == "annotation" for e in examples)
    assert record["is_chapters_match"] and not dropped
    assert len({e["example_id"] for e in examples}) == len(examples)


def test_a_summary_longer_than_its_chapter_is_flagged_and_kept(
    layers: Layers, silver_document: dict[str, str]
) -> None:
    pages = load_pages(layers, silver_document["autoreferat"])
    pages[1] = pages[1].replace(
        "У другому розділі наведено результати.",
        "У другому розділі наведено результати " + "методів і їх обговорення " * 10 + "докладно.",
    )
    write_pages(layers.documents / silver_document["autoreferat"] / "clean.jsonl", pages)
    parsed(layers, silver_document)
    pair = {
        "pair_id": "p-1",
        "dissertation": silver_document["dissertation"],
        "autoreferat": silver_document["autoreferat"],
    }
    examples, _, _ = align_pair(layers, pair)
    chapters = {e["chapter"]: e for e in examples if e["task"] == "chapter_summary"}
    assert chapters[2]["compression_ratio"] < 1
    assert "low_compression" in chapters[2]["warnings"]
    assert chapters[1]["compression_ratio"] > 1
    assert "low_compression" not in chapters[1]["warnings"]


def test_a_conclusion_copied_from_the_dissertation_is_flagged(
    layers: Layers, silver_document: dict[str, str]
) -> None:
    pages = load_pages(layers, silver_document["autoreferat"])
    pages[2] = "ВИСНОВКИ\n1. Перший висновок.\n2. Другий."
    write_pages(layers.documents / silver_document["autoreferat"] / "clean.jsonl", pages)
    parsed(layers, silver_document)
    pair = {
        "pair_id": "p-1",
        "dissertation": silver_document["dissertation"],
        "autoreferat": silver_document["autoreferat"],
    }
    examples, _, _ = align_pair(layers, pair)
    points = {e["point"]: e for e in examples if e["task"] == "conclusions" and e["point"]}
    assert points[1]["compression_ratio"] == 1
    assert "low_compression" in points[1]["warnings"]
    assert "low_compression" not in points[2]["warnings"]


def test_a_summary_without_a_marker_is_recovered_by_the_chapter_title(
    layers: Layers, silver_document: dict[str, str]
) -> None:
    pages = [
        "ЗАГАЛЬНА ХАРАКТЕРИСТИКА РОБОТИ\nДисертація складається зі вступу, двох розділів.",
        "ОСНОВНИЙ ЗМІСТ РОБОТИ\nУ вступі обґрунтовано актуальність.\n"
        "Огляд літератури містить історію питання.\n"
        "Результати дослідження наведені нижче.",
        "ВИСНОВКИ\n1. Перший.\n2. Другий.",
        "СПИСОК ОПУБЛІКОВАНИХ ПРАЦЬ\n1. Стаття.",
    ]
    path = layers.documents / silver_document["autoreferat"] / "clean.jsonl"
    write_pages(path, pages)
    dissertation, autoreferat = parsed(layers, silver_document)
    assert autoreferat.chapter_summaries == {}
    examples = candidate_examples(dissertation, autoreferat, Document(path))
    summaries = [e for e in examples if e["task"] == "chapter_summary"]
    assert [(e["chapter"], e["method"]) for e in summaries] == [(1, "title"), (2, "title")]
    view = read_view(layers, silver_document["autoreferat"])
    first = summaries[0]["target"]
    assert serialize_span(view, *first) == "Огляд літератури містить історію питання."


def test_only_the_ukrainian_annotation_becomes_a_target(
    layers: Layers, silver_document: dict[str, str]
) -> None:
    russian = "Данная диссертация посвящена исследованию правовых основ регулирования " * 6
    pages = [
        *load_pages(layers, silver_document["autoreferat"])[:-1],
        f"АНОТАЦІЯ\n{russian}\nABSTRACT\nAbstract text.",
    ]
    write_pages(layers.documents / silver_document["autoreferat"] / "clean.jsonl", pages)
    parsed(layers, silver_document)
    pair = {
        "pair_id": "p-1",
        "dissertation": silver_document["dissertation"],
        "autoreferat": silver_document["autoreferat"],
    }
    examples, _, dropped = align_pair(layers, pair)
    assert not any(e["task"] == "annotation" for e in examples)
    assert dropped == {"not_ukrainian_annotation": 1}


def load_pages(layers: Layers, doc_id: str) -> list[str]:
    return [page["text"] for page in read_pages(layers.documents / doc_id / "clean.jsonl")]


ANNOTATION_PAGE = (
    "АНОТАЦІЯ\n"
    "Буряк К. М. Теорія і практика запобігання злочинності у сімейній сфері\n"
    "в Україні. – Кваліфікаційна наукова праця на правах рукопису.\n"
    "Дисертація на здобуття наукового ступеня доктора юридичних наук за\n"
    "спеціальністю 12.00.08. – Одеський державний університет, Одеса, 2025.\n"
    "Дисертацію присвячено запобіганню злочинності у сімейній сфері.\n"
    "Ключові слова: злочинність, сім’я, запобігання.\n"
    "Buriak K. Theory and practice of preventing crime in the family sphere."
)


def test_annotation_body_drops_the_reference_the_keywords_and_what_follows(
    layers: Layers,
) -> None:
    path = layers.documents / "d-annotation" / "clean.jsonl"
    write_pages(path, [ANNOTATION_PAGE])
    document = Document(path)
    heading = len("АНОТАЦІЯ\n")
    annotation = Span(start=heading, end=len(ANNOTATION_PAGE), text="", pages=[1, 1])
    body = annotation_body(document, annotation)
    assert body is not None
    assert document.text[slice(*body)] == (
        "Дисертацію присвячено запобіганню злочинності у сімейній сфері."
    )
    keywords_only = Span(
        start=ANNOTATION_PAGE.index("Ключові"), end=len(ANNOTATION_PAGE), text="", pages=[1, 1]
    )
    assert annotation_body(document, keywords_only) is None


def test_a_dissertation_without_a_pair_becomes_an_own_annotation_example(
    layers: Layers, silver_document: dict[str, str]
) -> None:
    doc_id = silver_document["dissertation"]
    pages = load_pages(layers, doc_id)
    pages[0] = ANNOTATION_PAGE.replace("Buriak K.", "ABSTRACT\nBuriak K.")
    write_pages(layers.documents / doc_id / "clean.jsonl", pages)
    parsed(layers, silver_document)
    examples, record, dropped = align_single(layers, {"pair_id": "s-1", "dissertation": doc_id})
    assert [(e["task"], e["method"]) for e in examples] == [("annotation", "own_annotation")]
    assert examples[0]["target_text"] == (
        "Дисертацію присвячено запобіганню злочинності у сімейній сфері."
    )
    assert examples[0]["source_text"].startswith("Актуальність теми дослідження.")
    assert "Буряк" not in examples[0]["source_text"]
    assert record["autoreferat"] is None and record["examples"] == 1 and not dropped


def test_a_bibliographic_footnote_at_the_bottom_of_a_page_is_counted(layers: Layers) -> None:
    body = [f"Рядок основного тексту номер {n} сторінки." for n in range(12)]
    page = "\n".join([*body, "12 Іваненко І. І. Назва праці. Київ, 2018. С. 45."])
    write_pages(layers.documents / "d-footnote" / "clean.jsonl", [page])
    view = read_view(layers, "d-footnote")
    assert debris_counts(view, 0, len(page)) == (1, 0)
    assert debris_counts(view, 0, len(body[0])) == (0, 0)


def test_measure_example_counts_words_and_numbers_found_in_the_source() -> None:
    measures = measure_example(
        "Метод дав результат 12,5 відсотків у 2018 році.", "Результат метод 12,5 відсотків 99"
    )
    assert measures["lexical_similarity"] == 1.0
    assert measures["number_support"] == 0.5
    assert measure_example("Текст.", "")["lexical_similarity"] is None


def test_extractive_overlap_of_a_copied_and_a_new_target() -> None:
    source = "метод дав добрий результат у першому розділі"
    assert extractive_overlap(source, "метод дав добрий результат") == (1.0, 4.0)
    assert extractive_overlap(source, "зовсім інший текст") == (0.0, 0.0)
    assert extractive_overlap(source, "") == (None, None)


def test_extractive_fragments_mark_copied_runs_and_new_tokens() -> None:
    source = "метод дав добрий результат у першому розділі"
    assert extractive_fragments(source, "новий метод дав добрий результат") == ([0, 4], 5)
    assert extractive_fragments(source, "") == ([], 0)


def test_the_export_has_text_only_in_the_benchmark_and_splits_match_pairs(
    layers: Layers, pairing_catalog: pl.DataFrame
) -> None:
    layers.silver.mkdir(parents=True, exist_ok=True)
    pairing_catalog.write_parquet(layers.silver / "_catalog.parquet")
    layers.test_authors.write_text("is_published = false\nauthors = []\n", encoding="utf-8")
    run_pairing(layers.root)
    run_align(layers.root)
    run_licenses(layers.root, should_fetch=False)
    run_export(layers.root)
    benchmark = pl.read_parquet(layers.gold / "benchmark" / "examples.parquet")
    analytics = pl.read_parquet(layers.gold / "analytics" / "examples.parquet")
    pairs = pl.read_parquet(layers.gold / "analytics" / "pairs.parquet")
    assert {"source_text", "target_text"} <= set(benchmark.columns)
    assert not {"source_text", "target_text"} & set(analytics.columns)
    assert not {"source_text", "target_text"} & set(pairs.columns)
    assert analytics.height == benchmark.height > 0
    splits = pl.read_parquet(layers.pairs / "splits.parquet")
    assert set(benchmark["split"]) <= set(splits["split"])
    by_pair = dict(splits.select("pair_id", "split").iter_rows())
    assert all(by_pair[row["pair_id"]] == row["split"] for row in benchmark.iter_rows(named=True))
    manifest = load_json(layers.gold / "benchmark" / "manifest.json")
    assert manifest["examples"] == benchmark.height
    assert sum(c["examples"] for c in manifest["counts"]) == benchmark.height
    assert {"degree_level", "specialty_code", "defense_year"} <= set(benchmark.columns)
    license_columns = {"dissertation_license_id", "autoreferat_license_id", "allows_redistribution"}
    assert license_columns <= set(benchmark.columns) & set(analytics.columns) & set(pairs.columns)
    assert set(benchmark["dissertation_license_id"]) == {"unknown"}
    assert not benchmark["allows_redistribution"].any()
    assert sum(c["examples"] for c in manifest["counts"]) == benchmark.height
    assert {"dissertation_license_id", "autoreferat_license_id"} <= set(manifest["counts"][0])


def test_aligning_in_chunks_writes_the_examples_of_every_pair_and_single_in_order(
    layers: Layers, pairing_catalog: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    layers.silver.mkdir(parents=True, exist_ok=True)
    pairing_catalog.write_parquet(layers.silver / "_catalog.parquet")
    layers.test_authors.write_text("is_published = false\nauthors = []\n", encoding="utf-8")
    run_pairing(layers.root)
    monkeypatch.setattr(align, "ALIGN_CHUNK_PAIRS", 1)
    run_align(layers.root)
    accepted = pl.read_parquet(layers.pairs / "pairs.parquet").filter(
        pl.col("decision") == "accepted"
    )
    singles = pl.read_parquet(layers.pairs / "singles.parquet")
    expected = [
        example
        for pair in accepted.iter_rows(named=True)
        for example in align_pair(layers, pair)[0]
    ] + [
        example
        for single in singles.iter_rows(named=True)
        for example in align_single(layers, single)[0]
    ]
    written = pl.read_parquet(layers.alignments / "examples.parquet")
    assert accepted.height > 1 and singles.height > 0
    assert written.equals(pl.DataFrame(expected, schema=EXAMPLE_SCHEMA))
    assert not [path for path in (layers.alignments).iterdir() if path.is_dir()]


def test_text_analytics_counts_words_as_space_separated_pieces(tmp_path: Path) -> None:
    path = tmp_path / "examples.parquet"
    pl.DataFrame(
        {
            "example_id": ["e-1", "e-2"],
            "source_text": ["метод дав  результат", "один"],
            "target_text": ["метод дав", ""],
        }
    ).write_parquet(path)
    measures = text_analytics(path)
    texts = pl.read_parquet(path)
    assert measures["source_words"].to_list() == (
        texts["source_text"].str.split(" ").list.len().to_list()
    )
    assert measures["target_words"].to_list() == [2, 1]
    assert measures["target_chars"].to_list() == [9, 0]
    assert measures["extractive_coverage"].to_list() == [1.0, None]
