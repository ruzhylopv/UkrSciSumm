import hashlib
import logging
import re
from collections import Counter
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import polars as pl

from ukrscisumm.document import Document
from ukrscisumm.models import Autoreferat, Chapter, Dissertation, Span
from ukrscisumm.pipeline import Layers
from ukrscisumm.sections import ignore_case
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json, markdown_table, read_pages, write_text
from ukrscisumm.text import build_vocabulary, reflow_lines, squash
from ukrscisumm.texts import label_pages

logger = logging.getLogger(__name__)

DISSERTATION_HEADING = re.compile(r"^\s*розділ\b", re.I)
AUTOREFERAT_MENTION = re.compile(r"(?<!під)розділ", re.I)


def markers_by_title(
    document: Document, lo: int, hi: int, dissertation_chapters: list[Chapter]
) -> list[tuple[int, int, str]]:
    """Find chapter summaries that start with a line beginning with the dissertation's chapter
    title. «Результати та обговорення» may be printed as «Результати досліджень та їх
    обговорення», so up to two extra words are allowed between title words.

    Args:
        document: The autoreferat.
        lo: Offset where the main content starts.
        hi: Offset where the main content ends.
        dissertation_chapters: Chapters of the dissertation.

    Returns:
        (offset, chapter number, "title") per chapter found.
    """
    hits = []
    for chapter in dissertation_chapters:
        words = re.findall(r"[^\W\d_]+", chapter.title)[:4]
        if len(words) < 2:
            continue
        patterns = [r"^\s*" + r"\W+(?:\w+\W+){0,2}".join(map(re.escape, words))]
        if re.search(r"огляд", chapter.title, re.I):
            patterns.append(r"^\s*(?:(?:у|в)\s+)?огляд\w*\s+літератури")
        for pattern in patterns:
            i = document.find_line(
                ignore_case(pattern), document.line_at(lo), document.line_at(hi) + 1
            )
            if i is not None and lo <= document.lines[i][0] < hi:
                hits.append((document.indent_end(i), chapter.n, "title"))
                break
    return hits


def lines_matching(
    path: Path, pattern: re.Pattern[str], lo: int = 0, hi: int | None = None
) -> list[tuple[int, int, str]]:
    """Find the lines of a joined clean text in [lo, hi) that match a pattern.

    Args:
        path: Page-per-line JSONL file of the clean text.
        pattern: Pattern searched in every line.
        lo: Offset to start from.
        hi: Offset to stop before, None for the end.

    Returns:
        (page, offset, squashed line) per matching line.
    """
    document = Document(path)
    return [
        (document.page(offset), offset, squash(line))
        for offset, line in document.lines
        if offset >= lo and (hi is None or offset < hi) and pattern.search(line)
    ]


def suspects(chapters: int, toc_chapters: int, stated: int | None, summaries: int) -> list[str]:
    """Name the parser to look at first. The ToC and the count the autoreferat states are
    independent of the chapter parser, so when they agree with each other and not with it, the
    dissertation side is wrong.

    Args:
        chapters: Chapters found in the dissertation body.
        toc_chapters: Chapters in the dissertation's ToC.
        stated: Chapter count stated in the autoreferat.
        summaries: Chapter summaries found in the autoreferat.

    Returns:
        «dissertation chapters», «autoreferat summaries», both, or «unknown».
    """
    names = []
    if (toc_chapters and chapters != toc_chapters) or (stated and chapters != stated):
        names.append("dissertation chapters")
    if summaries != chapters and (not names or (stated and summaries != stated)):
        names.append("autoreferat summaries")
    return names or ["unknown"]


def mismatch_report(
    texts: dict[str, Path], dissertation: Dissertation, autoreferat: Autoreferat
) -> dict[str, Any]:
    """Describe a chapter and summary mismatch so the failing parser can be fixed: chapters from
    the body and the ToC, the count the autoreferat states, the summaries found, and the lines
    mentioning «розділ» with whether they were taken.

    Args:
        texts: Clean text of the dissertation and the autoreferat, by role.
        dissertation: Parsed dissertation.
        autoreferat: Parsed autoreferat.

    Returns:
        The debug report.
    """
    max_candidates = load_settings().check.max_candidates
    chapters = dissertation.chapters
    toc = [
        entry
        for entry in (dissertation.toc.entries if dissertation.toc else [])
        if entry.kind == "chapter"
    ]
    summaries = autoreferat.chapter_summaries
    chapter_numbers = [chapter.n for chapter in chapters]
    summary_numbers = sorted(map(int, summaries))
    taken = {chapter.start for chapter in chapters}
    dissertation_lines = [
        {"page": page, "line": line[:150], "taken": offset in taken}
        for page, offset, line in lines_matching(texts["dissertation"], DISSERTATION_HEADING)
    ]
    main = autoreferat.main_content
    summary_starts = {summary.start for summary in summaries.values()}
    autoreferat_lines = (
        [
            {
                "page": page,
                "line": line[:150],
                "taken": any(offset <= start <= offset + len(line) for start in summary_starts),
            }
            for page, offset, line in lines_matching(
                texts["autoreferat"], AUTOREFERAT_MENTION, main.start, main.end
            )
        ]
        if main
        else []
    )
    return {
        "counts": {
            "dissertation": len(chapters),
            "toc": len(toc),
            "stated_in_autoreferat": autoreferat.stated_chapters,
            "summaries": len(summaries),
        },
        "suspect": suspects(len(chapters), len(toc), autoreferat.stated_chapters, len(summaries)),
        "missing_summaries": [n for n in chapter_numbers if n not in summary_numbers],
        "extra_summaries": [n for n in summary_numbers if n not in chapter_numbers],
        "dissertation_chapters": [
            {"n": chapter.n, "title": chapter.title, "pages": chapter.pages} for chapter in chapters
        ],
        "toc_chapters": [
            {"n": entry.key, "title": entry.title, "page": entry.page} for entry in toc
        ],
        "summaries": [
            {
                "n": int(n),
                "found_by": summary.found_by,
                "pages": summary.pages,
                "head": squash(summary.text[:150]),
            }
            for n, summary in sorted(summaries.items(), key=lambda pair: int(pair[0]))
        ],
        "main_content_pages": main.pages if main else None,
        "dissertation_lines": dissertation_lines[:max_candidates],
        "autoreferat_lines": autoreferat_lines[:max_candidates],
    }


def mismatch_section(doc_id: str, mismatch: dict[str, Any]) -> list[str]:
    """Render the debug report of one chapter and summary mismatch as Markdown.

    Args:
        doc_id: Document id.
        mismatch: Report from mismatch_report.

    Returns:
        Markdown lines.
    """
    counts = mismatch["counts"]
    toc = {entry["n"]: entry for entry in mismatch["toc_chapters"]}
    chapters = {chapter["n"]: chapter for chapter in mismatch["dissertation_chapters"]}
    rows = [
        [
            n,
            chapters.get(n, {}).get("title", "—"),
            chapters.get(n, {}).get("pages", "—"),
            toc.get(n, {}).get("title", "—"),
            toc.get(n, {}).get("page", "—"),
        ]
        for n in sorted(set(chapters) | set(toc))
    ]
    lines = [
        f"### {doc_id}",
        "",
        f"dissertation **{counts['dissertation']}**, ToC {counts['toc']}, autoreferat states "
        f"{counts['stated_in_autoreferat']}, summaries **{counts['summaries']}** → suspect: "
        f"**{', '.join(mismatch['suspect'])}**",
        f"missing summaries {mismatch['missing_summaries']}, extra {mismatch['extra_summaries']}, "
        f"main content on pages {mismatch['main_content_pages']}",
        "",
        *markdown_table(["n", "dissertation chapter", "pages", "ToC title", "ToC page"], rows),
        "",
        "Summaries found:",
        "",
    ]
    lines += [
        f"- {summary['n']} ({summary['found_by']}, p. {summary['pages']}): {summary['head']}"
        for summary in mismatch["summaries"]
    ] or ["- none"]
    for key, label in (
        ("dissertation_lines", "Dissertation lines starting with «розділ»"),
        ("autoreferat_lines", "Autoreferat main-content lines mentioning «розділ»"),
    ):
        lines += ["", f"{label} (✓ = taken):", ""]
        lines += [
            f"- p. {line['page']} {'✓' if line['taken'] else '·'} {line['line']}"
            for line in mismatch[key]
        ] or ["- none"]
    return lines + [""]


FOOTER_LINES = 6
FOOTNOTE_START = re.compile(r"^\s*\d{1,3}\s+[^\W\d_]")
BIBLIOGRAPHIC = re.compile(r"\b[СсCc]\.\s*\d|\bТ\.\s*\d|\b(?:19|20)\d{2}\b|URL:|https?://")
WORD = re.compile(r"[^\W\d_]{4,}")
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
SHORT_LINE_LETTERS = re.compile(r"[^\W\d_]{3,}")
ANNOTATION_LANGUAGE = "uk"
ANNOTATION_REFERENCE = re.compile(
    r"[\s\S]{0,600}?\bдисертаці\w*\s+на\s+здобуття\b"
    r"[\s\S]{0,600}?\b(?:19|20)\d{2}\b\s*(?:р\.)?\s*\.",
    re.I,
)
ANNOTATION_KEYWORDS = re.compile(r"(?:^|(?<=[.!?] ))\s*ключові\s+слова\b", re.I | re.M)
ALIGN_CHUNK_PAIRS = 100
PARQUET_ROW_GROUP_ROWS = 1000
EXAMPLE_SCHEMA = {
    "example_id": pl.String,
    "pair_id": pl.String,
    "task": pl.String,
    "chapter": pl.Int64,
    "point": pl.Int64,
    "method": pl.String,
    "source_text": pl.String,
    "source_start": pl.Int64,
    "source_end": pl.Int64,
    "source_pages": pl.List(pl.Int64),
    "target_text": pl.String,
    "target_start": pl.Int64,
    "target_end": pl.Int64,
    "target_pages": pl.List(pl.Int64),
    "source_language": pl.String,
    "target_language": pl.String,
    "lexical_similarity": pl.Float64,
    "compression_ratio": pl.Float64,
    "number_support": pl.Float64,
    "source_footnote_lines": pl.Int64,
    "source_short_lines": pl.Int64,
    "target_footnote_lines": pl.Int64,
    "target_short_lines": pl.Int64,
    "warnings": pl.List(pl.String),
}


@dataclass(frozen=True)
class DocumentView:
    """A document's clean text prepared for serializing spans.

    Attributes:
        document: The joined clean text with its lines.
        paragraph_lines: Indexes of the lines that start a paragraph.
        vocabulary: Unbroken words, for reflow.
        page_languages: Language label of every page, None for a short page.
    """

    document: Document
    paragraph_lines: frozenset[int]
    vocabulary: frozenset[str]
    page_languages: tuple[str | None, ...]


def read_view(layers: Layers, doc_id: str) -> DocumentView:
    """Read a document's clean text with the paragraph starts and the page languages silver
    recorded.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        The prepared view.
    """
    path = layers.documents / doc_id / "clean.jsonl"
    document = Document(path)
    pages = read_pages(path)
    starts = {
        document.page_line(page["page"]) + index
        for page in pages
        for index in page.get("paragraphs", [])
    }
    return DocumentView(
        document=document,
        paragraph_lines=frozenset(starts),
        vocabulary=frozenset(build_vocabulary([line for _, line in document.lines])),
        page_languages=tuple(page.get("lang") for page in pages),
    )


def span_lines(view: DocumentView, start: int, end: int) -> list[tuple[str, bool]]:
    """Cut the lines of a span out of the clean text, the first and last line partially.

    Args:
        view: The document.
        start: Offset of the span start.
        end: Offset past the span end.

    Returns:
        (line text, whether it starts a paragraph) in reading order.
    """
    document = view.document
    first, last = document.line_at(start), document.line_at(max(end - 1, start))
    lines = []
    for index in range(first, last + 1):
        offset, line = document.lines[index]
        text = line[max(0, start - offset) : max(0, end - offset)]
        lines.append((text, index in view.paragraph_lines or index == first))
    return lines


def serialize_span(view: DocumentView, start: int, end: int) -> str:
    """Serialize a span for the benchmark: the clean lines reflowed into paragraphs. Source and
    target spans use this one extraction, so changing it changes every example.

    Args:
        view: The document.
        start: Offset of the span start.
        end: Offset past the span end.

    Returns:
        The reflowed text.
    """
    return reflow_lines(span_lines(view, start, end), set(view.vocabulary))


def debris_counts(view: DocumentView, start: int, end: int) -> tuple[int, int]:
    """Count the footnote-like lines and the short debris lines of a span, which poppler leaves
    inlined: a footnote is a line at the bottom of a page that starts with a reference number and
    holds a bibliographic pattern; a short line has no word of three letters.

    Args:
        view: The document.
        start: Offset of the span start.
        end: Offset past the span end.

    Returns:
        (footnote lines, short lines).
    """
    document = view.document
    footnotes = short = 0
    for index in range(document.line_at(start), document.line_at(max(end - 1, start)) + 1):
        offset, line = document.lines[index]
        if not line.strip():
            continue
        page = document.page(offset)
        footer_from = document.page_line(page + 1) - FOOTER_LINES
        if index >= footer_from and FOOTNOTE_START.match(line) and BIBLIOGRAPHIC.search(line):
            footnotes += 1
        if not SHORT_LINE_LETTERS.search(line):
            short += 1
    return footnotes, short


def span_language(view: DocumentView, start: int, end: int, text: str) -> str | None:
    """Name the language of a span: the majority of the page labels silver recorded when it covers
    several pages, lingua on the text when it lies within one page.

    Args:
        view: The document.
        start: Offset of the span start.
        end: Offset past the span end.
        text: The serialized span.

    Returns:
        ISO 639-1 code, None for a text too short to label.
    """
    document = view.document
    first, last = document.page(start), document.page(max(end - 1, start))
    if last > first:
        labels = [label for label in view.page_languages[first - 1 : last] if label]
        return Counter(labels).most_common(1)[0][0] if labels else None
    return label_pages([text])[0]["lang"]


def measure_example(source: str, target: str) -> dict[str, float | None]:
    """Measure how well a target is supported by its source.

    Args:
        source: Source text.
        target: Target text.

    Returns:
        lexical_similarity (the share of the target's words of four letters or more found in the
        source), compression_ratio (source words over target words) and number_support (the share
        of the target's numbers found in the source, None without numbers).
    """
    source_words = {word.lower() for word in WORD.findall(source)}
    target_words = [word.lower() for word in WORD.findall(target)]
    target_numbers = NUMBER.findall(target)
    source_numbers = set(NUMBER.findall(source))
    return {
        "lexical_similarity": (
            sum(word in source_words for word in target_words) / len(target_words)
            if target_words
            else None
        ),
        "compression_ratio": len(source.split()) / len(target.split()) if target.split() else None,
        "number_support": (
            sum(number in source_numbers for number in target_numbers) / len(target_numbers)
            if target_numbers
            else None
        ),
    }


def title_summaries(
    document: Document, autoreferat: Autoreferat, chapters: list[Chapter]
) -> dict[int, tuple[int, int, str]]:
    """Complete the chapter summaries of an autoreferat whose markers were missing or misnumbered:
    chapters without a marker-based summary are found by the start of their title in the main
    content. A found summary ends at the next summary start or at the end of the main content.

    Args:
        document: The autoreferat's clean text.
        autoreferat: Its parsed structure.
        chapters: Chapters of the paired dissertation.

    Returns:
        (start, end, method) per chapter number, marker summaries included.
    """
    summaries = {
        int(n): (summary.start, summary.end, summary.found_by)
        for n, summary in autoreferat.chapter_summaries.items()
    }
    main = autoreferat.main_content
    wanted = [chapter for chapter in chapters if chapter.n not in summaries]
    if not wanted or main is None:
        return summaries
    found = markers_by_title(document, main.start, main.end, wanted)
    starts = sorted({start for start, _, _ in summaries.values()} | {pos for pos, _, _ in found})
    for position, n, how in found:
        later = [start for start in starts if start > position]
        summaries[n] = (position, later[0] if later else main.end, how)
    return summaries


def chapter_span(chapter: Chapter) -> tuple[int, int] | None:
    """Find the source span of a chapter: its body and its conclusions.

    Args:
        chapter: A dissertation chapter.

    Returns:
        Start and end offsets, None for a chapter without a body.
    """
    if chapter.body is None:
        return None
    end = chapter.conclusions.end if chapter.conclusions else chapter.body.end
    return chapter.body.start, end


def annotation_body(document: Document, annotation: Span) -> tuple[int, int] | None:
    """Find the summary inside an annotation: after the bibliographic reference it opens with
    («Прізвище І. Б. Назва. – Кваліфікаційна наукова праця на правах рукопису. Дисертація на
    здобуття … – Місто, 2025.») and before its keywords («Ключові слова: …») and anything after
    them, such as an abstract in another language the parser did not separate.

    Args:
        document: The clean text holding the annotation.
        annotation: The annotation section.

    Returns:
        Start and end offsets of the summary, None when nothing is left.
    """
    text = document.text[annotation.start : annotation.end]
    reference = ANNOTATION_REFERENCE.match(text)
    start = reference.end() if reference else 0
    keywords = ANNOTATION_KEYWORDS.search(text, start)
    end = keywords.start() if keywords else len(text)
    body = text[start:end]
    if not body.strip():
        return None
    start += len(body) - len(body.lstrip())
    end -= len(body) - len(body.rstrip())
    return annotation.start + start, annotation.start + end


def body_span(dissertation: Dissertation) -> tuple[int, int] | None:
    """Find the source span of an annotation: the dissertation from its introduction, or its
    first chapter without one, to the end of its general conclusions, or of its last chapter.

    Args:
        dissertation: Parsed dissertation.

    Returns:
        Start and end offsets, None without an introduction and chapters.
    """
    first = dissertation.introduction.start if dissertation.introduction else None
    if first is None and dissertation.chapters:
        first = dissertation.chapters[0].start
    conclusions = dissertation.conclusions
    last = (
        conclusions.end
        if conclusions
        else (dissertation.chapters[-1].end if dissertation.chapters else None)
    )
    return (first, last) if first is not None and last is not None else None


def candidate_examples(
    dissertation: Dissertation,
    autoreferat: Autoreferat,
    autoreferat_document: Document,
) -> list[dict[str, Any]]:
    """List the source and target spans of a pair: every chapter summary against its chapter, the
    autoreferat conclusions against the dissertation conclusions as a whole and point by point
    when both are numbered alike, and the dissertation body against the Ukrainian annotation.

    Args:
        dissertation: Parsed dissertation.
        autoreferat: Parsed autoreferat.
        autoreferat_document: The autoreferat's clean text, for the title fallback.

    Returns:
        One dict per example with task, chapter, point, method and the span offsets of the source
        (dissertation) and target (autoreferat).
    """
    examples: list[dict[str, Any]] = []
    summaries = title_summaries(autoreferat_document, autoreferat, dissertation.chapters)
    for chapter in dissertation.chapters:
        span = chapter_span(chapter)
        if span is None or chapter.n not in summaries:
            continue
        start, end, method = summaries[chapter.n]
        examples.append(
            {
                "task": "chapter_summary",
                "chapter": chapter.n,
                "point": None,
                "method": method,
                "source": span,
                "target": (start, end),
            }
        )
    own, theirs = dissertation.conclusions, autoreferat.conclusions
    if own and theirs:
        examples.append(
            {
                "task": "conclusions",
                "chapter": None,
                "point": None,
                "method": "section",
                "source": (own.start, own.end),
                "target": (theirs.start, theirs.end),
            }
        )
        if own.items and len(own.items) == len(theirs.items):
            examples += [
                {
                    "task": "conclusions",
                    "chapter": None,
                    "point": source.n,
                    "method": "numbered",
                    "source": (source.start, source.end),
                    "target": (target.start, target.end),
                }
                for source, target in zip(own.items, theirs.items, strict=True)
            ]
    annotation = autoreferat.annotations.get(ANNOTATION_LANGUAGE)
    source = body_span(dissertation)
    target = annotation_body(autoreferat_document, annotation) if annotation else None
    if source and target:
        examples.append(
            {
                "task": "annotation",
                "chapter": None,
                "point": None,
                "method": "section",
                "source": source,
                "target": target,
            }
        )
    return examples


def single_candidates(dissertation: Dissertation, document: Document) -> list[dict[str, Any]]:
    """List the source and target spans of a single dissertation: its body against its own
    Ukrainian annotation, which a dissertation without an autoreferat, such as a PhD, carries.

    Args:
        dissertation: Parsed dissertation.
        document: Its clean text.

    Returns:
        One candidate dict like those of candidate_examples, or none without an annotation or a
        body; source and target are both offsets into the dissertation.
    """
    annotation = dissertation.annotation_uk
    source = body_span(dissertation)
    target = annotation_body(document, annotation) if annotation else None
    if not (source and target):
        return []
    return [
        {
            "task": "annotation",
            "chapter": None,
            "point": None,
            "method": "own_annotation",
            "source": source,
            "target": target,
        }
    ]


def build_example(
    pair_id: str,
    source_view: DocumentView,
    target_view: DocumentView,
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Serialize and measure one example.

    Args:
        pair_id: Pair id.
        source_view: The dissertation.
        target_view: The autoreferat.
        candidate: Spans from candidate_examples.

    Returns:
        The example row of EXAMPLE_SCHEMA.
    """
    (source_start, source_end), (target_start, target_end) = (
        candidate["source"],
        candidate["target"],
    )
    source = serialize_span(source_view, source_start, source_end)
    target = serialize_span(target_view, target_start, target_end)
    source_debris = debris_counts(source_view, source_start, source_end)
    target_debris = debris_counts(target_view, target_start, target_end)
    measures = measure_example(source, target)
    settings = load_settings().align
    similarity, compression = measures["lexical_similarity"], measures["compression_ratio"]
    is_dissimilar = similarity is not None and similarity < settings.min_alignment_similarity
    is_uncompressed = compression is not None and compression <= settings.min_compression_ratio
    warnings = [
        name
        for name, is_flagged in (
            ("low_similarity", is_dissimilar),
            ("low_compression", is_uncompressed),
        )
        if is_flagged
    ]
    digest = hashlib.sha256(
        f"{pair_id}:{candidate['task']}:{candidate['chapter']}:{candidate['point']}".encode()
    ).hexdigest()
    return {
        "example_id": f"e-{digest[:12]}",
        "pair_id": pair_id,
        "task": candidate["task"],
        "chapter": candidate["chapter"],
        "point": candidate["point"],
        "method": candidate["method"],
        "source_text": source,
        "source_start": source_start,
        "source_end": source_end,
        "source_pages": [
            source_view.document.page(source_start),
            source_view.document.page(max(source_end - 1, source_start)),
        ],
        "target_text": target,
        "target_start": target_start,
        "target_end": target_end,
        "target_pages": [
            target_view.document.page(target_start),
            target_view.document.page(max(target_end - 1, target_start)),
        ],
        "source_language": span_language(source_view, source_start, source_end, source),
        "target_language": span_language(target_view, target_start, target_end, target),
        **measures,
        "source_footnote_lines": source_debris[0],
        "source_short_lines": source_debris[1],
        "target_footnote_lines": target_debris[0],
        "target_short_lines": target_debris[1],
        "warnings": warnings,
    }


def is_ukrainian_example(example: dict[str, Any]) -> bool:
    """Decide whether an example is usable for the Ukrainian benchmark: neither side may be
    labelled with another language; a side too short to label passes.

    Args:
        example: Row from build_example.

    Returns:
        Whether both languages are Ukrainian or unknown.
    """
    return all(
        example[side] in (None, ANNOTATION_LANGUAGE)
        for side in ("source_language", "target_language")
    )


def build_examples(
    pair_id: str,
    source_view: DocumentView,
    target_view: DocumentView,
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Build the examples of one pair or single dissertation, dropping those with another
    language on either side.

    Args:
        pair_id: Pair id, or the id of a single dissertation.
        source_view: The dissertation.
        target_view: The document holding the targets.
        candidates: Spans from candidate_examples or single_candidates.

    Returns:
        The kept examples and the counts of examples dropped by reason.
    """
    dropped: Counter[str] = Counter()
    examples = []
    for candidate in candidates:
        example = build_example(pair_id, source_view, target_view, candidate)
        if is_ukrainian_example(example):
            examples.append(example)
        else:
            dropped[f"not_ukrainian_{candidate['task']}"] += 1
    return examples, dropped


def align_pair(
    layers: Layers, pair: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any], Counter[str]]:
    """Align one accepted pair into examples.

    Args:
        layers: Data layers.
        pair: Row of silver/pairs/pairs.parquet.

    Returns:
        The kept examples, the pair record (chapter numbers, summary numbers, whether they match,
        the methods that found the summaries) and the counts of examples dropped by reason.
    """
    dissertation_id, autoreferat_id = pair["dissertation"], pair["autoreferat"]
    folders = layers.documents / dissertation_id, layers.documents / autoreferat_id
    dissertation = Dissertation.model_validate(load_json(folders[0] / "structure.json"))
    autoreferat = Autoreferat.model_validate(load_json(folders[1] / "structure.json"))
    source_view = read_view(layers, dissertation_id)
    target_view = read_view(layers, autoreferat_id)
    candidates = candidate_examples(dissertation, autoreferat, target_view.document)
    examples, dropped = build_examples(pair["pair_id"], source_view, target_view, candidates)
    chapter_numbers = [chapter.n for chapter in dissertation.chapters]
    summary_numbers = sorted(map(int, autoreferat.chapter_summaries))
    record = {
        "pair_id": pair["pair_id"],
        "dissertation": dissertation_id,
        "autoreferat": autoreferat_id,
        "chapters": len(chapter_numbers),
        "summaries": len(summary_numbers),
        "is_chapters_match": bool(chapter_numbers) and chapter_numbers == summary_numbers,
        "examples": len(examples),
    }
    return examples, record, dropped


def align_single(
    layers: Layers, single: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any], Counter[str]]:
    """Align one single dissertation into its own annotation example.

    Args:
        layers: Data layers.
        single: Row of silver/pairs/singles.parquet.

    Returns:
        The kept examples, the record (like a pair record, without an autoreferat, summaries or
        a chapter match) and the counts of examples dropped by reason.
    """
    doc_id = single["dissertation"]
    dissertation = Dissertation.model_validate(
        load_json(layers.documents / doc_id / "structure.json")
    )
    view = read_view(layers, doc_id)
    candidates = single_candidates(dissertation, view.document)
    examples, dropped = build_examples(single["pair_id"], view, view, candidates)
    record = {
        "pair_id": single["pair_id"],
        "dissertation": doc_id,
        "autoreferat": None,
        "chapters": len(dissertation.chapters),
        "summaries": None,
        "is_chapters_match": None,
        "examples": len(examples),
    }
    return examples, record, dropped


def holders_of(catalog: pl.DataFrame) -> dict[str, list[str]]:
    """List the items that hold each document: its owner and the other items holding the file.

    Args:
        catalog: The silver catalog.

    Returns:
        Item ids per document id, the owner first.
    """
    owned = catalog.filter(pl.col("is_owner") & pl.col("doc_id").is_not_null())
    return {row["doc_id"]: [row["owner"], *row["also_in"]] for row in owned.iter_rows(named=True)}


def write_examples_part(parts: Path, examples: list[dict[str, Any]]) -> None:
    """Write a chunk of examples to the next numbered part file.

    Args:
        parts: Folder of the part files.
        examples: Example rows of EXAMPLE_SCHEMA.
    """
    number = sum(1 for _ in parts.glob("*.parquet"))
    pl.DataFrame(examples, schema=EXAMPLE_SCHEMA).write_parquet(parts / f"{number:05d}.parquet")


def run_align(root: Path) -> None:
    """Silver step 8: align every accepted pair and every single dissertation into examples and
    write silver/alignments/examples.parquet and pairs.parquet, the list of aligned pairs and
    single dissertations the license step reads, and _mismatch.md for pairs whose chapter
    summaries do not match their chapters.

    The examples of every ALIGN_CHUNK_PAIRS pairs or singles are written to a part file as they
    are built and the parts are streamed into examples.parquet at the end, so memory holds the
    texts of one chunk only.

    Args:
        root: Data root.
    """
    layers = Layers(root)
    pairs = pl.read_parquet(layers.pairs / "pairs.parquet").filter(pl.col("decision") == "accepted")
    singles = pl.read_parquet(layers.pairs / "singles.parquet")
    units = pairs.height + singles.height
    holders = holders_of(pl.read_parquet(layers.silver / "_catalog.parquet"))
    folder = layers.alignments
    folder.mkdir(parents=True, exist_ok=True)
    chunk: list[dict[str, Any]] = []
    total = 0
    records: list[dict[str, Any]] = []
    dropped: Counter[str] = Counter()
    mismatches: list[str] = []
    with TemporaryDirectory(dir=folder) as parts_folder:
        parts = Path(parts_folder)
        aligned = chain(
            (align_pair(layers, pair) for pair in pairs.iter_rows(named=True)),
            (align_single(layers, single) for single in singles.iter_rows(named=True)),
        )
        for index, (unit_examples, record, unit_dropped) in enumerate(aligned, 1):
            chunk += unit_examples
            total += len(unit_examples)
            dropped += unit_dropped
            autoreferat = record["autoreferat"]
            records.append(
                record
                | {
                    "dissertation_items": holders[record["dissertation"]],
                    "autoreferat_items": holders[autoreferat] if autoreferat else [],
                }
            )
            if record["is_chapters_match"] is False:
                folders = (
                    layers.documents / record["dissertation"],
                    layers.documents / autoreferat,
                )
                report = mismatch_report(
                    {
                        "dissertation": folders[0] / "clean.jsonl",
                        "autoreferat": folders[1] / "clean.jsonl",
                    },
                    Dissertation.model_validate(load_json(folders[0] / "structure.json")),
                    Autoreferat.model_validate(load_json(folders[1] / "structure.json")),
                )
                mismatches += mismatch_section(record["pair_id"], report)
            if index % ALIGN_CHUNK_PAIRS == 0:
                write_examples_part(parts, chunk)
                chunk = []
                logger.info("align: %d of %d pairs and singles, %d examples", index, units, total)
        write_examples_part(parts, chunk)
        pl.scan_parquet(sorted(parts.glob("*.parquet")), low_memory=True).sink_parquet(
            folder / "examples.parquet", row_group_size=PARQUET_ROW_GROUP_ROWS
        )
    pl.DataFrame(
        records,
        schema={
            "pair_id": pl.String,
            "dissertation": pl.String,
            "autoreferat": pl.String,
            "chapters": pl.Int64,
            "summaries": pl.Int64,
            "is_chapters_match": pl.Boolean,
            "examples": pl.Int64,
            "dissertation_items": pl.List(pl.String),
            "autoreferat_items": pl.List(pl.String),
        },
    ).filter(pl.col("examples") > 0).write_parquet(folder / "pairs.parquet")
    write_text(
        folder / "_mismatch.md",
        "\n".join(["# Chapter and summary mismatches", "", *mismatches]) + "\n",
    )
    logger.info(
        "align: %d examples from %d pairs and %d single dissertations, dropped %s",
        total,
        pairs.height,
        singles.height,
        dict(dropped),
    )
