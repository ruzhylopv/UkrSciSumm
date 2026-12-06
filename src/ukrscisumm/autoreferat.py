import re

from ukrscisumm.document import Document
from ukrscisumm.models import Autoreferat, ChapterSummary, Span
from ukrscisumm.sections import NUMBER, ignore_case, split_conclusions, to_int, whole_line

ORDINALS = {
    "перш": 1,
    "друг": 2,
    "трет": 3,
    "четверт": 4,
    "п[’'ʼ]?ят": 5,
    "шост": 6,
    "сьом": 7,
    "восьм": 8,
}
COUNTS = {
    "двох": 2,
    "трьох": 3,
    "чотирьох": 4,
    "п[’'ʼ]?яти": 5,
    "шести": 6,
    "семи": 7,
    "восьми": 8,
}

GENERAL = ignore_case(r"^\s*загальна\s+характеристика\b")
MAIN = ignore_case(r"^\s*основний\s+зміст\b")
CONCLUSIONS = whole_line(r"(загальні\s+)?висновки")
PUBLICATIONS = ignore_case(
    r"^\s*((список|перелік)\s+(\w+\s+){0,2}(праць|публікацій)|(основні\s+)?(положення|результати)"
    r"\b.{0,80}(опубліковано|викладено))"
)
ANNOTATIONS = {
    "uk": whole_line(r"анотація"),
    "ru": whole_line(r"аннотация"),
    "en": whole_line(r"(abstract|summary|annotation)"),
}
BACK_COVER = ignore_case(r"підписано\s+до\s+друку|^\s*автореферат\s*$")
INTRODUCTION_MARK = ignore_case(r"^\s*(у|в)\s+вступі\b")
SENTENCE = r"(?:^\s*|(?<=[.!?] ))"
ORDINAL_MARK = re.compile(
    SENTENCE + r"(?:(?:у|в)\s+)?(" + "|".join(ORDINALS) + r")\w*\s+розділ", re.I | re.M
)
TRAILING_ORDINAL_MARK = re.compile(
    SENTENCE + r"(?:(?:у|в)\s+)?розділ\w*\s+(" + "|".join(ORDINALS) + r")\w*", re.I | re.M
)
NUMBER_MARK = re.compile(SENTENCE + r"(?:(?:у|в)\s+)?розділ\w*\s+" + NUMBER + r"\b", re.I | re.M)
CHAPTER_COUNT = ignore_case(r"(\d{1,2}|" + "|".join(COUNTS) + r")\s+розділ")


def stem_value(stems: dict[str, int], word: str, is_full: bool = False) -> int:
    """Look up the number of a word by its stem regex, e.g. «третьому» -> 3.

    Args:
        stems: Stem regex to number.
        word: The word.
        is_full: Whether the stem must match the whole word.

    Returns:
        The number of the first matching stem.
    """
    matches = re.fullmatch if is_full else re.match
    return next(n for stem, n in stems.items() if matches(stem, word, re.I))


def chapter_markers(document: Document, lo: int, hi: int) -> list[tuple[int, int, str]]:
    """Find where each chapter summary starts: «У першому розділі», «Другий розділ ‒»,
    «Розділ перший», «У розділі 3». Only the autoreferat's own markers are used; a summary
    without one is found by the align step, which knows the dissertation's chapter titles.

    Args:
        document: The autoreferat.
        lo: Offset where the main content starts.
        hi: Offset where the main content ends.

    Returns:
        (chapter number, offset, how it was found), increasing in both number and offset.
    """
    text = document.text[lo:hi]
    hits = []
    for pattern in (ORDINAL_MARK, TRAILING_ORDINAL_MARK, NUMBER_MARK):
        for match in pattern.finditer(text):
            word = match.group(1)
            n = to_int(word) if pattern is NUMBER_MARK else stem_value(ORDINALS, word)
            marker = match.group(0)
            hits.append((match.start() + len(marker) - len(marker.lstrip()) + lo, n, "marker"))
    markers: list[tuple[int, int, str]] = []
    expected = 1
    for position, n, how in sorted(hits):
        if n >= expected and (not markers or position > markers[-1][1]):
            markers.append((n, position, how))
            expected = n + 1
    return markers


def parse_autoreferat(document: Document) -> tuple[Autoreferat, list[str]]:
    """Recover the structure of an autoreferat.

    The section headings are found in order: general characteristic, main content, conclusions,
    publications, annotations; every section ends at the next heading or at the back cover. The
    main content is then split into the introduction summary and one summary per chapter by the
    autoreferat's own markers; no dissertation is read.

    Args:
        document: The autoreferat's clean text.

    Returns:
        The structure and warnings about what was not found.
    """
    warnings: list[str] = []
    general_line = document.find_line(GENERAL)
    main_line = document.find_line(MAIN, general_line or 0)
    conclusions_line = document.find_line(
        CONCLUSIONS, main_line if main_line is not None else (general_line or 0)
    )
    after = conclusions_line if conclusions_line is not None else (main_line or 0)
    publications_line = document.find_line(PUBLICATIONS, after)
    annotation_lines = {
        key: document.find_line(pattern, after) for key, pattern in ANNOTATIONS.items()
    }
    last_annotation = max((i for i in annotation_lines.values() if i is not None), default=None)
    back_line = (
        document.find_line(BACK_COVER, last_annotation + 1) if last_annotation is not None else None
    )
    if back_line is not None:
        back_line = document.page_line(document.page(document.lines[back_line][0]))
    anchors = sorted(
        i
        for i in (general_line, main_line, conclusions_line, publications_line, back_line)
        + tuple(annotation_lines.values())
        if i is not None
    )

    def section(i: int | None) -> Span | None:
        if i is None:
            return None
        following = next((anchor for anchor in anchors if anchor > i), None)
        return document.span(document.end_of(i), document.offset_of(following))

    general, main, conclusions = (
        section(general_line),
        section(main_line),
        section(conclusions_line),
    )
    stated = None
    if general and (match := CHAPTER_COUNT.search(general.text)):
        word = match.group(1)
        stated = int(word) if word.isdigit() else stem_value(COUNTS, word, is_full=True)

    summaries: dict[str, ChapterSummary] = {}
    introduction_summary = None
    if main:
        markers = chapter_markers(document, main.start, main.end)
        ends = [position for _, position, _ in markers[1:]] + [main.end]
        summaries = {
            str(n): ChapterSummary(
                **document.nonempty_span(position, end).model_dump(), found_by=how
            )
            for (n, position, how), end in zip(markers, ends)
        }
        intro_line = document.find_line(
            INTRODUCTION_MARK, document.line_at(main.start), document.line_at(main.end) + 1
        )
        if intro_line is not None:
            intro_end = markers[0][1] if markers else main.end
            introduction_summary = document.span(document.lines[intro_line][0], intro_end)
        if not summaries:
            warnings.append("no chapter summaries")
    for key, i in (
        ("general_characteristic", general_line),
        ("main_content", main_line),
        ("publications", publications_line),
    ):
        if i is None:
            warnings.append(f"no {key}")
    autoreferat = Autoreferat(
        general_characteristic=general,
        stated_chapters=stated,
        main_content=document.bounds(main.start, main.end) if main else None,
        introduction_summary=introduction_summary,
        chapter_summaries=summaries,
        conclusions=split_conclusions(document, conclusions),
        publications=section(publications_line),
        annotations={key: section(i) for key, i in annotation_lines.items()},
    )
    return autoreferat, warnings
