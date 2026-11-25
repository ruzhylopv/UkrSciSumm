import re

from ukrscisumm.document import Document
from ukrscisumm.models import Autoreferat, Chapter, ChapterSummary, Span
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


def chapter_markers(
    document: Document, lo: int, hi: int, dissertation_chapters: list[Chapter]
) -> list[tuple[int, int, str]]:
    """Find where each chapter summary starts: «У першому розділі», «Другий розділ ‒»,
    «У розділі 3»; with no such markers, a line that starts with the chapter title.

    Args:
        document: The autoreferat.
        lo: Offset where the main content starts.
        hi: Offset where the main content ends.
        dissertation_chapters: Chapters of the dissertation, for the title fallback.

    Returns:
        (chapter number, offset, how it was found), increasing in both number and offset.
    """
    text = document.text[lo:hi]
    hits = []
    for pattern in (ORDINAL_MARK, NUMBER_MARK):
        for match in pattern.finditer(text):
            word = match.group(1)
            n = stem_value(ORDINALS, word) if pattern is ORDINAL_MARK else to_int(word)
            marker = match.group(0)
            hits.append((match.start() + len(marker) - len(marker.lstrip()) + lo, n, "marker"))
    if not hits:
        hits = markers_by_title(document, lo, hi, dissertation_chapters)
    markers: list[tuple[int, int, str]] = []
    expected = 1
    for position, n, how in sorted(hits):
        if n >= expected and (not markers or position > markers[-1][1]):
            markers.append((n, position, how))
            expected = n + 1
    return markers


def parse_autoreferat(
    document: Document, dissertation_chapters: list[Chapter]
) -> tuple[Autoreferat, list[str]]:
    """Recover the structure of an autoreferat.

    The section headings are found in order: general characteristic, main content, conclusions,
    publications, annotations; every section ends at the next heading or at the back cover. The
    main content is then split into the introduction summary and one summary per chapter.

    Args:
        document: The autoreferat's clean text.
        dissertation_chapters: Chapters of the dissertation, to match summaries to chapters.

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
        markers = chapter_markers(document, main.start, main.end, dissertation_chapters)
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
        missing = [
            chapter.n for chapter in dissertation_chapters if str(chapter.n) not in summaries
        ]
        if missing:
            warnings.append(f"no chapter summary for chapters {missing}")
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
