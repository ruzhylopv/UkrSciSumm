import re
from typing import NamedTuple

from ukrscisumm.document import Document
from ukrscisumm.models import Chapter, Dissertation, Heading, Span, Toc, TocEntry
from ukrscisumm.sections import NUMBER, ignore_case, split_conclusions, to_int, whole_line
from ukrscisumm.settings import load_settings
from ukrscisumm.text import squash

LEADERS = re.compile(r"(\.{4,}|…{2,}|_{4,}|·{4,})")
ANNOTATION_UK = whole_line(r"анотація")
ANNOTATION_EN = whole_line(r"(abstract|summary|annotation)")
PUBLICATIONS = ignore_case(r"^\s*(список|перелік)\s+(\w+\s+){0,2}(праць|публікацій)\b")
TOC = whole_line(r"зміст")
ABBREVIATIONS = ignore_case(r"^\s*(перелік|список)\s+(умовних\s+)?(скорочень|позначень)\b")
INTRODUCTION = whole_line(r"вступ")
CHAPTER = ignore_case(r"^\s*розділ\s+" + NUMBER + r"\b\.?\s*(.*)$")
CHAPTER_CONCLUSIONS = ignore_case(
    r"^\s*висновки\s+(до|по)\s+(розділу\s*"
    + NUMBER
    + r"|"
    + NUMBER
    + r"[\s-]*(го\s+)?розділу)\b\.?"
)
CHAPTER_REFERENCES = ignore_case(
    r"^\s*(список\s+(використаних\s+)?(джерел|літератури)|джерела\s+(та|і)\s+література)"
    r".{0,40}\bрозділу\b"
)
CONCLUSIONS = whole_line(r"(загальні\s+)?висновки")
BIBLIOGRAPHY = ignore_case(
    r"^\s*((список|перелік)\s+((використан\w+|цитован\w+|літературн\w+)\s+)?"
    r"(джерел|літератур|посилань)\w*|бібліографічний\s+список|"
    r"джерела\s+(та|і)\s+література|література)\b(?!.*\bрозділу\b).{0,60}$"
)
APPENDICES = ignore_case(r"^\s*додат(ок|ки)\b.{0,30}$")
SECTION = re.compile(r"^\s*(\d{1,2}(?:\. ?\d{1,2}){1,2})\.?\s*(?=[^\W\d_]|[«\"“])(.+)$")
TOC_LINE = re.compile(r"^(.*?)(?:\s*[.…_·]+\s*|\s+)(\d{1,3})$")
TOC_KINDS = (
    ("introduction", INTRODUCTION),
    ("conclusions", CONCLUSIONS),
    ("abbreviations", ABBREVIATIONS),
    ("bibliography", BIBLIOGRAPHY),
    ("appendices", APPENDICES),
)
FRONT_KEYS = (
    ("annotation_uk", ANNOTATION_UK),
    ("annotation_en", ANNOTATION_EN),
    ("publications", PUBLICATIONS),
)


class ChapterStart(NamedTuple):
    """Where a chapter heading was found.

    Attributes:
        n: Chapter number.
        line: Line index of the heading.
        title: Full chapter title.
        body_line: Line index after the heading.
    """

    n: int
    line: int
    title: str
    body_line: int


def is_body_heading(match: re.Match[str]) -> bool:
    """Check that a heading is in the body, not a ToC line: no dot leaders and no page number at
    the end («РОЗДІЛ 1» ends with the chapter number, not a page).

    Args:
        match: Match of a heading pattern in its line.

    Returns:
        Whether the line is a body heading.
    """
    line = match.string
    is_bare_chapter = bool(re.fullmatch(r"\s*розділ\s+\S+\s*", line, re.I))
    has_page_number = bool(re.search(r"\s\d{1,3}\s*$", line))
    return not LEADERS.search(line) and (not has_page_number or is_bare_chapter)


def section_number(match: re.Match[str]) -> str:
    """Read the section number of a SECTION match, «1. 1» -> «1.1».

    Args:
        match: SECTION match.

    Returns:
        The number without spaces.
    """
    return match.group(1).replace(" ", "")


def section_key(number: str) -> tuple[int, ...]:
    """Turn a section number into a sortable key, «1.10» -> (1, 10).

    Args:
        number: Section number.

    Returns:
        Its parts as integers.
    """
    return tuple(map(int, number.split(".")))


def letters_only(text: str) -> str:
    """Keep letters and digits, lowercase, to compare a heading wrapped over lines with its ToC
    title.

    Args:
        text: Heading text.

    Returns:
        The normalized text.
    """
    return re.sub(r"[\W_]", "", text.lower())


def is_upper(text: str) -> bool:
    """Check whether a line is in capitals: 3+ letters, at least 80% uppercase.

    Args:
        text: A line.

    Returns:
        Whether it is all caps.
    """
    letters = [char for char in text if char.isalpha()]
    return len(letters) >= 3 and sum(char.isupper() for char in letters) / len(letters) >= 0.8


def join_wrapped(parts: list[str]) -> str:
    """Join the lines of a wrapped title, undoing hyphenation («мікро- економіка»).

    Args:
        parts: Title lines.

    Returns:
        The title on one line.
    """
    return re.sub(r"(\w)- (\w)", r"\1-\2", squash(" ".join(parts)))


def read_heading(
    document: Document, index: int, first: str, toc_title: str | None, hi: int | None
) -> tuple[str, int]:
    """Read a heading that starts on a line and may wrap.

    A following line belongs to the heading if it continues the ToC title, or if it is all caps
    after an all-caps line (the ToC wording may differ: «методологія, методи» vs «МЕТОДОЛОГІЯ І
    МЕТОДИ»). Blank lines are skipped until the ToC title is read in full. The ToC may also be
    cut short («…квітень» for «…квітень 1918 р.)»), so a line may run past it.

    Args:
        document: The document.
        index: Line index of the heading.
        first: Heading text on that line, after its number.
        toc_title: Title of the same heading in the ToC.
        hi: Line index the heading cannot reach.

    Returns:
        The full title and the index of the line after it.
    """
    max_lines = load_settings().structure.max_title_lines
    parts = [first] if first.strip() else []
    stop = min(hi or len(document.lines), index + 1 + max_lines)
    target = letters_only(toc_title or "")
    j = index + 1
    while j < stop:
        line = document.lines[j][1]
        if not line.strip():
            if parts and not target:
                break
            j += 1
            continue
        joined = letters_only(" ".join(parts + [line]))
        fits = target and joined and (target.startswith(joined) or joined.startswith(target))
        caps = is_upper(line) and (not parts or is_upper(parts[-1]))
        if not (fits or caps):
            break
        parts.append(line)
        j += 1
        if target and joined.startswith(target):
            break
    title = join_wrapped(parts).strip(" .")
    return title or squash(toc_title or ""), j


def toc_kind(title: str) -> tuple[str, int | str | None]:
    """Classify a ToC entry by its title.

    Args:
        title: Entry title.

    Returns:
        Kind (see TocEntry) and key: the chapter number or the section number.
    """
    if match := CHAPTER.match(title):
        return "chapter", to_int(match.group(1))
    if match := CHAPTER_CONCLUSIONS.match(title):
        return "chapter_conclusions", to_int(chapter_conclusions_number(match))
    if CHAPTER_REFERENCES.match(title):
        return "chapter_references", None
    if match := SECTION.match(title):
        return "section", section_number(match)
    for kind, pattern in TOC_KINDS:
        if pattern.match(title):
            return kind, None
    return "other", None


def parse_toc(document: Document, lo: int, hi: int) -> list[TocEntry]:
    """Parse the table of contents. Entries end with a printed page number after dot leaders or
    spaces («дослідження.51», «Вступ…… .33»); titles may wrap over lines.

    Args:
        document: The document.
        lo: Line index of the «Зміст» heading.
        hi: Line index where the ToC ends.

    Returns:
        Entries in order, titles without their «Розділ 1.» or «1.1.» prefix.
    """
    entries: list[TocEntry] = []
    buffer: list[str] = []

    def flush(page: int | None) -> None:
        title = join_wrapped([LEADERS.sub(" ", " ".join(buffer))]).strip(" .…:")
        buffer.clear()
        if not title:
            return
        kind, key = toc_kind(title)
        if kind == "other" and page is None and entries:
            entries[-1].title += " " + title
            return
        entries.append(TocEntry(kind=kind, key=key, title=title, page=page))

    for i in range(lo + 1, hi):
        line = document.lines[i][1].strip()
        if not line:
            continue
        if buffer and toc_kind(line)[0] != "other":
            flush(None)
        match = TOC_LINE.match(line)
        if match and not re.fullmatch(r"розділ\s+\S+", match.group(1).strip(), re.I):
            buffer.append(match.group(1))
            flush(int(match.group(2)))
        else:
            buffer.append(line)
    if buffer:
        flush(None)
    for entry in entries:
        if entry.kind == "chapter" and (match := CHAPTER.match(entry.title)):
            entry.title = match.group(2).strip(" .") or entry.title
        if entry.kind == "section" and (match := SECTION.match(entry.title)):
            entry.title = match.group(2).strip(" .")
    return entries


def parse_front(
    document: Document, toc_line: int | None, body_line: int | None
) -> dict[str, Span | None]:
    """Find the annotations and the publication list before the ToC; each ends where the next
    front heading starts.

    Args:
        document: The document.
        toc_line: Line index of the ToC heading.
        body_line: Line index where the body starts.

    Returns:
        Span or None for annotation_uk, annotation_en and publications.
    """
    front_pages = load_settings().structure.front_pages
    hi = toc_line if toc_line is not None else document.page_line(front_pages)
    found = {key: document.find_line(pattern, 0, hi) for key, pattern in FRONT_KEYS}
    stops = sorted(i for i in [*found.values(), toc_line, body_line] if i is not None)
    front: dict[str, Span | None] = {}
    for key, i in found.items():
        following = next((stop for stop in stops if stop > i), None) if i is not None else None
        front[key] = (
            document.span(document.end_of(i), document.lines[following][0])
            if i is not None and following is not None
            else None
        )
    return front


def find_chapters(
    document: Document, lo: int, hi: int | None, toc: list[TocEntry]
) -> list[ChapterStart]:
    """Find chapter headings in order 1, 2, 3…; the first heading with the expected number after
    the previous chapter wins.

    Args:
        document: The document.
        lo: Line index to start from.
        hi: Line index to stop before, None for the end.
        toc: Parsed ToC, for the full chapter titles.

    Returns:
        Chapter starts in order.
    """
    toc_titles = {entry.key: entry.title for entry in toc if entry.kind == "chapter"}
    starts, expected, i = [], 1, lo

    def is_chapter_heading(match: re.Match[str]) -> bool:
        title = match.group(2)
        is_title_ok = not title or bool(
            re.match(r"[«\"“(]?[^\W\d_]", title) and (title[0].isupper() or not title[0].isalpha())
        )
        return to_int(match.group(1)) == expected and is_body_heading(match) and is_title_ok

    while found := document.find(CHAPTER, i, hi, is_chapter_heading):
        i, match = found
        title, body_line = read_heading(document, i, match.group(2), toc_titles.get(expected), hi)
        starts.append(ChapterStart(n=expected, line=i, title=title, body_line=body_line))
        expected += 1
        i = body_line
    return starts


def find_headings(
    document: Document, n: int, lo: int, hi: int, toc: list[TocEntry]
) -> list[Heading]:
    """Find the numbered subheadings n.1, n.2, n.2.1… of a chapter in increasing order; ToC
    subheadings the body prints without a number (or glued to the text) are then searched by
    their title.

    Args:
        document: The document.
        n: Chapter number.
        lo: Line index where the chapter body starts.
        hi: Line index where the chapter body ends.
        toc: Parsed ToC.

    Returns:
        Headings sorted by number.
    """
    toc_titles = {
        str(entry.key): entry.title
        for entry in toc
        if entry.kind == "section" and str(entry.key).split(".")[0] == str(n)
    }
    headings: list[Heading] = []
    last: tuple[int, ...] = ()
    for i in range(lo, hi):
        match = SECTION.match(document.lines[i][1])
        if not match or not is_body_heading(match) or len(match.group(0)) > 250:
            continue
        number = section_number(match)
        key = section_key(number)
        if key[0] != n or key <= last:
            continue
        title, _ = read_heading(document, i, match.group(2), toc_titles.get(number), hi)
        page = document.page(document.lines[i][0])
        start = document.indent_end(i)
        headings.append(
            Heading(number=number, title=title, start=start, page=page, found_by="number")
        )
        last = key
    found_numbers = {heading.number for heading in headings}
    for number, title in toc_titles.items():
        if number in found_numbers:
            continue
        words = re.findall(r"[^\W\d_]{2,}", title)[:5]
        if len(words) < 2:
            continue
        words_pattern = r"\W+".join(map(re.escape, words))
        pattern = ignore_case(r"^\s*(" + re.escape(number) + r"\.?\s*)?" + words_pattern)
        i = document.find_line(pattern, lo, hi)
        if i is not None:
            start = document.lines[i][0]
            headings.append(
                Heading(
                    number=number,
                    title=title,
                    start=start,
                    page=document.page(start),
                    found_by="toc_title",
                )
            )
    return sorted(headings, key=lambda heading: section_key(heading.number))


def chapter_conclusions_number(match: re.Match[str]) -> str:
    """Read the chapter number of a «Висновки до розділу N» or «Висновки до N розділу» match.

    Args:
        match: CHAPTER_CONCLUSIONS match; the pattern always captures the number.

    Returns:
        The number as printed.
    """
    return match.group(3) or match.group(4)


def parse_chapter(
    document: Document, start: ChapterStart, hi: int, toc: list[TocEntry], warnings: list[str]
) -> Chapter:
    """Split a chapter into its body, conclusions and reference list.

    Args:
        document: The document.
        start: Where the chapter heading is.
        hi: Line index where the chapter ends.
        toc: Parsed ToC.
        warnings: Collects what is missing.

    Returns:
        The chapter.
    """
    found = document.find(
        CHAPTER_CONCLUSIONS,
        start.body_line,
        hi,
        lambda match: to_int(chapter_conclusions_number(match)) == start.n,
    )
    conclusions_line = found[0] if found else None
    references_line = document.find_line(
        CHAPTER_REFERENCES,
        conclusions_line if conclusions_line is not None else start.body_line,
        hi,
    )
    body_hi = next(i for i in (conclusions_line, references_line, hi) if i is not None)
    conclusions = None
    if found:
        line, match = found
        conclusions_end = references_line if references_line is not None else hi
        conclusions = document.span(
            document.lines[line][0] + match.end(), document.offset_of(conclusions_end)
        )
    else:
        warnings.append(f"chapter {start.n}: no «Висновки до розділу»")
    bounds = document.nonempty_bounds(document.lines[start.line][0], document.offset_of(hi))
    references = (
        document.bounds(document.lines[references_line][0], document.offset_of(hi))
        if references_line is not None
        else None
    )
    return Chapter(
        n=start.n,
        title=start.title,
        **bounds.model_dump(),
        headings=find_headings(document, start.n, start.body_line, body_hi, toc),
        body=document.span(document.offset_of(start.body_line), document.offset_of(body_hi)),
        conclusions=conclusions,
        references=references,
    )


def parse_dissertation(document: Document) -> tuple[Dissertation, list[str]]:
    """Recover the structure of a dissertation.

    The table of contents is parsed first: it gives the full titles, so headings wrapped over
    several lines in the body are read up to the ToC title, and subheadings missing their number
    in the body are found by their title. Chapters are then found in order, each split into body,
    conclusions and references, followed by the general conclusions, bibliography and appendices.

    Args:
        document: The dissertation's clean text.

    Returns:
        The structure and warnings about what was not found.
    """
    warnings: list[str] = []
    front_end = document.page_line(load_settings().structure.front_pages)
    toc_line = document.find_line(TOC, 0, front_end)
    after_toc = (toc_line or -1) + 1
    intro_line = document.find_line(INTRODUCTION, after_toc, test=is_body_heading)
    abbreviations_line = document.find_line(ABBREVIATIONS, after_toc, intro_line, is_body_heading)
    body_line = abbreviations_line if abbreviations_line is not None else intro_line
    toc_end = body_line if body_line is not None else front_end
    toc = parse_toc(document, toc_line, toc_end) if toc_line is not None else []
    if toc_line is None:
        warnings.append("no table of contents")

    chapters_from = body_line if body_line is not None else after_toc
    starts = find_chapters(document, chapters_from, None, toc)
    last_line = starts[-1].body_line if starts else chapters_from
    last_chapter_conclusions = (
        document.find_line(CHAPTER_CONCLUSIONS, last_line) if starts else None
    )
    conclusions_line = document.find_line(
        CONCLUSIONS,
        last_chapter_conclusions if last_chapter_conclusions is not None else last_line,
    )
    bibliography_line = document.find_line(
        BIBLIOGRAPHY, conclusions_line if conclusions_line is not None else last_line
    )
    appendices_line = document.find_line(
        APPENDICES, bibliography_line if bibliography_line is not None else last_line
    )
    tail = [i for i in (conclusions_line, bibliography_line, appendices_line) if i is not None]

    def next_tail(i: int) -> int | None:
        return next((t for t in tail if t > i), None)

    chapters = []
    for k, start in enumerate(starts):
        hi = (
            starts[k + 1].line
            if k + 1 < len(starts)
            else (tail[0] if tail else len(document.lines))
        )
        chapters.append(parse_chapter(document, start, hi, toc, warnings))

    conclusions = (
        document.span(
            document.end_of(conclusions_line), document.offset_of(next_tail(conclusions_line))
        )
        if conclusions_line is not None
        else None
    )
    toc_chapters = sorted(int(entry.key or 0) for entry in toc if entry.kind == "chapter")
    chapter_numbers = [chapter.n for chapter in chapters]
    if toc and toc_chapters != chapter_numbers:
        warnings.append(f"chapters in ToC {toc_chapters} vs body {chapter_numbers}")
    for key, i in (
        ("introduction", intro_line),
        ("bibliography", bibliography_line),
        ("appendices", appendices_line),
    ):
        if i is None:
            warnings.append(f"no {key}")

    toc_section = None
    if toc_line is not None:
        toc_bounds = document.nonempty_bounds(
            document.lines[toc_line][0], document.offset_of(body_line)
        )
        toc_section = Toc(**toc_bounds.model_dump(), entries=toc)
    introduction = None
    if intro_line is not None:
        intro_end = starts[0].line if starts else next_tail(intro_line)
        introduction = document.span(document.end_of(intro_line), document.offset_of(intro_end))
    bibliography = (
        document.bounds(document.lines[bibliography_line][0], document.offset_of(appendices_line))
        if bibliography_line is not None
        else None
    )
    appendices = (
        document.bounds(document.lines[appendices_line][0], len(document.text))
        if appendices_line is not None
        else None
    )
    dissertation = Dissertation(
        **parse_front(document, toc_line, body_line),
        toc=toc_section,
        introduction=introduction,
        chapters=chapters,
        conclusions=split_conclusions(document, conclusions),
        bibliography=bibliography,
        appendices=appendices,
    )
    return dissertation, warnings
