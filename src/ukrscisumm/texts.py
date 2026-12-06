import re
import statistics
from collections import Counter
from collections.abc import Collection
from functools import cache, partial
from itertools import pairwise
from pathlib import Path
from typing import Any

from lingua import IsoCode639_1, LanguageDetector, LanguageDetectorBuilder

from ukrscisumm.fetch import stored_name
from ukrscisumm.glyphs import fix_encoding, fix_latin_i, is_broken, is_misdecoded
from ukrscisumm.models import DocumentRecord, DocumentText
from ukrscisumm.pdf import pdftotext, pdftotext_version
from ukrscisumm.pipeline import DocumentRejected, Layers, run_step, silver_docs, update_diagnostics
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json, save_json, write_pages
from ukrscisumm.text import cyrillic_ratio

PAGE_NUMBER = re.compile(r"^[-–—\s]*\d{1,4}[-–—\s]*$")
TABLE_NUMBER = re.compile(r"(?<![\w.,])[-−]?\d+(?:[.,]\d+)?(?!\w)")
PARAGRAPH_INDENT = 2
MAX_BLANK_GAPS = 0.5
TEXT_OUTPUTS = ("raw.jsonl", "clean.jsonl", "text.json")


def edge_key(line: str) -> str:
    """Normalize a header or footer line so it repeats across pages: lowercase, digits as «#».

    Args:
        line: A line at the top or bottom of a page.

    Returns:
        The normalized line.
    """
    return re.sub(r"\d+", "#", " ".join(line.split()).lower())


def is_table_row(line: str) -> bool:
    """Check whether a line holds a row of table values like «ЄС 2966 2817 2937»: at least two
    numbers with a decimal separator or two digits, not evenly spaced like the ticks of a chart
    axis («0,5 1,0 1,5», «2010 2011 2012»).

    Args:
        line: A line of a page.

    Returns:
        Whether the line is a table row.
    """
    values = [
        float(number.replace(",", ".").replace("−", "-"))
        for number in TABLE_NUMBER.findall(line)
        if re.search(r"[.,]|\d\d", number)
    ]
    steps = {round(after - before, 6) for before, after in pairwise(values)}
    return len(values) == 2 or len(steps) > 1


def is_debris(line: str) -> bool:
    """Check whether a line is an axis label, lone number or formula fragment: no word of 3+
    letters, no row of table values, and either nothing but digits and symbols or spread over
    layout columns. Keeps the tails of prose lines like «с. 125]» or «[279].

    Args:
        line: A line of a page.

    Returns:
        Whether to drop the line.
    """
    stripped = line.strip()
    if not stripped or re.search(r"[^\W\d_]{3,}", stripped) or is_table_row(stripped):
        return False
    if re.search(r"\S {3,}\S", stripped):
        return True
    return not re.search(r"[^\W\d_]", stripped) and not re.search(r"[.\]);,]$", stripped)


def edge_lines(lines: list[str]) -> list[int]:
    """Find the lines that can hold a header or footer: the first and last edge_lines non-empty
    lines of a page, an index twice if both.

    Args:
        lines: Lines of a page.

    Returns:
        Line indexes.
    """
    count = load_settings().texts.edge_lines
    nonempty = [i for i, line in enumerate(lines) if line.strip()]
    return nonempty[:count] + nonempty[-count:]


def clean_page(lines: list[str], headers: set[str]) -> tuple[str, list[int], Counter[str]]:
    """Clean one page and find the lines that start a paragraph.

    The page's body margin is its most common indent. A kept line starts a paragraph when it is
    indented beyond the margin, or when it follows a blank line on a page where blank lines do
    not separate most lines (double spacing). Line indexes refer to the clean page.

    Args:
        lines: Lines of the page as pdftotext -layout wrote them.
        headers: Normalized running headers and footers of the document.

    Returns:
        The clean page, the indexes of its paragraph starts, and how many lines of each kind
        were removed.
    """
    removed: Counter[str] = Counter()
    nonempty = [i for i, line in enumerate(lines) if line.strip()]
    dropped = set()
    for i in edge_lines(lines):
        if edge_key(lines[i]) in headers:
            dropped.add(i)
            removed["headers"] += 1
    for i in nonempty[:1] + nonempty[-1:]:
        if i not in dropped and PAGE_NUMBER.match(lines[i]):
            dropped.add(i)
            removed["page_numbers"] += 1
    indents = [len(lines[i]) - len(lines[i].lstrip()) for i in nonempty]
    margin = Counter(indents).most_common(1)[0][0] if indents else 0
    gaps = sum(after - before > 1 for before, after in pairwise(nonempty))
    is_double_spaced = gaps > MAX_BLANK_GAPS * (len(nonempty) - 1)
    kept: list[str] = []
    starts = []
    for i, line in enumerate(lines):
        if i in dropped:
            continue
        if is_debris(line):
            removed["debris"] += 1
            continue
        text = " ".join(line.split())
        if not text:
            if kept and kept[-1]:
                kept.append("")
            continue
        is_indented = len(line) - len(line.lstrip()) >= margin + PARAGRAPH_INDENT
        if is_indented or (kept and not kept[-1] and not is_double_spaced):
            starts.append(len(kept))
        kept.append(text)
    if kept and not kept[-1]:
        kept.pop()
    return "\n".join(kept), starts, removed


def clean_pages(pages: list[str]) -> tuple[list[str], list[list[int]], dict[str, Any]]:
    """Drop page numbers, running headers and footers and figure debris, and record where
    paragraphs start.

    A header or footer is an edge line whose normalized form repeats on at least header_share of
    the pages (and on 3 pages at least). A page number is a bare number as the first or last
    non-empty line. Remaining lines are squashed and runs of blank lines shortened to one.

    Args:
        pages: Page texts.

    Returns:
        Clean page texts (same numbering), the paragraph starts of every page as indexes of its
        clean lines, and how many lines of each kind were removed with the header lines found.
    """
    split = [page.split("\n") for page in pages]
    counts = Counter(
        key
        for lines in split
        for key in {edge_key(lines[i]) for i in edge_lines(lines)}
        if not PAGE_NUMBER.match(key.replace("#", "1"))
    )
    min_repeat = max(3, load_settings().texts.header_share * len(pages))
    headers = {key for key, n in counts.items() if n >= min_repeat}
    removed: Counter[str] = Counter({"page_numbers": 0, "headers": 0, "debris": 0})
    clean, paragraphs = [], []
    for lines in split:
        text, starts, page_removed = clean_page(lines, headers)
        clean.append(text)
        paragraphs.append(starts)
        removed.update(page_removed)
    return clean, paragraphs, {**removed, "header_lines": sorted(headers)}


def extract_text(path: Path) -> tuple[list[str], list[str], list[list[int]], dict[str, Any]]:
    """Extract the pages of a PDF, repair broken fonts, clean the text and measure its quality.

    Args:
        path: PDF file.

    Returns:
        Raw pages, clean pages, paragraph starts per clean page and diagnostics: page count,
        glyph-fixed and recoded pages, characters per page, needs_ocr for a scan, Cyrillic ratio
        before and after cleaning, removed lines. A RuntimeError is raised when pdftotext cannot
        read the PDF.
    """
    min_page_chars = load_settings().texts.min_page_chars
    raw = pdftotext(path)
    glyph_fixed_pages = [n for n, page in enumerate(raw, 1) if is_broken(page)]
    recoded_pages = [
        n for n, page in enumerate(raw, 1) if not is_broken(page) and is_misdecoded(page)
    ]
    fixed = [fix_latin_i(fix_encoding(page)) for page in raw]
    clean, paragraphs, removed = clean_pages(fixed)
    chars = [len("".join(page.split())) for page in raw]
    median = statistics.median(chars) if chars else 0
    diagnostics = {
        "pages": len(raw),
        "glyph_fixed_pages": glyph_fixed_pages,
        "recoded_pages": recoded_pages,
        "median_chars_per_page": median,
        "low_text_pages": [n for n, count in enumerate(chars, 1) if count < min_page_chars],
        "needs_ocr": median < min_page_chars,
        "cyrillic_ratio_raw": round(cyrillic_ratio("".join(raw)), 3),
        "cyrillic_ratio": round(cyrillic_ratio("".join(clean)), 3),
        "removed": removed,
    }
    return raw, clean, paragraphs, diagnostics


def text_problem(diagnostics: dict[str, Any]) -> str | None:
    """Name the reason the text of a document is unusable.

    Args:
        diagnostics: Diagnostics from extract_text.

    Returns:
        needs_ocr for a scan, low_cyrillic for too little Cyrillic (a broken font encoding or a
        foreign text), None for usable text.
    """
    if diagnostics["needs_ocr"]:
        return "needs_ocr"
    if diagnostics["cyrillic_ratio"] < load_settings().texts.min_cyrillic:
        return "low_cyrillic"
    return None


@cache
def language_detector(languages: tuple[str, ...]) -> LanguageDetector:
    """Build a lingua detector restricted to some languages, once per process.

    Args:
        languages: ISO 639-1 codes.

    Returns:
        The detector.
    """
    codes = [IsoCode639_1.from_str(code) for code in languages]
    return LanguageDetectorBuilder.from_iso_codes_639_1(*codes).build()


def label_pages(pages: list[str]) -> list[dict[str, Any]]:
    """Label every clean page with its most likely language and the confidence that it is
    Ukrainian. Run it only on text that passed the scan and Cyrillic checks: lingua labels
    garbage as some language with confidence.

    Args:
        pages: Clean page texts.

    Returns:
        {"lang": ISO 639-1 code, "lang_uk": confidence from 0 to 1} per page, both None for a
        page with fewer than min_language_chars non-space characters.
    """
    settings = load_settings().texts
    detector = language_detector(settings.languages)
    labels = []
    for page in pages:
        if len("".join(page.split())) < settings.min_language_chars:
            labels.append({"lang": None, "lang_uk": None})
            continue
        values = detector.compute_language_confidence_values(page)
        confidence = {value.language.iso_code_639_1.name.lower(): value.value for value in values}
        labels.append(
            {
                "lang": values[0].language.iso_code_639_1.name.lower(),
                "lang_uk": round(confidence["uk"], 3),
            }
        )
    return labels


def describe_language(doc_id: str, labels: list[dict[str, Any]]) -> DocumentText:
    """Take the document language as the majority of its page labels, so a few annotation
    pages in other languages do not change it.

    Args:
        doc_id: Document id.
        labels: Page labels from label_pages.

    Returns:
        The record for text.json.
    """
    languages = Counter(label["lang"] for label in labels if label["lang"])
    labelled = languages.total()
    return DocumentText(
        doc_id=doc_id,
        pages=len(labels),
        labelled_pages=labelled,
        language=languages.most_common(1)[0][0] if languages else None,
        language_shares={code: round(n / labelled, 3) for code, n in languages.most_common()},
    )


def extract_document(layers: Layers, doc_id: str) -> str:
    """Extract the text of one dissertation or autoreferat into raw.jsonl and clean.jsonl in its
    document folder, one line per PDF page, label the language of every clean page, and write
    text.json last. Outputs of an earlier run are removed first, so a rejection leaves none.

    Clean pages carry their paragraph starts (paragraphs), language (lang) and Ukrainian
    confidence (lang_uk). The checks run in order: a PDF pdftotext cannot read, a scan, too
    little Cyrillic, then fewer Ukrainian pages than min_ukrainian_pages. A failure raises
    DocumentRejected for this document only, never for its partner.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        A log line with the role, pages, Cyrillic ratio, language shares and glyph fixes.
    """
    folder = layers.documents / doc_id
    for name in TEXT_OUTPUTS:
        (folder / name).unlink(missing_ok=True)
    record = DocumentRecord.model_validate(load_json(folder / "document.json"))
    source = {"role": record.role, "owner": record.owner, "file": record.file}
    try:
        raw, clean, paragraphs, diagnostics = extract_text(
            layers.bronze / record.owner / stored_name(record.file)
        )
    except RuntimeError as error:
        raise DocumentRejected("unreadable_pdf", {**source, "error": repr(error)}) from error
    if problem := text_problem(diagnostics):
        raise DocumentRejected(problem, {**source, "text": diagnostics})
    labels = label_pages(clean)
    language = describe_language(doc_id, labels)
    if language.language_shares.get("uk", 0.0) < load_settings().texts.min_ukrainian_pages:
        details = {**source, "text": diagnostics, "language": language}
        raise DocumentRejected("not_ukrainian", details)
    write_pages(folder / "raw.jsonl", raw)
    fields = [{"paragraphs": starts, **label} for starts, label in zip(paragraphs, labels)]
    write_pages(folder / "clean.jsonl", clean, fields)
    update_diagnostics(layers, doc_id, "text", {**diagnostics, "pdftotext": pdftotext_version()})
    save_json(folder / "text.json", language)
    shares = " ".join(f"{code}={share}" for code, share in language.language_shares.items())
    glyphs, recoded = diagnostics["glyph_fixed_pages"], diagnostics["recoded_pages"]
    return (
        f"{record.role} {diagnostics['pages']}p cyr={diagnostics['cyrillic_ratio']} {shares}"
        + (f", glyphs fixed on {len(glyphs)}p" if glyphs else "")
        + (f", recoded from cp1251 on {len(recoded)}p" if recoded else "")
    )


def run_texts(
    root: Path, should_refresh: bool = False, doc_ids: Collection[str] | None = None
) -> None:
    """Step 2: extract page-level text, detect its language and run quality checks for every
    dissertation and autoreferat in silver. Documents with a text.json, and those this step
    quarantined, are skipped unless should_refresh is set; a refreshed document that now passes
    leaves quarantine.

    Args:
        root: Data root.
        should_refresh: Whether to extract documents again after the code or thresholds changed.
        doc_ids: Documents to work on, such as those of one batch; all of silver when None.
    """
    layers = Layers(root)
    run_step(
        layers,
        "text",
        silver_docs(layers, "text", doc_ids),
        partial(extract_document, layers),
        output=lambda doc_id: layers.documents / doc_id / "text.json",
        should_refresh=should_refresh,
        workers=load_settings().pipeline.workers,
    )
