import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from ukrscisumm.glyphs import fix_glyphs, is_broken
from ukrscisumm.models import DocumentRoles
from ukrscisumm.pdf import pdftotext
from ukrscisumm.pipeline import DocumentRejected, Layers, run_step, silver_docs, update_diagnostics
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json, write_pages
from ukrscisumm.text import cyrillic_ratio

TEXT_ROLES = ("dissertation", "autoreferat")
PAGE_NUMBER = re.compile(r"^[-–—\s]*\d{1,4}[-–—\s]*$")


def edge_key(line: str) -> str:
    """Normalize a header or footer line so it repeats across pages: lowercase, digits as «#».

    Args:
        line: A line at the top or bottom of a page.

    Returns:
        The normalized line.
    """
    return re.sub(r"\d+", "#", " ".join(line.split()).lower())


def is_debris(line: str) -> bool:
    """Check whether a line is an axis label, table cell or formula fragment: no word of 3+
    letters, and either nothing but digits and symbols or spread over layout columns. Keeps the
    tails of prose lines like «с. 125]» or «[279].

    Args:
        line: A line of a page.

    Returns:
        Whether to drop the line.
    """
    stripped = line.strip()
    if not stripped or re.search(r"[^\W\d_]{3,}", stripped):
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


def clean_pages(pages: list[str]) -> tuple[list[str], dict[str, Any]]:
    """Drop page numbers, running headers and footers and figure or table debris.

    A header or footer is an edge line whose normalized form repeats on at least header_share of
    the pages (and on 3 pages at least). A page number is a bare number as the first or last
    non-empty line. Remaining lines are squashed and runs of blank lines shortened.

    Args:
        pages: Page texts.

    Returns:
        Clean page texts (same numbering), and how many lines of each kind were removed with
        the header lines found.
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
    removed = {"page_numbers": 0, "headers": 0, "debris": 0}
    clean = []
    for lines in split:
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
        kept = []
        for i, line in enumerate(lines):
            if i in dropped:
                continue
            if is_debris(line):
                removed["debris"] += 1
                continue
            kept.append(" ".join(line.split()))
        clean.append(re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip())
    return clean, {**removed, "header_lines": sorted(headers)}


def extract_text(path: Path) -> tuple[list[str], list[str], dict[str, Any]]:
    """Extract the pages of a PDF, repair broken fonts, clean the text and measure its quality.

    Args:
        path: PDF file.

    Returns:
        Raw pages, clean pages and diagnostics: page count, glyph-fixed pages, characters per
        page, needs_ocr for a scan, Cyrillic ratio before and after cleaning, removed lines.
    """
    min_page_chars = load_settings().texts.min_page_chars
    raw = pdftotext(path)
    glyph_fixed_pages = [n for n, page in enumerate(raw, 1) if is_broken(page)]
    fixed = [fix_glyphs(page) if is_broken(page) else page for page in raw]
    clean, removed = clean_pages(fixed)
    chars = [len("".join(page.split())) for page in raw]
    median = statistics.median(chars) if chars else 0
    diagnostics = {
        "pages": len(raw),
        "glyph_fixed_pages": glyph_fixed_pages,
        "median_chars_per_page": median,
        "low_text_pages": [n for n, count in enumerate(chars, 1) if count < min_page_chars],
        "needs_ocr": median < min_page_chars,
        "cyrillic_ratio_raw": round(cyrillic_ratio("".join(raw)), 3),
        "cyrillic_ratio": round(cyrillic_ratio("".join(clean)), 3),
        "removed": removed,
    }
    return raw, clean, diagnostics


def text_problem(role: str, diagnostics: dict[str, Any]) -> str | None:
    """Explain why the text of a file is unusable.

    Args:
        role: Role of the file.
        diagnostics: Diagnostics from extract_text.

    Returns:
        The problem, None for usable text.
    """
    if diagnostics["needs_ocr"]:
        return f"{role}: needs_ocr (median {diagnostics['median_chars_per_page']} chars/page)"
    if diagnostics["cyrillic_ratio"] < load_settings().texts.min_cyrillic:
        return f"{role}: cyrillic ratio {diagnostics['cyrillic_ratio']}"
    return None


def extract_document(layers: Layers, doc_id: str) -> str:
    """Extract the text of a document's dissertation and autoreferat into {role}.raw.jsonl and
    {role}.clean.jsonl, one line per PDF page, and record the checks in diagnostics.json.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        A log line with pages, Cyrillic ratio and glyph fixes per file. DocumentRejected is
        raised for a scan, too little Cyrillic or a PDF pdftotext cannot read.
    """
    roles = DocumentRoles.model_validate(load_json(layers.silver / doc_id / "roles.json"))
    try:
        texts = {
            file.role: extract_text(layers.bronze / doc_id / file.file)
            for file in roles.files
            if file.role in TEXT_ROLES
        }
    except RuntimeError as error:
        reason = f"text extraction failed: {error!r}"
        raise DocumentRejected(reason, {**roles.model_dump(), "text": {}}) from error
    diagnostics = {
        role: {"file": file.file, **texts[role][2]}
        for file in roles.files
        if (role := file.role) in texts
    }
    problems = [
        problem for role, found in diagnostics.items() if (problem := text_problem(role, found))
    ]
    if problems:
        raise DocumentRejected("; ".join(problems), {**roles.model_dump(), "text": diagnostics})
    for role, (raw, clean, _) in texts.items():
        write_pages(layers.silver / doc_id / f"{role}.raw.jsonl", raw)
        write_pages(layers.silver / doc_id / f"{role}.clean.jsonl", clean)
    update_diagnostics(layers, doc_id, "text", diagnostics)
    notes = [
        f"{role}: {found['pages']}p cyr={found['cyrillic_ratio']}"
        + (
            f", glyphs fixed on {len(found['glyph_fixed_pages'])}p"
            if found["glyph_fixed_pages"]
            else ""
        )
        for role, found in diagnostics.items()
    ]
    return "ok " + "; ".join(notes)


def run_texts(root: Path) -> None:
    """Step 2: extract page-level text and run quality checks for every document in silver.
    Quarantined documents leave silver; rerun step 1 to bring them back.

    Args:
        root: Data root.
    """
    layers = Layers(root)
    run_step(layers, "text", silver_docs(layers), lambda doc_id: extract_document(layers, doc_id))
