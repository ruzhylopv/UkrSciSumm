from collections.abc import Collection
from functools import partial
from pathlib import Path
from typing import Any

from ukrscisumm.autoreferat import parse_autoreferat
from ukrscisumm.dissertation import parse_dissertation
from ukrscisumm.document import Document
from ukrscisumm.models import Autoreferat, Dissertation, DocumentRecord
from ukrscisumm.pipeline import Layers, extracted_docs, run_step, update_diagnostics
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json, save_json

PARSER = "structure/2"
OFFSETS = 'characters in the clean pages joined with "\\n"'
DISSERTATION_SECTIONS = (
    "annotation_uk",
    "annotation_en",
    "publications",
    "toc",
    "introduction",
    "conclusions",
    "bibliography",
    "appendices",
)
AUTOREFERAT_SECTIONS = (
    "general_characteristic",
    "main_content",
    "introduction_summary",
    "conclusions",
    "publications",
)


def summarize_dissertation(dissertation: Dissertation, warnings: list[str]) -> dict[str, Any]:
    """Describe what the dissertation parser found, for diagnostics.json.

    Args:
        dissertation: Parsed dissertation.
        warnings: What the parser did not find.

    Returns:
        Counts of chapters, ToC chapters, headings and conclusions, the found sections and the
        warnings.
    """
    chapters = dissertation.chapters
    toc_entries = dissertation.toc.entries if dissertation.toc else []
    return {
        "chapters": len(chapters),
        "chapter_numbers": [chapter.n for chapter in chapters],
        "toc_chapters": sum(entry.kind == "chapter" for entry in toc_entries),
        "headings": sum(len(chapter.headings) for chapter in chapters),
        "chapter_conclusions": sum(chapter.conclusions is not None for chapter in chapters),
        "conclusion_items": len(dissertation.conclusions.items) if dissertation.conclusions else 0,
        "found": [key for key in DISSERTATION_SECTIONS if getattr(dissertation, key)],
        "warnings": warnings,
    }


def summarize_autoreferat(autoreferat: Autoreferat, warnings: list[str]) -> dict[str, Any]:
    """Describe what the autoreferat parser found, for diagnostics.json.

    Args:
        autoreferat: Parsed autoreferat.
        warnings: What the parser did not find.

    Returns:
        The stated chapter count, the summary numbers and how they were found, the conclusion
        points, annotation languages, found sections and the warnings.
    """
    summaries = autoreferat.chapter_summaries.values()
    return {
        "stated_chapters": autoreferat.stated_chapters,
        "chapter_summaries": sorted(map(int, autoreferat.chapter_summaries)),
        "summaries_found_by": sorted({summary.found_by for summary in summaries}),
        "conclusion_items": len(autoreferat.conclusions.items) if autoreferat.conclusions else 0,
        "annotations": [key for key, value in autoreferat.annotations.items() if value],
        "found": [key for key in AUTOREFERAT_SECTIONS if getattr(autoreferat, key)],
        "warnings": warnings,
    }


def recover_structure(layers: Layers, doc_id: str) -> str:
    """Parse one dissertation or autoreferat into structure.json with the parser of its role; an
    output of an earlier run is removed first, so a failure leaves none. The autoreferat is
    parsed from its own markers, independent of any dissertation.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        A log line with what was found, warnings on separate lines.
    """
    folder = layers.documents / doc_id
    (folder / "structure.json").unlink(missing_ok=True)
    record = DocumentRecord.model_validate(load_json(folder / "document.json"))
    document = Document(folder / "clean.jsonl")
    parsed: Dissertation | Autoreferat
    if record.role == "dissertation":
        parsed, warnings = parse_dissertation(document)
        summary = summarize_dissertation(parsed, warnings)
        line = (
            f"dissertation {summary['chapters']} ch (ToC {summary['toc_chapters']}), "
            f"{summary['headings']} headings, {summary['chapter_conclusions']} ch.concl, "
            f"{summary['conclusion_items']} items"
        )
    else:
        parsed, warnings = parse_autoreferat(document)
        summary = summarize_autoreferat(parsed, warnings)
        line = (
            f"autoreferat summaries {summary['chapter_summaries']} by "
            f"{summary['summaries_found_by']}, {summary['conclusion_items']} items, "
            f"annot {summary['annotations']}"
        )
    head = {"doc_id": doc_id, "role": record.role, "parser": PARSER, "offsets": OFFSETS}
    save_json(folder / "structure.json", {**head, **parsed.model_dump()})
    update_diagnostics(layers, doc_id, "structure", {"parser": PARSER, **summary})
    return line + "".join(f"\n  ! {warning}" for warning in warnings)


def run_structure(
    root: Path, should_refresh: bool = False, doc_ids: Collection[str] | None = None
) -> None:
    """Step 4: recover the structure of every dissertation and autoreferat with a text; documents
    with a structure.json are skipped unless should_refresh is set.

    Args:
        root: Data root.
        should_refresh: Whether to parse documents again after the parser changed.
        doc_ids: Documents to work on, such as those of one batch; all of silver when None.
    """
    layers = Layers(root)
    run_step(
        layers,
        "structure",
        extracted_docs(layers, "structure", doc_ids),
        partial(recover_structure, layers),
        output=lambda doc_id: layers.documents / doc_id / "structure.json",
        should_refresh=should_refresh,
        workers=load_settings().pipeline.workers,
    )
