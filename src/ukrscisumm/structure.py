from pathlib import Path
from typing import Any

from ukrscisumm.autoreferat import parse_autoreferat
from ukrscisumm.dissertation import parse_dissertation
from ukrscisumm.document import Document
from ukrscisumm.models import Autoreferat, Dissertation
from ukrscisumm.pipeline import (
    Layers,
    item_clean_texts,
    paired_items,
    run_step,
    update_diagnostics,
)
from ukrscisumm.storage import save_json

PARSER = "structure/1"
STRUCTURE_ROLES = ("dissertation", "autoreferat")
OFFSETS = 'characters in the clean pages joined with "\\n"'


def summarize(
    dissertation: Dissertation,
    autoreferat: Autoreferat,
    dissertation_warnings: list[str],
    autoreferat_warnings: list[str],
) -> dict[str, Any]:
    """Describe what the parsers found, for diagnostics.json.

    Args:
        dissertation: Parsed dissertation.
        autoreferat: Parsed autoreferat.
        dissertation_warnings: What the dissertation parser did not find.
        autoreferat_warnings: What the autoreferat parser did not find.

    Returns:
        Parser version and counts of chapters, headings, summaries and found sections per file.
    """
    chapters = dissertation.chapters
    toc_entries = dissertation.toc.entries if dissertation.toc else []
    dissertation_sections = (
        "annotation_uk",
        "annotation_en",
        "publications",
        "toc",
        "introduction",
        "conclusions",
        "bibliography",
        "appendices",
    )
    autoreferat_sections = (
        "general_characteristic",
        "main_content",
        "introduction_summary",
        "conclusions",
        "publications",
    )
    summaries = autoreferat.chapter_summaries.values()
    return {
        "parser": PARSER,
        "dissertation": {
            "chapters": len(chapters),
            "toc_chapters": sum(entry.kind == "chapter" for entry in toc_entries),
            "headings": sum(len(chapter.headings) for chapter in chapters),
            "chapter_conclusions": sum(chapter.conclusions is not None for chapter in chapters),
            "conclusion_items": (
                len(dissertation.conclusions.items) if dissertation.conclusions else 0
            ),
            "found": [key for key in dissertation_sections if getattr(dissertation, key)],
            "warnings": dissertation_warnings,
        },
        "autoreferat": {
            "stated_chapters": autoreferat.stated_chapters,
            "chapter_summaries": sorted(map(int, autoreferat.chapter_summaries)),
            "summaries_found_by": sorted({summary.found_by for summary in summaries}),
            "conclusion_items": (
                len(autoreferat.conclusions.items) if autoreferat.conclusions else 0
            ),
            "annotations": [key for key, value in autoreferat.annotations.items() if value],
            "found": [key for key in autoreferat_sections if getattr(autoreferat, key)],
            "warnings": autoreferat_warnings,
        },
    }


def recover_structure(layers: Layers, doc_id: str) -> str:
    """Parse the dissertation and the autoreferat of a document into dissertation.json and
    autoreferat.json; outputs of an earlier run are removed first, so a failure leaves none.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        A log line with what was found, warnings on separate lines.
    """
    folder = layers.silver / doc_id
    for role in STRUCTURE_ROLES:
        (folder / f"{role}.json").unlink(missing_ok=True)
    texts = item_clean_texts(layers, doc_id)
    dissertation, dissertation_warnings = parse_dissertation(Document(texts["dissertation"]))
    autoreferat, autoreferat_warnings = parse_autoreferat(
        Document(texts["autoreferat"]), dissertation.chapters
    )
    diagnostics = summarize(dissertation, autoreferat, dissertation_warnings, autoreferat_warnings)
    head = {"doc_id": doc_id, "parser": PARSER, "offsets": OFFSETS}
    for role, parsed in (("dissertation", dissertation), ("autoreferat", autoreferat)):
        save_json(folder / f"{role}.json", {**head, "role": role, **parsed.model_dump()})
    update_diagnostics(layers, doc_id, "structure", diagnostics)
    found, summary = diagnostics["dissertation"], diagnostics["autoreferat"]
    warnings = found["warnings"] + summary["warnings"]
    return (
        f"ok dis {found['chapters']} ch, {found['headings']} headings, "
        f"{found['chapter_conclusions']} ch.concl, {found['conclusion_items']} items | "
        f"aref summaries {summary['chapter_summaries']} by {summary['summaries_found_by']}, "
        f"{summary['conclusion_items']} items, annot {summary['annotations']}"
        + "".join(f"\n  ! {warning}" for warning in warnings)
    )


def run_structure(root: Path) -> None:
    """Step 4: recover the structure of the dissertation and the autoreferat of every document.

    Args:
        root: Data root.
    """
    layers = Layers(root)
    run_step(
        layers, "structure", paired_items(layers), lambda doc_id: recover_structure(layers, doc_id)
    )
