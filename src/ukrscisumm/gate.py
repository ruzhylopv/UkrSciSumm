import logging
import re
from pathlib import Path
from typing import Any

from ukrscisumm.document import Document
from ukrscisumm.models import Autoreferat, Check, Dissertation, DocumentRoles, GateResult, Receipt
from ukrscisumm.pdf import pdftotext_version
from ukrscisumm.pipeline import (
    Layers,
    item_clean_texts,
    load_diagnostics,
    paired_items,
    update_diagnostics,
)
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json, load_json_if_exists, markdown_table, save_json, write_text
from ukrscisumm.structure import PARSER
from ukrscisumm.text import squash

logger = logging.getLogger(__name__)

CHECKS = ("structure", "chapters", "summaries")
DISSERTATION_HEADING = re.compile(r"^\s*розділ\b", re.I)
AUTOREFERAT_MENTION = re.compile(r"(?<!під)розділ", re.I)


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
    max_candidates = load_settings().gate.max_candidates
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


def check_document(layers: Layers, doc_id: str) -> GateResult:
    """Run the gate checks on a document. Steps 1 and 2 already guarantee one dissertation, one
    autoreferat and usable text; the gate checks what step 4 recovered.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        Outcome per check, with a debug report when the chapter summaries do not match the
        chapters, the data point gold is built on.
    """
    folder = layers.silver / doc_id
    error = load_diagnostics(layers, doc_id).get("structure", {}).get("error")
    dissertation_data = load_json_if_exists(folder / "dissertation.json")
    autoreferat_data = load_json_if_exists(folder / "autoreferat.json")
    checks: dict[str, Check] = {}
    mismatch = None
    if error or not dissertation_data or not autoreferat_data:
        checks["structure"] = Check(ok=False, detail=error or "step 4 output missing")
    else:
        checks["structure"] = Check(ok=True, detail="ok")
        dissertation = Dissertation.model_validate(dissertation_data)
        autoreferat = Autoreferat.model_validate(autoreferat_data)
        chapter_numbers = [chapter.n for chapter in dissertation.chapters]
        summary_numbers = sorted(map(int, autoreferat.chapter_summaries))
        n = len(chapter_numbers)
        checks["chapters"] = Check(
            ok=n >= load_settings().gate.min_chapters, detail=f"{n} chapter(s)"
        )
        is_matching = n > 0 and summary_numbers == chapter_numbers
        checks["summaries"] = Check(
            ok=is_matching,
            detail=(
                f"{len(summary_numbers)} summaries {summary_numbers} "
                f"for {n} chapters {chapter_numbers}"
            ),
        )
        if not is_matching:
            mismatch = mismatch_report(item_clean_texts(layers, doc_id), dissertation, autoreferat)
    failed = [name for name in CHECKS if name in checks and not checks[name].ok]
    return GateResult(passed=not failed, failed=failed, checks=checks, chapter_mismatch=mismatch)


def input_hashes(layers: Layers, doc_id: str) -> dict[str, dict[str, str]]:
    """Take the SHA-256 of every input PDF from the bronze receipt.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        Role and SHA-256 per file name.
    """
    roles = DocumentRoles.model_validate(load_json(layers.silver / doc_id / "roles.json"))
    receipt = Receipt.model_validate(load_json(layers.bronze / doc_id / "receipt.json"))
    hashes = {file.name: file.sha256 for file in receipt.files}
    return {
        file.file: {"role": file.role, "sha256": hashes[file.file]}
        for file in roles.files
        if file.file in hashes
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


def gate_report(results: dict[str, GateResult], changes: dict[str, list[str]]) -> str:
    """Render the gate results as Markdown, chapter mismatches first.

    Args:
        results: Gate result per document.
        changes: Documents that started (fixed) or stopped (broke) passing since the last run.

    Returns:
        The Markdown report.
    """
    passed = [doc_id for doc_id, result in results.items() if result.passed]
    lines = ["# Gate before gold", "", f"{len(passed)} of {len(results)} documents pass."]
    for name in CHECKS:
        failed = [doc_id for doc_id, result in results.items() if name in result.failed]
        if failed:
            lines.append(f"- `{name}` fails for {len(failed)}: " + ", ".join(failed))
    if changes["fixed"] or changes["broke"]:
        lines += [
            "",
            f"Since the previous run: now pass {changes['fixed'] or '—'}, "
            f"now fail {changes['broke'] or '—'}",
        ]
    mismatches = {doc_id: r.chapter_mismatch for doc_id, r in results.items() if r.chapter_mismatch}
    if mismatches:
        lines += ["", "## Chapter / summary mismatches", ""]
    for doc_id, mismatch in mismatches.items():
        lines += mismatch_section(doc_id, mismatch)
    others = {
        doc_id: result
        for doc_id, result in results.items()
        if result.failed and not result.chapter_mismatch
    }
    if others:
        lines += ["", "## Other failures", ""]
    lines += [
        f"- {doc_id}: "
        + "; ".join(f"{name}: {result.checks[name].detail}" for name in result.failed)
        for doc_id, result in others.items()
    ]
    return "\n".join(lines) + "\n"


def run_gate(root: Path) -> None:
    """Step 5: final checks before gold. Nothing is quarantined: a failing document stays in
    silver with a failed gate so the parser can be fixed and the step rerun. Writes the gate,
    input hashes and versions to diagnostics.json, and silver/_gate.json and _gate.md.

    Args:
        root: Data root.
    """
    layers = Layers(root)
    versions = {"pdftotext": pdftotext_version(), "structure": PARSER}
    report_json, report_md = layers.silver / "_gate.json", layers.silver / "_gate.md"
    previous = (load_json_if_exists(report_json) or {}).get("documents", {})

    results = {}
    for doc_id in paired_items(layers):
        result = check_document(layers, doc_id)
        update_diagnostics(layers, doc_id, "inputs", input_hashes(layers, doc_id))
        update_diagnostics(layers, doc_id, "versions", versions)
        update_diagnostics(layers, doc_id, "gate", result)
        results[doc_id] = result
        if result.failed:
            details = "; ".join(f"{name}: {result.checks[name].detail}" for name in result.failed)
            suspect = result.chapter_mismatch["suspect"] if result.chapter_mismatch else None
            logger.info(
                "%s: FAIL %s%s",
                doc_id,
                details,
                f"\n  suspect: {', '.join(suspect)}" if suspect else "",
            )

    was_passing = {doc_id: result["passed"] for doc_id, result in previous.items()}
    changes = {
        "fixed": sorted(d for d, r in results.items() if r.passed and was_passing.get(d) is False),
        "broke": sorted(
            d for d, r in results.items() if not r.passed and was_passing.get(d) is True
        ),
    }
    documents = {
        doc_id: result.model_dump(
            exclude=set() if result.chapter_mismatch else {"chapter_mismatch"}
        )
        for doc_id, result in results.items()
    }
    save_json(report_json, {"versions": versions, "changes": changes, "documents": documents})
    write_text(report_md, gate_report(results, changes))

    logger.info("%d of %d pass the gate", sum(r.passed for r in results.values()), len(results))
    for name in CHECKS:
        if failing := sum(name in r.failed for r in results.values()):
            logger.info("  %s: %d fail", name, failing)
    if previous:
        logger.info(
            "since the previous run: now pass %s, now fail %s",
            changes["fixed"] or "—",
            changes["broke"] or "—",
        )
    logger.info("report: %s", report_md)
