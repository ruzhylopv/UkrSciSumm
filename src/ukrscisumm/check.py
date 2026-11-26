import re
from collections.abc import Collection
from functools import partial
from pathlib import Path

from ukrscisumm.models import Autoreferat, Check, Dissertation, DocumentCheck, DocumentRecord
from ukrscisumm.pipeline import DocumentRejected, Layers, extracted_docs, run_step
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json, read_pages, save_json

MANUSCRIPT_MARK = re.compile(r"дисертаці\w+\s+є\s+рукопис", re.I)
REPORT_ONLY = frozenset({"toc_chapters"})
REJECTION = {"dissertation": "not_a_dissertation", "autoreferat": "not_an_autoreferat"}


def build_check(
    record: DocumentRecord, identity: dict[str, Check], quality: dict[str, Check]
) -> DocumentCheck:
    """Combine the identity and quality checks of a document.

    Args:
        record: The document.
        identity: Outcome per identity check.
        quality: Outcome per quality check.

    Returns:
        The result, flagging the failed quality checks that count.
    """
    return DocumentCheck(
        doc_id=record.doc_id,
        role=record.role,
        is_identity_ok=all(check.ok for check in identity.values()),
        identity=identity,
        quality=quality,
        flagged=[
            name for name, check in quality.items() if not check.ok and name not in REPORT_ONLY
        ],
    )


def check_dissertation(record: DocumentRecord, dissertation: Dissertation) -> DocumentCheck:
    """Check a dissertation. Identity: enough pages and a table of contents or a chapter, which a
    «Висновок кафедри» classified by its page count lacks. Quality: at least min_chapters
    chapters numbered 1..n; the ToC chapter count is reported but does not flag until measured.

    Args:
        record: The document.
        dissertation: Its parsed structure.

    Returns:
        The checks.
    """
    settings = load_settings()
    pages = record.pages or 0
    numbers = [chapter.n for chapter in dissertation.chapters]
    toc_entries = dissertation.toc.entries if dissertation.toc else []
    toc_chapters = sum(entry.kind == "chapter" for entry in toc_entries)
    identity = {
        "pages": Check(ok=pages >= settings.roles.min_dissertation_pages, detail=f"{pages} pages"),
        "structure": Check(
            ok=dissertation.toc is not None or bool(numbers),
            detail=f"toc {dissertation.toc is not None}, {len(numbers)} chapters",
        ),
    }
    quality = {
        "chapters": Check(
            ok=len(numbers) >= settings.check.min_chapters
            and numbers == list(range(1, len(numbers) + 1)),
            detail=f"chapters {numbers}",
        ),
        "toc_chapters": Check(
            ok=toc_chapters == len(numbers), detail=f"ToC {toc_chapters}, body {len(numbers)}"
        ),
    }
    return build_check(record, identity, quality)


def check_autoreferat(
    record: DocumentRecord, autoreferat: Autoreferat, front_text: str
) -> DocumentCheck:
    """Check an autoreferat. Identity: a general characteristic or a main content section, or the
    sentence «Дисертацією є рукопис» on the first pages, which short autoreferats set in two
    columns carry although their headings are broken. Quality: chapter summaries numbered 1..k,
    and k equal to the chapter count the general characteristic states, when it states one.

    Args:
        record: The document.
        autoreferat: Its parsed structure.
        front_text: Text of the first pages.

    Returns:
        The checks.
    """
    numbers = sorted(map(int, autoreferat.chapter_summaries))
    stated = autoreferat.stated_chapters
    has_general = autoreferat.general_characteristic is not None
    has_main = autoreferat.main_content is not None
    has_mark = MANUSCRIPT_MARK.search(front_text) is not None
    identity = {
        "sections": Check(
            ok=has_general or has_main or has_mark,
            detail=(
                f"general characteristic {has_general}, main content {has_main}, "
                f"manuscript sentence {has_mark}"
            ),
        )
    }
    quality = {
        "summaries": Check(
            ok=bool(numbers) and numbers == list(range(1, len(numbers) + 1)),
            detail=f"summaries {numbers}",
        ),
        "stated_chapters": Check(
            ok=stated is None or stated == len(numbers),
            detail=f"states {stated}, found {len(numbers)}",
        ),
    }
    return build_check(record, identity, quality)


def check_document(layers: Layers, doc_id: str) -> str:
    """Run the checks of one document's role and write check.json. A failed identity check
    quarantines the document; failed quality checks only flag it.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        A log line with the flagged checks. DocumentRejected is raised when the document is not
        what its role says.
    """
    folder = layers.documents / doc_id
    record = DocumentRecord.model_validate(load_json(folder / "document.json"))
    structure = load_json(folder / "structure.json")
    if record.role == "dissertation":
        result = check_dissertation(record, Dissertation.model_validate(structure))
    else:
        pages = read_pages(folder / "clean.jsonl", load_settings().check.front_pages)
        front_text = " ".join(page["text"] for page in pages)
        result = check_autoreferat(record, Autoreferat.model_validate(structure), front_text)
    save_json(folder / "check.json", result)
    if not result.is_identity_ok:
        failed = {name: check.detail for name, check in result.identity.items() if not check.ok}
        raise DocumentRejected(REJECTION[record.role], {"role": record.role, "failed": failed})
    flagged = f", flagged {result.flagged}" if result.flagged else ", quality ok"
    return f"{record.role} identity ok{flagged}"


def run_check(
    root: Path, should_refresh: bool = False, doc_ids: Collection[str] | None = None
) -> None:
    """Step 5: check every dissertation and autoreferat with a structure; documents with a
    check.json are skipped unless should_refresh is set.

    Args:
        root: Data root.
        should_refresh: Whether to check documents again after the parser or thresholds changed.
        doc_ids: Documents to work on, such as those of one batch; all of silver when None.
    """
    layers = Layers(root)
    run_step(
        layers,
        "check",
        [
            doc_id
            for doc_id in extracted_docs(layers, "check", doc_ids)
            if (layers.documents / doc_id / "structure.json").exists()
        ],
        partial(check_document, layers),
        output=lambda doc_id: layers.documents / doc_id / "check.json",
        should_refresh=should_refresh,
        workers=load_settings().pipeline.workers,
    )
