import logging
import re
import shutil
from pathlib import Path
from typing import Any

from ukrscisumm.models import DocumentRoles, FileRole
from ukrscisumm.pdf import page_count, pdftotext
from ukrscisumm.pipeline import DocumentRejected, Layers, run_step
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json_if_exists, save_json
from ukrscisumm.text import squash, unspace

logger = logging.getLogger(__name__)

ROLES = ("dissertation", "autoreferat", "review", "other")
TEXT_PATTERNS = [
    ("review", re.compile(r"\b(відгук|відзив)\b\W+(\w+\W+){0,3}опонент", re.I)),
    ("autoreferat", re.compile(r"\bавтореферат\b\W+дисертаці", re.I)),
    ("dissertation", re.compile(r"кваліфікаційна\W+наукова\W+праця|\bдисертація\b", re.I)),
]
NAME_PATTERNS = [
    ("review", re.compile(r"відгук|відзив|opponent|review", re.I)),
    ("autoreferat", re.compile(r"^aref|автореферат|autoref", re.I)),
    ("dissertation", re.compile(r"^dis[_\-. ]|дисертац|dissert", re.I)),
]


def match_role(patterns: list[tuple[str, re.Pattern[str]]], text: str | None) -> str | None:
    """Find the first role whose pattern occurs in a text. Order matters: a review talks about
    «дисертацію», an autoreferat says «дисертації на здобуття».

    Args:
        patterns: (role, pattern) in priority order.
        text: Text to search.

    Returns:
        The role, None if no pattern occurs.
    """
    for role, pattern in patterns:
        if text and pattern.search(text):
            return role
    return None


def role_by_pages(pages: int | None) -> str | None:
    """Guess the role from the page count.

    Args:
        pages: Page count.

    Returns:
        autoreferat or dissertation, None if the count says nothing.
    """
    settings = load_settings().roles
    if pages is None:
        return None
    shortest, longest = settings.autoreferat_pages
    if shortest <= pages <= longest:
        return "autoreferat"
    if pages >= settings.min_dissertation_pages:
        return "dissertation"
    return None


def title_page(path: Path) -> str | None:
    """Find the title page: the first page with real text, as one line with letter-spacing
    undone.

    Args:
        path: PDF file.

    Returns:
        Text of the title page, None for a scan or a blank cover.
    """
    settings = load_settings().roles
    for page in pdftotext(path, is_layout=False, first_page=1, last_page=settings.title_pages):
        text = unspace(squash(page))
        if len(text) >= settings.min_title_chars:
            return text
    return None


def bitstream_descriptions(bitstreams: list[dict[str, Any]]) -> dict[str, str]:
    """Collect the dc.description of every bitstream from bitstreams.json.

    Args:
        bitstreams: Raw DSpace bitstream objects.

    Returns:
        Description per file name, empty if there is none.
    """
    descriptions = {}
    for bitstream in bitstreams:
        values = (bitstream.get("metadata") or {}).get("dc.description") or []
        text = " ".join(value.get("value") or "" for value in values)
        descriptions[bitstream["name"]] = text.strip()
    return descriptions


def classify_file(path: Path, description: str) -> FileRole:
    """Assign a role to a file. Signals, most reliable first, the first one that answers wins:
    title page text, file name, bitstream description, page count.

    Args:
        path: PDF file.
        description: dc.description of the bitstream.

    Returns:
        The role with every signal's vote.
    """
    pages, error, title = None, None, None
    try:
        pages = page_count(path)
        title = title_page(path)
    except RuntimeError as failure:
        error = repr(failure)
    votes = {
        "title": match_role(TEXT_PATTERNS, title),
        "name": match_role(NAME_PATTERNS, path.stem),
        "desc": match_role(TEXT_PATTERNS, description) or match_role(NAME_PATTERNS, description),
        "pages": role_by_pages(pages),
    }
    decided_by = next((signal for signal, vote in votes.items() if vote), None)
    return FileRole(
        file=path.name,
        pages=pages,
        error=error,
        role=(votes[decided_by] if decided_by else None) or "other",
        decided_by=decided_by,
        votes=votes,
        conflict=len({vote for vote in votes.values() if vote}) > 1,
        has_text=title is not None,
    )


def rejection_reason(counts: dict[str, int]) -> str | None:
    """Explain why a document lacks exactly one dissertation and exactly one autoreferat.

    Args:
        counts: Number of files per role.

    Returns:
        The reason, None for a usable pair.
    """
    dissertations, autoreferats = counts["dissertation"], counts["autoreferat"]
    if dissertations == 1 and autoreferats == 1:
        return None
    if dissertations == 0 and autoreferats == 0:
        return "no dissertation and no autoreferat"
    if autoreferats == 0:
        return "dissertation without autoreferat"
    if dissertations == 0:
        return "autoreferat without dissertation"
    return f"ambiguous: {dissertations} dissertation(s), {autoreferats} autoreferat(s)"


def assign_roles(layers: Layers, doc_id: str) -> str:
    """Assign a role to every PDF of a bronze document and write silver/{doc_id}/roles.json.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        A log line with the number of files per role. DocumentRejected is raised unless there
        is exactly one dissertation and one autoreferat.
    """
    folder = layers.bronze / doc_id
    descriptions = bitstream_descriptions(load_json_if_exists(folder / "bitstreams.json") or [])
    pdfs = sorted(path for path in folder.iterdir() if path.suffix.lower() == ".pdf")
    files = [classify_file(path, descriptions.get(path.name, "")) for path in pdfs]
    for file in files:
        if file.conflict or file.error:
            logger.warning(
                "%s ! %s: role=%s by %s, votes=%s%s",
                doc_id,
                file.file,
                file.role,
                file.decided_by,
                file.votes,
                f", error={file.error}" if file.error else "",
            )
    counts = {role: sum(file.role == role for file in files) for role in ROLES}
    roles = DocumentRoles(doc_id=doc_id, counts=counts, files=files)
    summary = ", ".join(f"{role}={n}" for role, n in counts.items() if n)
    if reason := rejection_reason(counts):
        logger.info("%s: [%s]", doc_id, summary)
        raise DocumentRejected(reason, roles.model_dump())
    save_json(layers.silver / doc_id / "roles.json", roles)
    return f"ok [{summary}]"


def run_roles(root: Path) -> None:
    """Step 1: assign roles to the files of every bronze document. As the first step it rebuilds
    silver/ and quarantine/ from scratch; the later steps must be rerun after it.

    Args:
        root: Data root.
    """
    layers = Layers(root)
    if not layers.bronze.is_dir():
        raise FileNotFoundError(f"no bronze layer at {layers.bronze}")
    for folder in (layers.silver, layers.quarantine):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
    doc_ids = sorted(
        path.name
        for path in layers.bronze.iterdir()
        if path.is_dir() and not path.name.startswith("_")
    )
    run_step(layers, "roles", doc_ids, lambda doc_id: assign_roles(layers, doc_id))
