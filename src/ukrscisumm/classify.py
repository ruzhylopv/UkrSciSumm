import logging
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import polars as pl

from ukrscisumm.fetch import safe_name
from ukrscisumm.glyphs import fix_glyphs, is_broken
from ukrscisumm.models import DocumentRecord, DocumentRoles, FileRole, Receipt, RoleSignals
from ukrscisumm.pdf import page_count, pdftotext
from ukrscisumm.pipeline import (
    DOCUMENT_PREFIX,
    TEXT_ROLES,
    DocumentSkipped,
    Layers,
    document_id,
    run_step,
)
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json, load_json_if_exists, save_json
from ukrscisumm.text import squash, unspace

logger = logging.getLogger(__name__)

ROLES = ("dissertation", "autoreferat", "review", "other")
DECIDING_SIGNALS = ("title", "name", "desc", "repository")
READ_THREADS = 16
TEXT_PATTERNS = [
    (
        "review",
        re.compile(
            r"\b(відгук|відзив)\b\W+(\w+\W+){0,3}опонент|\bрецензі\w*\W+(\w+\W+){0,12}дисертац",
            re.I,
        ),
    ),
    (
        "other",
        re.compile(
            r"\bвисновок\W+(\w+\W+){0,3}кафедр|\bоблікова\W+картка|\bрішення\W+(\w+\W+){0,5}рад"
            r"|\bпротокол\b|\bстенограм",
            re.I,
        ),
    ),
    (
        "autoreferat",
        re.compile(
            r"\bавтореферат\b\W+дисертаці|^\W*\d*\W*загальна\W+характеристика\W+роботи", re.I
        ),
    ),
    ("dissertation", re.compile(r"кваліфікаційна\W+наукова\W+праця|\bдисертація\b", re.I)),
]
NAME_PATTERNS = [
    ("review", re.compile(r"відгук|відзив|рецензі|vidguk|vidhuk|retsenz|opponent|review", re.I)),
    (
        "other",
        re.compile(r"висновок\W*кафедр|облікова|рішення|rishennia|протокол|стенограм", re.I),
    ),
    (
        "autoreferat",
        re.compile(r"^aref|^ref[_\-. ]|^ar-|_a[kd]d(?![a-z])|автореф|autoref|avtoref", re.I),
    ),
    (
        "dissertation",
        re.compile(
            r"^dis[_\-. ]|(^|[_\-. ])diss|дисертац|диссер|dissert|dysertats|_[kd]d(?![a-z])", re.I
        ),
    ),
]
WORD = re.compile(r"[^\W\d_]+(?:[-'’ʼ][^\W\d_]+)*")


@dataclass(frozen=True)
class Holder:
    """One upload of a PDF: the item holding it and what the item says about it.

    Attributes:
        item: Bronze item id.
        file: File name in the item's bronze folder.
        sha256: SHA-256 of the file.
        description: dc.description of the bitstream, empty without one.
        authors: dc.contributor.author of the item, read only for files held by several items.
        fetched_at: When the item was fetched, ISO 8601.
        role_guess: Prefilter role_guess of the item when this is its only PDF, else None.
    """

    item: str
    file: str
    sha256: str
    description: str
    authors: tuple[str, ...]
    fetched_at: str
    role_guess: str | None


@dataclass(frozen=True)
class BronzeItem:
    """A fetched bronze item with what classification reads about it.

    Attributes:
        item: Bronze item id.
        receipt: Its receipt, listing every file with its SHA-256.
        descriptions: dc.description per file name, from bitstreams.json.
        role_guess: Prefilter role_guess of the item, None when the catalog lacks it.
    """

    item: str
    receipt: Receipt
    descriptions: dict[str, str]
    role_guess: str | None


def match_role(patterns: list[tuple[str, re.Pattern[str]]], text: str | None) -> str | None:
    """Find the first role whose pattern occurs in a text. Order matters: a review talks about
    «дисертацію», an autoreferat says «дисертації на здобуття», and the department's conclusion
    or the council's decision names the dissertation it is about.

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
    """Find the title page: the first page with real text, as one line with shifted Cyrillic
    glyphs repaired and letter-spacing undone.

    Args:
        path: PDF file.

    Returns:
        Text of the title page, None for a scan or a blank cover.
    """
    settings = load_settings().roles
    for page in pdftotext(path, is_layout=False, first_page=1, last_page=settings.title_pages):
        text = unspace(squash(fix_glyphs(page) if is_broken(page) else page))
        if len(text) >= settings.min_title_chars:
            return text
    return None


def read_signals(path: Path, description: str) -> RoleSignals:
    """Read the poppler signals of a PDF: page count and title page.

    Args:
        path: PDF file.
        description: dc.description of the bitstream.

    Returns:
        The signals, with the error when poppler cannot read the file.
    """
    pages, error, title = None, None, None
    try:
        pages = page_count(path)
        title = title_page(path)
    except RuntimeError as failure:
        error = repr(failure)
    return RoleSignals(
        file=path.name, description=description, pages=pages, title=title, error=error
    )


def decide_role(signals: RoleSignals) -> FileRole:
    """Assign a role to a PDF from its signals. The first deciding signal that answers wins, most
    reliable first: title page text, file name, bitstream description, and the item's role_guess
    as a last resort for its single PDF. The page count confirms a role but never decides it, and
    a PDF shorter than min_dissertation_pages is never a dissertation.

    Args:
        signals: Signals of the PDF as uploaded to its owner item.

    Returns:
        The role with every signal's vote.
    """
    description = signals.description
    votes = {
        "title": match_role(TEXT_PATTERNS, signals.title),
        "name": match_role(NAME_PATTERNS, Path(signals.file).stem),
        "desc": match_role(TEXT_PATTERNS, description) or match_role(NAME_PATTERNS, description),
        "repository": signals.role_guess if signals.role_guess in TEXT_ROLES else None,
        "pages": role_by_pages(signals.pages),
    }
    decided_by = next((signal for signal in DECIDING_SIGNALS if votes[signal]), None)
    role = (votes[decided_by] if decided_by else None) or "other"
    min_pages = load_settings().roles.min_dissertation_pages
    if role == "dissertation" and signals.pages is not None and signals.pages < min_pages:
        role, decided_by = "other", "pages"
    return FileRole(
        file=signals.file,
        pages=signals.pages,
        error=signals.error,
        role=role,
        decided_by=decided_by,
        votes=votes,
        conflict=len({vote for vote in votes.values() if vote}) > 1,
        has_text=signals.title is not None,
    )


def bitstream_descriptions(bitstreams: list[dict[str, Any]]) -> dict[str, str]:
    """Collect the dc.description of every bitstream from bitstreams.json.

    Args:
        bitstreams: Raw DSpace bitstream objects.

    Returns:
        Description per file name in the bronze folder, empty if there is none.
    """
    descriptions = {}
    for bitstream in bitstreams:
        values = (bitstream.get("metadata") or {}).get("dc.description") or []
        text = " ".join(value.get("value") or "" for value in values)
        descriptions[safe_name(bitstream["name"])] = text.strip()
    return descriptions


def read_bronze_item(layers: Layers, item: str) -> BronzeItem | None:
    """Read the receipt and bitstream descriptions of a bronze item.

    Args:
        layers: Data layers.
        item: Bronze item id.

    Returns:
        The item without its role_guess, None when it has no receipt (an unfinished fetch).
    """
    folder = layers.bronze / item
    receipt = load_json_if_exists(folder / "receipt.json")
    if receipt is None:
        return None
    bitstreams = load_json_if_exists(folder / "bitstreams.json") or []
    return BronzeItem(
        item=item,
        receipt=Receipt.model_validate(receipt),
        descriptions=bitstream_descriptions(bitstreams),
        role_guess=None,
    )


def read_bronze_items(layers: Layers) -> list[BronzeItem]:
    """Read every fetched bronze item, in threads since the reads wait on storage, and attach the
    prefilter role_guess joined on API root and item uuid.

    Args:
        layers: Data layers.

    Returns:
        Items sorted by id; folders starting with «_» and unfinished fetches are left out.
    """
    names = sorted(
        path.name
        for path in layers.bronze.iterdir()
        if path.is_dir() and not path.name.startswith("_")
    )
    with ThreadPoolExecutor(READ_THREADS) as executor:
        items = [item for item in executor.map(partial(read_bronze_item, layers), names) if item]
    logger.info("bronze: %d fetched items of %d folders", len(items), len(names))
    catalog_path = layers.prefilter / "catalog.parquet"
    if not catalog_path.exists():
        return items
    uuids = [item.receipt.item_uuid for item in items if item.receipt.item_uuid]
    guesses = (
        pl.scan_parquet(catalog_path)
        .select("api_root", "uuid", "role_guess")
        .filter(pl.col("uuid").is_in(uuids))
        .collect()
    )
    by_key = {(api_root, uuid): guess for api_root, uuid, guess in guesses.iter_rows()}
    return [
        BronzeItem(
            item=item.item,
            receipt=item.receipt,
            descriptions=item.descriptions,
            role_guess=by_key.get((item.receipt.api_base, item.receipt.item_uuid)),
        )
        for item in items
    ]


def is_pdf(name: str) -> bool:
    """Check whether a bronze file is a PDF by its extension.

    Args:
        name: File name.

    Returns:
        Whether it ends in .pdf, ignoring case.
    """
    return Path(name).suffix.lower() == ".pdf"


def read_authors(layers: Layers, item: str) -> tuple[str, ...]:
    """Read dc.contributor.author of a bronze item.

    Args:
        layers: Data layers.
        item: Bronze item id.

    Returns:
        Author names as the repository spells them.
    """
    metadata = load_json(layers.bronze / item / "item.json").get("metadata", {})
    values = metadata.get("dc.contributor.author") or []
    return tuple(value["value"] for value in values if value.get("value"))


def group_documents(layers: Layers, items: list[BronzeItem]) -> dict[str, list[Holder]]:
    """Group the PDFs of bronze by SHA-256 into documents. The authors of an item are read only
    when one of its PDFs sits in several items, since they decide the owner.

    Args:
        layers: Data layers.
        items: Fetched bronze items.

    Returns:
        Holders per document id, sorted by item id.
    """
    uploads: dict[str, list[tuple[BronzeItem, str, str]]] = defaultdict(list)
    for item in items:
        pdfs = [file for file in item.receipt.files if is_pdf(file.name)]
        for file in pdfs:
            uploads[file.sha256].append((item, file.name, file.sha256))
    single_pdf = {
        item.item for item in items if sum(is_pdf(file.name) for file in item.receipt.files) == 1
    }
    shared = sorted({item.item for held in uploads.values() if len(held) > 1 for item, *_ in held})
    authors = {item: read_authors(layers, item) for item in shared}
    return {
        document_id(sha256): [
            Holder(
                item=item.item,
                file=name,
                sha256=sha256,
                description=item.descriptions.get(name, ""),
                authors=authors.get(item.item, ()),
                fetched_at=item.receipt.fetched_at,
                role_guess=item.role_guess if item.item in single_pdf else None,
            )
            for item, name, sha256 in sorted(held, key=lambda upload: upload[0].item)
        ]
        for sha256, held in uploads.items()
    }


def name_parts(author: str) -> tuple[str, str]:
    """Split a repository author into the surname and the initials of the given name and
    patronymic: «Боснюк, Юлія Павлівна», «Боснюк Ю. П.».

    Args:
        author: Author name as the repository spells it.

    Returns:
        Surname and up to two initials, both casefolded; the initials are empty when absent.
    """
    author = squash(author)
    if "," in author:
        surname, rest = author.split(",", 1)
    else:
        surname, _, rest = author.partition(" ")
    initials = "".join(word[0] for word in WORD.findall(rest.casefold())[:2])
    return surname.strip().casefold(), initials


def author_on_title(title: str | None, author: str) -> bool:
    """Check whether a title page names an author: the surname as a word, with the given name and
    patronymic matching the initials in order right after it («Боснюк Оксана Павлівна») or right
    before it («О. П. Боснюк»).

    Args:
        title: Title page text, None without one.
        author: Author name as the repository spells it.

    Returns:
        Whether the title page names this author.
    """
    surname, initials = name_parts(author)
    if not title or not surname:
        return False
    words = WORD.findall(title.casefold())
    k = len(initials)
    for i, word in enumerate(words):
        before, after = words[max(0, i - k) : i], words[i + 1 : i + 1 + k]
        sides = ("".join(other[0] for other in side) for side in (before, after))
        if word == surname and initials in sides:
            return True
    return False


def resolve_owner(holders: list[Holder], title: str | None) -> tuple[Holder, str]:
    """Choose the item a document belongs to: the only holder, else the one whose author the
    title page names, else the earliest fetched; settle_owners revisits the last case.

    Args:
        holders: Every upload of the document.
        title: Title page text, None without one.

    Returns:
        The owner's upload and how it was chosen: only, author or fetched_at.
    """
    if len(holders) == 1:
        return holders[0], "only"
    agreeing = [
        holder
        for holder in holders
        if any(author_on_title(title, author) for author in holder.authors)
    ]
    if len(agreeing) == 1:
        return agreeing[0], "author"
    return min(agreeing or holders, key=lambda holder: (holder.fetched_at, holder.item)), (
        "fetched_at"
    )


def build_record(
    holders: list[Holder],
    owner: Holder,
    owned_by: str,
    pages: int | None,
    title: str | None,
    error: str | None,
) -> DocumentRecord:
    """Decide the role of a document as uploaded to its owner and build its record.

    Args:
        holders: Every upload of the document.
        owner: The owner's upload, whose file name, description and role_guess vote.
        owned_by: How the owner was chosen.
        pages: Page count.
        title: Title page text.
        error: Why the PDF could not be read.

    Returns:
        The record for document.json.
    """
    decision = decide_role(
        RoleSignals(
            file=owner.file,
            description=owner.description,
            pages=pages,
            title=title,
            error=error,
            role_guess=owner.role_guess,
        )
    )
    return DocumentRecord(
        doc_id=document_id(owner.sha256),
        sha256=owner.sha256,
        owner=owner.item,
        also_in=[holder.item for holder in holders if holder.item != owner.item],
        owned_by=owned_by,
        file=owner.file,
        pages=pages,
        error=error,
        title_page=title,
        role=decision.role,
        decided_by=decision.decided_by,
        votes=decision.votes,
        conflict=decision.conflict,
    )


def classify_document(layers: Layers, documents: dict[str, list[Holder]], doc_id: str) -> str:
    """Read one PDF once, choose its owner, decide its role and write
    silver/documents/{doc_id}/document.json.

    Args:
        layers: Data layers.
        documents: Holders per document id.
        doc_id: Document id.

    Returns:
        A log line with the role and the owner. DocumentSkipped is raised for a review or another
        file, which keeps its document.json but goes no further.
    """
    holders = documents[doc_id]
    first = holders[0]
    signals = read_signals(layers.bronze / first.item / first.file, first.description)
    owner, owned_by = resolve_owner(holders, signals.title)
    record = build_record(holders, owner, owned_by, signals.pages, signals.title, signals.error)
    save_json(layers.documents / doc_id / "document.json", record)
    if record.conflict or record.error:
        logger.warning(
            "%s ! %s/%s: role=%s by %s, votes=%s%s",
            doc_id,
            record.owner,
            record.file,
            record.role,
            record.decided_by,
            record.votes,
            f", error={record.error}" if record.error else "",
        )
    if record.role not in TEXT_ROLES:
        raise DocumentSkipped(record.role)
    also_in = (
        f" (also in {', '.join(record.also_in)}, owner by {owned_by})" if record.also_in else ""
    )
    return f"{record.role} by {record.decided_by}: {record.owner}/{record.file}{also_in}"


def load_records(layers: Layers, doc_ids: list[str]) -> dict[str, DocumentRecord]:
    """Read the document.json of documents.

    Args:
        layers: Data layers.
        doc_ids: Document ids.

    Returns:
        Record per document id, documents without document.json left out.
    """
    records = {}
    for doc_id in doc_ids:
        data = load_json_if_exists(layers.documents / doc_id / "document.json")
        if data:
            records[doc_id] = DocumentRecord.model_validate(data)
    return records


def drop_stale_records(layers: Layers, documents: dict[str, list[Holder]]) -> list[str]:
    """Remove the document.json of documents whose holders changed since it was written, such as
    a PDF that a later fetch found in one more item, so classification runs on them again.

    Args:
        layers: Data layers.
        documents: Holders per document id.

    Returns:
        Ids of the dropped documents.
    """
    stale = [
        doc_id
        for doc_id, record in load_records(layers, sorted(documents)).items()
        if {record.owner, *record.also_in} != {holder.item for holder in documents[doc_id]}
    ]
    for doc_id in stale:
        (layers.documents / doc_id / "document.json").unlink()
    if stale:
        logger.info("classify: %d documents whose holders changed are classified again", len(stale))
    return stale


def settle_owners(
    records: dict[str, DocumentRecord], documents: dict[str, list[Holder]]
) -> list[DocumentRecord]:
    """Revisit the shared documents whose title page named no holder's author: when exactly one
    holder would then own one dissertation and one autoreferat, it becomes the owner.

    Args:
        records: Record per document id.
        documents: Holders per document id.

    Returns:
        The records whose owner changed, rebuilt with owned_by role_counts.
    """
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records.values():
        counts[record.owner][record.role] += 1
    changed = []
    for record in records.values():
        if record.owned_by != "fetched_at":
            continue
        options = []
        for holder in documents[record.doc_id]:
            candidate = build_record(
                documents[record.doc_id],
                holder,
                "role_counts",
                record.pages,
                record.title_page,
                record.error,
            )
            roles = counts[holder.item].copy()
            if holder.item == record.owner:
                roles[record.role] -= 1
            roles[candidate.role] += 1
            if roles["dissertation"] == 1 and roles["autoreferat"] == 1:
                options.append(candidate)
        if len(options) == 1 and options[0].owner != record.owner:
            counts[record.owner][record.role] -= 1
            counts[options[0].owner][options[0].role] += 1
            changed.append(options[0])
    return changed


def write_item_roles(
    layers: Layers, items: list[BronzeItem], records: dict[str, DocumentRecord]
) -> None:
    """Rebuild the item-based silver read by steps 3 to 5 until they work per document: every
    item folder and item quarantine file goes, and items owning exactly one dissertation and one
    autoreferat get silver/{item}/roles.json with their document ids. Every item's role counts
    are logged and recorded in
    silver/_stages/roles.json for the funnel; no item is quarantined for lack of a partner.

    Args:
        layers: Data layers.
        items: Fetched bronze items.
        records: Record per document id.
    """
    layers.silver.mkdir(parents=True, exist_ok=True)
    for path in layers.silver.iterdir():
        if path.is_dir() and not path.name.startswith("_") and path != layers.documents:
            shutil.rmtree(path)
    for path in layers.quarantine.glob("*.json"):
        if not path.name.startswith(DOCUMENT_PREFIX):
            path.unlink()
    owned: dict[str, list[DocumentRecord]] = defaultdict(list)
    for record in records.values():
        owned[record.owner].append(record)
    outcomes = []
    for item in items:
        files = [
            FileRole(
                file=record.file,
                pages=record.pages,
                error=record.error,
                role=record.role,
                decided_by=record.decided_by,
                votes=record.votes,
                conflict=record.conflict,
                has_text=record.title_page is not None,
            )
            for record in sorted(owned[item.item], key=lambda record: record.file)
        ]
        counts = {role: sum(file.role == role for file in files) for role in ROLES}
        summary = ", ".join(f"{role}={n}" for role, n in counts.items() if n) or "no owned PDF"
        logger.info("%s: [%s]", item.item, summary)
        if counts["dissertation"] == 1 and counts["autoreferat"] == 1:
            documents = {
                record.role: record.doc_id
                for record in owned[item.item]
                if record.role in TEXT_ROLES
            }
            roles = DocumentRoles(doc_id=item.item, counts=counts, files=files, documents=documents)
            save_json(layers.silver / item.item / "roles.json", roles)
            outcomes.append({"doc_id": item.item, "status": "ok", "reason": None})
        else:
            outcomes.append({"doc_id": item.item, "status": "skipped", "reason": summary})
    save_json(layers.stages / "roles.json", outcomes)
    logger.info(
        "roles: %d of %d items hold one pair",
        Counter(o["status"] for o in outcomes)["ok"],
        len(items),
    )


def write_file_catalog(
    layers: Layers, items: list[BronzeItem], records: dict[str, DocumentRecord]
) -> pl.DataFrame:
    """Write silver/_catalog.parquet, one row per bronze file, so every file is accounted for: a
    PDF with its document, a .doc or a video with its format only, and an item without files
    as one row of format none.

    Args:
        layers: Data layers.
        items: Fetched bronze items.
        records: Record per document id.

    Returns:
        The catalog.
    """
    rows = []
    for item in items:
        receipt = item.receipt
        base = {
            "item": item.item,
            "repository": urlparse(receipt.api_base).netloc,
            "api_base": receipt.api_base,
            "item_uuid": receipt.item_uuid,
            "role_guess": item.role_guess,
        }
        if not receipt.files:
            rows.append({**base, "format": "none"})
        for file in receipt.files:
            row: dict[str, Any] = {
                **base,
                "file": file.name,
                "format": Path(file.name).suffix.lower().lstrip(".") or "unknown",
                "bytes": file.bytes,
                "sha256": file.sha256,
            }
            record = records.get(document_id(file.sha256)) if is_pdf(file.name) else None
            if record:
                row |= {
                    "doc_id": record.doc_id,
                    "owner": record.owner,
                    "is_owner": record.owner == item.item,
                    "also_in": [
                        other for other in (record.owner, *record.also_in) if other != item.item
                    ],
                    "role": record.role,
                    "decided_by": record.decided_by,
                    "conflict": record.conflict,
                    "pages": record.pages,
                }
            rows.append(row)
    schema = {
        "item": pl.String,
        "repository": pl.String,
        "api_base": pl.String,
        "item_uuid": pl.String,
        "role_guess": pl.String,
        "file": pl.String,
        "format": pl.String,
        "bytes": pl.Int64,
        "sha256": pl.String,
        "doc_id": pl.String,
        "owner": pl.String,
        "is_owner": pl.Boolean,
        "also_in": pl.List(pl.String),
        "role": pl.String,
        "decided_by": pl.String,
        "conflict": pl.Boolean,
        "pages": pl.Int64,
    }
    catalog = pl.DataFrame([{key: row.get(key) for key in schema} for row in rows], schema=schema)
    layers.silver.mkdir(parents=True, exist_ok=True)
    catalog.write_parquet(layers.silver / "_catalog.parquet")
    return catalog


def run_classify(root: Path, should_refresh: bool = False) -> None:
    """Silver step 1: group every bronze PDF into documents by SHA-256, choose each document's
    owner, classify it and write silver/documents/{doc_id}/document.json, then the file catalog
    and the item-based roles.json. Documents already classified are skipped unless
    should_refresh is set; silver/ and quarantine/ are not wiped.

    Args:
        root: Data root.
        should_refresh: Whether to classify documents that already have a document.json.
    """
    layers = Layers(root)
    if not layers.bronze.is_dir():
        raise FileNotFoundError(f"no bronze layer at {layers.bronze}")
    items = read_bronze_items(layers)
    documents = group_documents(layers, items)
    drop_stale_records(layers, documents)
    outcomes = run_step(
        layers,
        "classify",
        sorted(documents),
        partial(classify_document, layers, documents),
        output=lambda doc_id: layers.documents / doc_id / "document.json",
        should_refresh=should_refresh,
        workers=load_settings().pipeline.workers,
    )
    records = load_records(layers, sorted(documents))
    changed = settle_owners(records, documents)
    for record in changed:
        logger.info("%s: owner %s by role counts", record.doc_id, record.owner)
        save_json(layers.documents / record.doc_id / "document.json", record)
        records[record.doc_id] = record
    if changed:
        roles = {record.doc_id: record.role for record in changed}
        for outcome in outcomes:
            if (role := roles.get(outcome["doc_id"])) is not None:
                is_text = role in TEXT_ROLES
                outcome |= {
                    "status": "ok" if is_text else "skipped",
                    "reason": None if is_text else role,
                }
        save_json(layers.stages / "classify.json", outcomes)
    write_file_catalog(layers, items, records)
    write_item_roles(layers, items, records)
