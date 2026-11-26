import json
import re
from collections.abc import Collection
from functools import cache, partial
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ukrscisumm.degrees import field_for_code, parse_council, parse_degree
from ukrscisumm.keys import author_key, fold_word, title_key, udc_key
from ukrscisumm.models import (
    DocumentMeta,
    DocumentRecord,
    MatchKeys,
    MetaConflict,
    MetaField,
    Receipt,
)
from ukrscisumm.pipeline import Layers, extracted_docs, run_step, update_diagnostics
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json, load_json_if_exists, read_pages, save_json
from ukrscisumm.text import MONTHS, has_cyrillic, is_ukrainian, squash, strip_name

SPECIALTY_OLD = re.compile(r"(\d{2}\.\d{2}\.\d{2})")
SPECIALTY_NEW = re.compile(r"(?:спеціальн\w*|^)\s*[:–—-]?\s*(\d{3})\b", re.I | re.M)
CITATION_SPECIALTY = re.compile(
    r"спеціальн\w*\s+(\d{2}\.\d{2}\.\d{2}|\d{3})\s*(.*?)(?=\s*[/(]|\s+[–-]\s+Харків|$)", re.I
)
CITATION_YEAR = re.compile(r"\b((?:19|20)\d{2})\.?\s*(?:[-–]\s*\d+\s*с\.?)?\s*$")
REPOSITORY_FIELDS = (
    "title",
    "title_en",
    "author",
    "keywords",
    "subject_categories",
    "language",
    "institution",
    "source_url",
)
BOTH_ROLES_FIELDS = (
    "specialty_code",
    "specialty_name",
    "author_full",
    "degree_level",
    "degree_field",
    "year_title_page",
    "title_pdf",
    "supervisor",
    "udc",
)
AUTOREFERAT_FIELDS = ("defense_date", "defense_year_line", "council", "done_at")
ROLE_FIELDS = {
    "dissertation": BOTH_ROLES_FIELDS,
    "autoreferat": BOTH_ROLES_FIELDS + AUTOREFERAT_FIELDS,
}
REQUIRED = {
    "dissertation": ("title", "author", "specialty_code", "degree_level", "defense_year", "field"),
    "autoreferat": (
        "title",
        "author",
        "specialty_code",
        "degree_level",
        "council",
        "defense_year",
        "field",
    ),
}
SUBJECT_CATEGORIES = "Research Subject Categories"
NAME_WORD = r"[А-ЯІЇЄҐ][А-ЯІЇЄҐа-яіїєґ'’ʼ-]+"
PATRONYMIC = r"[А-ЯІЇЄҐ][А-ЯІЇЄҐа-яіїєґ'’ʼ-]*(?:ович|евич|йович|ьович|івна|ївна|овна|евна|ична|ич)"
INITIALS = r"[А-ЯІЇЄҐ]\.\s?[А-ЯІЇЄҐ]\."
SUPERVISOR_MARK = re.compile(r"Науков\w+\s+(?:керівник|консультант)\w*", re.I)
SUPERVISOR_NAME = re.compile(
    rf"(?:{NAME_WORD}\s+{NAME_WORD}\s+(?:{PATRONYMIC})\b|{NAME_WORD}\s+{INITIALS}|"
    rf"{INITIALS}\s+{NAME_WORD})",
    re.I,
)
SUPERVISOR_WINDOW = 300
UDC_LINE = re.compile(r"УДК\s*(.*)")
SPACED_UDC = re.compile(r"^У\s?Д\s?К\b")
UDC_CHARS = re.compile(r"[\d.:()+/=\-–\"“”’ʼ']+")
AUTHOR_LINE = re.compile(rf"{NAME_WORD}(?:\s+{NAME_WORD}){{1,2}}")
TITLE_SKIP = re.compile(r"^\s*(дисертація|автореферат|на\s+тему|рукопис)\W*$", re.I)
TITLE_STOP = re.compile(
    r"^\s*(спеціальн|подається|на\s+здобуття|дисертації\s|на\s+правах|кваліфікаційна|"
    r"науков\w+\s+(керівник|консультант)|\d{2}\.\d{2}\.\d{2}|\d{2,3}\s*[–—-]|галузь\s+знань|"
    r"(дисертація|автореферат)\s+\S|захист\s|робот[ауи]\s+викона)",
    re.I,
)
MIN_TITLE_CHARS = 10
MAX_TITLE_CHARS = 400


def meta_field(value: Any, provenance: str, source: str) -> MetaField | None:
    """Wrap a metadata value with where it came from.

    Args:
        value: The value.
        provenance: repository, pdf or derived.
        source: Exact source.

    Returns:
        The field, None for an empty value.
    """
    if value in (None, "", []):
        return None
    return MetaField(value=value, provenance=provenance, source=source)


def dublin_core(item: dict[str, Any], key: str) -> list[str]:
    """Read the non-empty values of a metadata field from a raw DSpace item.

    Args:
        item: Raw item.json.
        key: Field name, e.g. dc.title.

    Returns:
        Stripped values.
    """
    values = item.get("metadata", {}).get(key, [])
    return [value["value"].strip() for value in values if (value.get("value") or "").strip()]


def first(values: list[str]) -> str | None:
    """Take the first value of a list.

    Args:
        values: Values.

    Returns:
        The first one, None for an empty list.
    """
    return values[0] if values else None


def from_repository(
    item: dict[str, Any], collection_name: str, collection_path: str
) -> dict[str, MetaField | None]:
    """Collect metadata from the repository: item.json fields, the degree, specialty and year in
    dc.identifier.citation, and the council in the collection path, which holds the council
    often only in a community above the collection, e.g.
    «Дисертації > Дисертації, прийняті до захисту > Спеціалізована вчена рада Д 41.086.04».

    Args:
        item: Raw item.json of the owner item.
        collection_name: Name of the owning collection, empty without one.
        collection_path: Community and collection names joined by «>», empty without one.

    Returns:
        Field per name, None where the repository has no value.
    """
    fields: dict[str, MetaField | None] = {}

    def put(name: str, value: Any, source: str) -> None:
        fields[name] = meta_field(value, "repository", source)

    title = first(dublin_core(item, "dc.title"))
    put("title", title and title.rstrip(". "), "dc.title")
    english = first([t for t in dublin_core(item, "dc.title.alternative") if not has_cyrillic(t)])
    put("title_en", english and english.rstrip(". "), "dc.title.alternative")
    authors = dublin_core(item, "dc.contributor.author")
    put(
        "author", first([a for a in authors if is_ukrainian(a)] or authors), "dc.contributor.author"
    )
    subjects = dublin_core(item, "dc.subject")
    put("keywords", [s for s in subjects if not s.startswith(SUBJECT_CATEGORIES)], "dc.subject")
    categories = [s.split("::", 1)[1] for s in subjects if s.startswith(f"{SUBJECT_CATEGORIES}::")]
    put("subject_categories", categories, "dc.subject")
    put("language", first(dublin_core(item, "dc.language.iso")), "dc.language.iso")
    publisher = first(dublin_core(item, "dc.publisher"))
    put("institution", publisher and re.sub(r"^Харків\s*:\s*", "", publisher), "dc.publisher")
    put("source_url", first(dublin_core(item, "dc.identifier.uri")), "dc.identifier.uri")
    issued = first(dublin_core(item, "dc.date.issued")) or ""
    put("year_issued", int(issued[:4]) if re.match(r"\d{4}", issued) else None, "dc.date.issued")

    citation = squash(first(dublin_core(item, "dc.identifier.citation")) or "")
    level, degree_field = parse_degree(citation)
    put("degree_level", level, "dc.identifier.citation")
    put("degree_field", degree_field, "dc.identifier.citation")
    if match := CITATION_SPECIALTY.search(citation):
        put("specialty_code", match.group(1), "dc.identifier.citation")
        put("specialty_name", strip_name(match.group(2)) or None, "dc.identifier.citation")
    year = CITATION_YEAR.search(citation)
    put("year_citation", int(year.group(1)) if year else None, "dc.identifier.citation")

    put("collection_path", squash(collection_path) or None, "harvested collections.json path")
    put(
        "council",
        parse_council(squash(collection_path)) or parse_council(squash(collection_name)),
        "harvested collections.json path",
    )
    council_field = re.search(r"\(([^)]+)\)", squash(collection_name))
    put(
        "council_field",
        council_field.group(1).lower() if council_field else None,
        "collection.json name",
    )
    return fields


@cache
def harvested_collections(path: Path) -> dict[str, Any]:
    """Read the harvested collections.json of a repository once per process.

    Args:
        path: bronze/_metadata/{netloc}/collections.json.

    Returns:
        Collection uuid to {"handle", "name", "path"}, empty when the repository was not harvested.
    """
    return load_json_if_exists(path) or {}


def read_collection(layers: Layers, owner: str) -> tuple[str, str]:
    """Find the name and the full path of the collection an item belongs to: the uuid comes from
    the item's bronze collection.json and the path from the harvest of its repository.

    Args:
        layers: Data layers.
        owner: Bronze item id.

    Returns:
        Collection name and path, empty strings without a collection or a harvest.
    """
    folder = layers.bronze / owner
    collection = load_json_if_exists(folder / "collection.json") or {}
    receipt = Receipt.model_validate(load_json(folder / "receipt.json"))
    harvested = harvested_collections(
        layers.metadata / urlparse(receipt.api_base).netloc / "collections.json"
    )
    known = harvested.get(collection.get("uuid"), {})
    return known.get("name") or collection.get("name") or "", known.get("path") or ""


def specialty_on(text: str) -> tuple[str | None, str | None]:
    """Find the specialty on a title page: «01.04.07 – фізика…» or «спеціальність 091 Біологія».

    Args:
        text: Page text with its lines.

    Returns:
        Code and name, (None, None) if absent.
    """
    for line in text.split("\n"):
        match = SPECIALTY_OLD.search(line)
        if match and not re.search(r"УДК|\d{2}\.\d{2}\.\d{4}", line):
            return match.group(1), strip_name(line[match.end() :])
        match = SPECIALTY_NEW.search(line)
        if match and re.match(r"\s*[–—-]?\s*[«\"“]?[А-ЯІЇЄҐ]", line[match.end() :]):
            return match.group(1), strip_name(line[match.end() :])
    return None, None


def defense_on(text: str) -> tuple[str | None, int | None]:
    """Find the defense date in «Захист відбудеться 1 лютого 2018 р. о 14 годині».

    Args:
        text: Page text on one line.

    Returns:
        ISO date (None without a day and month) and year, (None, None) if absent.
    """
    match = re.search(
        r"Захист(?:\s+дисертації)?\s+відбудеться\s+(.{0,80}?)\s+(?:о|об)\s+[\d_]", text
    )
    if not match:
        return None, None
    when = match.group(1)
    year_match = re.search(r"\b((?:19|20)\d{2})\b", when)
    day = re.search(r"(\d{1,2})\s*[»”\"“]?\s*(" + "|".join(MONTHS) + r")", when)
    year = int(year_match.group(1)) if year_match else None
    date = f"{year}-{MONTHS[day.group(2)]:02d}-{int(day.group(1)):02d}" if day and year else None
    return date, year


def done_at_on(text: str) -> str | None:
    """Find where the work was done: «Роботу виконано на кафедрі…».

    Args:
        text: Page text on one line.

    Returns:
        The place, at most 400 characters, None if absent.
    """
    match = re.search(
        r"Робот[ау]\s+викона\w*\s+(.+?)(?=\s+Науков\w+\s+(?:керівник|консультант)|\s+Офіційн|$)",
        text,
    )
    return strip_name(match.group(1))[:400] if match else None


def page_lines(text: str) -> list[str]:
    """Split a title page into stripped non-empty lines, with a letter-spaced «У Д К» repaired.

    Args:
        text: Page text with its lines.

    Returns:
        The lines in order.
    """
    return [SPACED_UDC.sub("УДК", line.strip()) for line in text.split("\n") if line.strip()]


def author_line_index(lines: list[str], surname: str | None) -> int | None:
    """Find the line of a title page that holds the author's name: a line of two or three words
    starting with the repository surname (Russian and Ukrainian spellings are equal), else the
    line above «УДК» when it ends in a patronymic.

    Args:
        lines: Non-empty lines of the page.
        surname: Surname from the repository, None without one.

    Returns:
        The line index, None if absent.
    """
    if surname:
        for i, line in enumerate(lines):
            words = line.split()
            if (
                2 <= len(words) <= 4
                and fold_word(words[0].strip(",")) == fold_word(surname)
                and all(re.fullmatch(r"[\w'’ʼ.,-]+", word) for word in words)
            ):
                return i
    udc_at = next((i for i, line in enumerate(lines) if line.startswith("УДК")), None)
    if udc_at:
        candidate = squash(lines[udc_at - 1])
        if AUTHOR_LINE.fullmatch(candidate) and re.search(PATRONYMIC + r"$", candidate, re.I):
            return udc_at - 1
    return None


def full_name_on(text: str, surname: str | None) -> str | None:
    """Find the author's full name on a title page.

    Args:
        text: Page text with its lines.
        surname: Surname from the repository.

    Returns:
        The full name with capitalized words, None if absent.
    """
    lines = page_lines(text)
    i = author_line_index(lines, surname)
    if i is None or len(lines[i].split()) != 3:
        return None
    words = lines[i].split()
    return " ".join(word.capitalize() if word.isupper() else word for word in words)


def title_on(text: str, surname: str | None) -> str | None:
    """Find the work title on a title page: the lines after the author and the «УДК» line, up to
    the specialty or «Дисертація на здобуття…» / «Автореферат дисертації…». A lone «ДИСЕРТАЦІЯ»
    or «На тему:» before the title is skipped.

    Args:
        text: Page text with its lines.
        surname: Surname from the repository.

    Returns:
        The title on one line without surrounding quotes, None if not found.
    """
    lines = page_lines(text)
    author_at = author_line_index(lines, surname)
    anchors = [i for i, line in enumerate(lines) if line.startswith("УДК")]
    if author_at is not None:
        anchors.append(author_at)
    if not anchors:
        return None
    title: list[str] = []
    for line in lines[max(anchors) + 1 :]:
        if TITLE_STOP.match(line) or (title and TITLE_SKIP.match(line)):
            break
        if not TITLE_SKIP.match(line):
            title.append(line)
    joined = strip_name(squash(" ".join(title)))
    return joined if MIN_TITLE_CHARS <= len(joined) <= MAX_TITLE_CHARS else None


def supervisor_on(text: str) -> str | None:
    """Find the scientific supervisor: the first name after «Науковий керівник» or «Науковий
    консультант», written in full or with initials.

    Args:
        text: Page text on one line.

    Returns:
        The name with capitalized words, None if absent.
    """
    mark = SUPERVISOR_MARK.search(text)
    if not mark:
        return None
    window = text[mark.end() : mark.end() + SUPERVISOR_WINDOW]
    name = SUPERVISOR_NAME.search(window)
    if not name:
        return None
    return " ".join(
        w.capitalize() if w.isupper() and len(w) > 2 else w for w in name.group(0).split()
    )


def udc_on(text: str) -> str | None:
    """Find the UDC code: «УДК 546.302 - 386 + 547.77» -> «546.302-386+547.77».

    Args:
        text: Page text with its lines.

    Returns:
        The code without spaces, None if absent.
    """
    for line in page_lines(text):
        if match := UDC_LINE.match(line):
            code = "".join(UDC_CHARS.findall(match.group(1).replace(" ", "")))
            if re.search(r"\d", code):
                return code.strip(".:-")
    return None


def title_year_on(text: str) -> int | None:
    """Find the year at the bottom of a title page, «Харків – 2018».

    Args:
        text: Page text with its lines.

    Returns:
        The year, None if absent.
    """
    lines = [line for line in text.split("\n") if line.strip()]
    match = re.search(r"[–—-]?\s*((?:19|20)\d{2})\s*(?:р\.?)?\s*$", lines[-1]) if lines else None
    return int(match.group(1)) if match else None


def from_pdf(
    layers: Layers, record: DocumentRecord, surname: str | None
) -> dict[str, list[MetaField]]:
    """Collect metadata from the document's own title pages, page by page. A role reads only the
    fields it can state: the council, defense date and place of work are on autoreferat title
    pages only, the title, supervisor and UDC on both.

    Args:
        layers: Data layers.
        record: The document.
        surname: Author's surname from the repository, to find the author's line.

    Returns:
        Every hit per field in reading order; the first one wins, the rest show conflicts.
    """
    fields = ROLE_FIELDS[record.role]
    found: dict[str, list[MetaField | None]] = {key: [] for key in fields}
    title_pages = load_settings().meta.title_pages
    pages = read_pages(layers.documents / record.doc_id / "clean.jsonl", title_pages)
    for page in pages:
        text, flat, source = page["text"], squash(page["text"]), f"{record.role} p.{page['page']}"
        values: dict[str, Any] = {}
        code, name = specialty_on(text)
        values["specialty_code"] = code
        values["specialty_name"] = name or None if code else None
        values["author_full"] = full_name_on(text, surname)
        values["degree_level"], values["degree_field"] = parse_degree(flat, r"ступеня\s+")
        values["title_pdf"] = title_on(text, surname)
        values["supervisor"] = supervisor_on(flat)
        values["udc"] = udc_on(text)
        if page is pages[0]:
            values["year_title_page"] = title_year_on(text)
        if record.role == "autoreferat":
            values["defense_date"], values["defense_year_line"] = defense_on(flat)
            values["council"] = parse_council(flat, r"спеціалізованої\s+вченої\s+ради\s+")
            values["done_at"] = done_at_on(flat)
        for key in fields:
            found[key].append(meta_field(values.get(key), "pdf", source))
    return {key: [value for value in values if value] for key, values in found.items()}


def comparable(value: Any) -> str:
    """Normalize a value to compare candidates: squashed, lowercase, without «».

    Args:
        value: A field value.

    Returns:
        A JSON string of the normalized value.
    """
    if isinstance(value, str):
        value = squash(value).lower().replace("«", "").replace("»", "")
    return json.dumps(value, ensure_ascii=False)


def pick(
    name: str, candidates: list[MetaField | None], conflicts: list[MetaConflict]
) -> MetaField | None:
    """Choose the first non-empty candidate; disagreeing candidates are recorded, not dropped.

    Args:
        name: Field name.
        candidates: Candidates in priority order.
        conflicts: Collects the fields whose candidates disagree.

    Returns:
        The chosen field, None without candidates.
    """
    present = [candidate for candidate in candidates if candidate]
    if len({comparable(candidate.value) for candidate in present}) > 1:
        conflicts.append(MetaConflict(field=name, candidates=present))
    return present[0] if present else None


def as_year(field: MetaField | None) -> MetaField | None:
    """Reduce a date field to its year.

    Args:
        field: A year or an ISO date.

    Returns:
        The field with an integer year.
    """
    if field is None or not isinstance(field.value, str):
        return field
    return field.model_copy(update={"value": int(field.value[:4])})


def text_value(field: MetaField | None) -> str | None:
    """Read the value of a text field.

    Args:
        field: A field or None.

    Returns:
        Its value, None for a missing field.
    """
    return str(field.value) if field else None


def build_meta(layers: Layers, record: DocumentRecord) -> DocumentMeta:
    """Merge the repository and title page metadata of a document into the content of meta.json.

    Sources disagree at times (dc.date.issued 2017 vs a defense on 1 February 2018); one value
    is still chosen by a fixed priority and all candidates go to "conflicts". The title page
    states the specialty exactly, while the citation was typed in by hand later, so the PDF
    wins for the specialty. The defense year comes from the defense date, else the year on the
    defense line, else the title page, else the repository.

    Args:
        layers: Data layers.
        record: The document; its owner item supplies the repository fields.

    Returns:
        The metadata with its match keys and conflicts.
    """
    item = load_json(layers.bronze / record.owner / "item.json")
    collection_name, collection_path = read_collection(layers, record.owner)
    repository = from_repository(item, collection_name, collection_path)
    author = repository["author"]
    surname = str(author.value).split(",")[0].strip() or None if author else None
    pdf = from_pdf(layers, record, surname)
    conflicts: list[MetaConflict] = []
    chosen: dict[str, MetaField | None] = {key: repository[key] for key in REPOSITORY_FIELDS}
    chosen["collection_path"] = repository["collection_path"]

    def choose(name: str, *candidates: MetaField | None) -> None:
        chosen[name] = pick(name, list(candidates), conflicts)

    for name in ("author_full", "title_pdf", "supervisor", "udc"):
        choose(name, *pdf[name][:1])
    choose("specialty_code", *pdf["specialty_code"][:1], repository.get("specialty_code"))
    choose("specialty_name", *pdf["specialty_name"][:1], repository.get("specialty_name"))
    choose("degree_level", repository.get("degree_level"), *pdf["degree_level"][:1])
    choose(
        "degree_field",
        repository.get("degree_field"),
        *pdf["degree_field"][:1],
        repository["council_field"],
    )
    choose("council", repository["council"], *pdf.get("council", [])[:1])
    choose("defense_date", *pdf.get("defense_date", [])[:1])
    choose("done_at", *pdf.get("done_at", [])[:1])

    code = chosen["specialty_code"].value if chosen["specialty_code"] else None
    branch, how = field_for_code(str(code) if code else None)
    chosen["field"] = meta_field(branch, "derived", how or "")

    years = [
        *(pdf.get("defense_date", [])[:1] or pdf.get("defense_year_line", [])[:1]),
        *pdf["year_title_page"],
        repository["year_citation"],
        repository["year_issued"],
    ]
    year = pick("year", [as_year(candidate) for candidate in years], conflicts)
    chosen["defense_year"] = (
        meta_field(year.value, "derived", f"{year.provenance}: {year.source}") if year else None
    )
    repository_author = author_key(text_value(repository["author"]))
    pdf_author = author_key(text_value(chosen["author_full"]))
    repository_title = title_key(text_value(repository["title"]))
    pdf_title = title_key(text_value(chosen["title_pdf"]))
    udc = text_value(chosen["udc"])
    keys = MatchKeys(
        author_key=pdf_author or repository_author,
        author_key_repository=repository_author,
        author_key_pdf=pdf_author,
        title_key=pdf_title or repository_title,
        title_key_repository=repository_title,
        title_key_pdf=pdf_title,
        supervisor_key=author_key(text_value(chosen["supervisor"])),
        udc=udc,
        udc_key=udc_key(udc),
    )
    return DocumentMeta(
        doc_id=record.doc_id,
        role=record.role,
        owner=record.owner,
        keys=keys,
        conflicts=conflicts,
        **{name: chosen.get(name) for name in DocumentMeta.model_fields if name in chosen},
    )


def collect_meta(layers: Layers, doc_id: str) -> str:
    """Write silver/documents/{doc_id}/meta.json and list missing fields in diagnostics.json;
    nothing is quarantined here.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        A log line with the author key, the missing fields and the conflicts.
    """
    record = DocumentRecord.model_validate(load_json(layers.documents / doc_id / "document.json"))
    meta = build_meta(layers, record)
    save_json(layers.documents / doc_id / "meta.json", meta)
    missing = [key for key in REQUIRED[record.role] if not getattr(meta, key)]
    update_diagnostics(
        layers, doc_id, "meta", {"missing": missing, "conflicts": len(meta.conflicts)}
    )
    conflicts = [
        f"\n  conflict {conflict.field}: "
        + " vs ".join(
            f"{candidate.value!r} ({candidate.source})" for candidate in conflict.candidates
        )
        for conflict in meta.conflicts
    ]
    return (
        f"{record.role} {meta.keys.author_key}"
        + (f"  missing={missing}" if missing else "")
        + "".join(conflicts)
    )


def run_meta(
    root: Path, should_refresh: bool = False, doc_ids: Collection[str] | None = None
) -> None:
    """Step 3: collect the metadata of every document with a text into meta.json; documents with
    a meta.json are skipped unless should_refresh is set.

    Args:
        root: Data root.
        should_refresh: Whether to collect documents again after the code changed.
        doc_ids: Documents to work on, such as those of one batch; all of silver when None.
    """
    layers = Layers(root)
    run_step(
        layers,
        "meta",
        extracted_docs(layers, "meta", doc_ids),
        partial(collect_meta, layers),
        output=lambda doc_id: layers.documents / doc_id / "meta.json",
        should_refresh=should_refresh,
        workers=load_settings().pipeline.workers,
    )
