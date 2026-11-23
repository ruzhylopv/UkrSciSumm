import json
import re
from pathlib import Path
from typing import Any

from ukrscisumm.degrees import field_for_code, parse_council, parse_degree
from ukrscisumm.models import MetaField
from ukrscisumm.pipeline import (
    Layers,
    item_clean_texts,
    paired_items,
    run_step,
    update_diagnostics,
)
from ukrscisumm.settings import load_settings
from ukrscisumm.storage import load_json, load_json_if_exists, read_pages, save_json
from ukrscisumm.text import MONTHS, has_cyrillic, is_ukrainian, squash, strip_name, translit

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
PDF_FIELDS = (
    "specialty_code",
    "specialty_name",
    "defense_date",
    "defense_year_line",
    "council",
    "done_at",
    "author_full",
    "degree_level",
    "degree_field",
    "year_title_page",
)
REQUIRED = ("title", "author", "specialty_code", "degree_level", "council", "defense_year", "field")
SUBJECT_CATEGORIES = "Research Subject Categories"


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
    item: dict[str, Any], collection: dict[str, Any]
) -> dict[str, MetaField | None]:
    """Collect metadata from the repository: item.json fields, the degree, specialty and year in
    dc.identifier.citation, and the council in the collection name, e.g.
    «Д 64.051.13 (Фізико-математичні науки)».

    Args:
        item: Raw item.json.
        collection: Raw collection.json, empty if the item has no owning collection.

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

    name = squash(collection.get("name") or "")
    put("council", parse_council(name), "collection.json name")
    council_field = re.search(r"\(([^)]+)\)", name)
    put(
        "council_field",
        council_field.group(1).lower() if council_field else None,
        "collection.json name",
    )
    return fields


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


def full_name_on(text: str, surname: str | None) -> str | None:
    """Find the author's full name: a line of three words starting with the surname.

    Args:
        text: Page text with its lines.
        surname: Surname from the repository.

    Returns:
        The full name with capitalized words, None if absent.
    """
    if not surname:
        return None
    for line in text.split("\n"):
        words = line.split()
        if (
            len(words) == 3
            and words[0].lower() == surname.lower()
            and all(re.fullmatch(r"[\w'’ʼ-]+", word) for word in words)
        ):
            return " ".join(word.capitalize() if word.isupper() else word for word in words)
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


def from_pdf(layers: Layers, doc_id: str, surname: str | None) -> dict[str, list[MetaField]]:
    """Collect metadata from the title pages, autoreferat first, page by page.

    Args:
        layers: Data layers.
        doc_id: Document id.
        surname: Author's surname, to find the full name.

    Returns:
        Every hit per field in reading order; the first one wins, the rest show conflicts.
    """
    found: dict[str, list[MetaField | None]] = {key: [] for key in PDF_FIELDS}
    title_pages = load_settings().meta.title_pages
    texts = item_clean_texts(layers, doc_id)
    for role in ("autoreferat", "dissertation"):
        pages = read_pages(texts[role], title_pages)
        for page in pages:
            text, flat, source = page["text"], squash(page["text"]), f"{role} p.{page['page']}"

            def put(name: str, value: Any) -> None:
                found[name].append(meta_field(value, "pdf", source))

            code, name = specialty_on(text)
            if code:
                put("specialty_code", code)
                put("specialty_name", name or None)
            date, year = defense_on(flat)
            put("defense_date", date)
            put("defense_year_line", year)
            put("council", parse_council(flat, r"спеціалізованої\s+вченої\s+ради\s+"))
            put("done_at", done_at_on(flat))
            put("author_full", full_name_on(text, surname))
            level, degree_field = parse_degree(flat, r"ступеня\s+")
            put("degree_level", level)
            put("degree_field", degree_field)
            if page is pages[0]:
                put("year_title_page", title_year_on(text))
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
    name: str, candidates: list[MetaField | None], conflicts: list[dict[str, Any]]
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
        conflicts.append({"field": name, "candidates": present})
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


def build_meta(layers: Layers, doc_id: str) -> dict[str, Any]:
    """Merge the repository and PDF metadata of a document into the content of meta.json.

    Sources disagree at times (dc.date.issued 2017 vs a defense on 1 February 2018); one value
    is still chosen by a fixed priority and all candidates go to "conflicts". The title page
    states the specialty exactly, while the citation was typed in by hand later, so the PDF
    wins for the specialty. The defense year comes from the defense date, else the year on the
    defense line, else the title page, else the repository.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        Field per name, the derived field, defense year and slug, and the conflicts.
    """
    item = load_json(layers.bronze / doc_id / "item.json")
    collection = load_json_if_exists(layers.bronze / doc_id / "collection.json") or {}
    repository = from_repository(item, collection)
    author = repository["author"]
    surname = str(author.value).split(",")[0].strip() or None if author else None
    pdf = from_pdf(layers, doc_id, surname)
    conflicts: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"doc_id": doc_id}
    for key in REPOSITORY_FIELDS:
        meta[key] = repository[key]

    def choose(name: str, *candidates: MetaField | None) -> None:
        meta[name] = pick(name, list(candidates), conflicts)

    choose("author_full", *pdf["author_full"][:1])
    choose("specialty_code", *pdf["specialty_code"][:1], repository.get("specialty_code"))
    choose("specialty_name", *pdf["specialty_name"][:1], repository.get("specialty_name"))
    choose("degree_level", repository.get("degree_level"), *pdf["degree_level"][:1])
    choose(
        "degree_field",
        repository.get("degree_field"),
        *pdf["degree_field"][:1],
        repository["council_field"],
    )
    choose("council", repository["council"], *pdf["council"][:1])
    choose("defense_date", *pdf["defense_date"][:1])
    choose("done_at", *pdf["done_at"][:1])

    code = meta["specialty_code"].value if meta["specialty_code"] else None
    branch, how = field_for_code(code)
    meta["field"] = meta_field(branch, "derived", how or "")

    years = [
        *(pdf["defense_date"][:1] or pdf["defense_year_line"][:1]),
        *pdf["year_title_page"],
        repository["year_citation"],
        repository["year_issued"],
    ]
    chosen = pick("year", [as_year(year) for year in years], conflicts)
    meta["defense_year"] = (
        meta_field(chosen.value, "derived", f"{chosen.provenance}: {chosen.source}")
        if chosen
        else None
    )
    surname_latin = translit(surname or "unknown").replace(" ", "-")
    year = chosen.value if chosen else "nodate"
    meta["slug"] = meta_field(
        f"{year}_{surname_latin}_{code or 'nocode'}",
        "derived",
        "defense_year + transliterated surname (КМУ 2010) + specialty_code",
    )
    meta["conflicts"] = conflicts
    return meta


def collect_meta(layers: Layers, doc_id: str, slugs: set[str]) -> str:
    """Write silver/{doc_id}/meta.json and list missing fields in diagnostics.json; nothing is
    quarantined here.

    Args:
        layers: Data layers.
        doc_id: Document id.
        slugs: Slugs taken by earlier documents; two theses by the same surname, year and
            specialty get the handle suffix appended.

    Returns:
        A log line with the slug, missing fields and conflicts.
    """
    meta = build_meta(layers, doc_id)
    slug = meta["slug"].value
    if slug in slugs:
        slug = f"{slug}_{doc_id.rsplit('-', 1)[-1]}"
        meta["slug"] = meta["slug"].model_copy(update={"value": slug})
    slugs.add(slug)
    save_json(layers.silver / doc_id / "meta.json", meta)
    missing = [key for key in REQUIRED if not meta.get(key)]
    update_diagnostics(
        layers, doc_id, "meta", {"missing": missing, "conflicts": len(meta["conflicts"])}
    )
    conflicts = [
        f"\n  conflict {conflict['field']}: "
        + " vs ".join(
            f"{candidate.value!r} ({candidate.source})" for candidate in conflict["candidates"]
        )
        for conflict in meta["conflicts"]
    ]
    return slug + (f"  missing={missing}" if missing else "") + "".join(conflicts)


def run_meta(root: Path) -> None:
    """Step 3: collect the metadata of every document in silver into meta.json.

    Args:
        root: Data root.
    """
    layers = Layers(root)
    slugs: set[str] = set()
    run_step(
        layers, "meta", paired_items(layers), lambda doc_id: collect_meta(layers, doc_id, slugs)
    )
