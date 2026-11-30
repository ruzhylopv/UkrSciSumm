from pydantic import BaseModel


class FileReceipt(BaseModel):
    """One downloaded file of a bronze item.

    Attributes:
        name: File name in the bronze folder.
        bytes: File size.
        sha256: SHA-256 of the file.
        md5_ok: Whether the MD5 matches the repository checksum, None without a checksum.
    """

    name: str
    bytes: int
    sha256: str
    md5_ok: bool | None


class Receipt(BaseModel):
    """What was fetched for a bronze item, from where and when; written last, so it marks a
    finished fetch.

    Attributes:
        given_url: URL as given, possibly a hdl.handle.net link.
        handle_url: Repository handle URL the given URL resolved to.
        handle: Handle, {prefix}/{suffix}.
        item_uuid: DSpace uuid of the item.
        api_base: REST API base of the repository.
        fetched_at: UTC time of the fetch, ISO 8601.
        files: Downloaded files.
    """

    given_url: str
    handle_url: str
    handle: str
    item_uuid: str | None
    api_base: str
    fetched_at: str
    files: list[FileReceipt]


class LicenseReceipt(BaseModel):
    """What was fetched about the license of an item and when; written last, so it marks a
    finished license fetch.

    Attributes:
        api_base: REST API root of the repository.
        item_uuid: DSpace uuid of the item.
        last_modified: lastModified of the item at license time, None when the repository gives
            none.
        fetched_at: UTC time of the fetch, ISO 8601.
        files: Downloaded LICENSE and CC-LICENSE bitstreams, named {bundle}/{name}.
    """

    api_base: str
    item_uuid: str
    last_modified: str | None
    fetched_at: str
    files: list[FileReceipt]


class FileRole(BaseModel):
    """Role of one bronze file and the signals that decided it.

    Attributes:
        file: File name.
        pages: Page count, None if the PDF could not be read.
        error: Why the PDF could not be read.
        role: dissertation, autoreferat, review or other.
        decided_by: Signal that decided the role, None for other.
        votes: Role suggested by every signal (title, name, desc, pages), None if it is silent.
        conflict: Whether the signals suggest different roles.
        has_text: Whether a title page with real text was found.
    """

    file: str
    pages: int | None
    error: str | None
    role: str
    decided_by: str | None
    votes: dict[str, str | None]
    conflict: bool
    has_text: bool


class RoleSignals(BaseModel):
    """What classification reads about one PDF as uploaded to one item.

    Attributes:
        file: File name in the bronze folder.
        description: dc.description of the bitstream, empty without one.
        pages: Page count, None if the PDF could not be read.
        title: Text of the title page on one line, None for a scan, a blank cover or an
            unreadable PDF.
        error: Why the PDF could not be read.
        role_guess: Prefilter role_guess of the item when this is its only PDF, else None.
    """

    file: str
    description: str
    pages: int | None
    title: str | None
    error: str | None
    role_guess: str | None = None


class DocumentRecord(BaseModel):
    """One distinct PDF of bronze, silver/documents/{doc_id}/document.json.

    Attributes:
        doc_id: «d-» and the first 12 hex digits of the SHA-256.
        sha256: SHA-256 of the PDF.
        owner: Item the document belongs to; only it contributes repository fields.
        also_in: Other items holding the same file.
        owned_by: How the owner was chosen: only (one item holds it), author (the title page
            names the item's author), role_counts (the only item left with one dissertation and
            one autoreferat) or fetched_at (the earliest fetched item).
        file: File name in the owner's bronze folder.
        pages: Page count, None if the PDF could not be read.
        error: Why the PDF could not be read.
        title_page: Text of the title page on one line, None without one.
        role: dissertation, autoreferat, review or other.
        decided_by: Signal that decided the role, pages for a dissertation too short to be one,
            None when no signal answered.
        votes: Role suggested by every signal (title, name, desc, repository, pages), None if it
            is silent.
        conflict: Whether the signals suggest different roles.
    """

    doc_id: str
    sha256: str
    owner: str
    also_in: list[str]
    owned_by: str
    file: str
    pages: int | None
    error: str | None
    title_page: str | None
    role: str
    decided_by: str | None
    votes: dict[str, str | None]
    conflict: bool


class DocumentText(BaseModel):
    """Language of one document's clean text, silver/documents/{doc_id}/text.json; written last
    by the text step, so it marks a finished extraction.

    Attributes:
        doc_id: Document id.
        pages: Page count.
        labelled_pages: Pages long enough to get a language label.
        language: Most frequent label among labelled pages, None without any.
        language_shares: Share of labelled pages per language, ISO 639-1 code to share.
    """

    doc_id: str
    pages: int
    labelled_pages: int
    language: str | None
    language_shares: dict[str, float]


class MetaField(BaseModel):
    """A metadata value with where it came from.

    Attributes:
        value: The value.
        provenance: repository, pdf or derived.
        source: Exact source, e.g. a DSpace field or «autoreferat p.1».
    """

    value: int | str | list[str]
    provenance: str
    source: str


class MetaConflict(BaseModel):
    """A metadata field whose sources disagree.

    Attributes:
        field: Field name.
        candidates: Every value found, in priority order; the first one was chosen.
    """

    field: str
    candidates: list[MetaField]


class MatchKeys(BaseModel):
    """Normalized keys of a document that matching compares; None where the document does not
    state the value.

    Attributes:
        author_key: Folded surname and initials, from the title page when it names the author,
            else from the repository.
        author_key_repository: The same from dc.contributor.author of the owner item.
        author_key_pdf: The same from the title page.
        title_key: Normalized work title, from the title page when found, else from dc.title.
        title_key_repository: The same from dc.title.
        title_key_pdf: The same from the title page.
        supervisor_key: Author key of the scientific supervisor.
        udc: UDC code as written on the title page.
        udc_key: Main number of the UDC code.
    """

    author_key: str | None
    author_key_repository: str | None
    author_key_pdf: str | None
    title_key: str | None
    title_key_repository: str | None
    title_key_pdf: str | None
    supervisor_key: str | None
    udc: str | None
    udc_key: str | None


class DocumentMeta(BaseModel):
    """Metadata of one document, silver/documents/{doc_id}/meta.json. Repository fields come from
    the owner item only, title page fields from the document's own first pages; a field a role
    cannot state is None.

    Attributes:
        doc_id: Document id.
        role: dissertation or autoreferat.
        owner: Item whose repository metadata the fields carry.
        title: dc.title without a trailing dot.
        title_en: English alternative title.
        author: dc.contributor.author.
        keywords: dc.subject without research categories.
        subject_categories: Research subject categories.
        language: dc.language.iso.
        institution: dc.publisher.
        source_url: dc.identifier.uri.
        collection_path: Community and collection names above the item, from the harvest.
        title_pdf: Work title on the title page.
        supervisor: Scientific supervisor on the title page.
        udc: UDC code on the title page.
        author_full: Author's full name on the title page.
        specialty_code: Specialty code, the title page winning over the citation.
        specialty_name: Specialty name.
        degree_level: candidate, doctor or phd.
        degree_field: Field of science of the degree.
        council: Specialized council code.
        defense_date: ISO defense date, autoreferat only.
        done_at: Where the work was done, autoreferat only.
        field: Branch of science derived from the specialty code.
        defense_year: Year chosen by priority among the defense date, defense line, title page,
            citation and issue date.
        keys: Match keys.
        conflicts: Fields whose sources disagree.
    """

    doc_id: str
    role: str
    owner: str
    title: MetaField | None
    title_en: MetaField | None
    author: MetaField | None
    keywords: MetaField | None
    subject_categories: MetaField | None
    language: MetaField | None
    institution: MetaField | None
    source_url: MetaField | None
    collection_path: MetaField | None
    title_pdf: MetaField | None
    supervisor: MetaField | None
    udc: MetaField | None
    author_full: MetaField | None
    specialty_code: MetaField | None
    specialty_name: MetaField | None
    degree_level: MetaField | None
    degree_field: MetaField | None
    council: MetaField | None
    defense_date: MetaField | None
    done_at: MetaField | None
    field: MetaField | None
    defense_year: MetaField | None
    keys: MatchKeys
    conflicts: list[MetaConflict]


class Bounds(BaseModel):
    """Character offsets of a section in the joined clean text and its page range.

    Attributes:
        start: Offset of the first character.
        end: Offset past the last character.
        pages: First and last page.
    """

    start: int
    end: int
    pages: list[int]


class Span(Bounds):
    """Bounds of a section together with its text.

    Attributes:
        text: The joined clean text between start and end.
    """

    text: str


class NumberedItem(Span):
    """A numbered point of a conclusions section.

    Attributes:
        n: Point number, from 1.
    """

    n: int


class Conclusions(Span):
    """A conclusions section split into its numbered points.

    Attributes:
        preamble: Text before point 1, None without points.
        items: Points 1, 2, 3… in order, empty if the conclusions are prose.
    """

    preamble: Span | None
    items: list[NumberedItem]


class ChapterSummary(Span):
    """The part of the autoreferat that summarizes one chapter.

    Attributes:
        found_by: marker («У першому розділі», «Розділ перший») or title (a line starting with
            the chapter title).
    """

    found_by: str


class Heading(BaseModel):
    """A numbered subheading of a chapter.

    Attributes:
        number: Section number, e.g. «1.2» or «1.2.1».
        title: Heading text without its number.
        start: Offset of the heading line.
        page: Page of the heading.
        found_by: number (numbered line in the body) or toc_title (found by its ToC title).
    """

    number: str
    title: str
    start: int
    page: int
    found_by: str


class TocEntry(BaseModel):
    """An entry of the dissertation's table of contents.

    Attributes:
        kind: chapter, chapter_conclusions, chapter_references, section, introduction,
            conclusions, abbreviations, bibliography, appendices or other.
        key: Chapter number for chapters and chapter conclusions, section number for sections.
        title: Entry title without its «Розділ 1.» or «1.1.» prefix.
        page: Printed page number, None if the entry has none.
    """

    kind: str
    key: int | str | None
    title: str
    page: int | None


class Toc(Bounds):
    """The table of contents with its parsed entries.

    Attributes:
        entries: Entries in order.
    """

    entries: list[TocEntry]


class Chapter(BaseModel):
    """A dissertation chapter with its parts.

    Attributes:
        n: Chapter number.
        title: Full chapter title.
        start: Offset of the chapter heading.
        end: Offset past the chapter end.
        pages: First and last page.
        headings: Numbered subheadings.
        body: Text from the heading to the chapter conclusions.
        conclusions: Text of «Висновки до розділу».
        references: Bounds of the chapter's reference list.
    """

    n: int
    title: str
    start: int
    end: int
    pages: list[int]
    headings: list[Heading]
    body: Span | None
    conclusions: Span | None
    references: Bounds | None


class Dissertation(BaseModel):
    """Recovered structure of a dissertation; bibliography and appendices keep bounds only.

    Attributes:
        annotation_uk: Ukrainian annotation.
        annotation_en: English annotation.
        publications: The author's publication list in the front matter.
        toc: Table of contents.
        introduction: Introduction.
        chapters: Chapters in order.
        conclusions: General conclusions with their numbered points.
        bibliography: Bounds of the bibliography.
        appendices: Bounds of the appendices.
    """

    annotation_uk: Span | None
    annotation_en: Span | None
    publications: Span | None
    toc: Toc | None
    introduction: Span | None
    chapters: list[Chapter]
    conclusions: Conclusions | None
    bibliography: Bounds | None
    appendices: Bounds | None


class Autoreferat(BaseModel):
    """Recovered structure of an autoreferat.

    Attributes:
        general_characteristic: «Загальна характеристика роботи».
        stated_chapters: Number of chapters the general characteristic states.
        main_content: Bounds of «Основний зміст роботи».
        introduction_summary: Summary of the introduction («У вступі…»).
        chapter_summaries: Summary per chapter number, as a string key.
        conclusions: Conclusions with their numbered points.
        publications: List of the author's publications.
        annotations: Annotation per language: uk, ru, en.
    """

    general_characteristic: Span | None
    stated_chapters: int | None
    main_content: Bounds | None
    introduction_summary: Span | None
    chapter_summaries: dict[str, ChapterSummary]
    conclusions: Conclusions | None
    publications: Span | None
    annotations: dict[str, Span | None]


class Check(BaseModel):
    """Outcome of one document check.

    Attributes:
        ok: Whether the check passed.
        detail: What was found.
    """

    ok: bool
    detail: str


class DocumentCheck(BaseModel):
    """Checks of one dissertation or autoreferat, silver/documents/{doc_id}/check.json. Identity
    decides whether the file is really a dissertation or an autoreferat and gates entry into
    pairing; quality only flags, because the align step decides per pair.

    Attributes:
        doc_id: Document id.
        role: dissertation or autoreferat.
        is_identity_ok: Whether every identity check passed.
        identity: Outcome per identity check.
        quality: Outcome per quality check.
        flagged: Quality checks that failed and count; a check that is only reported never
            flags.
    """

    doc_id: str
    role: str
    is_identity_ok: bool
    identity: dict[str, Check]
    quality: dict[str, Check]
    flagged: list[str]


class RepositoryProbe(BaseModel):
    """Outcome of probing one repository for a DSpace REST API, read back by the crawler to pick
    the API root and to know which hosts sit behind Cloudflare.

    Attributes:
        url: Repository URL as listed in the manifest.
        api_root: First API root passing every check, None when there is none.
        dspace_version: Version reported by that API root, None without one.
        is_behind_cloudflare: Whether any response came through Cloudflare, even a successful one.
        is_challenged: Whether Cloudflare answered any request with a bot challenge.
        failures: Why each tried candidate failed, in the order tried.
    """

    url: str
    api_root: str | None
    dspace_version: str | None
    is_behind_cloudflare: bool
    is_challenged: bool
    failures: list[str]


class HarvestReceipt(BaseModel):
    """What was harvested from one repository into bronze/_metadata and when; written last, so
    it marks a finished harvest.

    Attributes:
        api_root: REST API root of the repository.
        started_at: UTC time the harvest started, ISO 8601.
        finished_at: UTC time the harvest finished, ISO 8601.
        expected: Items the discovery search reported on the first page.
        items: Unique items written.
        collections: Collections listed.
    """

    api_root: str
    started_at: str
    finished_at: str
    expected: int
    items: int
    collections: int
