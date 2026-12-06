import tomllib
from functools import cache
from pathlib import Path

from decouple import config
from pydantic import BaseModel

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(
    config("UKRSCISUMM_CONFIG", default=str(REPOSITORY_ROOT / "config" / "pipeline.toml"))
)
DATA_ROOT = Path(config("UKRSCISUMM_DATA_ROOT", default=str(REPOSITORY_ROOT / ".data")))
REMOTE = config("UKRSCISUMM_REMOTE", default="drive:v2")
REMOTE_ITEMS = config("UKRSCISUMM_REMOTE_ITEMS", default="drive:v1/bronze")


class FetchSettings(BaseModel):
    """Options of the DSpace fetcher.

    Attributes:
        host: Repository of bare handles and uuids given as collections.
        user_agent: User-Agent header identifying the project to repository operators.
        pause_seconds: Pause before every request, to be gentle with university servers.
        page_size: Page size of paginated REST and HAL listings.
        timeout_seconds: Timeout of a single HTTP request.
        retries: Retries of a request that failed with a connection error, 429 or 5xx.
        backoff_factor: Exponential backoff factor between retries.
        workers: Repositories harvested or fetched in parallel, each with its own polite session.
    """

    host: str
    user_agent: str
    pause_seconds: float
    page_size: int
    timeout_seconds: float
    retries: int
    backoff_factor: float
    workers: int


class ProbeSettings(BaseModel):
    """Options of the repository probe, which checks for a DSpace REST API.

    Attributes:
        timeout_seconds: Timeout of a single probe request, shorter than the fetcher's.
        retries: Retries of a probe request, few since unreachable hosts are common.
        workers: Repositories probed in parallel, each with its own polite session.
    """

    timeout_seconds: float
    retries: int
    workers: int


class StepSettings(BaseModel):
    """Options shared by the silver steps.

    Attributes:
        workers: Documents processed in parallel processes; poppler dominates the cost.
    """

    workers: int


class BatchSettings(BaseModel):
    """Options of the batches the per-document silver steps run in.

    Attributes:
        max_gigabytes: Largest total size of the PDFs of one batch, in 10^9 bytes; a group of
            items sharing a PDF larger than this forms a batch of its own.
        transfers: Files rclone transfers in parallel.
        checkers: Files rclone checks in parallel.
        drive_pacer_min_sleep: Shortest pause between Google Drive API calls, such as «10ms».
        drive_pacer_burst: Google Drive API calls allowed without a pause.
    """

    max_gigabytes: float
    transfers: int
    checkers: int
    drive_pacer_min_sleep: str
    drive_pacer_burst: int


class RolesSettings(BaseModel):
    """Thresholds of the classify step, which assigns a role to every PDF.

    Attributes:
        title_pages: Pages searched for the title page.
        min_title_chars: Fewer characters mean a scan or a blank cover, not a usable title page.
        autoreferat_pages: Inclusive page count range of an autoreferat; it confirms a role
            but never decides one alone.
        min_dissertation_pages: Smallest page count of a dissertation; a shorter PDF is never
            one, whatever its title says.
    """

    title_pages: int
    min_title_chars: int
    autoreferat_pages: tuple[int, int]
    min_dissertation_pages: int


class TextsSettings(BaseModel):
    """Thresholds of step 2, which extracts and cleans the text and detects its language.

    Attributes:
        min_page_chars: A median of fewer non-space characters per page means a scanned PDF.
        min_cyrillic: Smallest share of Cyrillic among letters.
        edge_lines: Lines at the top and bottom of a page that can hold a header or footer.
        header_share: An edge line repeated on this share of pages is a running header or footer.
        languages: ISO 639-1 codes lingua chooses from; must include «uk».
        min_language_chars: Clean pages with fewer non-space characters get no language label.
        min_ukrainian_pages: A smaller share of Ukrainian among labelled pages quarantines the
            document as not Ukrainian.
    """

    min_page_chars: int
    min_cyrillic: float
    edge_lines: int
    header_share: float
    languages: tuple[str, ...]
    min_language_chars: int
    min_ukrainian_pages: float


class MetaSettings(BaseModel):
    """Options of step 3, which collects metadata.

    Attributes:
        title_pages: Pages read from each file: the title page, its back side and a blank cover.
    """

    title_pages: int


class StructureSettings(BaseModel):
    """Thresholds of step 4, which recovers the document structure.

    Attributes:
        front_pages: Pages that can hold the annotations, publications and table of contents.
        max_title_lines: Most lines a heading can wrap over.
        max_preamble: Largest share of a conclusions section that may precede its point 1.
    """

    front_pages: int
    max_title_lines: int
    max_preamble: float


class CheckSettings(BaseModel):
    """Thresholds of step 5, the per-role checks before pairing.

    Attributes:
        min_chapters: Fewest chapters a dissertation must have.
        max_candidates: Lines mentioning «розділ» listed per file in a mismatch report.
    """

    min_chapters: int
    front_pages: int
    max_candidates: int


class PairingSettings(BaseModel):
    """Options of the pair step, which pairs autoreferats with dissertations.

    Attributes:
        year_window: Blocking admits a pair whose defense years differ by at most this much; a
            missing year passes.
        accept_score: An assigned edge scoring below this is not accepted automatically.
        review_score: An assigned edge scoring below this is not a pair at all; between it and
            accept_score the edge goes to the review queue.
        ambiguity_margin: An assigned edge whose score exceeds the best competing edge of either
            endpoint by less than this goes to review.
        near_duplicate: Conclusions containment from which two documents of one role are
            versions of the same text.
        weights: Weight of each scored feature: title, author, supervisor, udc, chapter_titles,
            conclusions.
        split_seed: Seed of the hash that assigns authors to splits.
        train_share: Share of authors in train.
        validation_share: Share of authors in validation; the rest is test.
    """

    year_window: int
    accept_score: float
    review_score: float
    ambiguity_margin: float
    near_duplicate: float
    weights: dict[str, float]
    split_seed: int
    train_share: float
    validation_share: float


class AlignSettings(BaseModel):
    """Options of the align step, which aligns the paired documents.

    Attributes:
        min_alignment_similarity: Lexical similarity below which an aligned example is flagged.
        min_compression_ratio: Source words over target words at or below which an aligned
            example is flagged, since a summary should be shorter than its source and a copy is
            not a summary.
    """

    min_alignment_similarity: float
    min_compression_ratio: float


class PipelineSettings(BaseModel):
    """All pipeline options, one table per component of config/pipeline.toml.

    Attributes:
        fetch: Options of the DSpace fetcher.
        probe: Options of the repository probe.
        pipeline: Options shared by the silver steps.
        batches: Options of the batches.
        roles: Thresholds of the classify step.
        texts: Thresholds of step 2.
        meta: Options of step 3.
        structure: Thresholds of step 4.
        check: Thresholds of step 5.
        pairing: Options of the pair step.
        align: Options of the align step.
    """

    fetch: FetchSettings
    probe: ProbeSettings
    pipeline: StepSettings
    batches: BatchSettings
    roles: RolesSettings
    texts: TextsSettings
    meta: MetaSettings
    structure: StructureSettings
    check: CheckSettings
    pairing: PairingSettings
    align: AlignSettings


@cache
def load_settings(path: Path = CONFIG_PATH) -> PipelineSettings:
    """Load and validate the pipeline configuration, once per path.

    Args:
        path: TOML configuration file.

    Returns:
        The validated settings.
    """
    with path.open("rb") as file:
        return PipelineSettings.model_validate(tomllib.load(file))
