import logging
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ukrscisumm.storage import load_json, load_json_if_exists, save_json

logger = logging.getLogger(__name__)

DOCUMENT_PREFIX = "d-"
TEXT_ROLES = ("dissertation", "autoreferat")
STEPS = ("classify", "text", "meta", "structure", "check")
WORKER: dict[str, Callable[[str], str]] = {}


def configure_logging() -> None:
    """Log to stdout with a timestamp, level and logger name, in the CLI and in step workers."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


@dataclass(frozen=True)
class Layers:
    """Folders of the data layers under one root.

    Attributes:
        root: Data root holding bronze/, silver/, gold/ and quarantine/.
    """

    root: Path

    @property
    def bronze(self) -> Path:
        """Raw data as fetched: one folder per repository item with its API responses and
        original files, and the folders starting with «_» below."""
        return self.root / "bronze"

    @property
    def metadata(self) -> Path:
        """Harvested metadata of every repository item, one folder per repository, no files."""
        return self.bronze / "_metadata"

    @property
    def prefilter(self) -> Path:
        """Catalog of harvested items with their signals and the prefilter report."""
        return self.bronze / "_prefilter"

    @property
    def licenses(self) -> Path:
        """Raw license bundles and bitstreams of the items behind aligned pairs."""
        return self.bronze / "_licenses"

    @property
    def silver(self) -> Path:
        """Cleaned and joined records: documents, their catalog, pairs and alignments."""
        return self.root / "silver"

    @property
    def documents(self) -> Path:
        """One folder per distinct PDF, named by its document id."""
        return self.silver / "documents"

    @property
    def stages(self) -> Path:
        """Outcome of every document per step, read by the funnel report."""
        return self.silver / "_stages"

    @property
    def batches(self) -> Path:
        """Summary of every batch run, one JSON file per batch."""
        return self.silver / "_batches"

    @property
    def pushed(self) -> Path:
        """Local record of every batch whose push to the drive finished, one JSON file per batch;
        it stays local, so run_batches skips only what this data root pushed."""
        return self.batches / "_pushed"

    @property
    def pairs(self) -> Path:
        """Candidate edges, accepted pairs, unmatched documents and splits."""
        return self.silver / "pairs"

    @property
    def test_authors(self) -> Path:
        """The frozen test authors, kept with the data instead of the repository because they
        name real people; pairing and the dataset release read it."""
        return self.root / "test_authors.toml"

    @property
    def alignments(self) -> Path:
        """Aligned examples with their source and target text, and the aligned pair list."""
        return self.silver / "alignments"

    @property
    def gold(self) -> Path:
        """The benchmark and its analytics without source text."""
        return self.root / "gold"

    @property
    def quarantine(self) -> Path:
        """One JSON file per rejected document, with the stage and the reason."""
        return self.root / "quarantine"


class DocumentRejected(Exception):
    """Raised by a step to move a document from silver to quarantine.

    Attributes:
        reason: Why the document cannot be used.
        details: What the step found, saved to the quarantine file.

    Args:
        reason: Why the document cannot be used.
        details: What the step found, saved to the quarantine file.
    """

    def __init__(self, reason: str, details: dict[str, Any]) -> None:
        super().__init__(reason)
        self.reason = reason
        self.details = details


class DocumentSkipped(Exception):
    """Raised by a step for a document that stays in silver but goes no further, such as a review.

    Attributes:
        reason: Why the document goes no further, e.g. its role.

    Args:
        reason: Why the document goes no further, e.g. its role.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def document_id(sha256: str) -> str:
    """Build the id of a document from the SHA-256 of its PDF, so the same file in several items
    is one document and its id survives reruns and later fetches.

    Args:
        sha256: Hex SHA-256 of the PDF.

    Returns:
        «d-» and the first 12 hex digits, e.g. d-3fa91c02be41.
    """
    return f"{DOCUMENT_PREFIX}{sha256[:12]}"


def quarantined_at(layers: Layers, doc_id: str) -> str | None:
    """Find the step that quarantined a document.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        The step name, None for a document that is not quarantined.
    """
    record = load_json_if_exists(layers.quarantine / f"{doc_id}.json")
    return record["stage"] if record else None


def silver_docs(
    layers: Layers, stage: str | None = None, doc_ids: Iterable[str] | None = None
) -> list[str]:
    """List the dissertations and autoreferats in silver that a step works on; reviews and other
    files have a document.json too but go no further. A document quarantined by a later step
    passed this one, so a step still lists it and a fix that makes it pass can release it.

    Args:
        layers: Data layers.
        stage: The step asking. Documents it quarantined, and documents a later step
            quarantined, are listed too; without a step only documents that are not quarantined.
        doc_ids: Documents to choose from, such as those of one batch; all of silver when None.

    Returns:
        Sorted document ids.
    """
    paths = (
        layers.documents.glob(f"{DOCUMENT_PREFIX}*/document.json")
        if doc_ids is None
        else (layers.documents / doc_id / "document.json" for doc_id in doc_ids)
    )
    return sorted(
        path.parent.name
        for path in paths
        if path.exists()
        and load_json(path)["role"] in TEXT_ROLES
        and is_open_to(quarantined_at(layers, path.parent.name), stage)
    )


def is_open_to(quarantined: str | None, stage: str | None) -> bool:
    """Decide whether a step works on a document given the step that quarantined it.

    Args:
        quarantined: The step that quarantined the document, None if it is not quarantined.
        stage: The step asking, None for none.

    Returns:
        Whether the document is not quarantined or was quarantined by this or a later step.
    """
    if quarantined is None:
        return True
    return stage is not None and STEPS.index(quarantined) >= STEPS.index(stage)


def extracted_docs(layers: Layers, stage: str, doc_ids: Iterable[str] | None = None) -> list[str]:
    """List the dissertations and autoreferats whose text has been extracted, the documents the
    steps after the text step work on.

    Args:
        layers: Data layers.
        stage: The step asking, see silver_docs.
        doc_ids: Documents to choose from; all of silver when None.

    Returns:
        Sorted document ids.
    """
    return [
        doc_id
        for doc_id in silver_docs(layers, stage, doc_ids)
        if (layers.documents / doc_id / "text.json").exists()
    ]


def update_diagnostics(layers: Layers, doc_id: str, key: str, value: Any) -> None:
    """Set one key of the document's diagnostics.json; each step owns one key.

    Args:
        layers: Data layers.
        doc_id: Document id.
        key: The step's key.
        value: What the step found.
    """
    path = layers.documents / doc_id / "diagnostics.json"
    diagnostics = load_json_if_exists(path) or {}
    diagnostics[key] = value
    save_json(path, diagnostics)


def load_diagnostics(layers: Layers, doc_id: str) -> dict[str, Any]:
    """Read the document's diagnostics.json.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        Diagnostics per step key, empty if there are none yet.
    """
    return load_json_if_exists(layers.documents / doc_id / "diagnostics.json") or {}


def quarantine(
    layers: Layers, doc_id: str, stage: str, reason: str, details: dict[str, Any]
) -> None:
    """Write quarantine/{doc_id}.json. The document keeps its silver folder, whose document.json
    records what the file is, and silver_docs no longer lists it.

    Args:
        layers: Data layers.
        doc_id: Document id.
        stage: Step that rejected the document.
        reason: Why the document cannot be used.
        details: What the step found.
    """
    record = {**details, "doc_id": doc_id, "stage": stage, "reason": reason}
    save_json(layers.quarantine / f"{doc_id}.json", record)


def start_worker(process: Callable[[str], str]) -> None:
    """Prepare a step worker process: configure logging and keep the step function, so each task
    only sends a document id.

    Args:
        process: Processes one document and returns a line for the log.
    """
    configure_logging()
    WORKER["process"] = process


def run_document(doc_id: str, process: Callable[[str], str] | None = None) -> dict[str, Any]:
    """Process one document and turn its outcome into a record, in the caller or in a worker.

    Args:
        doc_id: Document id.
        process: Step function, None to use the one start_worker kept.

    Returns:
        {"doc_id", "status", "reason"}, with "line" for ok and "details" for quarantined.
    """
    try:
        line = (process or WORKER["process"])(doc_id)
        return {"doc_id": doc_id, "status": "ok", "reason": None, "line": line}
    except DocumentSkipped as skip:
        return {"doc_id": doc_id, "status": "skipped", "reason": skip.reason}
    except DocumentRejected as rejection:
        return {
            "doc_id": doc_id,
            "status": "quarantined",
            "reason": rejection.reason,
            "details": rejection.details,
        }
    except Exception as error:
        logger.exception("%s: ERROR %r", doc_id, error)
        return {"doc_id": doc_id, "status": "error", "reason": repr(error)}


def run_step(
    layers: Layers,
    stage: str,
    doc_ids: Iterable[str],
    process: Callable[[str], str],
    output: Callable[[str], Path] | None = None,
    should_refresh: bool = False,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Run one pipeline step over documents and record every outcome in silver/_stages/.

    A document whose output already exists, or that this step quarantined before, is skipped
    unless should_refresh is set. A document whose processing raises DocumentSkipped stays in
    silver and goes no further; DocumentRejected sends it to quarantine, and a document this step
    quarantined before leaves quarantine once it passes. Any other error is logged and recorded
    under the step's key in diagnostics.json; the document stays in silver and the step goes on
    with the next one. With more than one worker, documents run in a process pool and process
    must be picklable.

    Args:
        layers: Data layers.
        stage: Step name, also its key in diagnostics.json.
        doc_ids: Documents to process.
        process: Processes one document and returns a line for the log.
        output: Path of the file a document's processing writes last, to skip finished
            documents.
        should_refresh: Whether to process documents whose output exists.
        workers: Documents processed in parallel processes.

    Returns:
        [{"doc_id", "status", "reason"}] in document order, as saved.
    """
    doc_ids = list(doc_ids)
    is_done = {
        doc_id: output is not None
        and not should_refresh
        and (output(doc_id).exists() or quarantined_at(layers, doc_id) == stage)
        for doc_id in doc_ids
    }
    pending = [doc_id for doc_id in doc_ids if not is_done[doc_id]]
    results: dict[str, dict[str, Any]] = {}
    if workers > 1 and len(pending) > 1:
        with ProcessPoolExecutor(workers, initializer=start_worker, initargs=(process,)) as pool:
            for result in pool.map(run_document, pending):
                results[result["doc_id"]] = record_outcome(layers, stage, result)
    else:
        for doc_id in pending:
            results[doc_id] = record_outcome(layers, stage, run_document(doc_id, process))
    skipped = {"status": "skipped_existing", "reason": None}
    outcomes = [results.get(doc_id) or {"doc_id": doc_id, **skipped} for doc_id in doc_ids]
    save_json(layers.stages / f"{stage}.json", outcomes)
    counts = Counter(outcome["status"] for outcome in outcomes)
    logger.info("%s: %s", stage, ", ".join(f"{n} {status}" for status, n in counts.items()))
    return outcomes


def record_outcome(layers: Layers, stage: str, result: dict[str, Any]) -> dict[str, Any]:
    """Log the outcome of one document and apply it: quarantine, release from a quarantine of
    this step, or an error in diagnostics.json.

    Args:
        layers: Data layers.
        stage: Step name.
        result: Record from run_document.

    Returns:
        {"doc_id", "status", "reason"} for silver/_stages/{stage}.json.
    """
    doc_id, status, reason = result["doc_id"], result["status"], result["reason"]
    if status in ("ok", "skipped") and quarantined_at(layers, doc_id) == stage:
        (layers.quarantine / f"{doc_id}.json").unlink()
        logger.info("%s: released from quarantine", doc_id)
    if status == "ok":
        logger.info("%s: %s", doc_id, result["line"])
    elif status == "skipped":
        logger.info("%s: skipped (%s)", doc_id, reason)
    elif status == "quarantined":
        quarantine(layers, doc_id, stage, reason, result["details"])
        logger.info("%s: QUARANTINE (%s)", doc_id, reason)
    else:
        update_diagnostics(layers, doc_id, stage, {"error": reason})
    return {"doc_id": doc_id, "status": status, "reason": reason}


def load_stage(layers: Layers, stage: str) -> list[dict[str, Any]]:
    """Read the outcomes run_step recorded for a step.

    Args:
        layers: Data layers.
        stage: Step name.

    Returns:
        [{"doc_id", "status", "reason"}], empty if the step has not run.
    """
    path = layers.stages / f"{stage}.json"
    return load_json(path) if path.exists() else []
