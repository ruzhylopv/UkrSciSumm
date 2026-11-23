import logging
import shutil
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ukrscisumm.models import DocumentRoles
from ukrscisumm.storage import load_json, load_json_if_exists, save_json

logger = logging.getLogger(__name__)

DOCUMENT_PREFIX = "d-"
TEXT_ROLES = ("dissertation", "autoreferat")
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
        root: Data root holding stone/, bronze/, silver/, gold/, platinum/ and quarantine/.
    """

    root: Path

    @property
    def stone(self) -> Path:
        """Metadata of every repository item, one folder per repository, no files."""
        return self.root / "stone"

    @property
    def bronze(self) -> Path:
        """Raw API responses and original files, one folder per repository item."""
        return self.root / "bronze"

    @property
    def prefilter(self) -> Path:
        """Catalog of stone items with their signals and the report of bronze step 1."""
        return self.bronze / "_prefilter"

    @property
    def silver(self) -> Path:
        """Extracted text and structure of the documents still in the pipeline."""
        return self.root / "silver"

    @property
    def documents(self) -> Path:
        """One folder per distinct PDF, named by its document id."""
        return self.silver / "documents"

    @property
    def gold(self) -> Path:
        """Candidate edges, accepted pairs, unmatched documents and splits."""
        return self.root / "gold"

    @property
    def platinum(self) -> Path:
        """Aligned examples of the benchmark and analytics without source text."""
        return self.root / "platinum"

    @property
    def quarantine(self) -> Path:
        """One JSON file per rejected document, with the stage and the reason."""
        return self.root / "quarantine"

    @property
    def stages(self) -> Path:
        """Outcome of every document per step, read by the funnel report."""
        return self.silver / "_stages"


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


def silver_folder(layers: Layers, doc_id: str) -> Path:
    """Find the silver folder of a document id or, until the item-based steps are replaced, of an
    item id.

    Args:
        layers: Data layers.
        doc_id: Document id (d-…) or bronze item id.

    Returns:
        silver/documents/{doc_id} for a document, silver/{doc_id} for an item.
    """
    if doc_id.startswith(DOCUMENT_PREFIX):
        return layers.documents / doc_id
    return layers.silver / doc_id


def quarantined_at(layers: Layers, doc_id: str) -> str | None:
    """Find the step that quarantined a document.

    Args:
        layers: Data layers.
        doc_id: Document or item id.

    Returns:
        The step name, None for a document that is not quarantined.
    """
    record = load_json_if_exists(layers.quarantine / f"{doc_id}.json")
    return record["stage"] if record else None


def silver_docs(layers: Layers, stage: str | None = None) -> list[str]:
    """List the dissertations and autoreferats in silver that are not quarantined; reviews and
    other files have a document.json too but go no further.

    Args:
        layers: Data layers.
        stage: Also list the documents this step quarantined, so it can revisit them.

    Returns:
        Sorted document ids.
    """
    return sorted(
        path.parent.name
        for path in layers.documents.glob(f"{DOCUMENT_PREFIX}*/document.json")
        if load_json(path)["role"] in TEXT_ROLES
        and quarantined_at(layers, path.parent.name) in (None, stage)
    )


def item_roles(layers: Layers) -> dict[str, DocumentRoles]:
    """Read silver/{item}/roles.json of every item holding exactly one dissertation and one
    autoreferat.

    Args:
        layers: Data layers.

    Returns:
        Roles per item id, sorted by item id.
    """
    return {
        path.parent.name: DocumentRoles.model_validate(load_json(path))
        for path in sorted(layers.silver.glob("*/roles.json"))
        if not path.parent.name.startswith("_")
    }


def paired_items(layers: Layers) -> list[str]:
    """List the bronze items holding exactly one dissertation and one autoreferat whose text both
    have and neither is quarantined; the item-based steps 3 to 5 run on them until they are
    replaced by per-document steps.

    Args:
        layers: Data layers.

    Returns:
        Sorted item ids.
    """
    return [
        item
        for item, roles in item_roles(layers).items()
        if all(
            (layers.documents / doc_id / "text.json").exists()
            and quarantined_at(layers, doc_id) is None
            for doc_id in roles.documents.values()
        )
    ]


def item_clean_texts(layers: Layers, item: str) -> dict[str, Path]:
    """Find the clean text of an item's dissertation and autoreferat for the item-based steps.

    Args:
        layers: Data layers.
        item: Bronze item id with silver/{item}/roles.json.

    Returns:
        Path of clean.jsonl in the document folder, by role.
    """
    roles = DocumentRoles.model_validate(load_json(layers.silver / item / "roles.json"))
    return {
        role: layers.documents / doc_id / "clean.jsonl" for role, doc_id in roles.documents.items()
    }


def update_diagnostics(layers: Layers, doc_id: str, key: str, value: Any) -> None:
    """Set one key of the document's diagnostics.json; each step owns one key.

    Args:
        layers: Data layers.
        doc_id: Document or item id.
        key: The step's key.
        value: What the step found.
    """
    path = silver_folder(layers, doc_id) / "diagnostics.json"
    diagnostics = load_json_if_exists(path) or {}
    diagnostics[key] = value
    save_json(path, diagnostics)


def load_diagnostics(layers: Layers, doc_id: str) -> dict[str, Any]:
    """Read the document's diagnostics.json.

    Args:
        layers: Data layers.
        doc_id: Document or item id.

    Returns:
        Diagnostics per step key, empty if there are none yet.
    """
    return load_json_if_exists(silver_folder(layers, doc_id) / "diagnostics.json") or {}


def quarantine(
    layers: Layers, doc_id: str, stage: str, reason: str, details: dict[str, Any]
) -> None:
    """Write quarantine/{doc_id}.json. An item leaves silver; a document keeps its folder, whose
    document.json records what the file is, and silver_docs no longer lists it.

    Args:
        layers: Data layers.
        doc_id: Document or item id.
        stage: Step that rejected the document.
        reason: Why the document cannot be used.
        details: What the step found.
    """
    record = {**details, "doc_id": doc_id, "stage": stage, "reason": reason}
    save_json(layers.quarantine / f"{doc_id}.json", record)
    if not doc_id.startswith(DOCUMENT_PREFIX):
        shutil.rmtree(layers.silver / doc_id, ignore_errors=True)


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
