import logging
import shutil
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ukrscisumm.storage import load_json, load_json_if_exists, save_json

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Layers:
    """Folders of the data layers under one root.

    Attributes:
        root: Data root holding bronze/, silver/ and quarantine/.
    """

    root: Path

    @property
    def stone(self) -> Path:
        """Metadata of every repository item, one folder per repository, no files."""
        return self.root / "stone"

    @property
    def bronze(self) -> Path:
        """Raw API responses and original files, one folder per document."""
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


def silver_docs(layers: Layers) -> list[str]:
    """List the documents that survived every step so far, those with roles.json; folders
    starting with «_» hold reports, not documents.

    Args:
        layers: Data layers.

    Returns:
        Sorted document ids.
    """
    paths = layers.silver.glob("*/roles.json")
    return sorted(path.parent.name for path in paths if not path.parent.name.startswith("_"))


def update_diagnostics(layers: Layers, doc_id: str, key: str, value: Any) -> None:
    """Set one key of silver/{doc_id}/diagnostics.json; each step owns one key.

    Args:
        layers: Data layers.
        doc_id: Document id.
        key: The step's key.
        value: What the step found.
    """
    path = layers.silver / doc_id / "diagnostics.json"
    diagnostics = load_json_if_exists(path) or {}
    diagnostics[key] = value
    save_json(path, diagnostics)


def load_diagnostics(layers: Layers, doc_id: str) -> dict[str, Any]:
    """Read silver/{doc_id}/diagnostics.json.

    Args:
        layers: Data layers.
        doc_id: Document id.

    Returns:
        Diagnostics per step key, empty if there are none yet.
    """
    return load_json_if_exists(layers.silver / doc_id / "diagnostics.json") or {}


def quarantine(
    layers: Layers, doc_id: str, stage: str, reason: str, details: dict[str, Any]
) -> None:
    """Write quarantine/{doc_id}.json and remove the document from silver.

    Args:
        layers: Data layers.
        doc_id: Document id.
        stage: Step that rejected the document.
        reason: Why the document cannot be used.
        details: What the step found.
    """
    record = {**details, "doc_id": doc_id, "stage": stage, "reason": reason}
    save_json(layers.quarantine / f"{doc_id}.json", record)
    shutil.rmtree(layers.silver / doc_id, ignore_errors=True)


def run_step(
    layers: Layers, stage: str, doc_ids: Iterable[str], process: Callable[[str], str]
) -> None:
    """Run one pipeline step over documents and record every outcome in silver/_stages/.

    A document whose processing raises DocumentRejected goes to quarantine. Any other error is
    logged and recorded under the step's key in diagnostics.json; the document stays in silver
    and the step goes on with the next one.

    Args:
        layers: Data layers.
        stage: Step name, also its key in diagnostics.json.
        doc_ids: Documents to process.
        process: Processes one document and returns a line for the log.
    """
    outcomes = []
    for doc_id in doc_ids:
        try:
            logger.info("%s: %s", doc_id, process(doc_id))
            outcomes.append({"doc_id": doc_id, "status": "ok", "reason": None})
        except DocumentRejected as rejection:
            quarantine(layers, doc_id, stage, rejection.reason, rejection.details)
            logger.info("%s: QUARANTINE (%s)", doc_id, rejection.reason)
            outcomes.append({"doc_id": doc_id, "status": "quarantined", "reason": rejection.reason})
        except Exception as error:
            logger.exception("%s: ERROR %r", doc_id, error)
            update_diagnostics(layers, doc_id, stage, {"error": repr(error)})
            outcomes.append({"doc_id": doc_id, "status": "error", "reason": repr(error)})
    save_json(layers.stages / f"{stage}.json", outcomes)
    counts = Counter(outcome["status"] for outcome in outcomes)
    logger.info("%s: %s", stage, ", ".join(f"{n} {status}" for status, n in counts.items()))


def load_stage(layers: Layers, stage: str) -> list[dict[str, Any]]:
    """Read the outcomes run_step recorded for a step.

    Args:
        layers: Data layers.
        stage: Step name.

    Returns:
        [{"doc_id", "status", "reason"}], empty if the step has not run since step 1.
    """
    path = layers.stages / f"{stage}.json"
    return load_json(path) if path.exists() else []
