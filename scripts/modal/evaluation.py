import json
import logging
import os
import shutil
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath

import modal
from modal.types import FileEntryType

from ukrscisumm.training.artifacts import collect_code_revision, utc_timestamp, write_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger(__name__)

REPOSITORY = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/root")
GPU = "L40S"
VOLUME_ROOT = PurePosixPath("/vol")
HF_HOME = PurePosixPath("/cache/huggingface")
REMOTE_CONFIG = Path("/root/config")
EVALUATION_CONFIG = REMOTE_CONFIG / "evaluation.toml"
FAITHFULNESS_CONFIG = REMOTE_CONFIG / "faithfulness.toml"
RELEASE_FILES = ("manifest.json", "test/requests.jsonl", "test/references.jsonl")
PREDICTIONS_FILE = "summaries.jsonl"
OUTPUT_DIRECTORIES = ("evaluation", "faithfulness")
RECORD_FILES = {"evaluation": "evaluation.json", "faithfulness": "faithfulness.json"}
RUN_RECORD_FILE = "modal-evaluation.json"
NLI_BATCH_SIZE = 32
HOUR = 3600

image = (
    modal.Image.debian_slim(python_version="3.14")
    .uv_sync(str(REPOSITORY), extras=["evaluation"], extra_options="--no-dev")
    .env({"HF_HOME": str(HF_HOME), "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
    .add_local_dir(REPOSITORY / "config", str(REMOTE_CONFIG))
    .add_local_python_source("ukrscisumm", ignore=[])
)
volume = modal.Volume.from_name("ukrscisumm-inference", create_if_missing=True)
hf_cache = modal.Volume.from_name("ukrscisumm-hf-cache", create_if_missing=True)
app = modal.App("ukrscisumm-evaluation", image=image)


@app.function(
    gpu=GPU,
    cpu=8,
    memory=32768,
    volumes={VOLUME_ROOT: volume, HF_HOME: hf_cache},
    timeout=3 * HOUR,
)
def score_on_gpu(
    release_dir: str, predictions_dir: str, training_release: str | None, should_overwrite: bool
) -> dict[str, dict[str, dict[str, object]]]:
    """Run ukrscisumm evaluate and evaluate-faithfulness on one GPU with every metric.

    Both commands' functions run unchanged, with all their checks: release files against the
    manifest, complete predictions of exactly this test split from one model and setting, and
    the training release of a trained model. The NLI model runs on CUDA with a larger batch;
    device and batch size are outside the configuration hash, so scores stay comparable with
    CPU runs. A finished output directory is kept unless should_overwrite, so a relaunch only
    runs what is missing.

    Args:
        release_dir: Release directory on the volume with the manifest and test files.
        predictions_dir: Directory on the volume holding summaries.jsonl.
        training_release: Declared training release of a trained model without run.json.
        should_overwrite: Whether to score again over existing output directories.

    Returns:
        Metrics of each output directory, keyed by evaluation and faithfulness.
    """
    from ukrscisumm.evaluation.config import load_evaluation_config
    from ukrscisumm.evaluation.faithfulness import (
        FAITHFULNESS_METRICS,
        load_faithfulness_config,
        run_faithfulness,
    )
    from ukrscisumm.evaluation.scoring import METRICS, METRICS_FILE, run_evaluation

    os.environ["UKRSCISUMM_LAUNCHER"] = f"modal:1x{GPU}"
    release, predictions = Path(release_dir), Path(predictions_dir)
    faithfulness = load_faithfulness_config(FAITHFULNESS_CONFIG)
    entailment = faithfulness.entailment.model_copy(
        update={"device": "cuda", "batch_size": NLI_BATCH_SIZE}
    )
    pending = {
        name
        for name in OUTPUT_DIRECTORIES
        if should_overwrite or not (predictions / name / RECORD_FILES[name]).exists()
    }
    try:
        if "evaluation" in pending:
            run_evaluation(
                release,
                predictions,
                load_evaluation_config(EVALUATION_CONFIG),
                list(METRICS),
                should_overwrite=should_overwrite,
                config_path=EVALUATION_CONFIG,
                training_release=training_release,
            )
            volume.commit()
        if "faithfulness" in pending:
            run_faithfulness(
                release,
                predictions,
                faithfulness.model_copy(update={"entailment": entailment}),
                list(FAITHFULNESS_METRICS),
                should_overwrite=should_overwrite,
                config_path=FAITHFULNESS_CONFIG,
            )
    finally:
        volume.commit()
        hf_cache.commit()
    return {
        name: json.loads((predictions / name / METRICS_FILE).read_text(encoding="utf-8"))
        for name in OUTPUT_DIRECTORIES
    }


def upload_files(local_dir: Path, names: tuple[str, ...], remote_root: PurePosixPath) -> str:
    """Upload files of a local directory to a volume path named by their combined SHA-256.

    Args:
        local_dir: Directory holding the files.
        names: Relative file paths to upload.
        remote_root: Volume directory under which the content-addressed directory is created.

    Returns:
        The content-addressed directory inside containers.
    """
    contents = {name: (local_dir / name).read_bytes() for name in names}
    digest = sha256(
        "".join(
            f"{name}:{sha256(content).hexdigest()}\n" for name, content in contents.items()
        ).encode()
    ).hexdigest()
    remote = remote_root / digest[:16]
    logger.info("Uploading %s from %s to volume path %s", ", ".join(names), local_dir, remote)
    with volume.batch_upload(force=True) as batch:
        for name, content in contents.items():
            batch.put_file(BytesIO(content), str(remote / name))
    return str(VOLUME_ROOT / remote)


def download_directory(remote_dir: str, local_dir: Path) -> int:
    """Copy every file of a volume directory to a local directory.

    Args:
        remote_dir: Directory path inside containers, under VOLUME_ROOT.
        local_dir: Destination directory, created when missing.

    Returns:
        Number of files written.
    """
    prefix = PurePosixPath(remote_dir).relative_to(VOLUME_ROOT)
    entries = [
        entry
        for entry in volume.listdir(str(prefix), recursive=True)
        if entry.type == FileEntryType.FILE
    ]
    for entry in entries:
        target = local_dir / PurePosixPath(entry.path).relative_to(prefix)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as stream:
            for chunk in volume.read_file(entry.path):
                stream.write(chunk)
    return len(entries)


@app.local_entrypoint()
def main(
    release_dir: str,
    predictions_dir: str,
    training_release: str | None = None,
    overwrite: bool = False,
) -> None:
    """Score a prediction run on the test split of a release on a Modal L40S GPU.

    Upload the release test files and summaries.jsonl, run ukrscisumm evaluate (ROUGE,
    chrF++, BERTScore) and evaluate-faithfulness (numbers, NLI entailment) in one container,
    and download evaluation/ and faithfulness/ into the local prediction run, as the JUPITER
    and Kaggle jobs write them. modal-evaluation.json records the launcher and the local Git
    revision, which the container cannot see. The same command again downloads finished
    outputs and runs only what is missing.

    Args:
        release_dir: Local dataset release directory with manifest.json and test/.
        predictions_dir: Local prediction run directory holding summaries.jsonl.
        training_release: Release a trained model was trained on, declared when its run
            directory has no run.json, such as for a Hub adapter.
        overwrite: Score again and replace local and remote output directories.
    """
    release = Path(release_dir).resolve()
    predictions = Path(predictions_dir).resolve()
    existing = [predictions / name for name in OUTPUT_DIRECTORIES if (predictions / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{existing} exist; pass --overwrite to replace them")
    remote_release = upload_files(release, RELEASE_FILES, PurePosixPath("releases", release.name))
    remote_predictions = upload_files(
        predictions, (PREDICTIONS_FILE,), PurePosixPath("scoring", predictions.name)
    )
    record: dict[str, object] = {
        "started_at": utc_timestamp(),
        "launcher": f"modal:1x{GPU}",
        "release": {"local_path": str(release), "path": remote_release},
        "predictions": {
            "local_path": str(predictions),
            "path": remote_predictions,
            "sha256": sha256((predictions / PREDICTIONS_FILE).read_bytes()).hexdigest(),
        },
        "training_release": training_release,
        "faithfulness_runtime": {"device": "cuda", "batch_size": NLI_BATCH_SIZE},
        "code": collect_code_revision(),
    }
    metrics = score_on_gpu.remote(remote_release, remote_predictions, training_release, overwrite)
    for name in OUTPUT_DIRECTORIES:
        shutil.rmtree(predictions / name, ignore_errors=True)
        count = download_directory(f"{remote_predictions}/{name}", predictions / name)
        logger.info("Downloaded %d files to %s", count, predictions / name)
    write_json(predictions / RUN_RECORD_FILE, {**record, "finished_at": utc_timestamp()})
    for name, summary in metrics.items():
        logger.info("%s, all tasks: %s", name, json.dumps(summary["tasks"]["all"]))
